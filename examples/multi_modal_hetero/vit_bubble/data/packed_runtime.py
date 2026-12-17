"""Opt-in process-local packed input helpers; no changes on import."""

import os


def packing_metadata(lengths, width=8192, device="cpu"):
    """Keep each real document; attach unused physical slots to the final one.

    Causal attention/GDN cannot send these masked tail slots back into real
    tokens. Real lengths remain available separately for native mRoPE. This
    avoids constructing a tiny artificial document for padding alone.
    """
    import torch

    lengths = tuple(map(int, lengths))
    if not lengths or min(lengths) <= 0 or sum(lengths) > width:
        raise ValueError((lengths, width))
    real = [0]
    for n in lengths:
        real.append(real[-1] + n)
    physical = list(real)
    physical[-1] = width
    actual_cu = torch.tensor(real, dtype=torch.int32, device=device)
    physical_cu = torch.tensor(physical, dtype=torch.int32, device=device)
    maximum = max(b - a for a, b in zip(physical, physical[1:], strict=False))
    return dict(
        qkv_format="thd",
        cu_seqlens_q=actual_cu,
        cu_seqlens_kv=actual_cu,
        cu_seqlens_q_padded=physical_cu,
        cu_seqlens_kv_padded=physical_cu,
        max_seqlen_q=maximum,
        max_seqlen_kv=maximum,
        total_tokens=width,
    )


def short_segment_plan(offsets, minimum=65):
    """Map a packed GDN call onto the existing two-chunk kernel precondition."""
    offsets = tuple(map(int, offsets))
    if (
        len(offsets) < 2
        or offsets[0] != 0
        or any(a >= b for a, b in zip(offsets, offsets[1:], strict=False))
    ):
        raise ValueError(offsets)
    expanded: list[int] = []
    restore: list[int] = []
    padded: list[int] = [0]
    sentinel = offsets[-1]
    for start, end in zip(offsets, offsets[1:], strict=False):
        n = end - start
        restore.extend(range(len(expanded), len(expanded) + n))
        expanded.extend(range(start, end))
        expanded.extend([sentinel] * max(0, minimum - n))
        padded.append(len(expanded))
    return dict(
        offsets=padded,
        expanded=expanded,
        restore=restore,
        extra=len(expanded) - sentinel,
    )


def wrap_gdn(raw):
    """Preserve real tokens/gradients while serving rare <=64-token documents.

    ``raw`` is the explicitly chosen existing GDN implementation. No fallback
    to dense cross-document computation is allowed. Dense calls pass through.
    """

    def call(q, k, v, g, beta, *, cu_seqlens=None, **kwargs):
        import torch

        if cu_seqlens is None:
            return raw(q, k, v, g, beta, cu_seqlens=None, **kwargs)
        offsets = cu_seqlens.detach().cpu().tolist()
        lengths = [b - a for a, b in zip(offsets, offsets[1:], strict=False)]
        if q.shape[0] != 1 or offsets[-1] != q.shape[1]:
            raise ValueError("Packed GDN needs B1 and complete physical offsets")
        if min(lengths) >= 65:
            return raw(q, k, v, g, beta, cu_seqlens=cu_seqlens, **kwargs)
        if kwargs.get("initial_state") is not None or kwargs.get(
            "output_final_state", False
        ):
            raise ValueError("Short packed documents cannot carry recurrent state")
        plan = short_segment_plan(offsets)
        expanded = torch.tensor(plan["expanded"], device=q.device, dtype=torch.long)
        restore = torch.tensor(plan["restore"], device=q.device, dtype=torch.long)

        def extend(x, value):
            shape = list(x.shape)
            shape[1] = 1
            return (
                torch.cat(
                    [x, torch.full(shape, value, device=x.device, dtype=x.dtype)], dim=1
                )
                .index_select(1, expanded)
                .contiguous()
            )

        # beta=0 has a known derivative boundary in this installed stack.
        # Padding is AFTER a real segment; padded outputs are discarded.
        qq, kk, vv = extend(q, 0), extend(k, 0), extend(v, 0)
        gg, bb = extend(g, -1), extend(beta, 0.5)
        cu = torch.tensor(
            plan["offsets"], device=cu_seqlens.device, dtype=cu_seqlens.dtype
        )
        out, state = raw(qq, kk, vv, gg, bb, cu_seqlens=cu, **kwargs)
        if state is not None:
            raise ValueError("Packed GDN unexpectedly returned final state")
        return out.index_select(1, restore), None

    return call


def install_mimo_dp_hook(step_module, language_key):
    """Select per-language-replica packing metadata AFTER native DP slicing.

    Global MIMO MBS equals language DP size; local MBS must be one for THD.
    The original utility still owns sample/image slicing and encoder balance.
    """
    if os.getenv("DCVLM_PACKED_RUNTIME", "0") != "1":
        raise RuntimeError("DCVLM_PACKED_RUNTIME=1 required for private hook")
    original = step_module._slice_batch_for_colocated

    def sliced(model, batch):
        metadata = batch.get("_dcvlm_packing_by_dp")
        if metadata is None:
            return original(model, batch)
        group = model.mimo_config.module_to_grid_map[language_key].get_pg(["dp"])
        if len(metadata) != group.size() or batch["input_ids"].shape[0] != group.size():
            raise ValueError("This private packed path requires local language MBS1")
        geometry = batch.get("_dcvlm_geometry_by_dp")
        if geometry is not None and len(geometry) != group.size():
            raise ValueError(
                "Packed geometry must have one row for each language DP replica"
            )
        from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule import (
            P1_WIN_SHARD_KEY,
            PREDECODED_MB_KEY,
        )

        p1_win = batch.get(P1_WIN_SHARD_KEY)
        predec = batch.get(PREDECODED_MB_KEY)
        clean = {
            k: v
            for k, v in batch.items()
            if k
            not in (
                "_dcvlm_packing_by_dp",
                "_dcvlm_geometry_by_dp",
                "_dcvlm_input_audit",
                P1_WIN_SHARD_KEY,
                PREDECODED_MB_KEY,
            )
        }
        if clean.get("packing_kwargs") is not None:
            raise ValueError("Conflicting global and per-DP packing metadata")
        result = original(model, clean)
        result["packing_kwargs"] = metadata[group.rank()]
        if geometry is not None:
            rep_geo = geometry[group.rank()]
            result["_dcvlm_geometry"] = rep_geo
            result["visual_grids"] = rep_geo["grids"]
        if p1_win is not None:
            result[P1_WIN_SHARD_KEY] = p1_win
        if predec is not None:
            result[PREDECODED_MB_KEY] = predec
        return result

    step_module._slice_batch_for_colocated = sliced
    return original
