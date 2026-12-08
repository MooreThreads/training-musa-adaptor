"""TE 2.13 ring attention and Core multimodal context-parallel gradients on MUSA."""

from __future__ import annotations

import functools
import sys
from itertools import pairwise

from ..._engine import AttrPatch
from ...backends import musa_available
from ...ops.attention import (
    configured_attention_selection,
    core_packed_cp_offsets,
    te213_musa_flash_shim,
)

_TARGET = "transformer_engine.pytorch.attention.dot_product_attention.context_parallel"
_BACKEND_TARGET = "transformer_engine.pytorch.attention.dot_product_attention.utils"
_PADDED_RING = "megatron.attention.cp-ring-padded-offsets"
_PADDED_RING_TE220 = _PADDED_RING + ".te220"
_BACKWARD = "megatron.attention.cp-ring-dropout.backward"
_BACKWARD_TE220 = _BACKWARD + ".te220"
_FORWARD = "megatron.attention.cp-ring-dropout.forward"
_FORWARD_TE220 = _FORWARD + ".te220"
_PADDED_SELECTOR_TE220 = "megatron.attention.cp-padded-selector.te220"
_GATES = (
    "transformer_engine >=2.13,<2.14",
    "flash-attn >=2.8,<2.9",
)
_GATES_TE220 = (
    "transformer_engine >=2.20,<2.21",
    "flash-attn >=2.8,<2.9",
)


def _eligible(fa3, layout, options, q, k, v, section):
    import torch

    if fa3 or layout != "bshd" or not 0 < options.get("dropout_p", 0) < 1:
        return False
    if (
        options.get("softmax_scale") is None
        or options.get("softcap")
        or options.get("alibi_slopes") is not None
        or options.get("return_softmax")
        or options.get("window_size_left", -1) != -1
        or options.get("window_size_right", -1) not in (-1, 0)
        or section not in ("diagonal", "lower-triangle", "upper-triangle", "all")
    ):
        return False
    return (
        all(
            type(x) is torch.Tensor and x.ndim == 4 and x.dtype == torch.bfloat16
            for x in (q, k, v)
        )
        and q.device.type == "musa"
        and q.device == k.device == v.device
        and q.shape[0] == k.shape[0]
        and q.shape[2:] == k.shape[2:]
        and k.shape == v.shape
        and q.numel() > 0
        and k.numel() > 0
        and (section != "diagonal" or q.shape[1] == k.shape[1])
        and torch.musa.get_device_capability(q.device) == (3, 1)
    )


def _packed_lse_provider(_patch_id):
    from flash_attn.backends import musa

    if callable(getattr(musa, "_compact_varlen_lse", None)) and callable(
        getattr(musa, "_expand_varlen_lse", None)
    ):
        return musa
    return None


def _packed_tile(provider, fa3, layout, q, options, dimensions=(64, 128)):
    if provider is None or fa3 or layout != "thd" or options.get("dropout_p", 0) != 0:
        return False
    import torch

    return (
        type(q) is torch.Tensor
        and q.ndim == 3
        and q.size(-1) in dimensions
        and q.dtype == torch.bfloat16
        and q.device.type == "musa"
        and torch.musa.get_device_capability(q.device) == (3, 1)
        and configured_attention_selection().policy == "auto"
    )


def _narrow_packed_head_size(provider, fa3, layout, options, section, tensors):
    import torch

    q, k, v = tensors[:3]
    if (
        options.get("softmax_scale") is None
        or options.get("softcap")
        or options.get("alibi_slopes") is not None
        or options.get("return_softmax")
        or options.get("window_size_left", -1) != -1
        or options.get("window_size_right", -1) not in (-1, 0)
        or section not in ("diagonal", "lower-triangle", "upper-triangle", "all")
        or not _packed_tile(provider, fa3, layout, q, options, (16, 32))
    ):
        return None
    if (
        all(
            type(t) is torch.Tensor
            and t.device == q.device
            and t.dtype == q.dtype
            and t.layout == torch.strided
            and t.ndim == 3
            and t.size(-1) == q.size(-1)
            for t in tensors
        )
        and q.numel() > 0
        and k.numel() > 0
        and k.shape == v.shape
        and q.size(1) % k.size(1) == 0
        and all(t.shape == q.shape for t in tensors[3:])
        and not torch.musa.is_current_stream_capturing()
    ):
        return q.size(-1)
    return None


def _pad_ring_heads(tensors, width):
    import torch.nn.functional as F

    return tuple(F.pad(t, (0, 128 - width)) for t in tensors)


def _trim_ring_gradients(gradients, width):
    if width is None:
        return gradients
    return tuple(t[..., :width].contiguous() for t in gradients)


def _blocks(q, k, causal, scale, dropout, seed):
    import torch

    generator = torch.Generator(device=q.device).manual_seed(int(seed))
    key = k.transpose(1, 2).float()
    positions = torch.arange(k.shape[1], device=q.device) if causal else None
    # Bound the temporary score matrices to 1M elements or one complete query row.
    rows = max(1, min(64, 1048576 // (q.shape[0] * q.shape[2] * k.shape[1])))
    for start in range(0, q.shape[1], rows):
        span = slice(start, min(start + rows, q.shape[1]))
        query = q[:, span].transpose(1, 2).float()
        scores = (query @ key.transpose(-1, -2)) * scale
        if positions is not None:
            scores = scores.masked_fill(
                positions > positions[span, None], float("-inf")
            )
        keep = (
            torch.rand(
                scores.shape, device=q.device, dtype=torch.float32, generator=generator
            )
            >= dropout
        )
        yield span, query, key, scores, keep.float() / (1 - dropout)


def _tile_forward(q, k, v, causal, scale, dropout, seed):
    import torch

    outputs, lses = [], []
    with torch.autocast(device_type=q.device.type, enabled=False):
        values = v.transpose(1, 2).float()
        for _, _, _, scores, mask in _blocks(q, k, causal, scale, dropout, seed):
            lses.append(scores.logsumexp(-1))
            outputs.append((scores.softmax(-1) * mask) @ values)
    return (
        torch.cat(outputs, 2).transpose(1, 2).contiguous().to(q.dtype),
        torch.cat(lses, -1),
        seed,
    )


def _tile_backward(q, k, v, causal, scale, dropout, seed, output, dout, global_lse):
    import torch

    dq = []
    with torch.autocast(device_type=q.device.type, enabled=False):
        values = v.transpose(1, 2).float()
        dk = torch.zeros_like(k.transpose(1, 2), dtype=torch.float32)
        dv = torch.zeros_like(values)
        for span, query, key, scores, mask in _blocks(
            q, k, causal, scale, dropout, seed
        ):
            # TE already merged output and LSE across the ring. The per-tile
            # softmax derivative needs the global normalization and dot(dO, O).
            probs = (scores - global_lse[:, :, span, None]).exp()
            dy = dout[:, span].transpose(1, 2).float()
            delta = (dy * output[:, span].transpose(1, 2).float()).sum(-1, keepdim=True)
            ds = probs * ((dy @ values.transpose(-1, -2)) * mask - delta) * scale
            dq.append(ds @ key)
            dk.add_(ds.transpose(-1, -2) @ query)
            dv.add_((probs * mask).transpose(-1, -2) @ dy)
    return tuple(
        t.transpose(1, 2).contiguous().to(q.dtype) for t in (torch.cat(dq, 2), dk, dv)
    )


def _packed_token_positions(offsets, size):
    """Map physical THD rows to sequence, position and logical length on device."""
    import torch

    positions = torch.arange(size, device=offsets.device, dtype=offsets.dtype)
    sequence = torch.searchsorted(offsets[1:], positions, right=True)
    within = positions - offsets.index_select(0, sequence)
    lengths = offsets[1:] - offsets[:-1]
    # Physical storage past the last logical token belongs to an empty sequence.
    lengths = torch.cat((lengths, lengths.new_zeros(1)))
    return sequence, within, lengths.index_select(0, sequence)


def _packed_gqa_backward(q, k, v, dout, output, lse, cu_q, cu_k, scale, causal):
    """One ring tile's derivatives using the output and normalization from all tiles."""
    import torch

    tokens, heads, dim = q.shape
    keys, kv_heads, _ = k.shape
    heads_per_group = heads // kv_heads

    def grouped(tensor):
        # Each GEMM accumulates dK and dV for all query heads sharing one KV head.
        return (
            tensor.transpose(0, 1)
            .reshape(kv_heads, heads_per_group * tensor.size(0), -1)
            .float()
        )

    seq_q, pos_q, len_q = _packed_token_positions(cu_q, tokens)
    seq_k, pos_k, len_k = _packed_token_positions(cu_k, keys)
    valid_q = pos_q < len_q
    valid_k = pos_k < len_k
    key = k.masked_fill(~valid_k[:, None, None], 0).transpose(0, 1).float()
    value = v.masked_fill(~valid_k[:, None, None], 0).transpose(0, 1).float()
    dq = torch.empty_like(q)
    dk = torch.zeros_like(key)
    dv = torch.zeros_like(value)
    # Limit score storage to one million elements or one full query row.
    rows = max(1, min(64, (1 << 20) // (keys * heads)))
    with torch.autocast(device_type=q.device.type, enabled=False):
        for start in range(0, tokens, rows):
            span = slice(start, start + rows)
            count = q[span].size(0)
            padding = ~valid_q[span, None, None]
            query = grouped(q[span].masked_fill(padding, 0))
            grad = grouped(dout[span].masked_fill(padding, 0))
            scores = ((query @ key.transpose(1, 2)) * scale).view(heads, count, keys)
            keep = (
                (seq_q[span, None] == seq_k[None]) & valid_q[span, None] & valid_k[None]
            )
            if causal:
                keep &= (
                    pos_k[None] <= pos_q[span, None] + len_k[None] - len_q[span, None]
                )
            log_prob = (scores - lse[:, span, None]).masked_fill(
                ~keep[None], -float("inf")
            )
            prob = log_prob.exp().reshape(kv_heads, heads_per_group * count, keys)
            delta = (grad * grouped(output[span].masked_fill(padding, 0))).sum(
                -1, keepdim=True
            )
            grad_scores = prob * ((grad @ value.transpose(1, 2)) - delta) * scale
            dq[span] = (grad_scores @ key).view(heads, count, dim).transpose(0, 1)
            dk.add_(grad_scores.transpose(1, 2) @ query)
            dv.add_(prob.transpose(1, 2) @ grad)
    return (
        dq,
        dk.transpose(0, 1).contiguous().to(k.dtype),
        dv.transpose(0, 1).contiguous().to(v.dtype),
    )


def _forward(original):
    if not musa_available() or not te213_musa_flash_shim():
        return None
    import torch

    packed = _packed_lse_provider(_FORWARD)
    is_graph_capturing = original.__globals__["is_graph_capturing"]

    @functools.wraps(original)
    def forward(
        use_flash_attn_3,
        qkv_format,
        fa_forward_kwargs,
        flash_attn_fwd,
        max_seqlen_q,
        max_seqlen_kv,
        q_part,
        k_part,
        v_part,
        cu_seqlens_q_per_step,
        cu_seqlens_kv_per_step,
        section,
    ):
        options = fa_forward_kwargs
        if (
            _eligible(
                use_flash_attn_3, qkv_format, options, q_part, k_part, v_part, section
            )
            and configured_attention_selection().policy == "auto"
            and not is_graph_capturing()
        ):
            # Draw from TE's active device RNG stream. A private generator
            # reproduces this tile in backward, leaving the model's RNG alone.
            seed = (
                torch.empty((), device=q_part.device, dtype=torch.int64).random_().cpu()
            )
            return _tile_forward(
                q_part,
                k_part,
                v_part,
                section == "diagonal",
                options["softmax_scale"],
                options["dropout_p"],
                seed,
            )
        inputs = (q_part, k_part, v_part)
        width = _narrow_packed_head_size(
            packed, use_flash_attn_3, qkv_format, options, section, inputs
        )
        if width is not None:
            q_part, k_part, v_part = _pad_ring_heads(inputs, width)
        result = original(
            use_flash_attn_3,
            qkv_format,
            fa_forward_kwargs,
            flash_attn_fwd,
            max_seqlen_q,
            max_seqlen_kv,
            q_part,
            k_part,
            v_part,
            cu_seqlens_q_per_step,
            cu_seqlens_kv_per_step,
            section,
        )
        if width is not None:
            out, lse, rng = result
            result = out[..., :width].contiguous(), lse, rng
        if _packed_tile(packed, use_flash_attn_3, qkv_format, q_part, options):
            out, lse, rng = result
            if lse.ndim == 3:
                # TE merges tiles in [heads, packed tokens]. MATE already emits this layout.
                limit = (
                    max_seqlen_q // 2 if section == "upper-triangle" else max_seqlen_q
                )
                lse = packed._compact_varlen_lse(
                    lse, cu_seqlens_q_per_step, q_part.size(0), limit
                )
                return out, lse, rng
        return result

    return forward


def _backward(original):
    if not musa_available() or not te213_musa_flash_shim():
        return None
    import torch

    packed = _packed_lse_provider(_BACKWARD)

    @functools.wraps(original)
    def backward(
        use_flash_attn_3,
        qkv_format,
        max_seqlen_q,
        max_seqlen_kv,
        cu_seqlens_q_per_step,
        cu_seqlens_kv_per_step,
        step,
        cp_size,
        fa_backward_kwargs,
        flash_attn_bwd,
        rng_states,
        softmax_lse,
        softmax_lse_,
        q_part,
        k_part,
        v_part,
        out_part,
        dout_part,
        section,
    ):
        # Native FA2 returns a device RNG state. The paired fallback saves a
        # CPU scalar so backward recognizes the exact forward implementation.
        seed = rng_states[cp_size - step - 1]
        if (
            type(seed) is torch.Tensor
            and seed.ndim == 0
            and seed.device.type == "cpu"
            and seed.dtype == torch.int64
            and _eligible(
                use_flash_attn_3,
                qkv_format,
                fa_backward_kwargs,
                q_part,
                k_part,
                v_part,
                section,
            )
        ):
            lse = softmax_lse_ if section == "upper-triangle" else softmax_lse
            return _tile_backward(
                q_part,
                k_part,
                v_part,
                section == "diagonal",
                fa_backward_kwargs["softmax_scale"],
                fa_backward_kwargs["dropout_p"],
                seed,
                out_part,
                dout_part,
                lse,
            )
        inputs = (q_part, k_part, v_part, out_part, dout_part)
        width = _narrow_packed_head_size(
            packed, use_flash_attn_3, qkv_format, fa_backward_kwargs, section, inputs
        )
        if width is not None:
            q_part, k_part, v_part, out_part, dout_part = _pad_ring_heads(inputs, width)
        if _packed_tile(
            packed, use_flash_attn_3, qkv_format, q_part, fa_backward_kwargs
        ):
            upper = section == "upper-triangle"
            active_lse = softmax_lse_ if upper else softmax_lse
            index = cp_size - step - 1
            cu_q = (
                None if cu_seqlens_q_per_step is None else cu_seqlens_q_per_step[index]
            )
            cu_k = (
                None
                if cu_seqlens_kv_per_step is None
                else cu_seqlens_kv_per_step[index]
            )
            if (
                cp_size in (2, 4)
                and section in ("diagonal", "lower-triangle", "upper-triangle", "all")
                and fa_backward_kwargs.get("deterministic") is True
                and fa_backward_kwargs.get("softmax_scale") is not None
                and not fa_backward_kwargs.get("softcap")
                and fa_backward_kwargs.get("alibi_slopes") is None
                and fa_backward_kwargs.get("window_size_left", -1) == -1
                and fa_backward_kwargs.get("window_size_right", -1) in (-1, 0)
                and all(
                    type(t) is torch.Tensor
                    and t.device == q_part.device
                    and t.dtype == q_part.dtype
                    for t in (k_part, v_part, out_part, dout_part)
                )
                and k_part.ndim == 3
                and k_part.shape == v_part.shape
                and k_part.size(0) > 0
                and q_part.size(0) > 0
                and k_part.size(2) == q_part.size(2)
                and q_part.size(1) > k_part.size(1) > 0
                and q_part.size(1) % k_part.size(1) == 0
                and dout_part.shape == out_part.shape == q_part.shape
                and type(active_lse) is torch.Tensor
                and active_lse.device == q_part.device
                and active_lse.dtype == torch.float32
                and active_lse.shape == (q_part.size(1), q_part.size(0))
                and cu_q is not None
                and cu_k is not None
                and all(
                    type(t) is torch.Tensor
                    and t.device == q_part.device
                    and t.dtype == torch.int32
                    and t.ndim == 1
                    for t in (cu_q, cu_k)
                )
                and cu_q.numel() == cu_k.numel() >= 2
                and not torch.musa.is_current_stream_capturing()
            ):
                grads = _packed_gqa_backward(
                    q_part,
                    k_part,
                    v_part,
                    dout_part,
                    out_part,
                    active_lse,
                    cu_q,
                    cu_k,
                    fa_backward_kwargs["softmax_scale"],
                    section == "diagonal",
                )
                return _trim_ring_gradients(grads, width)
            if not packed._same_api_enabled() and active_lse.ndim == 2:
                # The default muDNN backward consumes padded LSE. The vendor
                # MATE path accepts this layout and compacts it internally.
                limit = max_seqlen_q // 2 if upper else max_seqlen_q
                padded = packed._expand_varlen_lse(
                    active_lse, cu_q, q_part.size(0), limit
                )
                if upper:
                    softmax_lse_ = padded
                else:
                    softmax_lse = padded
        grads = original(
            use_flash_attn_3,
            qkv_format,
            max_seqlen_q,
            max_seqlen_kv,
            cu_seqlens_q_per_step,
            cu_seqlens_kv_per_step,
            step,
            cp_size,
            fa_backward_kwargs,
            flash_attn_bwd,
            rng_states,
            softmax_lse,
            softmax_lse_,
            q_part,
            k_part,
            v_part,
            out_part,
            dout_part,
            section,
        )
        return _trim_ring_gradients(grads, width)

    return backward


def _local_valid_tokens(actual, physical, count, size, rank):
    """Find the real tokens in this rank's two mirror-image chunks of each sequence."""
    import torch

    offsets = physical // size
    position = torch.arange(count, device=physical.device)
    sequence = torch.bucketize(
        position, offsets[1:].to(position.dtype).contiguous(), right=True
    )
    within = position - offsets.index_select(0, sequence)
    half = ((offsets[1:] - offsets[:-1]) // 2).index_select(0, sequence)
    location = torch.where(
        within < half, rank * half + within, (2 * size - rank - 2) * half + within
    )
    return location < (actual[1:] - actual[:-1]).index_select(0, sequence)


def _mask_packed_tokens(tensor, valid):
    return tensor.masked_fill((~valid).view(-1, *([1] * (tensor.ndim - 1))), 0)


def _physical_self_offsets(
    torch, logical_q, logical_k, physical_q, physical_k, q, size
):
    core_offsets = core_packed_cp_offsets.get()
    if core_offsets is not None and logical_q is physical_q and logical_k is physical_k:
        # FA2 passes the logical lengths twice. Associate only this Core call's own
        # tensors with the physical offsets that were present before backend selection.
        source_q, source_k, storage_q, storage_k = core_offsets
        if source_q is logical_q and source_k is logical_k:
            physical_q, physical_k = storage_q, storage_k
    offsets = (logical_q, logical_k, physical_q, physical_k)
    if any(
        type(x) is not torch.Tensor
        or x.device != q.device
        or x.dtype != torch.int32
        or x.ndim != 1
        or not x.is_contiguous()
        for x in offsets
    ):
        return None
    if logical_q.numel() < 2 or any(x.shape != logical_q.shape for x in offsets[1:]):
        return None
    if logical_q is physical_q and logical_k is physical_k:
        return None
    actual, keys, physical, key_storage = torch.stack(offsets).cpu().tolist()
    if actual != keys or physical != key_storage or actual == physical:
        return None
    if actual[0] or physical[0] or physical[-1] != size * q.size(0):
        return None
    lengths = [end - start for start, end in pairwise(actual)]
    spans = [end - start for start, end in pairwise(physical)]
    if any(
        length < 0 or length > span or span % (2 * size)
        for length, span in zip(lengths, spans, strict=True)
    ):
        return None
    return logical_q, physical_q, max(spans)


def _padded_causal_ring(original):
    if not musa_available() or not te213_musa_flash_shim():
        return None
    if _packed_lse_provider(_PADDED_RING) is None:
        return None
    import torch

    @functools.wraps(original)
    def ring(
        is_training,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_kv,
        max_seqlen_q,
        max_seqlen_kv,
        cu_seqlens_q_padded,
        cu_seqlens_kv_padded,
        dropout_p,
        cp_group,
        cp_global_ranks,
        cp_stream,
        cp_comm_type,
        softmax_scale=None,
        qkv_format="bshd",
        attn_mask_type="causal",
        attn_bias_type="no_bias",
        attn_bias=None,
        deterministic=False,
        use_fused_attention=False,
        window_size=None,
        fp8=False,
        fp8_meta=None,
        quantizers=None,
        pad_between_seqs=False,
        use_flash_attn_3=False,
        softmax_type="vanilla",
        softmax_offset=None,
        fp8_output=False,
        layer_number=1,
        return_max_logit=False,
    ):
        valid = None
        if (
            qkv_format == "thd"
            and cp_comm_type == "p2p"
            and attn_mask_type in ("causal", "padding_causal")
            and not use_fused_attention
            and not use_flash_attn_3
            and dropout_p == 0
            and not fp8
            and not fp8_output
            and not return_max_logit
            and attn_bias_type == "no_bias"
            and attn_bias is None
            and softmax_type == "vanilla"
            and softmax_offset is None
            and window_size in (None, (-1, -1), (-1, 0))
            and type(max_seqlen_q) is int
            and type(max_seqlen_kv) is int
            and all(
                type(t) is torch.Tensor
                and t.layout == torch.strided
                and t.ndim == 3
                and t.device.type == "musa"
                and t.dtype == torch.bfloat16
                for t in (q, k, v)
            )
            and q.device == k.device == v.device
            and q.size(0) > 0
            and k.shape == v.shape
            and k.size(0) == q.size(0)
            and q.size(2) == k.size(2)
            and q.size(2) in (64, 128)
            and q.size(1) > 0
            and k.size(1) > 0
            and q.size(1) % k.size(1) == 0
            and isinstance(cp_group, torch.distributed.ProcessGroup)
            and cp_group.size() in (2, 4)
            and configured_attention_selection().policy == "auto"
            and not torch.compiler.is_compiling()
            and not torch._C._are_functorch_transforms_active()
            and torch.autograd.forward_ad._current_level < 0
            and not torch.musa.is_current_stream_capturing()
            and torch.musa.get_device_capability(q.device) == (3, 1)
        ):
            size = cp_group.size()
            layout = _physical_self_offsets(
                torch,
                cu_seqlens_q,
                cu_seqlens_kv,
                cu_seqlens_q_padded,
                cu_seqlens_kv_padded,
                q,
                size,
            )
            if layout is not None:
                actual, physical, longest = layout
                valid = _local_valid_tokens(
                    actual, physical, q.size(0), size, cp_group.rank()
                )
                q, k, v = (_mask_packed_tokens(t, valid) for t in (q, k, v))
                # Causality keeps valid queries from attending to later padding
                # in their own sequence. Every sequence retains its storage interval.
                cu_seqlens_q = cu_seqlens_kv = cu_seqlens_q_padded = (
                    cu_seqlens_kv_padded
                ) = physical
                max_seqlen_q = max(max_seqlen_q, longest)
                max_seqlen_kv = max(max_seqlen_kv, longest)
                pad_between_seqs = False
        output = original(
            is_training,
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_kv,
            max_seqlen_q,
            max_seqlen_kv,
            cu_seqlens_q_padded,
            cu_seqlens_kv_padded,
            dropout_p,
            cp_group,
            cp_global_ranks,
            cp_stream,
            cp_comm_type,
            softmax_scale=softmax_scale,
            qkv_format=qkv_format,
            attn_mask_type=attn_mask_type,
            attn_bias_type=attn_bias_type,
            attn_bias=attn_bias,
            deterministic=deterministic,
            use_fused_attention=use_fused_attention,
            window_size=window_size,
            fp8=fp8,
            fp8_meta=fp8_meta,
            quantizers=quantizers,
            pad_between_seqs=pad_between_seqs,
            use_flash_attn_3=use_flash_attn_3,
            softmax_type=softmax_type,
            softmax_offset=softmax_offset,
            fp8_output=fp8_output,
            layer_number=layer_number,
            return_max_logit=return_max_logit,
        )
        return _mask_packed_tokens(output, valid) if valid is not None else output

    return ring


def _has_padded_offsets(torch, logical_q, logical_k, physical_q, physical_k):
    for logical, physical in ((logical_q, physical_q), (logical_k, physical_k)):
        if (
            type(logical) is torch.Tensor
            and type(physical) is torch.Tensor
            and physical is not logical
            and (
                logical.shape != physical.shape
                or logical.device != physical.device
                or not torch.equal(logical, physical)
            )
        ):
            return True
    return False


def _padded_ring_te220_active() -> bool:
    module = sys.modules.get(_TARGET)
    if module is None:
        return False
    return bool(
        getattr(
            getattr(module, "attn_forward_func_with_cp", None),
            "_tma_padded_ring_te220",
            False,
        )
    )


def _forward_te220(original):
    if not musa_available() or not te213_musa_flash_shim():
        return None
    import torch

    packed = _packed_lse_provider(_FORWARD_TE220)
    is_graph_capturing = original.__globals__["is_graph_capturing"]

    @functools.wraps(original)
    def forward(
        use_flash_attn_3,
        use_flash_attn_4,
        qkv_format,
        fa_forward_kwargs,
        flash_attn_fwd,
        max_seqlen_q,
        max_seqlen_kv,
        pad_between_seqs,
        cu_seqlens_q_padded,
        cu_seqlens_kv_padded,
        q_part,
        k_part,
        v_part,
        cu_seqlens_q_per_step,
        cu_seqlens_kv_per_step,
        section,
    ):
        fa_new = use_flash_attn_3 or use_flash_attn_4
        options = fa_forward_kwargs
        if (
            _eligible(fa_new, qkv_format, options, q_part, k_part, v_part, section)
            and configured_attention_selection().policy == "auto"
            and not is_graph_capturing()
        ):
            seed = (
                torch.empty((), device=q_part.device, dtype=torch.int64).random_().cpu()
            )
            return _tile_forward(
                q_part,
                k_part,
                v_part,
                section == "diagonal",
                options["softmax_scale"],
                options["dropout_p"],
                seed,
            )
        inputs = (q_part, k_part, v_part)
        width = _narrow_packed_head_size(
            packed, fa_new, qkv_format, options, section, inputs
        )
        if width is not None:
            q_part, k_part, v_part = _pad_ring_heads(inputs, width)
        result = original(
            use_flash_attn_3,
            use_flash_attn_4,
            qkv_format,
            fa_forward_kwargs,
            flash_attn_fwd,
            max_seqlen_q,
            max_seqlen_kv,
            pad_between_seqs,
            cu_seqlens_q_padded,
            cu_seqlens_kv_padded,
            q_part,
            k_part,
            v_part,
            cu_seqlens_q_per_step,
            cu_seqlens_kv_per_step,
            section,
        )
        if width is not None:
            out, lse, rng = result
            result = out[..., :width].contiguous(), lse, rng
        if _packed_tile(packed, fa_new, qkv_format, q_part, options):
            out, lse, rng = result
            if lse.ndim == 3:
                limit = (
                    max_seqlen_q // 2 if section == "upper-triangle" else max_seqlen_q
                )
                lse = packed._compact_varlen_lse(
                    lse, cu_seqlens_q_per_step, q_part.size(0), limit
                )
                return out, lse, rng
        return result

    return forward


def _backward_te220(original):
    if not musa_available() or not te213_musa_flash_shim():
        return None
    import torch

    packed = _packed_lse_provider(_BACKWARD_TE220)

    @functools.wraps(original)
    def backward(
        use_flash_attn_3,
        use_flash_attn_4,
        qkv_format,
        max_seqlen_q,
        max_seqlen_kv,
        cu_seqlens_q_per_step,
        cu_seqlens_kv_per_step,
        step,
        cp_size,
        fa_backward_kwargs,
        flash_attn_bwd,
        rng_states,
        softmax_lse,
        softmax_lse_,
        pad_between_seqs,
        cu_seqlens_q_padded,
        cu_seqlens_kv_padded,
        q_part,
        k_part,
        v_part,
        out_part,
        dout_part,
        section,
    ):
        fa_new = use_flash_attn_3 or use_flash_attn_4
        seed = rng_states[cp_size - step - 1]
        if (
            type(seed) is torch.Tensor
            and seed.ndim == 0
            and seed.device.type == "cpu"
            and seed.dtype == torch.int64
            and _eligible(
                fa_new,
                qkv_format,
                fa_backward_kwargs,
                q_part,
                k_part,
                v_part,
                section,
            )
        ):
            lse = softmax_lse_ if section == "upper-triangle" else softmax_lse
            return _tile_backward(
                q_part,
                k_part,
                v_part,
                section == "diagonal",
                fa_backward_kwargs["softmax_scale"],
                fa_backward_kwargs["dropout_p"],
                seed,
                out_part,
                dout_part,
                lse,
            )
        inputs = (q_part, k_part, v_part, out_part, dout_part)
        width = _narrow_packed_head_size(
            packed, fa_new, qkv_format, fa_backward_kwargs, section, inputs
        )
        if width is not None:
            q_part, k_part, v_part, out_part, dout_part = _pad_ring_heads(inputs, width)
        if _packed_tile(packed, fa_new, qkv_format, q_part, fa_backward_kwargs):
            upper = section == "upper-triangle"
            active_lse = softmax_lse_ if upper else softmax_lse
            index = cp_size - step - 1
            cu_q = (
                None if cu_seqlens_q_per_step is None else cu_seqlens_q_per_step[index]
            )
            cu_k = (
                None
                if cu_seqlens_kv_per_step is None
                else cu_seqlens_kv_per_step[index]
            )
            if (
                cp_size in (2, 4)
                and section in ("diagonal", "lower-triangle", "upper-triangle", "all")
                and fa_backward_kwargs.get("deterministic") is True
                and fa_backward_kwargs.get("softmax_scale") is not None
                and not fa_backward_kwargs.get("softcap")
                and fa_backward_kwargs.get("alibi_slopes") is None
                and fa_backward_kwargs.get("window_size_left", -1) == -1
                and fa_backward_kwargs.get("window_size_right", -1) in (-1, 0)
                and all(
                    type(t) is torch.Tensor
                    and t.device == q_part.device
                    and t.dtype == q_part.dtype
                    for t in (k_part, v_part, out_part, dout_part)
                )
                and k_part.ndim == 3
                and k_part.shape == v_part.shape
                and k_part.size(0) > 0
                and q_part.size(0) > 0
                and k_part.size(2) == q_part.size(2)
                and q_part.size(1) > k_part.size(1) > 0
                and q_part.size(1) % k_part.size(1) == 0
                and dout_part.shape == out_part.shape == q_part.shape
                and type(active_lse) is torch.Tensor
                and active_lse.device == q_part.device
                and active_lse.dtype == torch.float32
                and active_lse.shape == (q_part.size(1), q_part.size(0))
                and cu_q is not None
                and cu_k is not None
                and all(
                    type(t) is torch.Tensor
                    and t.device == q_part.device
                    and t.dtype == torch.int32
                    and t.ndim == 1
                    for t in (cu_q, cu_k)
                )
                and cu_q.numel() == cu_k.numel() >= 2
                and not torch.musa.is_current_stream_capturing()
            ):
                grads = _packed_gqa_backward(
                    q_part,
                    k_part,
                    v_part,
                    dout_part,
                    out_part,
                    active_lse,
                    cu_q,
                    cu_k,
                    fa_backward_kwargs["softmax_scale"],
                    section == "diagonal",
                )
                return _trim_ring_gradients(grads, width)
            if not packed._same_api_enabled() and active_lse.ndim == 2:
                limit = max_seqlen_q // 2 if upper else max_seqlen_q
                padded = packed._expand_varlen_lse(
                    active_lse, cu_q, q_part.size(0), limit
                )
                if upper:
                    softmax_lse_ = padded
                else:
                    softmax_lse = padded
        grads = original(
            use_flash_attn_3,
            use_flash_attn_4,
            qkv_format,
            max_seqlen_q,
            max_seqlen_kv,
            cu_seqlens_q_per_step,
            cu_seqlens_kv_per_step,
            step,
            cp_size,
            fa_backward_kwargs,
            flash_attn_bwd,
            rng_states,
            softmax_lse,
            softmax_lse_,
            pad_between_seqs,
            cu_seqlens_q_padded,
            cu_seqlens_kv_padded,
            q_part,
            k_part,
            v_part,
            out_part,
            dout_part,
            section,
        )
        return _trim_ring_gradients(grads, width)

    return backward


def _padded_causal_ring_te220(original):
    if not musa_available() or not te213_musa_flash_shim():
        return None
    if _packed_lse_provider(_PADDED_RING_TE220) is None:
        return None
    import inspect

    import torch

    default_lb = (
        inspect.signature(original).parameters["load_balancing_strategy"].default
    )

    @functools.wraps(original)
    def ring(
        is_training,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_kv,
        max_seqlen_q,
        max_seqlen_kv,
        cu_seqlens_q_padded,
        cu_seqlens_kv_padded,
        dropout_p,
        cp_group,
        cp_global_ranks,
        cp_stream,
        cp_comm_type,
        softmax_scale=None,
        qkv_format="bshd",
        attn_mask_type="causal",
        attn_bias_type="no_bias",
        attn_bias=None,
        deterministic=False,
        use_fused_attention=False,
        window_size=None,
        softcap=0.0,
        fp8=False,
        fp8_meta=None,
        quantizers=None,
        pad_between_seqs=False,
        use_flash_attn_3=False,
        use_flash_attn_4=False,
        softmax_type="vanilla",
        softmax_offset=None,
        fp8_output=False,
        layer_number=1,
        return_max_logit=False,
        load_balancing_strategy=default_lb,
    ):
        valid = None
        if (
            qkv_format == "thd"
            and cp_comm_type == "p2p"
            and attn_mask_type in ("causal", "padding_causal")
            and not use_fused_attention
            and not use_flash_attn_3
            and not use_flash_attn_4
            and dropout_p == 0
            and not softcap
            and not fp8
            and not fp8_output
            and not return_max_logit
            and attn_bias_type == "no_bias"
            and attn_bias is None
            and softmax_type == "vanilla"
            and softmax_offset is None
            and window_size in (None, (-1, -1), (-1, 0))
            and load_balancing_strategy == default_lb
            and type(max_seqlen_q) is int
            and type(max_seqlen_kv) is int
            and all(
                type(t) is torch.Tensor
                and t.layout == torch.strided
                and t.ndim == 3
                and t.device.type == "musa"
                and t.dtype == torch.bfloat16
                for t in (q, k, v)
            )
            and q.device == k.device == v.device
            and q.size(0) > 0
            and k.shape == v.shape
            and k.size(0) == q.size(0)
            and q.size(2) == k.size(2)
            and q.size(2) in (64, 128)
            and q.size(1) > 0
            and k.size(1) > 0
            and q.size(1) % k.size(1) == 0
            and isinstance(cp_group, torch.distributed.ProcessGroup)
            and cp_group.size() in (2, 4)
            and configured_attention_selection().policy == "auto"
            and not torch.compiler.is_compiling()
            and not torch._C._are_functorch_transforms_active()
            and torch.autograd.forward_ad._current_level < 0
            and not torch.musa.is_current_stream_capturing()
            and torch.musa.get_device_capability(q.device) == (3, 1)
        ):
            size = cp_group.size()
            layout = _physical_self_offsets(
                torch,
                cu_seqlens_q,
                cu_seqlens_kv,
                cu_seqlens_q_padded,
                cu_seqlens_kv_padded,
                q,
                size,
            )
            if layout is not None:
                actual, physical, longest = layout
                valid = _local_valid_tokens(
                    actual, physical, q.size(0), size, cp_group.rank()
                )
                q, k, v = (_mask_packed_tokens(t, valid) for t in (q, k, v))
                cu_seqlens_q = cu_seqlens_kv = cu_seqlens_q_padded = (
                    cu_seqlens_kv_padded
                ) = physical
                max_seqlen_q = max(max_seqlen_q, longest)
                max_seqlen_kv = max(max_seqlen_kv, longest)
                pad_between_seqs = False
        if (
            valid is None
            and pad_between_seqs
            and qkv_format == "thd"
            and cp_comm_type == "p2p"
            and not use_fused_attention
            and not use_flash_attn_3
            and not use_flash_attn_4
            and type(q) is torch.Tensor
            and q.device.type == "musa"
            and torch.musa.get_device_capability(q.device) == (3, 1)
            and _has_padded_offsets(
                torch,
                cu_seqlens_q,
                cu_seqlens_kv,
                cu_seqlens_q_padded,
                cu_seqlens_kv_padded,
            )
        ):
            raise RuntimeError(
                "MUSA FA2 padded THD context parallel only supports BF16 causal "
                "self-attention (D64/D128, CP2/CP4) with matching Q/KV sequence offsets."
            )
        output = original(
            is_training,
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_kv,
            max_seqlen_q,
            max_seqlen_kv,
            cu_seqlens_q_padded,
            cu_seqlens_kv_padded,
            dropout_p,
            cp_group,
            cp_global_ranks,
            cp_stream,
            cp_comm_type,
            softmax_scale=softmax_scale,
            qkv_format=qkv_format,
            attn_mask_type=attn_mask_type,
            attn_bias_type=attn_bias_type,
            attn_bias=attn_bias,
            deterministic=deterministic,
            use_fused_attention=use_fused_attention,
            window_size=window_size,
            softcap=softcap,
            fp8=fp8,
            fp8_meta=fp8_meta,
            quantizers=quantizers,
            pad_between_seqs=pad_between_seqs,
            use_flash_attn_3=use_flash_attn_3,
            use_flash_attn_4=use_flash_attn_4,
            softmax_type=softmax_type,
            softmax_offset=softmax_offset,
            fp8_output=fp8_output,
            layer_number=layer_number,
            return_max_logit=return_max_logit,
            load_balancing_strategy=load_balancing_strategy,
        )
        return _mask_packed_tokens(output, valid) if valid is not None else output

    ring.__dict__["_tma_padded_ring_te220"] = True
    return ring


def _padded_cp_backend_selector_te220(original):
    """Allow FA2 backend selection for padded THD CP rings handled by _padded_causal_ring_te220."""
    if not musa_available() or not te213_musa_flash_shim():
        return None
    if _packed_lse_provider(_PADDED_SELECTOR_TE220) is None:
        return None
    import os
    from dataclasses import replace as dc_replace

    import torch

    @functools.wraps(original)
    def get_attention_backend(attention_params=None):
        result = original(attention_params)
        if (
            attention_params is None
            or any(result[5])
            or not getattr(attention_params, "pad_between_seqs", False)
            or not getattr(attention_params, "context_parallel", False)
        ):
            return result
        if (
            _padded_ring_te220_active()
            and getattr(attention_params, "cp_comm_type", None) == "p2p"
            and getattr(attention_params, "cp_size", 1) in (2, 4)
            and getattr(attention_params, "qkv_type", torch.Tensor) is torch.Tensor
            and getattr(attention_params, "qkv_dtype", None) == torch.bfloat16
            and getattr(attention_params, "qkv_layout", None)
            in ("thd_thd_thd", "t3hd", "th3d", "thd_t2hd", "thd_th2d")
            and getattr(attention_params, "attn_mask_type", None)
            in ("causal", "padding_causal")
            and type(getattr(attention_params, "max_seqlen_q", None)) is int
            and type(getattr(attention_params, "max_seqlen_kv", None)) is int
            and attention_params.max_seqlen_q == attention_params.max_seqlen_kv
            and attention_params.max_seqlen_q > 0
            and getattr(attention_params, "num_tokens_q", 0)
            == getattr(attention_params, "num_tokens_kv", 0)
            and getattr(attention_params, "num_heads", 0) > 0
            and getattr(attention_params, "num_gqa_groups", 0) > 0
            and attention_params.num_heads % attention_params.num_gqa_groups == 0
            and getattr(attention_params, "head_dim_qk", None)
            == getattr(attention_params, "head_dim_v", None)
            and getattr(attention_params, "head_dim_qk", None) in (64, 128)
            and getattr(attention_params, "attention_dropout", 0.0) == 0.0
            and not getattr(attention_params, "softcap", 0.0)
            and not getattr(attention_params, "fp8", False)
            and not getattr(attention_params, "fp8_output", False)
            and not getattr(attention_params, "return_max_logit", False)
            and getattr(attention_params, "core_attention_bias_type", "no_bias")
            == "no_bias"
            and not getattr(attention_params, "core_attention_bias_shape", None)
            and getattr(attention_params, "softmax_type", "vanilla") == "vanilla"
            and getattr(attention_params, "window_size", None)
            in (None, (-1, -1), (-1, 0))
            and getattr(attention_params, "inference_params", None) is None
            and not getattr(attention_params, "has_score_mod", False)
            and not getattr(attention_params, "cuda_graph", False)
            and os.environ.get("NVTE_FLASH_ATTN", "1") != "0"
            and os.environ.get("NVTE_FLASH_ATTN_V2", "1") != "0"
            and configured_attention_selection().policy == "auto"
            and not torch.compiler.is_compiling()
            and torch.musa.get_device_capability() == (3, 1)
        ):
            retry = original(dc_replace(attention_params, pad_between_seqs=False))
            if retry[0]:
                return retry
        return result

    return get_attention_backend


def _scatter_sequence_gradient(global_t, cp_size, group):
    import torch

    # Each CP rank receives its sequence slice from every batch. The wire
    # layout is [rank, batch, local_sequence, ...], flattened only across
    # the first two axes for c10d's concatenated reduce_scatter_tensor API.
    local_sequence = global_t.size(1) // cp_size
    packed = global_t.unflatten(1, (cp_size, local_sequence)).movedim(1, 0).contiguous()
    local = global_t.new_empty((global_t.size(0), local_sequence, *global_t.shape[2:]))
    torch.distributed.reduce_scatter_tensor(local, packed.flatten(0, 1), group=group)
    return local


def _multimodal_cp_gradient(original):
    if not musa_available():
        return None
    import torch

    get_size = original.__globals__["get_context_parallel_world_size"]
    get_group = original.__globals__["get_context_parallel_group"]

    @functools.wraps(original)
    def reduce_scatter(global_t):
        if (
            type(global_t) is not torch.Tensor
            or global_t.device.type != "musa"
            or global_t.layout != torch.strided
            or global_t.dtype not in (torch.bfloat16, torch.float32)
            or global_t.ndim < 2
            or global_t.numel() == 0
        ):
            return original(global_t)
        size = get_size()
        if size == 1 or global_t.size(1) % size:
            return original(global_t)
        group = get_group()
        if torch.distributed.get_backend(
            group
        ) != "mccl" or torch.musa.get_device_capability(global_t.device) != (3, 1):
            return original(global_t)
        return _scatter_sequence_gradient(global_t, size, group)

    return reduce_scatter


PATCHES = (
    AttrPatch(
        id="megatron.multimodal.cp-gather-gradient",
        target="megatron.core.models.multimodal.context_parallel:_reduce_scatter_along_second_dim",
        # Audited on torch_musa 2.9.0.post1 and 2.13.0.post1+ea6d1ac:
        # reduce_scatter_tensor packing contract is unchanged.
        version_gates=("megatron-core >=0.20,<0.21", "torch_musa >=2.9,<2.14"),
        replace=_multimodal_cp_gradient,
        rationale="On S5000 the list reduction rejects expanded gradients and can sum the wrong batch slices from strided sequence views.",
        strategy="Pack the sequence slices in process-group rank order and reduce-scatter a single contiguous tensor on the original MCCL group.",
        upstream="Core 0.20.1 multimodal GatherFromContextParallelRanks.backward.",
        remove_when="The MCCL list reduction reproduces the rank-wise adjoint for expanded, strided and batch-major gradients.",
    ),
    AttrPatch(
        id=_BACKWARD,
        target=f"{_TARGET}:cp_p2p_bwd_flash_attn",
        replace=_backward,
        version_gates=_GATES,
        rationale="The MUSA FA2 backend rejects dense ring attention with dropout, and requires a gradient against the ring-wide softmax.",
        strategy="Use TE's global output and LSE to differentiate each ring tile. For deterministic, dropout-free THD grouped-query attention at D64/D128 on CP2/CP4, accumulate all query heads sharing each KV head in fixed FP32 blocks. For dropout-free BF16 THD D16/D32 tiles, zero-extend Q/K/V, O and dO to D128, use the original softmax scale and return only the original gradient columns.",
        upstream="Transformer Engine 2.13 on MUSA, context_parallel.py:cp_p2p_bwd_flash_attn.",
        remove_when="Native FA2 P2P dropout gradients agree with the global masked reference on S5000.",
    ),
    AttrPatch(
        id=_FORWARD,
        target=f"{_TARGET}:cp_p2p_fwd_flash_attn",
        replace=_forward,
        requires=(_BACKWARD,),
        version_gates=_GATES,
        rationale="The S5000 muDNN FA2 shim rejects nonzero attention dropout in the context-parallel P2P ring.",
        strategy="Preserve TE ring communication and causal sections. Compute dense dropout from FP32 score blocks. For dropout-free BF16 THD D16/D32, zero-extend the head to D128 and restore its width after the native forward. Compact padded muDNN LSE with the vendor helper before TE merges D64/D128 tiles.",
        upstream="Transformer Engine 2.13 on MUSA, context_parallel.py:cp_p2p_fwd_flash_attn.",
        remove_when="Native FA2 supports nonzero P2P dropout with correct ring output and gradients on S5000.",
    ),
    AttrPatch(
        id=_PADDED_RING,
        target=f"{_TARGET}:attn_forward_func_with_cp",
        rebind_prefixes=("transformer_engine.pytorch.attention",),
        requires=(_FORWARD, _BACKWARD),
        version_gates=(*_GATES, "torch_musa >=2.9,<2.10"),
        replace=_padded_causal_ring,
        rationale="The vendor FlashAttention interface forwards logical THD lengths as physical offsets to the P2P ring. A padded sequence can then load rows from another sequence.",
        strategy="For BF16 causal self-attention at D64/D128 on CP2/CP4, partition the original physical sequence spans, mask each rank's trailing padding and retain the native communication ring.",
        upstream="Core 0.20.1 TEDotProductAttention._forward and vendor TE 2.13 FlashAttention.forward / attn_forward_func_with_cp.",
        remove_when="The native FA2 ring receives distinct logical and padded offsets and its output and Q/K/V gradients agree with per-sequence dense attention.",
    ),
    AttrPatch(
        id=_BACKWARD_TE220,
        target=f"{_TARGET}:cp_p2p_bwd_flash_attn",
        replace=_backward_te220,
        version_gates=_GATES_TE220,
        rationale="TE 2.20.2 adds use_flash_attn_4, pad_between_seqs, and cu_seqlens_{q,kv}_padded to cp_p2p_bwd_flash_attn while pairing with the same MUSA FA2 2.8.3.post4 shim that rejects dense dropout and needs compact/expanded varlen LSE and deterministic packed GQA backward.",
        strategy="Keep the exact TE 2.20.2 23-parameter signature of cp_p2p_bwd_flash_attn and apply the same MUSA FA2 ring dropout, narrow-head D16/D32 padding, deterministic GQA FP32 accumulation, and varlen LSE expansion handling.",
        upstream="MUSA Transformer Engine 2.20.2+14b44a12 context_parallel.py:cp_p2p_bwd_flash_attn.",
        remove_when="Native FA2 P2P dropout, varlen LSE, and deterministic GQA backward agree with the global masked reference on S5000.",
    ),
    AttrPatch(
        id=_FORWARD_TE220,
        target=f"{_TARGET}:cp_p2p_fwd_flash_attn",
        replace=_forward_te220,
        requires=(_BACKWARD_TE220,),
        version_gates=_GATES_TE220,
        rationale="TE 2.20.2 adds use_flash_attn_4, pad_between_seqs, and cu_seqlens_{q,kv}_padded to cp_p2p_fwd_flash_attn while pairing with the same MUSA FA2 2.8.3.post4 shim.",
        strategy="Keep the exact TE 2.20.2 16-parameter signature of cp_p2p_fwd_flash_attn and apply the same MUSA FA2 ring dropout, narrow-head D16/D32 padding, and varlen LSE compaction before TE merges tiles.",
        upstream="MUSA Transformer Engine 2.20.2+14b44a12 context_parallel.py:cp_p2p_fwd_flash_attn.",
        remove_when="Native FA2 supports nonzero P2P dropout and compact varlen LSE natively on S5000.",
    ),
    AttrPatch(
        id=_PADDED_RING_TE220,
        target=f"{_TARGET}:attn_forward_func_with_cp",
        rebind_prefixes=("transformer_engine.pytorch.attention",),
        requires=(_FORWARD_TE220, _BACKWARD_TE220),
        version_gates=(*_GATES_TE220, "torch_musa >=2.13,<2.14"),
        replace=_padded_causal_ring_te220,
        rationale="TE 2.20.2 adds softcap, use_flash_attn_4, and load_balancing_strategy to attn_forward_func_with_cp; the MUSA FA2 backend still cannot consume padded THD CP offsets directly.",
        strategy="Keep the exact TE 2.20.2 signature of attn_forward_func_with_cp. For BF16 causal self-attention at D64/D128 on CP2/CP4 (DUAL_CHUNK_SWAP), partition the physical sequence spans, mask each rank's trailing padding, and retain the native P2P communication ring.",
        upstream="Core 0.20.1 TEDotProductAttention._forward and MUSA TE 2.20.2+14b44a12 FlashAttention.forward / attn_forward_func_with_cp.",
        remove_when="The native FA2/FusedAttention backend natively supports pad_between_seqs with THD CP on S5000.",
    ),
    AttrPatch(
        id=_PADDED_SELECTOR_TE220,
        target=f"{_BACKEND_TARGET}:get_attention_backend",
        version_gates=(*_GATES_TE220, "torch_musa >=2.13,<2.14"),
        replace=_padded_cp_backend_selector_te220,
        rationale="TE 2.20.2 removed TE 2.13's forced use_flash_attention=True override; when cuDNN FusedAttention is unavailable in MUSA builds, get_attention_backend disables FA2 for pad_between_seqs=True and raises NoBackend before _padded_causal_ring_te220 can run.",
        strategy="Only when original get_attention_backend returns NoBackend on S5000 for the exact BF16 causal D64/D128 CP2/CP4 padded THD P2P window handled by _padded_causal_ring_te220 (and NVTE_FLASH_ATTN is not disabled), retry selection with pad_between_seqs=False so FA2 routes into the padded ring patch.",
        upstream="MUSA Transformer Engine 2.20.2+14b44a12 dot_product_attention/utils.py:get_attention_backend and dot_product_attention.py:2862.",
        remove_when="Remove alongside megatron.attention.cp-ring-padded-offsets.te220 when MUSA TE natively selects a backend for padded THD CP.",
    ),
)
