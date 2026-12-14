"""Audited LF v1 CP/Ulysses fixes for variable-length MUSA batches."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch

__all__ = [
    "PATCHES",
    "_repair_position_ids",
    "replace_padding_and_split_data",
    "replace_ulysses_forward",
]

_LF = "llamafactory >=0.9.5,<0.9.6"
_BOARD = (_LF, "torch-musa >=2.13,<2.14")


def _is_musa_tensor(value: Any) -> bool:
    return getattr(getattr(value, "device", None), "type", None) == "musa"


def _repair_position_ids(split: Any, original: Any, cp_rank: int) -> Any:
    """Only invent positions for padding; never rewrite actual or packed token positions."""
    import torch

    width, length = split.shape[-1], original.shape[-1]
    start = cp_rank * width
    kept = min(width, max(0, length - start))
    if kept == width:
        return split  # preserve real values, including packed-sequence position resets
    offset = start + kept - length
    extra = torch.arange(
        offset, offset + width - kept, device=split.device, dtype=split.dtype
    )
    if length:
        extra = original[..., -1:] + 1 + extra
    else:
        extra = extra.expand(*split.shape[:-1], width - kept)
    return torch.cat((split[..., :kept], extra), dim=-1)


def replace_padding_and_split_data(original: Any) -> Any:
    """Reuse LF's collective split and repair only MUSA position ids."""

    @functools.wraps(original)
    def padding_and_split_data(
        data: dict[str, Any], device_mesh: Any = None
    ) -> dict[str, Any]:
        position_ids = data.get("position_ids")
        if (
            device_mesh is None
            or position_ids is None
            or not _is_musa_tensor(position_ids)
        ):
            return original(data, device_mesh)
        import torch

        if (
            not isinstance(position_ids, torch.Tensor)
            or position_ids.ndim != 2
            or position_ids.dtype not in (torch.int32, torch.int64)
        ):
            return original(data, device_mesh)
        cp = device_mesh["cp"]
        cp_size, cp_rank = int(cp.size()), int(cp.get_local_rank())
        if cp_size <= 1:
            return original(data, device_mesh)
        result = original(data, device_mesh)
        split = result.get("position_ids")
        if (
            not isinstance(split, torch.Tensor)
            or split.ndim != 2
            or split.shape[-1] == 0
        ):
            return result
        result["position_ids"] = _repair_position_ids(split, position_ids, cp_rank)
        return result

    return padding_and_split_data


def _segment_layout(mask, positions):
    """Compact valid tokens and locate both row starts and LF position resets."""
    import torch

    rows, width = mask.shape
    if positions.shape not in ((rows, width), (1, width)):
        raise ValueError("MUSA Ulysses expects position_ids shaped [B,S] or [1,S]")
    valid = mask.to(torch.bool).reshape(-1).nonzero().flatten()
    if valid.numel() == 0:
        return valid, None, 0
    row = valid // width
    # Qwen can share one row across all samples; index that row without a B*S copy.
    indices = valid % width if positions.size(0) == 1 and rows > 1 else valid
    pos = positions.reshape(-1).index_select(0, indices)
    starts = torch.ones_like(row, dtype=torch.bool)
    starts[1:] = (row[1:] != row[:-1]) | (pos[1:] == 0)
    cuts = starts.nonzero().flatten().to(torch.int32)
    offsets = torch.cat((cuts, cuts.new_tensor([valid.numel()])))
    return valid, offsets, int(offsets.diff().max().item())


def replace_ulysses_forward(original: Any) -> Any:
    """Keep LF's all-to-all and autograd; retain the true geometry on its FA2 call."""
    from copy import copy

    @functools.wraps(original)
    def forward(
        self,
        query,
        key,
        value,
        attention_mask,
        query_length,
        dropout_p=0.0,
        softmax_scale=None,
        position_ids=None,
        causal=True,
        deterministic=False,
        target_dtype=None,
        *args,
    ):
        # Provider type is a group-wide model property, not a rank-local mask
        # decision. A registered child must keep its module, hooks and signature.
        call_self = self
        if position_ids is not None and _is_musa_tensor(query):
            import torch

            if isinstance(self.attn_fn, torch.nn.Module):
                return original(
                    self,
                    query,
                    key,
                    value,
                    attention_mask,
                    query_length,
                    dropout_p,
                    softmax_scale,
                    position_ids,
                    causal,
                    deterministic,
                    target_dtype,
                    *args,
                )
            import torch.distributed as dist

            # The named axis must execute the same collectives on every CP rank.
            # HF may optimize away only *some* ranks' fully valid local mask.
            local = (
                torch.ones(query.shape[:2], device=query.device, dtype=torch.int32)
                if attention_mask is None
                else attention_mask.to(torch.int32).contiguous()
            )
            if local.ndim != 2 or local.shape != query.shape[:2]:
                raise ValueError("MUSA Ulysses expects a 2-D token padding mask")
            pieces = [
                torch.empty_like(local) for _ in range(dist.get_world_size(self.spg))
            ]
            dist.all_gather(pieces, local, group=self.spg)
            global_mask = torch.cat(pieces, dim=1)
            captured = self.attn_fn

            # A call-local proxy: never mutate the live module or a framework global.
            def run_with_layout(q, k, v, mask, **kwargs):
                pos = kwargs.pop("position_ids")  # already gathered by LF
                valid, offsets, max_len = _segment_layout(global_mask, pos)
                if not valid.numel():
                    # An empty reduction keeps each autograd edge without reading
                    # invalid values (including NaN/Inf) or summing large FP16s.
                    return (
                        q.new_zeros((*q.shape[:-1], v.shape[-1]))
                        + q[:0].sum()
                        + k[:0].sum().to(q.dtype)
                        + v[:0].sum().to(q.dtype)
                    )

                def compact(x):
                    return x.flatten(0, 1).index_select(0, valid).unsqueeze(0)

                kwargs.update(
                    query_length=valid.numel(),
                    cu_seq_lens_q=offsets,
                    cu_seq_lens_k=offsets,
                    max_length_q=max_len,
                    max_length_k=max_len,
                )
                y = captured(compact(q), compact(k), compact(v), None, **kwargs)
                if isinstance(y, tuple):
                    y = y[0]
                return (
                    y.new_zeros((q.shape[0] * q.shape[1], *y.shape[2:]))
                    .index_copy(0, valid, y.squeeze(0))
                    .reshape(q.shape[0], q.shape[1], *y.shape[2:])
                )

            call_self = copy(self)
            call_self.attn_fn = run_with_layout
        return original(
            call_self,
            query,
            key,
            value,
            attention_mask,
            query_length,
            dropout_p,
            softmax_scale,
            position_ids,
            causal,
            deterministic,
            target_dtype,
            *args,
        )

    return forward


PATCHES = (
    AttrPatch(
        id="llamafactory.v1.cp.ulysses-position-mask",
        target="llamafactory.v1.plugins.model_plugins.parallelization.ulysses:UlyssesAttention.forward",
        replace=replace_ulysses_forward,
        version_gates=_BOARD,
        rationale=(
            "LF discards the caller attention mask when position ids are gathered; "
            "the MUSA FA2 bridge then routes variable-length GQA into invalid dense SDPA."
        ),
        strategy=(
            "Gather one mask per rank, including ranks with an implicit all-valid shard; respect packed resets and recover zeros for padded queries. "
            "Use explicit varlen intervals for function providers; preserve value width on empty inputs. Leave registered module callbacks to LF."
        ),
        upstream="LLaMA-Factory v0.9.5 v1/plugins/model_plugins/parallelization/ulysses.py:79-166",
        remove_when="LF passes its variable-length mask with gathered position ids; rerun MUSA GQA CP2 parity.",
    ),
    AttrPatch(
        id="llamafactory.v1.cp.position-ids-padding",
        target="llamafactory.v1.plugins.model_plugins.parallelization.sequence_parallel:padding_and_split_data",
        replace=replace_padding_and_split_data,
        version_gates=_BOARD,
        rationale=(
            "LF pads position ids with zero; these create false FA2 varlen boundaries and "
            "drop supervised tokens on variable-length CP batches."
        ),
        strategy=(
            "Reuse LF padding for labels and loss weights and continue only padded positions monotonically, "
            "handle empty sequences, and leave CPU/CUDA/non-CP inputs on LF's original path."
        ),
        upstream="LLaMA-Factory v0.9.5 v1/plugins/model_plugins/parallelization/sequence_parallel.py:padding_and_split_data",
        remove_when="LF preserves monotonic positions and semantic padding in its upstream split.",
    ),
)
