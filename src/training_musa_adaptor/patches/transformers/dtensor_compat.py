"""Distinguish strided DTensor placements from plain Shard for HF sharding."""

from __future__ import annotations

import copy
import functools
from typing import Any

from ..._engine import AttrPatch


class _StridedPlacementView:
    """The newer HF loader distinguishes strided placements from plain Shard."""

    def __init__(self, placement):
        self._placement = placement

    def is_shard(self, dim=None):
        return False

    def __getattr__(self, name):
        return getattr(self._placement, name)


def replace_shard_tensor(original: Any) -> Any:
    import torch

    distributed = getattr(torch, "distributed", None)
    if distributed is None or not distributed.is_available():
        return None
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        return None
    from torch.distributed.tensor.placement_types import _StridedShard

    @functools.wraps(original)
    def shard_tensor(self, source, tensor_idx=None, device=None, dtype=None):
        if not any(
            isinstance(p, _StridedShard) and p.is_shard() for p in self.placements
        ):
            return original(
                self, source, tensor_idx=tensor_idx, device=device, dtype=dtype
            )
        view = copy.copy(self)
        view.placements = tuple(
            _StridedPlacementView(p) if isinstance(p, _StridedShard) else p
            for p in self.placements
        )
        return original(view, source, tensor_idx=tensor_idx, device=device, dtype=dtype)

    return shard_tensor


PATCHES: tuple[AttrPatch, ...] = (
    AttrPatch(
        id="transformers.dtensor.strided-shard.classification",
        target="transformers.distributed.sharding_utils:DtensorShardOperation.shard_tensor",
        replace=replace_shard_tensor,
        version_gates=("transformers >=5.14,<5.20",),
        rationale="After exposing the size/offset APIs, three loader tests reveal that torch 2.7 classifies _StridedShard as plain Shard and HF consequently reads contiguous instead of interleaved slices.",
        strategy="Decline before importing DTensor when torch.distributed is unavailable; keep real dependency errors visible. Delegate the HF shard-on-read algorithm using a shallow operation view whose strided placements report non-plain shard semantics. Preserve the original operation and torch placement behavior, with no tensor copy, global class rewrite or collective.",
        upstream="transformers/distributed/sharding_utils.py:DtensorShardOperation.shard_tensor; torch 2.7 Placement.is_shard uses isinstance; round report includes independent strided slice tests",
        remove_when="Remove when HF distinguishes strided placements on the supported torch build; rerun 1D/2D same/different-dimension checkpoint slice tests without the patch.",
    ),
)
