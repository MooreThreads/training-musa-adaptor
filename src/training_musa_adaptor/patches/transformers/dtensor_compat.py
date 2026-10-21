"""Expose the newer Shard size/offset contract before HF consumers execute.

Transformers 5.14 introduced distributed.sharding_utils; 5.13.1 lacks that
consumer. PyTorch 2.7's helper has a return_offset flag defaulting to False,
whereas 2.8's renamed helper always returns the actual offset. Never alias
those methods directly. The vendor gate limits deployment to MUSA 2.7.1.
"""

from __future__ import annotations

import copy
import functools
from typing import Any

from ..._engine import AttrPatch, HookPatch

METHOD_NAMES = ("_local_shard_size_and_offset", "local_shard_size_and_offset")
_owned: list[tuple[Any, str, Any]] = []


def install_methods(shard: Any) -> bool:
    original = shard._local_shard_size_on_dim

    def size_and_offset(
        curr_local_size: int, num_chunks: int, rank: int
    ) -> tuple[int, int]:
        return original(curr_local_size, num_chunks, rank, return_offset=True)

    added = []
    try:
        for name in METHOD_NAMES:
            if not hasattr(shard, name):
                method = staticmethod(size_and_offset)
                record = (shard, name, method)
                _owned.append(record)
                added.append(record)
                setattr(shard, name, method)
    except BaseException:
        for owner, name, method in reversed(added):
            if vars(owner).get(name) is method:
                delattr(owner, name)
            _owned.remove((owner, name, method))
        raise
    return bool(added)


def install() -> bool:
    import torch

    distributed = getattr(torch, "distributed", None)
    if distributed is None or not distributed.is_available():
        return False
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        return False
    from torch.distributed.tensor.placement_types import Shard

    return install_methods(Shard)


def undo() -> None:
    while _owned:
        owner, name, method = _owned[-1]
        if vars(owner).get(name) is method:
            delattr(owner, name)
        _owned.pop()


PATCHES: tuple[AttrPatch | HookPatch, ...] = (
    HookPatch(
        id="transformers.dtensor.shard-size-offset",
        trigger="transformers.distributed.sharding_utils",
        run=install,
        undo=undo,
        version_gates=(
            "transformers >=5.14,<5.20",
            "torch >=2.7,<2.8",
            "torch_musa >=2.7.1,<2.7.2",
        ),
        rationale="Transformers sharding consumers call two Shard methods absent from torch 2.7, causing failures before tensor slicing.",
        strategy="Only when MUSA and torch.distributed are available, and before the HF consumer executes, add only absent static methods using the captured old helper with return_offset=True. Undo deletes owned descriptors only; existing and later third-party definitions remain intact. No collective or tensor allocation is performed.",
        upstream="transformers/distributed/sharding_utils.py (v5.14-v5.17); pytorch torch/distributed/tensor/placement_types.py (v2.6/v2.7/v2.8); source audit in round report",
        remove_when="Remove when the supported vendor Shard exposes both contracts; verify uneven and empty shards, DTensor redistribution and loading without this patch.",
    ),
)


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


PATCHES += (
    AttrPatch(
        id="transformers.dtensor.strided-shard.classification",
        target="transformers.distributed.sharding_utils:DtensorShardOperation.shard_tensor",
        replace=replace_shard_tensor,
        version_gates=(
            "transformers >=5.14,<5.20",
            "torch >=2.7.1,<2.9.1,!=2.8.*",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="After exposing the size/offset APIs, three loader tests reveal that torch 2.7 classifies _StridedShard as plain Shard and HF consequently reads contiguous instead of interleaved slices.",
        strategy="Decline before importing DTensor when torch.distributed is unavailable; keep real dependency errors visible. Delegate the HF shard-on-read algorithm using a shallow operation view whose strided placements report non-plain shard semantics. Preserve the original operation and torch placement behavior, with no tensor copy, global class rewrite or collective.",
        upstream="transformers/distributed/sharding_utils.py:DtensorShardOperation.shard_tensor; torch 2.7 Placement.is_shard uses isinstance; round report includes independent strided slice tests",
        remove_when="Remove when HF distinguishes strided placements on the supported torch build; rerun 1D/2D same/different-dimension checkpoint slice tests without the patch.",
    ),
)
