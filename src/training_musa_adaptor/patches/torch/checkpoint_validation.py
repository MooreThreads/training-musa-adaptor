"""Bounded NumPy overlap checks for distributed checkpoint CPU metadata.

Migrated from the SFT workspace's hook/ckpt_fast_validation.py. Unusual
metadata and all rejected plans delegate to the captured PyTorch validators,
preserving their empty-shard rules, exceptions and diagnostic messages.
"""

from __future__ import annotations

import functools
import math

from ..._engine import AttrPatch
from ..._engine.compat import find_spec_without_watchers, source_digest_matches

_SHARDS_SHA = "82f72bec78f4488d60b5315cb146ae937215e899f4b6f4aa016cd137486d9634"
_PLAN_SHA = "b2b25f563e58a1946419054a75618158085a4d21aea78f20d00065b05754c27e"
_BLOCK = 1024
_INT64_MAX = (1 << 63) - 1
# Release-line gate: exact-build precision stays in the factory source-digest
# probes. Adjacent upstream sources were audited, but other MUSA stacks were
# not exercised. See docs/CHECKPOINT_VALIDATION.md.
_GATES = ("torch_musa >=2.9.0,<2.10.0",)


def _positive_boxes(offsets, sizes, np):
    """Return int64 arrays only for nonempty, positive, nonoverflowing boxes."""
    if not offsets or not offsets[0]:
        return None
    ndim = len(offsets[0])
    for offset, size in zip(offsets, sizes, strict=True):
        if len(offset) != ndim or len(size) != ndim:
            return None
        for start, length in zip(offset, size, strict=True):
            if (
                not isinstance(start, int)
                or not isinstance(length, int)
                or start < 0
                or length <= 0
                or start + length > _INT64_MAX
            ):
                return None
    return np.asarray(offsets, dtype=np.int64), np.asarray(sizes, dtype=np.int64)


def _box_any_overlap(offsets, sizes, np, block=_BLOCK):
    """Chunk pair comparisons without allocating a full N by N matrix."""
    n = len(offsets)
    ends = offsets + sizes
    for start in range(0, n, block):
        stop = min(start + block, n)
        overlap = np.ones((stop - start, n), dtype=bool)
        for dim in range(offsets.shape[1]):
            overlap &= (offsets[start:stop, dim, None] < ends[None, :, dim]) & (
                offsets[None, :, dim] < ends[start:stop, dim, None]
            )
        overlap[np.arange(stop - start), np.arange(start, stop)] = False
        if overlap.any():
            return True
    return False


def replace_shard_validation(original):
    if not source_digest_matches(
        original, _SHARDS_SHA, "torch.checkpoint.fast-shard-validation"
    ):
        return None
    if find_spec_without_watchers("numpy") is None:
        return None
    import numpy as np

    @functools.wraps(original)
    def validate_non_overlapping_shards_metadata(shards):
        if not shards or len(shards) <= 1:
            return original(shards)
        boxes = _positive_boxes(
            [s.shard_offsets for s in shards], [s.shard_sizes for s in shards], np
        )
        if boxes is None:
            return original(shards)
        offsets, sizes = boxes
        sharded_dims = ((offsets != offsets[0]) | (sizes != sizes[0])).any(axis=0)
        # Preserve PyTorch's cheaper O(N log N) one-dimensional algorithm.
        if sharded_dims.sum() <= 1 or _box_any_overlap(offsets, sizes, np):
            return original(shards)
        return None

    return validate_non_overlapping_shards_metadata


def replace_plan_validation(original):
    if not source_digest_matches(
        original, _PLAN_SHA, "torch.checkpoint.fast-plan-validation"
    ):
        return None
    if find_spec_without_watchers("numpy") is None:
        return None
    import numpy as np
    from torch.distributed.checkpoint.metadata import BytesStorageMetadata

    @functools.wraps(original)
    def _validate_global_plan(global_plan, metadata):
        for value in metadata.state_dict_metadata.values():
            if isinstance(value, BytesStorageMetadata) or len(value.size) == 0:
                continue
            boxes = _positive_boxes(
                [c.offsets for c in value.chunks], [c.sizes for c in value.chunks], np
            )
            if boxes is None or any(
                not isinstance(dim, int) or dim <= 0 or dim > _INT64_MAX
                for dim in value.size
            ):
                return original(global_plan, metadata)
            offsets, sizes = boxes
            if offsets.shape[1] != len(value.size):
                return original(global_plan, metadata)
            if ((offsets + sizes) > np.asarray(value.size)[None, :]).any():
                return original(global_plan, metadata)
            # Python integers preserve volumes beyond int64. Single-plan and
            # cached empty-plan validation deliberately allow incomplete fill.
            if len(global_plan) > 1 and sum(
                math.prod(c.sizes) for c in value.chunks
            ) != math.prod(value.size):
                return original(global_plan, metadata)
            if _box_any_overlap(offsets, sizes, np):
                return original(global_plan, metadata)
        return True

    return _validate_global_plan


PATCHES = (
    AttrPatch(
        id="torch.checkpoint.fast-shard-validation",
        target="torch.distributed._shard.sharding_spec._internals:validate_non_overlapping_shards_metadata",
        replace=replace_shard_validation,
        rebind_prefixes=(
            "torch.distributed._shard.sharding_spec.api",
            "torch.distributed._shard.sharded_tensor.api",
        ),
        version_gates=_GATES,
        rationale="Large distributed optimizer checkpoints spend substantial host time in Python pairwise multidimensional shard validation.",
        strategy="Use chunked NumPy comparisons on positive int64-safe metadata; preserve one-dimensional upstream sorting, unusual metadata, rejection diagnostics and the two imported caller aliases.",
        upstream="PyTorch v2.8.0/v2.9.0/v2.9.1 sharding_spec/_internals.py and sharding_spec/api.py, sharded_tensor/api.py callers; vendor 2.9.0.post1. Exact source guard and audit in docs/CHECKPOINT_VALIDATION.md.",
        remove_when="Remove after upstream multidimensional validation has equivalent host performance; compare accepted and rejected metadata plus checkpoint save and resume without this patch.",
    ),
    AttrPatch(
        id="torch.checkpoint.fast-plan-validation",
        target="torch.distributed.checkpoint.default_planner:_validate_global_plan",
        replace=replace_plan_validation,
        version_gates=_GATES,
        rationale="DCP global plan validation loops over every chunk pair in Python for large MoE optimizer checkpoints.",
        strategy="Vectorize positive chunk bounds and overlaps in bounded row blocks, retain Python integer volumes and the len(global_plan)>1 fill rule, and delegate unusual or invalid input to original diagnostics.",
        upstream="PyTorch v2.8.0/v2.9.0/v2.9.1 default_planner.py validator and DefaultSavePlanner.create_global_plan caller; vendor 2.9.0.post1. See docs/CHECKPOINT_VALIDATION.md.",
        remove_when="Remove when upstream plan validation performs equivalently; verify empty, scalar, single-plan, overlapping and out-of-bounds metadata and distributed save/resume.",
    ),
)
