"""Pure-Python MIMO visual batch slicing and load-balancing helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

__all__ = [
    "IMAGES_PER_SAMPLE_KEY",
    "ENCODER_PRESLICED_KEY",
    "ENCODER_FULL_GRID_KEY",
    "_SPLIT_METADATA_KEYS",
    "_slice_patch_packed_range",
    "_sample_image_range",
    "_balanced_bounds",
    "encoder_image_range",
    "_checked_presliced",
    "_slice_patch_packed_visual_dict_impl",
    "_drop_split_metadata",
    "slice_batch_for_megatron_mimo_impl",
]

IMAGES_PER_SAMPLE_KEY = "images_per_sample"
ENCODER_PRESLICED_KEY = "encoder_presliced_range"
ENCODER_FULL_GRID_KEY = "encoder_full_grid_thw"
_SPLIT_METADATA_KEYS = (
    IMAGES_PER_SAMPLE_KEY,
    ENCODER_PRESLICED_KEY,
    ENCODER_FULL_GRID_KEY,
)


def _slice_patch_packed_range(
    value: dict[str, Any], img_lo: int, img_hi: int
) -> dict[str, Any]:
    g = value["grid_thw"]
    hs = value["hidden_states"]
    patches_per_image = g.prod(dim=-1)
    total_patches = int(patches_per_image.sum().item())
    if hs.size(0) != total_patches:
        raise ValueError(
            f"Patch-packed visual input has hidden_states.size(0)={hs.size(0)} "
            f"!= sum(grid_thw products) ({total_patches})."
        )
    patch_offsets = [0] + patches_per_image.cumsum(0).tolist()

    out: dict[str, Any] = {}
    for key, sub_value in value.items():
        if key in _SPLIT_METADATA_KEYS:
            continue
        if key == "grid_thw":
            out[key] = g[img_lo:img_hi].contiguous()
        elif key == "hidden_states":
            out[key] = hs[patch_offsets[img_lo] : patch_offsets[img_hi]].contiguous()
        else:
            out[key] = sub_value
    return out


def _sample_image_range(
    value: dict[str, Any], sample_lo: int, sample_hi: int
) -> tuple[int, int]:
    counts = [int(c) for c in value[IMAGES_PER_SAMPLE_KEY].tolist()]
    n_images = int(value["grid_thw"].size(0))
    if sum(counts) != n_images:
        raise ValueError(
            f"Patch-packed visual input has {n_images} images but {IMAGES_PER_SAMPLE_KEY} sums to {sum(counts)}."
        )
    return sum(counts[:sample_lo]), sum(counts[:sample_hi])


def _balanced_bounds(weights: list[int], parts: int) -> list[int]:
    n = len(weights)
    allow_empty = n < parts
    prefix = [0]
    for w in weights:
        prefix.append(prefix[-1] + w)
    inf = float("inf")
    best = [[inf] * (n + 1) for _ in range(parts + 1)]
    cut = [[0] * (n + 1) for _ in range(parts + 1)]
    best[0][0] = 0
    for k in range(1, parts + 1):
        for i in range(n + 1):
            for j in range(i + 1 if allow_empty else i):
                cost = max(best[k - 1][j], prefix[i] - prefix[j])
                if cost < best[k][i]:
                    best[k][i] = cost
                    cut[k][i] = j
    bounds = [n]
    for k in range(parts, 0, -1):
        bounds.append(cut[k][bounds[-1]])
    return bounds[::-1]


def encoder_image_range(
    grid_thw: torch.Tensor,
    images_per_sample: torch.Tensor | None,
    dp_rank: int,
    dp_size: int,
    colocated_language_dp_size: int | None = None,
) -> tuple[int, int]:
    n_images = int(grid_thw.size(0))
    if dp_size == 1:
        return 0, n_images
    if images_per_sample is not None:
        value = {"grid_thw": grid_thw, IMAGES_PER_SAMPLE_KEY: images_per_sample}
        batch = int(images_per_sample.numel())
        if (
            colocated_language_dp_size is not None
            and dp_size > colocated_language_dp_size
        ):
            scale = dp_size // colocated_language_dp_size
            replica, slot = divmod(dp_rank, scale)
            if batch % colocated_language_dp_size != 0:
                raise ValueError(
                    f"Batch size {batch} is not divisible by language DP {colocated_language_dp_size}."
                )
            per_replica = batch // colocated_language_dp_size
            img_lo, img_hi = _sample_image_range(
                value, replica * per_replica, (replica + 1) * per_replica
            )
            patches = grid_thw[img_lo:img_hi].prod(dim=-1).tolist()
            bounds = _balanced_bounds([int(p) for p in patches], scale)
            return img_lo + bounds[slot], img_lo + bounds[slot + 1]
        if batch % dp_size != 0:
            raise ValueError(
                f"Batch size {batch} is not divisible by encoder DP ({dp_size})."
            )
        per_shard = batch // dp_size
        return _sample_image_range(
            value, dp_rank * per_shard, (dp_rank + 1) * per_shard
        )
    if n_images % dp_size != 0:
        raise ValueError(
            f"Patch-packed visual input has num_images_in_microbatch ({n_images}) "
            f"is not divisible by encoder DP ({dp_size}). Set MIMO MICRO_BATCH_SIZE "
            f"so that each encoder DP shard receives a whole number of images."
        )
    imgs_per_shard = n_images // dp_size
    return dp_rank * imgs_per_shard, (dp_rank + 1) * imgs_per_shard


def _checked_presliced(
    value: dict[str, Any],
    dp_rank: int,
    dp_size: int,
    colocated_language_dp_size: int | None = None,
) -> dict[str, Any]:
    lo, hi = (int(x) for x in value[ENCODER_PRESLICED_KEY].tolist())
    expected = encoder_image_range(
        value[ENCODER_FULL_GRID_KEY],
        value.get(IMAGES_PER_SAMPLE_KEY),
        dp_rank,
        dp_size,
        colocated_language_dp_size,
    )
    if (lo, hi) != expected:
        accepted_replica_range = False
        if (
            colocated_language_dp_size is not None
            and dp_size > colocated_language_dp_size
        ):
            from . import get_colocated_bubble_engine

            if get_colocated_bubble_engine() is not None:
                counts = value.get(IMAGES_PER_SAMPLE_KEY)
                if (
                    counts is not None
                    and int(counts.numel()) % colocated_language_dp_size == 0
                ):
                    scale = dp_size // colocated_language_dp_size
                    replica = dp_rank // scale
                    per = int(counts.numel()) // colocated_language_dp_size
                    rep_range = _sample_image_range(
                        {
                            "grid_thw": value[ENCODER_FULL_GRID_KEY],
                            IMAGES_PER_SAMPLE_KEY: counts,
                        },
                        replica * per,
                        (replica + 1) * per,
                    )
                    if (lo, hi) == rep_range:
                        accepted_replica_range = True
        if not accepted_replica_range:
            raise ValueError(
                f"Pre-sliced encoder range {[lo, hi]} does not match dp_rank={dp_rank}/{dp_size} "
                f"(language DP {colocated_language_dp_size}) owns {list(expected)}."
            )
    return {k: v for k, v in value.items() if k not in _SPLIT_METADATA_KEYS}


def _slice_patch_packed_visual_dict_impl(
    value: dict[str, Any],
    dp_rank: int,
    dp_size: int,
    colocated_language_dp_size: int | None = None,
) -> dict[str, Any]:
    if ENCODER_PRESLICED_KEY in value:
        return _checked_presliced(value, dp_rank, dp_size, colocated_language_dp_size)
    img_lo, img_hi = encoder_image_range(
        value["grid_thw"],
        value.get(IMAGES_PER_SAMPLE_KEY),
        dp_rank,
        dp_size,
        colocated_language_dp_size,
    )
    return _slice_patch_packed_range(value, img_lo, img_hi)


def _drop_split_metadata(batch: dict[str, Any]) -> dict[str, Any]:
    from megatron.bridge.data.megatron_mimo.dp_utils import _is_patch_packed_visual_dict

    out: dict[str, Any] | None = None
    for key, value in batch.items():
        if isinstance(value, dict):
            if _is_patch_packed_visual_dict(value) and any(
                k in value for k in _SPLIT_METADATA_KEYS
            ):
                new_value = {
                    k: v for k, v in value.items() if k not in _SPLIT_METADATA_KEYS
                }
            else:
                new_value = _drop_split_metadata(value)
            if new_value is not value:
                if out is None:
                    out = dict(batch)
                out[key] = new_value
    return batch if out is None else out


def slice_batch_for_megatron_mimo_impl(
    batch: dict[str, Any],
    dp_rank: int,
    dp_size: int,
    colocated_language_dp_size: int | None = None,
) -> dict[str, Any]:
    import torch
    from megatron.bridge.data.megatron_mimo.dp_utils import (
        _batch_dim_for_tensor,
        _is_patch_packed_visual_dict,
    )

    if dp_size == 1:
        return _drop_split_metadata(batch)

    sliced = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor) and value.dim() > 0:
            batch_dim = _batch_dim_for_tensor(key, value)
            dim_size = value.size(batch_dim)
            if dim_size % dp_size != 0:
                raise ValueError(
                    f"Batch size {dim_size} for key '{key}' is not divisible "
                    f"by DP size {dp_size}. Ensure micro_batch_size is divisible "
                    f"by every module's data_parallel_size."
                )
            per_rank = dim_size // dp_size
            start = dp_rank * per_rank
            end = start + per_rank
            sliced[key] = value.narrow(batch_dim, start, end - start).contiguous()
        elif isinstance(value, dict):
            if _is_patch_packed_visual_dict(value):
                sliced[key] = _slice_patch_packed_visual_dict_impl(
                    value, dp_rank, dp_size, colocated_language_dp_size
                )
            else:
                sliced[key] = slice_batch_for_megatron_mimo_impl(
                    value, dp_rank, dp_size, colocated_language_dp_size
                )
        elif isinstance(value, list) and len(value) > 0:
            list_len = len(value)
            if list_len % dp_size == 0:
                per_rank = list_len // dp_size
                start = dp_rank * per_rank
                end = start + per_rank
                sliced[key] = value[start:end]
            else:
                sliced[key] = value
        else:
            sliced[key] = value
    return sliced
