"""Zero-edit AttrPatches for Bridge v0.7.1 MIMO data slicing, collators, and HF adapters.

Targets 3 existing Megatron-Bridge files:
  - megatron.bridge.data.datasets.direct_sft (picklable _BoundCollate)
  - megatron.bridge.data.sources.hf_adapters (multi_image_qa, video_frames_qa)
  - megatron.bridge.data.megatron_mimo.dp_utils (balanced/presliced visual slicing)
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from ..._engine import AttrPatch
from ...integrations.multi_modal_hetero.dp_helpers import (
    ENCODER_FULL_GRID_KEY,
    ENCODER_PRESLICED_KEY,
    IMAGES_PER_SAMPLE_KEY,
    _slice_patch_packed_visual_dict_impl,
    encoder_image_range,
    slice_batch_for_megatron_mimo_impl,
)

if TYPE_CHECKING:
    import torch

__all__ = [
    "PATCHES",
    "IMAGES_PER_SAMPLE_KEY",
    "ENCODER_PRESLICED_KEY",
    "ENCODER_FULL_GRID_KEY",
    "encoder_image_range",
    "slice_batch_for_megatron_mimo_impl",
]

_BRIDGE_GATE = ("megatron-bridge >=0.7,<0.8", "megatron-core >=0.20,<0.21")
_BRIDGE_REVIEWED = "v0.7.1 (e5e4889a28b9)"


# ── 1. DirectSFTDataset picklable collate ───────────────────────────────────


class _BoundCollate:
    """Module-level callable so DirectSFTDataset can be pickled by DataLoader workers."""

    def __init__(self, collate_impl, processor, collate_kwargs: dict) -> None:
        self.collate_impl = collate_impl
        self.processor = processor
        self.collate_kwargs = collate_kwargs

    def __call__(self, batch: list) -> dict[str, torch.Tensor]:
        return self.collate_impl(batch, self.processor, **self.collate_kwargs)


def _patch_direct_sft_init(original):
    @functools.wraps(original)
    def __init__(
        self,
        base_examples: list[dict[str, Any]],
        target_length: int,
        processor: Any,
        collate_impl=None,
        sequence_length: int | None = None,
        pad_to_max_length: bool = False,
        pad_to_multiple_of: int = 128,
        enable_in_batch_packing: bool = False,
        defer_in_batch_packing_to_step: bool = False,
        in_batch_packing_pad_to_multiple_of: int = 1,
    ) -> None:
        from megatron.bridge.data.datasets.direct_sft import _collate_kwargs_for_impl

        assert (
            isinstance(base_examples, list) and len(base_examples) > 0
        ), "base_examples must be a non-empty list"
        self._base_examples = base_examples
        self._length = int(max(0, target_length))
        self._processor = processor
        collate_key = type(processor).__name__ if processor is not None else "default"
        explicit_collate_impl = collate_impl is not None
        if collate_impl is None:
            from megatron.bridge.data.collators.registry import resolve_model_collate

            collate_impl = resolve_model_collate(collate_key)
        assert collate_impl is not None

        collate_kwargs: dict[str, Any] = {
            "sequence_length": sequence_length,
            "pad_to_max_length": pad_to_max_length,
            "pad_to_multiple_of": pad_to_multiple_of,
            "enable_in_batch_packing": enable_in_batch_packing
            and not defer_in_batch_packing_to_step,
            "in_batch_packing_pad_to_multiple_of": in_batch_packing_pad_to_multiple_of,
        }
        if explicit_collate_impl:
            collate_kwargs = _collate_kwargs_for_impl(
                collate_impl,
                collate_kwargs,
                require_packing_support=bool(collate_kwargs["enable_in_batch_packing"]),
            )
        self.collate_fn = _BoundCollate(collate_impl, self._processor, collate_kwargs)

    return __init__


# ── 2. HF dataset adapters (multi_image_qa, video_frames_qa) ────────────────


def _multi_image_qa_adapter(
    example: Mapping[str, Any], kwargs: Mapping[str, Any]
) -> dict[str, Any] | None:
    images = example.get("images") or []
    answers = example.get("answers") or []
    if not images or len(images) != len(answers):
        return None
    prompt = str(kwargs.get("prompt", "Describe this image."))
    conversation: list[dict[str, Any]] = []
    for image, answer in zip(images, answers, strict=False):
        conversation.append(
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        )
        conversation.append(
            {"role": "assistant", "content": [{"type": "text", "text": str(answer)}]}
        )
    return {"conversation": conversation}


def _video_frames_qa_adapter(
    example: Mapping[str, Any], _: Mapping[str, Any]
) -> dict[str, Any] | None:
    frames = example.get("frames") or []
    if not frames:
        return None
    video_part: dict[str, Any] = {"type": "video", "video": list(frames)}
    if example.get("sample_fps") is not None:
        video_part["sample_fps"] = float(example["sample_fps"])
    if example.get("frame_hw"):
        video_part["resized_height"], video_part["resized_width"] = (
            int(v) for v in example["frame_hw"]
        )
    return {
        "conversation": [
            {
                "role": "user",
                "content": [
                    video_part,
                    {"type": "text", "text": str(example["question"])},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": str(example["answer"])}],
            },
        ]
    }


def _patch_hf_adapters_dict(current):
    if not isinstance(current, dict):
        return None
    return {
        **current,
        "multi_image_qa": _multi_image_qa_adapter,
        "video_frames_qa": _video_frames_qa_adapter,
    }


# ── 3. dp_utils (exact upstream 3-arg signatures; helpers live in core.dp_helpers)


def _patch_slice_patch_packed_visual_dict(original):
    @functools.wraps(original)
    def _slice_patch_packed_visual_dict(
        value: dict[str, Any],
        dp_rank: int,
        dp_size: int,
    ) -> dict[str, Any]:
        return _slice_patch_packed_visual_dict_impl(value, dp_rank, dp_size)

    return _slice_patch_packed_visual_dict


def _patch_slice_batch_for_megatron_mimo(original):
    @functools.wraps(original)
    def slice_batch_for_megatron_mimo(
        batch: dict[str, Any],
        dp_rank: int,
        dp_size: int,
    ) -> dict[str, Any]:
        return slice_batch_for_megatron_mimo_impl(batch, dp_rank, dp_size)

    return slice_batch_for_megatron_mimo


PATCHES = (
    AttrPatch(
        id="multi_modal_hetero.bridge.data.direct_sft.init",
        target="megatron.bridge.data.datasets.direct_sft:DirectSFTDataset.__init__",
        replace=_patch_direct_sft_init,
        version_gates=_BRIDGE_GATE,
        rationale="Replace closure collate_fn with picklable _BoundCollate for spawn/forkserver DataLoader workers.",
        strategy=(
            "Replace DirectSFTDataset.__init__ with exact upstream signature; bind module-level "
            "_BoundCollate instead of an inner closure so multiprocessing workers can pickle datasets."
        ),
        upstream=f"Megatron-Bridge {_BRIDGE_REVIEWED} src/megatron/bridge/data/datasets/direct_sft.py:DirectSFTDataset.__init__",
        remove_when=(
            "Remove once Megatron-Bridge upstream replaces the closure collate_fn in DirectSFTDataset with a picklable callable."
        ),
    ),
    AttrPatch(
        id="multi_modal_hetero.bridge.data.hf_adapters.registry",
        target="megatron.bridge.data.sources.hf_adapters:_ADAPTERS",
        replace=_patch_hf_adapters_dict,
        version_gates=_BRIDGE_GATE,
        rationale="Register multi_image_qa and video_frames_qa dataset adapters.",
        strategy=(
            "Return a copied dict adding multi_image_qa and video_frames_qa entries so Engine.uninstall "
            "restores the original _ADAPTERS mapping cleanly."
        ),
        upstream=f"Megatron-Bridge {_BRIDGE_REVIEWED} src/megatron/bridge/data/sources/hf_adapters.py:_ADAPTERS",
        remove_when=(
            "Remove once Megatron-Bridge upstream ships multi_image_qa and video_frames_qa adapters."
        ),
    ),
    AttrPatch(
        id="multi_modal_hetero.bridge.data.dp_utils.slice_visual",
        target="megatron.bridge.data.megatron_mimo.dp_utils:_slice_patch_packed_visual_dict",
        replace=_patch_slice_patch_packed_visual_dict,
        version_gates=_BRIDGE_GATE,
        rationale="Support images_per_sample, balanced patch partitioning, and pre-sliced collate ranges.",
        strategy=(
            "Replace _slice_patch_packed_visual_dict keeping exact upstream 3-arg signature; delegate to "
            "core.dp_helpers without attaching extra attributes to dp_utils."
        ),
        upstream=f"Megatron-Bridge {_BRIDGE_REVIEWED} src/megatron/bridge/data/megatron_mimo/dp_utils.py:_slice_patch_packed_visual_dict",
        remove_when=(
            "Remove once Megatron-Bridge upstream handles images_per_sample and pre-sliced visual dicts in dp_utils."
        ),
    ),
    AttrPatch(
        id="multi_modal_hetero.bridge.data.dp_utils.slice_batch",
        target="megatron.bridge.data.megatron_mimo.dp_utils:slice_batch_for_megatron_mimo",
        replace=_patch_slice_batch_for_megatron_mimo,
        rebind_prefixes=("megatron.bridge",),
        version_gates=_BRIDGE_GATE,
        rationale="Strip split metadata on DP=1 and delegate patch-packed slicing to core.dp_helpers.",
        strategy=(
            "Replace slice_batch_for_megatron_mimo keeping exact upstream 3-arg signature; colocated "
            "fan-in callers pass colocated_language_dp_size via core.dp_helpers.slice_batch_for_megatron_mimo_impl."
        ),
        upstream=f"Megatron-Bridge {_BRIDGE_REVIEWED} src/megatron/bridge/data/megatron_mimo/dp_utils.py:slice_batch_for_megatron_mimo",
        remove_when=(
            "Remove once Megatron-Bridge upstream strips split metadata and supports balanced slicing in dp_utils."
        ),
    ),
)
