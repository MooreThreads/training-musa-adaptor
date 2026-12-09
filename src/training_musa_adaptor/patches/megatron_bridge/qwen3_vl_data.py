"""Qwen3-VL data-side replacements: MRoPE ids and vision indices built on the CPU.

Upstream Qwen3-VL recomputes MRoPE position ids inside every model forward
with ``get_rope_index``: per-sample Python loops over device tensors with
``.item()``/``.tolist()`` reads, on every pipeline stage. The energon task
encoder already has the unpadded token ids and image/video grids of each
sample on the host inside the loader workers, so it can build the same ids
there (16017891), batch-wide in ``QwenVLTaskEncoder.batch`` so the grid
bookkeeping is exactly upstream's. The batch also records the (batch, sequence) coordinates of
the vision placeholder tokens so the model can place vision embeddings by
index instead of a bool mask (f5cd96a9).

All additions are optional: a batch whose layout the builder rejects keeps
upstream's 2D ids, and the model then recomputes MRoPE exactly as upstream.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING

from ..._engine import AttrPatch

if TYPE_CHECKING:  # annotations only; runtime imports stay inside functions
    import numpy as np
    import torch

logger = logging.getLogger("training_musa_adaptor")

_VISION_START_DEFAULT = 151652
_warned: set[str] = set()


def _warn_once(key: str, message: str, *args) -> None:
    if key not in _warned:
        _warned.add(key)
        logger.warning(message, *args)


# ---------------------------------------------------------------------------
# MRoPE position ids (a batch-level port of modelling_qwen3_vl.rope.get_rope_index)
# ---------------------------------------------------------------------------
def _normalize_thw_grid(grid) -> np.ndarray | None:
    import numpy as np
    import torch

    if grid is None:
        return None
    if isinstance(grid, (list, tuple)) and len(grid) == 0:
        return None
    if isinstance(grid, (list, tuple)):
        grid = [g.detach().cpu().numpy() if torch.is_tensor(g) else g for g in grid]
    elif torch.is_tensor(grid):
        grid = grid.detach().cpu().numpy()
    grid = np.asarray(grid, dtype=np.int64)
    if grid.size == 0:
        return None
    return grid.reshape(-1, 3)


def _text_block(length: int, start: int) -> np.ndarray:
    import numpy as np

    return (
        np.broadcast_to(np.arange(length, dtype=np.int64).reshape(1, -1), (3, length))
        + start
    )


def build_batch_position_ids(
    input_ids: np.ndarray,
    image_grid_thw,
    video_grid_thw,
    *,
    spatial_merge_size: int,
    image_token_id: int,
    video_token_id: int,
    vision_start_token_id: int,
) -> np.ndarray:
    """``[3, B, S]`` MRoPE ids of a padded batch, exactly as ``get_rope_index`` computes them.

    A NumPy port of Bridge's ``get_rope_index`` with ``attention_mask=None``,
    as the model calls it. Like upstream, the image/video grid counters run
    across the whole batch, and every placeholder run opened by one
    vision-start token consumes one (per-frame) grid row; a multi-frame video
    behind a single vision-start token therefore shifts later rows exactly as
    it does upstream. Reproducing that keeps this an optimisation only.
    """
    import numpy as np

    input_ids = np.asarray(input_ids)
    batch_size, seq_len = input_ids.shape
    image_grid_thw = _normalize_thw_grid(image_grid_thw)
    video_grid_thw = _normalize_thw_grid(video_grid_thw)

    if video_grid_thw is not None:
        # Qwen3-VL timestamps every frame separately, so each frame is its own grid.
        video_grid_thw = np.repeat(video_grid_thw, video_grid_thw[:, 0], axis=0)
        video_grid_thw[:, 0] = 1

    if image_grid_thw is None and video_grid_thw is None:
        return np.ascontiguousarray(
            np.broadcast_to(
                np.arange(seq_len, dtype=np.int64), (3, batch_size, seq_len)
            )
        )

    position_ids = np.ones((3, batch_size, seq_len), dtype=np.int64)
    image_index, video_index = 0, 0
    for i in range(batch_size):
        sample = input_ids[i]
        vision_start_indices = np.where(sample == vision_start_token_id)[0]
        if vision_start_indices.size and vision_start_indices[-1] + 1 >= seq_len:
            raise ValueError(
                "vision-start token at the end of a sample"
            )  # upstream IndexError
        vision_tokens = sample[vision_start_indices + 1]
        image_nums = int((vision_tokens == image_token_id).sum())
        video_nums = int((vision_tokens == video_token_id).sum())
        input_tokens = sample.tolist()
        llm_pos_ids_list = []
        st = 0
        remain_images, remain_videos = image_nums, video_nums
        for _ in range(image_nums + video_nums):
            if image_token_id in input_tokens and remain_images > 0:
                ed_image = input_tokens.index(image_token_id, st)
            else:
                ed_image = len(input_tokens) + 1
            if video_token_id in input_tokens and remain_videos > 0:
                ed_video = input_tokens.index(video_token_id, st)
            else:
                ed_video = len(input_tokens) + 1
            if ed_image < ed_video:
                t, h, w = image_grid_thw[image_index]
                image_index += 1
                remain_images -= 1
                ed = ed_image
            else:
                t, h, w = video_grid_thw[video_index]
                video_index += 1
                remain_videos -= 1
                ed = ed_video
            llm_grid_t = int(t)
            llm_grid_h = int(h) // spatial_merge_size
            llm_grid_w = int(w) // spatial_merge_size
            text_len = ed - st
            st_idx = int(llm_pos_ids_list[-1].max()) + 1 if llm_pos_ids_list else 0
            llm_pos_ids_list.append(_text_block(text_len, st_idx))
            t_index = np.broadcast_to(
                np.arange(llm_grid_t, dtype=np.int64).reshape(-1, 1),
                (llm_grid_t, llm_grid_h * llm_grid_w),
            ).reshape(-1)
            h_index = np.broadcast_to(
                np.arange(llm_grid_h, dtype=np.int64).reshape(1, -1, 1),
                (llm_grid_t, llm_grid_h, llm_grid_w),
            ).reshape(-1)
            w_index = np.broadcast_to(
                np.arange(llm_grid_w, dtype=np.int64).reshape(1, 1, -1),
                (llm_grid_t, llm_grid_h, llm_grid_w),
            ).reshape(-1)
            llm_pos_ids_list.append(
                np.stack([t_index, h_index, w_index]) + text_len + st_idx
            )
            st = ed + llm_grid_t * llm_grid_h * llm_grid_w
        if st < len(input_tokens):
            st_idx = int(llm_pos_ids_list[-1].max()) + 1 if llm_pos_ids_list else 0
            llm_pos_ids_list.append(_text_block(len(input_tokens) - st, st_idx))
        llm_positions = np.concatenate(llm_pos_ids_list, axis=1).reshape(3, -1)
        position_ids[:, i, :] = llm_positions  # shape mismatch raises, as upstream does
    return position_ids


# ---------------------------------------------------------------------------
# padding_utils.pad_or_truncate_pos_to_len
# ---------------------------------------------------------------------------
def wrap_pad_or_truncate_pos_to_len(original):
    """Accept 3D ``[3, B, S]`` MRoPE ids besides upstream's 2D ``[B, S]``.

    Padding continues each sample from its maximum position, which is what
    ``get_rope_index`` assigns to trailing (pad) text tokens. 2D input calls
    the upstream function unchanged.
    """

    import torch

    @functools.wraps(original)
    def pad_or_truncate_pos_to_len(pos, target_len: int, max_cap: int):
        if pos is None or pos.dim() != 3:
            return original(pos, target_len, max_cap)
        current_len = pos.size(-1)
        if current_len < target_len:
            if current_len > 0:
                starts = pos.amax(dim=(0, 2)) + 1
            else:
                starts = torch.zeros(pos.size(1), device=pos.device, dtype=pos.dtype)
            offsets = torch.arange(
                target_len - current_len, device=pos.device, dtype=pos.dtype
            )
            addition = starts.to(pos.dtype).view(1, -1, 1) + offsets.view(1, 1, -1)
            return torch.cat([pos, addition.expand(pos.size(0), -1, -1)], dim=-1)
        if current_len > max_cap:
            return pos[..., :max_cap]
        return pos

    return pad_or_truncate_pos_to_len


# ---------------------------------------------------------------------------
# QwenVLTaskEncoder
# ---------------------------------------------------------------------------
def _vision_start_token_id(tokenizer) -> int:
    import numpy as np

    for probe in (
        lambda: tokenizer.vision_start_token_id,
        lambda: tokenizer.convert_tokens_to_ids("<|vision_start|>"),
    ):
        try:
            value = probe()
        except Exception:  # noqa: BLE001 - mirror upstream _resolve_hf_mm_token_ids
            continue
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            return int(value)
    return _VISION_START_DEFAULT


@functools.cache
def generic_visual_inputs_class(base):
    """0.6.2 ``GenericVisualInputs`` (videos included upstream) plus vision token positions."""

    @dataclasses.dataclass
    class Qwen3VLGenericVisualInputs(base):
        # CPU-built (batch, sequence) coordinates of vision placeholder tokens,
        # batch-major, in the order the vision encoder emits embeddings.
        vision_token_positions: torch.Tensor | None = None

    Qwen3VLGenericVisualInputs.__module__ = __name__
    Qwen3VLGenericVisualInputs.__qualname__ = "Qwen3VLGenericVisualInputs"
    return Qwen3VLGenericVisualInputs


def __getattr__(name):
    # Pickled batches cross loader worker processes; resolve the class by name.
    if name == "Qwen3VLGenericVisualInputs":
        from megatron.bridge.training.utils.visual_inputs import GenericVisualInputs

        return generic_visual_inputs_class(GenericVisualInputs)
    raise AttributeError(name)


# ---------------------------------------------------------------------------
# Megatron-Bridge 0.6.2: QwenVLTaskEncoder moved to models/qwen_vl/data/energon.py
# and collates through qwen2_5_collate_fn (videos travel in GenericVisualInputs).
# ---------------------------------------------------------------------------
def _collate_packed(batch) -> bool:
    """Collate-time in-batch packing: [1, T] THD rows, which qwen3_vl_step rejects."""
    return getattr(batch, "cu_seqlens_q", None) is not None


def wrap_batch_062(original):
    """0.6.2 ``batch``: replace the collated 2D ``position_ids`` with CPU MRoPE ids.

    Same builder as :func:`wrap_batch`; the grids now come from the collated
    ``visual_inputs``. Collate-packed batches and layouts the port rejects keep
    upstream's ids, so the model recomputes MRoPE exactly as upstream.
    """

    import torch

    @functools.wraps(original)
    def batch(self, samples):
        result = original(self, samples)
        if _collate_packed(result):
            return result
        visual = result.visual_inputs
        try:
            if "_training_musa_adaptor_vision_start" not in self.__dict__:
                self.__dict__["_training_musa_adaptor_vision_start"] = (
                    _vision_start_token_id(self.hf_tokenizer)
                )
            position_ids = build_batch_position_ids(
                result.input_ids.numpy(),
                getattr(visual, "image_grid_thw", None),
                getattr(visual, "video_grid_thw", None),
                spatial_merge_size=self.merge_size,
                image_token_id=self.image_token_id,
                video_token_id=self.video_token_id,
                vision_start_token_id=self.__dict__[
                    "_training_musa_adaptor_vision_start"
                ],
            )
        except Exception as exc:  # noqa: BLE001 - the model recomputes MRoPE instead
            _warn_once(
                "batch062",
                "Qwen3-VL task encoder: CPU MRoPE ids unavailable (%s); the model "
                "recomputes them for such batches",
                exc,
            )
            return result
        result.position_ids = torch.from_numpy(position_ids)
        return result

    return batch


def wrap_encode_batch_062(original):
    """0.6.2 ``encode_batch``: add vision token coordinates to ``visual_inputs``.

    0.6.2 batches carry no placeholder masks; the coordinates are those of the
    image/video placeholder tokens in ``input_ids``, which is how the model's
    ``reorganize_inputs`` locates them without masks.
    """

    import torch

    @functools.wraps(original)
    def encode_batch(self, batch):
        raw = original(self, batch)
        visual = raw.get("visual_inputs")
        input_ids = raw.get("input_ids")
        if visual is None or not torch.is_tensor(input_ids) or _collate_packed(batch):
            return raw
        cls = generic_visual_inputs_class(type(visual))
        fields = {f.name: getattr(visual, f.name) for f in dataclasses.fields(visual)}
        mask = (input_ids == self.image_token_id) | (input_ids == self.video_token_id)
        raw["visual_inputs"] = cls(
            **fields,
            vision_token_positions=mask.nonzero(as_tuple=False)
            .to(torch.long)
            .contiguous(),
        )
        return raw

    return encode_batch


# ---------------------------------------------------------------------------
# Bridge 0.6.2 JSON/HF media normalization
# ---------------------------------------------------------------------------


def _strip_null_media_fields(examples):
    """Remove JSON-schema null media keys before qwen_vl_utils sees conversations.

    HuggingFace's JSON loader unions nested content fields.  When an image part
    and a text part share a list, it adds ``image=None`` (and similar keys) to
    text parts.  qwen_vl_utils treats the presence of the key as a media part
    and then calls ``fetch_image(None)``.  Keep real media values and remove
    only null placeholders.
    """

    cleaned = []
    for example in examples:
        if not isinstance(example, Mapping):
            cleaned.append(example)
            continue
        conversation = example.get("conversation")
        if not isinstance(conversation, list):
            cleaned.append(example)
            continue
        turns = []
        for turn in conversation:
            if not isinstance(turn, Mapping) or not isinstance(
                turn.get("content"), list
            ):
                turns.append(turn)
                continue
            content = []
            for part in turn["content"]:
                if isinstance(part, Mapping):
                    part = dict(part)
                    for key in list(part):
                        if part[key] is None:
                            part.pop(key)
                content.append(part)
            normalized_turn = dict(turn)
            normalized_turn["content"] = content
            turns.append(normalized_turn)
        normalized = dict(example)
        normalized["conversation"] = turns
        cleaned.append(normalized)
    return cleaned


def wrap_qwen2_5_collate_062(original):
    """Normalize HF JSON content before the Bridge Qwen-VL collator."""

    @functools.wraps(original)
    def collate(examples, *args, **kwargs):
        return original(_strip_null_media_fields(examples), *args, **kwargs)

    return collate


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

_PADDING = "megatron.bridge.training.utils.padding_utils"
#: 062-family data wrappers: packed-input passthrough plus try/except safety
#: fallback to upstream ids, verified against 0.6.2-0.7.1 source (qwen2_5_collate_fn
#: signature identical, encode_batch body identical); <0.8 is a conservative
#: re-check bound (no 0.8 tag exists upstream at audit time).
_BRIDGE_062_VARIANT_GATES = ("megatron-bridge >=0.6.2,<0.8",)
#: 3D positional-ids correction: 3D/2D/None branches source-stable across
#: 0.4.2-0.7.1; <0.8 is a conservative re-check bound (no 0.8 tag upstream).
_BRIDGE_STABLE_GATES = ("megatron-bridge >=0.4.2,<0.8",)
_ENCODER_062 = "megatron.bridge.models.qwen_vl.data.energon"
_ENCODER_062_UPSTREAM = "Megatron-Bridge 0.6.2 models/qwen_vl/data/energon.py:"
_COLLATE_062 = "megatron.bridge.models.qwen_vl.data.collate_fn"


def _data_wrapper(name: str):
    def replace(current):
        return globals()[name](current)

    return replace


PATCHES = (
    AttrPatch(
        id="megatron.bridge.qwen3-vl.data.null-media-fields.bridge062",
        target=f"{_COLLATE_062}:qwen2_5_collate_fn",
        replace=_data_wrapper("wrap_qwen2_5_collate_062"),
        rebind_prefixes=("megatron.bridge",),
        version_gates=_BRIDGE_062_VARIANT_GATES,
        rationale=(
            "HuggingFace's JSON loader unions nested content fields and adds "
            "image=None to text parts when one conversation contains both text "
            "and image entries. qwen_vl_utils treats the key's presence as a "
            "media item and calls fetch_image(None)."
        ),
        strategy=(
            "Remove None-valued fields from copies of conversation content, then "
            "forward all arguments to the original collator. Rebind loaded Bridge "
            "consumers such as the Energon task encoder."
        ),
        upstream=(
            "Megatron-Bridge 0.6.2 and 0.7.1 models/qwen_vl/data/collate_fn.py "
            "qwen2_5_collate_fn and its import in models/qwen_vl/data/energon.py."
        ),
        remove_when=(
            "Remove when the upstream JSON/HF VLM loader no longer materializes "
            "null media keys, or qwen_vl_utils ignores them."
        ),
    ),
    AttrPatch(
        rebind_prefixes=("megatron.bridge",),
        id="megatron.bridge.padding.position-ids.mrope-3d",
        target=f"{_PADDING}:pad_or_truncate_pos_to_len",
        replace=_data_wrapper("wrap_pad_or_truncate_pos_to_len"),
        version_gates=_BRIDGE_STABLE_GATES,
        rationale=(
            "The step pads position ids with pad_or_truncate_pos_to_len, which only "
            "knows [B, S] ids; the task-encoder MRoPE ids are [3, B, S] (16017891)."
        ),
        strategy=(
            "Wrapper: 3D ids are padded per sample from its maximum position + 1, "
            "which is what get_rope_index assigns to trailing pad text, and truncated "
            "on the last dimension; 2D ids and None call upstream unchanged."
        ),
        upstream=(
            "Megatron-Bridge 0.4.2/0.6.2 training/utils/padding_utils.py:"
            "pad_or_truncate_pos_to_len (identical)"
        ),
        remove_when="Remove when upstream pads 3D MRoPE ids with the same continuation.",
    ),
    AttrPatch(
        id="megatron.bridge.qwen3-vl.task-encoder.mrope-batch.bridge062",
        target=f"{_ENCODER_062}:QwenVLTaskEncoder.batch",
        replace=_data_wrapper("wrap_batch_062"),
        version_gates=_BRIDGE_062_VARIANT_GATES,
        rationale=(
            "Megatron-Bridge 0.6.2 still recomputes MRoPE ids in every Qwen3-VL model "
            "forward with get_rope_index (per-sample Python loops over device tensors, "
            "on every pipeline stage) while the energon task encoder, now collating "
            "through qwen2_5_collate_fn, emits 2D text ids (16017891)."
        ),
        strategy=(
            "0.6.2 variant of the mrope-batch wrapper: after the upstream batch, "
            "replace position_ids with [3, B, S] ids from the NumPy get_rope_index "
            "port, reading the grids from the collated visual_inputs. Collate-packed "
            "batches and layouts the port rejects keep upstream's ids."
        ),
        upstream=_ENCODER_062_UPSTREAM
        + "QwenVLTaskEncoder.batch; models/qwen_vl/modelling_qwen3_vl/rope.py:get_rope_index",
        remove_when=(
            "Remove when upstream builds MRoPE ids in the data pipeline; keep the "
            "get_rope_index parity test until then."
        ),
    ),
    AttrPatch(
        id="megatron.bridge.qwen3-vl.task-encoder.visual-inputs.bridge062",
        target=f"{_ENCODER_062}:QwenVLTaskEncoder.encode_batch",
        replace=_data_wrapper("wrap_encode_batch_062"),
        version_gates=_BRIDGE_062_VARIANT_GATES,
        rationale=(
            "The model locates vision tokens with a bool mask, a device-synchronising "
            "nonzero per forward (f5cd96a9). 0.6.2 already carries video tensors in "
            "GenericVisualInputs, so only the coordinates are missing."
        ),
        strategy=(
            "Wrapper: re-wrap visual_inputs in a GenericVisualInputs subclass adding "
            "vision_token_positions, the batch-major (b, s) coordinates of the image/"
            "video placeholder tokens in input_ids, computed in the loader workers. "
            "The shared GenericVisualInputs is not modified; collate-packed batches "
            "are left as upstream built them."
        ),
        upstream=_ENCODER_062_UPSTREAM
        + "QwenVLTaskEncoder.encode_batch; training/utils/visual_inputs.py:GenericVisualInputs",
        remove_when=(
            "Remove when upstream carries vision coordinates in the Qwen3-VL batch."
        ),
    ),
)
