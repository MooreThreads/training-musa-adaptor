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


def wrap_batch(original):
    """Replace the batch's 2D ``position_ids`` with ``[3, B, S]`` MRoPE ids built on the CPU.

    ``batch`` runs in the loader workers and already holds the padded token
    matrix (pads are 0, as the model sees them) and the batch's grids. If the
    layout is one ``get_rope_index`` would reject, keep upstream's 2D ids so
    the model recomputes (and fails) exactly as upstream.
    """

    import torch

    @functools.wraps(original)
    def batch(self, samples):
        result = original(self, samples)
        try:
            if "_training_musa_adaptor_vision_start" not in self.__dict__:
                self.__dict__["_training_musa_adaptor_vision_start"] = (
                    _vision_start_token_id(self.hf_tokenizer)
                )
            position_ids = build_batch_position_ids(
                result.input_ids.numpy(),
                result.image_grid_thw,
                result.video_grid_thw,
                spatial_merge_size=self.merge_size,
                image_token_id=self.image_token_id,
                video_token_id=self.video_token_id,
                vision_start_token_id=self.__dict__[
                    "_training_musa_adaptor_vision_start"
                ],
            )
        except Exception as exc:  # noqa: BLE001 - the model recomputes MRoPE instead
            _warn_once(
                "batch",
                "Qwen3-VL task encoder: CPU MRoPE ids unavailable (%s); the model "
                "recomputes them for such batches",
                exc,
            )
            return result
        result.position_ids = torch.from_numpy(position_ids)
        return result

    return batch


@functools.cache
def visual_inputs_class(base):
    """Qwen3-VL visual inputs: the upstream fields plus videos and vision token positions."""

    @dataclasses.dataclass
    class Qwen3VLVisualInputs(base):
        # Video tensors and temporal/spatial grid metadata.
        pixel_values_videos: torch.Tensor | None = None
        video_grid_thw: torch.Tensor | None = None
        # CPU-built (batch, sequence) coordinates of vision placeholder tokens,
        # batch-major, in the order the vision encoder emits embeddings.
        vision_token_positions: torch.Tensor | None = None

    Qwen3VLVisualInputs.__module__ = __name__
    Qwen3VLVisualInputs.__qualname__ = "Qwen3VLVisualInputs"
    return Qwen3VLVisualInputs


def __getattr__(name):
    # Pickled batches cross loader worker processes; resolve the class by name.
    if name == "Qwen3VLVisualInputs":
        from megatron.bridge.training.utils.visual_inputs import Qwen2_5_VLVisualInputs

        return visual_inputs_class(Qwen2_5_VLVisualInputs)
    raise AttributeError(name)


def wrap_encode_batch(original):
    """Carry video tensors and vision token coordinates in ``visual_inputs``.

    Upstream builds ``Qwen2_5_VLVisualInputs(pixel_values, image_grid_thw)``
    only, so energon video batches reach the model without their pixels.
    Coordinates are computed only from boolean placeholder masks.
    """

    import torch

    @functools.wraps(original)
    def encode_batch(self, batch):
        raw = original(self, batch)
        visual = raw.get("visual_inputs")
        if visual is None:
            return raw
        cls = visual_inputs_class(type(visual))
        fields = {f.name: getattr(visual, f.name) for f in dataclasses.fields(visual)}
        image_mask = getattr(batch, "image_input_mask", None)
        video_mask = getattr(batch, "video_input_mask", None)
        positions = None
        if (
            torch.is_tensor(image_mask)
            and torch.is_tensor(video_mask)
            and image_mask.dtype == torch.bool
            and video_mask.dtype == torch.bool
        ):
            positions = (
                (image_mask | video_mask)
                .nonzero(as_tuple=False)
                .to(torch.long)
                .contiguous()
            )
        raw["visual_inputs"] = cls(
            **fields,
            pixel_values_videos=getattr(batch, "pixel_values_videos", None),
            video_grid_thw=getattr(batch, "video_grid_thw", None),
            vision_token_positions=positions,
        )
        return raw

    return encode_batch


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

_BRIDGE_GATE = ("megatron-bridge >=0.4.2,<0.4.3",)
_PADDING = "megatron.bridge.training.utils.padding_utils"
_ENCODER = "megatron.bridge.recipes.qwen_vl.data.energon.task_encoder"
_ENCODER_UPSTREAM = (
    "Megatron-Bridge 0.4.2 recipes/qwen_vl/data/energon/task_encoder.py:"
)


def _data_wrapper(name: str):
    def replace(current):
        return globals()[name](current)

    return replace


PATCHES = (
    AttrPatch(
        rebind_prefixes=("megatron.bridge",),
        id="megatron.bridge.padding.position-ids.mrope-3d",
        target=f"{_PADDING}:pad_or_truncate_pos_to_len",
        replace=_data_wrapper("wrap_pad_or_truncate_pos_to_len"),
        version_gates=_BRIDGE_GATE,
        rationale=(
            "The step pads position ids with pad_or_truncate_pos_to_len, which only "
            "knows [B, S] ids; the task-encoder MRoPE ids are [3, B, S] (16017891)."
        ),
        strategy=(
            "Wrapper: 3D ids are padded per sample from its maximum position + 1, "
            "which is what get_rope_index assigns to trailing pad text, and truncated "
            "on the last dimension; 2D ids and None call upstream unchanged."
        ),
        upstream="Megatron-Bridge 0.4.2 training/utils/padding_utils.py:pad_or_truncate_pos_to_len",
        remove_when="Remove when upstream pads 3D MRoPE ids with the same continuation.",
    ),
    AttrPatch(
        id="megatron.bridge.qwen3-vl.task-encoder.mrope-batch",
        target=f"{_ENCODER}:QwenVLTaskEncoder.batch",
        replace=_data_wrapper("wrap_batch"),
        version_gates=_BRIDGE_GATE,
        rationale=(
            "Qwen3-VL recomputes MRoPE ids in every model forward with get_rope_index: "
            "per-sample Python loops over device tensors with .item()/.tolist() reads, "
            "on every pipeline stage, while QwenVLTaskEncoder.batch emits 2D text ids "
            "the model discards. batch() already holds the padded ids and the grids on "
            "the host in the loader workers (16017891)."
        ),
        strategy=(
            "Wrapper: after the upstream batch, replace position_ids with [3, B, S] ids "
            "from a NumPy port of get_rope_index(attention_mask=None) run on the padded "
            "batch, keeping upstream's batch-wide grid counters (unlike the 0.4.1 "
            "per-sample builder, which diverged for multi-frame videos). A batch the "
            "port rejects keeps upstream's 2D ids, so the model recomputes as upstream."
        ),
        upstream=_ENCODER_UPSTREAM
        + "QwenVLTaskEncoder.batch; models/qwen_vl/modelling_qwen3_vl/rope.py:get_rope_index",
        remove_when=(
            "Remove when upstream builds MRoPE ids in the data pipeline; keep the "
            "get_rope_index parity test until then."
        ),
    ),
    AttrPatch(
        id="megatron.bridge.qwen3-vl.task-encoder.visual-inputs",
        target=f"{_ENCODER}:QwenVLTaskEncoder.encode_batch",
        replace=_data_wrapper("wrap_encode_batch"),
        version_gates=_BRIDGE_GATE,
        rationale=(
            "encode_batch builds Qwen2_5_VLVisualInputs(pixel_values, image_grid_thw) "
            "only, so energon video batches reach the model without their pixels; the "
            "model also locates vision tokens with a bool mask (f5cd96a9)."
        ),
        strategy=(
            "Wrapper: re-wrap visual_inputs in a Qwen3-VL subclass that adds "
            "pixel_values_videos, video_grid_thw and vision_token_positions, the "
            "batch-major (b, s) coordinates of boolean image/video placeholder masks. "
            "The shared Qwen2_5_VLVisualInputs is not modified."
        ),
        upstream=_ENCODER_UPSTREAM
        + "QwenVLTaskEncoder.encode_batch; training/utils/visual_inputs.py",
        remove_when=(
            "Remove when upstream carries video tensors and vision coordinates in "
            "the Qwen3-VL energon batch."
        ),
    ),
)
