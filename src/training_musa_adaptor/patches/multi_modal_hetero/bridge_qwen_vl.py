"""Zero-edit AttrPatch for empty grid_thw in Qwen3VLVisionModel.forward (Bridge v0.7.1).

Registered AFTER TMA's ``megatron_bridge`` suite so the vision forward patch
wraps TMA's ``qwen3_vl_vision.py`` shape-cache forward from the OUTSIDE:
  - Non-empty ``grid_thw`` passes straight through to TMA's cached forward
    with zero behavioral change.
  - Empty ``grid_thw`` (``shape[0] == 0``, e.g. empty encoder DP shards in
    colocated MIMO) synthesizes a minimal 1-merged-token dummy image, invokes
    the inner (TMA-wrapped) forward so all DDP/FSDP hooks and CUDA graphs stay
    aligned, then attaches independent zero-weight anchors and slices back to
    0 rows.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

from ..._engine import AttrPatch

if TYPE_CHECKING:
    import torch

__all__ = ["PATCHES"]

_BRIDGE_GATE = ("megatron-bridge >=0.7,<0.8", "megatron-core >=0.20,<0.21")


def _wrap_vision_forward(current):
    @functools.wraps(current)
    def forward(
        self,
        hidden_states: torch.Tensor | None,
        grid_thw: torch.Tensor,
        inference_params=None,
        extra_block_kwargs: dict | None = None,
    ):
        import torch

        assert grid_thw is not None
        assert self.input_tensor is None
        assert inference_params is None

        if grid_thw.shape[0] == 0:
            merge = self.spatial_merge_size
            ref_weight = self.pos_embed.weight
            device = ref_weight.device
            dtype = (
                hidden_states.dtype if hidden_states is not None else ref_weight.dtype
            )
            dummy_grid = grid_thw.new_tensor([[1, merge, merge]], device=device)
            patch_dim = (
                self.config.in_channels
                * self.config.temporal_patch_size
                * self.patch_size**2
            )
            dummy_hidden = torch.zeros(
                (merge * merge, patch_dim), device=device, dtype=dtype
            )
            out_hidden, out_deepstack = current(
                self, dummy_hidden, dummy_grid, inference_params, extra_block_kwargs
            )
            out_hidden = out_hidden[:0] + (out_hidden * 0).sum()
            out_deepstack = [feat[:0] + (feat * 0).sum() for feat in out_deepstack]
            return out_hidden, out_deepstack

        return current(
            self, hidden_states, grid_thw, inference_params, extra_block_kwargs
        )

    return forward


_BRIDGE_REVIEWED = "v0.7.1 (e5e4889a28b9)"

PATCHES = (
    AttrPatch(
        id="multi_modal_hetero.bridge.qwen3_vl.vision_model.empty_grid",
        target="megatron.bridge.models.qwen_vl.modelling_qwen3_vl.vision_model:Qwen3VLVisionModel.forward",
        replace=_wrap_vision_forward,
        version_gates=_BRIDGE_GATE,
        rationale="Handle empty grid_thw in Qwen3VLVisionModel.forward outside TMA's host-shape cache wrapper.",
        strategy=(
            "Wrap Qwen3VLVisionModel.forward with exact upstream signature after megatron_bridge's shape-cache "
            "patch; pass non-empty grids straight through and run a 1-merged-token zero-anchored dummy forward "
            "on empty grids (shape[0]==0) so DDP/FSDP hooks and CUDA graphs stay aligned."
        ),
        upstream=f"Megatron-Bridge {_BRIDGE_REVIEWED} src/megatron/bridge/models/qwen_vl/modelling_qwen3_vl/vision_model.py:Qwen3VLVisionModel.forward",
        remove_when=(
            "Remove once Megatron-Bridge upstream handles empty grid_thw in Qwen3VLVisionModel.forward "
            "(tracked by NVIDIA/Megatron-LM PR #10351) and test_vision_model_empty_grid passes disabled."
        ),
    ),
)
