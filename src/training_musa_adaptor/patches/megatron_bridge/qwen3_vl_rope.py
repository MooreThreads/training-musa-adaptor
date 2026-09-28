"""Qwen3-VL absolute RoPE on MUSA's fused ``torch.rope`` kernel (497a4ff6).

``apply_rotary_pos_emb_absolute`` applies Qwen3-VL's per-token rotary
frequencies with Megatron's unfused ``_apply_rotary_pos_emb_bshd``: cos, sin,
rotate-half and two multiplies as separate element-wise kernels, in every
vision and language attention layer. torch_musa ships a fused ``torch.rope``
for the common layout, one frequency row per position shared by the whole
batch. Calls in that layout use it; every other call (partial rotary, MRoPE
with a batch dimension > 1, other devices, fused-RoPE configs) runs upstream.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

from ..._engine import AttrPatch

if TYPE_CHECKING:  # annotations only; runtime imports stay inside functions
    import torch


def _musa_rope(t: torch.Tensor, freqs: torch.Tensor, rotary_interleaved: bool):
    """``torch.rope`` for ``t`` [S, B, H, D] or [T, H, D] and ``freqs`` [S, 1, 1, D]; else None."""
    import torch

    if not hasattr(torch, "rope") or t.device.type != "musa":
        return None
    if freqs.dim() != 4 or freqs.shape[1] != 1 or freqs.shape[2] != 1:
        return None
    if freqs.shape[0] != t.shape[0] or freqs.shape[-1] != t.shape[-1]:
        return None
    freqs_2d = freqs.reshape(freqs.shape[0], freqs.shape[-1])
    if freqs_2d.device != t.device:
        freqs_2d = freqs_2d.to(t.device)
    if t.dim() == 3:
        return torch.rope(
            t.unsqueeze(1),
            freqs_2d,
            rotary_interleaved=rotary_interleaved,
            batch_first=False,
        ).squeeze(1)
    if t.dim() == 4:
        return torch.rope(
            t, freqs_2d, rotary_interleaved=rotary_interleaved, batch_first=False
        )
    return None


def wrap_apply_rotary_pos_emb_absolute(original):
    """Route eligible calls to ``torch.rope``; keep upstream's fp32 handling and all other paths."""

    @functools.wraps(original)
    def apply_rotary_pos_emb_absolute(t, freqs, config, cu_seqlens=None):
        if getattr(config, "apply_rope_fusion", False):
            return original(t, freqs, config, cu_seqlens)  # upstream asserts on this
        orig_t_dtype = t.dtype
        x = t.float() if config.apply_rotary_pos_emb_in_fp32 else t
        result = _musa_rope(x, freqs, config.rotary_interleaved)
        if result is None:
            return original(t, freqs, config, cu_seqlens)
        if config.apply_rotary_pos_emb_in_fp32:
            result = result.to(orig_t_dtype)
        return result

    return apply_rotary_pos_emb_absolute


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

_BRIDGE_GATE = ("megatron-bridge >=0.4.2,<0.4.3",)
_ROPE = "megatron.bridge.models.qwen_vl.modelling_qwen3_vl.rope"


def _rope_factory(current):
    return wrap_apply_rotary_pos_emb_absolute(current)


PATCHES = (
    AttrPatch(
        id="megatron.bridge.qwen3-vl.rope.musa-fused",
        target=f"{_ROPE}:apply_rotary_pos_emb_absolute",
        replace=_rope_factory,
        version_gates=_BRIDGE_GATE,
        rationale=(
            "Qwen3-VL applies its absolute (per-token) rotary frequencies with "
            "Megatron's unfused _apply_rotary_pos_emb_bshd in every vision and "
            "language attention layer; torch_musa provides a fused torch.rope kernel "
            "for the one-frequency-row-per-position layout (MUSA 0.4.1 line, "
            "497a4ff6). MUSA-specific performance, not a correctness fix."
        ),
        strategy=(
            "Wrapper: on MUSA tensors with freqs [S, 1, 1, D] covering the full head "
            "dimension, run torch.rope (after upstream's optional fp32 cast, casting "
            "back as upstream); everything else -- partial rotary, MRoPE freqs with a "
            "batch dimension > 1, apply_rope_fusion, other devices, a torch without "
            "torch.rope -- calls upstream unchanged."
        ),
        upstream=(
            "Megatron-Bridge 0.4.2 models/qwen_vl/modelling_qwen3_vl/rope.py:"
            "apply_rotary_pos_emb_absolute; Megatron-Core 0.19 rope_utils.py:"
            "_apply_rotary_pos_emb_bshd"
        ),
        remove_when=(
            "Remove when upstream dispatches to a fused kernel for this layout or "
            "torch.rope no longer beats the unfused path in the vision rope benchmark."
        ),
    ),
)
