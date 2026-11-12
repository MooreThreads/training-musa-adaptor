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

#: Targets source-verified identical (or contract-compatible) on Megatron-Bridge
#: 0.4.2 and 0.6.2, the two supported releases; releases in between are not reviewed.
_BRIDGE_042_062 = ("megatron-bridge >=0.4.2,<0.6.3",)
_ROPE = "megatron.bridge.models.qwen_vl.modelling_qwen3_vl.rope"
_MCORE_BRIDGE_GATE = (
    "mcore-bridge >=1.6.2,<1.7",
    "megatron-core >=0.16,<0.20",
    "transformers >=5.16,<5.17",
    "torch_musa >=2.7.0,<2.9.1",
)


def _preserve_mrope_fusion(original):
    """Preserve requested mRoPE fusion after Swift's generic reset.

    Swift's installed ``get_mcore_model_config`` unconditionally clears
    ``apply_rope_fusion`` for every non-plain-RoPE model. Restore the audited
    dense, non-packed, CP=1 mRoPE combination; disable this patch when
    the upstream behavior is required.
    """

    @functools.wraps(original)
    def get_mcore_model_config(args, hf_config):
        config = original(args, hf_config)
        if (
            getattr(args, "apply_rope_fusion", False)
            and getattr(config, "position_embedding_type", None) == "mrope"
            and not getattr(args, "packing", False)
            and not getattr(args, "padding_free", False)
            and getattr(args, "context_parallel_size", 1) == 1
            and getattr(config, "attention_scaling", 1) == 1
        ):
            config.apply_rope_fusion = True
        return config

    return get_mcore_model_config


def _rope_factory(current):
    return wrap_apply_rotary_pos_emb_absolute(current)


PATCHES = (
    AttrPatch(
        id="mcore_bridge.qwen35.mrope-rope-fusion",
        target="swift.megatron.model.utils:get_mcore_model_config",
        replace=_preserve_mrope_fusion,
        version_gates=_MCORE_BRIDGE_GATE,
        rationale="The S5000 Qwen3.5 profile enables dense mRoPE fusion, but the installed Swift model-config helper clears apply_rope_fusion for every mRoPE model before the mcore-bridge GPT model sees it.",
        strategy="Preserve the requested apply_rope_fusion flag for mRoPE, CP=1, non-packed, non-padding-free, attention_scaling=1 training; respect explicit False. Preserve the upstream rejection/disable behavior for packed, padded, CP or scaled configurations.",
        upstream="ms-swift swift/megatron/model/utils.py:get_mcore_model_config, mcore-bridge config/parser.py:hf_to_mcore_config and model/gpt_model.py mRoPE path; historical S5000 launcher audited in run_qwen3_5_35b_s5000_test.sh.",
        remove_when="Remove when installed Swift preserves apply_rope_fusion for the audited mRoPE configuration or provides an equivalent fused dispatch.",
    ),
    AttrPatch(
        id="megatron.bridge.qwen3-vl.rope.musa-fused",
        target=f"{_ROPE}:apply_rotary_pos_emb_absolute",
        replace=_rope_factory,
        version_gates=_BRIDGE_042_062,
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
            "Megatron-Bridge 0.4.2/0.6.2 models/qwen_vl/modelling_qwen3_vl/rope.py:"
            "apply_rotary_pos_emb_absolute; Megatron-Core 0.19 rope_utils.py:"
            "_apply_rotary_pos_emb_bshd"
        ),
        remove_when=(
            "Remove when upstream dispatches to a fused kernel for this layout or "
            "torch.rope no longer beats the unfused path in the vision rope benchmark."
        ),
    ),
)
