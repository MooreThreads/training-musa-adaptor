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
    """Route eligible FP32 non-interleaved calls to ``torch.rope``; preserve upstream paths."""

    @functools.wraps(original)
    def apply_rotary_pos_emb_absolute(t, freqs, config, cu_seqlens=None):
        import torch

        if getattr(config, "apply_rope_fusion", False):
            return original(t, freqs, config, cu_seqlens)  # upstream asserts on this
        # The fused operator computes trigonometry and products in FP32.
        # Keep upstream's intermediate rounding when native low precision is
        # requested, and preserve upstream's interleaved and non-FP32-freq paths.
        if (
            config.rotary_interleaved
            or freqs.dtype != torch.float32
            or (not config.apply_rotary_pos_emb_in_fp32 and t.dtype != torch.float32)
        ):
            return original(t, freqs, config, cu_seqlens)
        orig_t_dtype = t.dtype
        x = t.float() if config.apply_rotary_pos_emb_in_fp32 else t
        result = _musa_rope(x, freqs, False)
        if result is None:
            return original(t, freqs, config, cu_seqlens)
        if config.apply_rotary_pos_emb_in_fp32:
            result = result.to(orig_t_dtype)
        return result

    return apply_rotary_pos_emb_absolute


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

#: apply_rotary_pos_emb_absolute shares the identical 4-arg contract across
#: Megatron-Bridge 0.4.2, 0.6.2 and 0.7.1 (v0.7.1 e5e4889); <0.8 is a
#: conservative unaudited-release boundary.
_BRIDGE_ROPE_GATES = ("megatron-bridge >=0.4.2,<0.8",)
_ROPE = "megatron.bridge.models.qwen_vl.modelling_qwen3_vl.rope"
#: mrope gate: the mcore-bridge clause covers v1.6.2..v1.6.5 plus v1.7.x.
#: Every apply_rope_fusion consumer segment (gpt_model / transformer_layer /
#: mtp_layer / mtp / parser) is text-equal across v1.6.0..v1.7.1 except the
#: 1.7.x MTP-init block moving to model/mtp.py, which keeps rope fusion on
#: the backbone and disables it only for MTP layers (v1.7.1 mtp.py uses
#: _shift_rope and a copied config); v1.7.1's parser forces apply_rope_fusion
#: off only for mimo_v2. <1.8 is a conservative re-check bound (no 1.8 tag
#: upstream). megatron-core v0.19.2..v0.20.1: the apply_rope_fusion consumer
#: surface on the qwen3-vl mRoPE line is additive-only -- the rope_utils.py
#: fused dispatcher gains defaulted parameters (inverse /
#: mla_output_remove_interleaving / max_seqlen) plus extra warning
#: fallbacks, MultimodalRotaryEmbedding is unchanged, and transformer_config
#: keeps mrope_section (its rope-related edits are MLA-only); <0.21 is a
#: conservative re-check bound (no core_v0.21 tag; audited tip
#: core_v0.20.1). transformers v5.16.1..v5.19.0: rope_scaling/mrope_section
#: config fields are unchanged and the swift 4.6.1 target still clears
#: apply_rope_fusion for mRoPE; <5.20 is a conservative re-check bound
#: (5.20+ sources unaudited).
_MCORE_BRIDGE_GATE = (
    "mcore-bridge >=1.6.2,<1.8",
    "megatron-core >=0.16,<0.21",
    "transformers >=5.16,<5.20",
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
        rebind_prefixes=("megatron.bridge.models.qwen_vl",),
        version_gates=_BRIDGE_ROPE_GATES,
        rationale=(
            "Qwen3-VL applies its absolute (per-token) rotary frequencies with "
            "Megatron's unfused _apply_rotary_pos_emb_bshd in every vision and "
            "language attention layer; torch_musa provides a fused torch.rope kernel "
            "for the one-frequency-row-per-position layout (MUSA 0.4.1 line, "
            "497a4ff6). MUSA-specific performance, not a correctness fix."
        ),
        strategy=(
            "Wrapper: on MUSA tensors with non-interleaved full-head FP32 rotation "
            "and FP32 freqs [S, 1, 1, D], run torch.rope (after upstream's optional "
            "fp32 cast, casting back as upstream); everything else -- low-precision "
            "rotation when apply_rotary_pos_emb_in_fp32 is False, non-FP32 freqs, "
            "interleaved rotary, partial rotary, MRoPE freqs with batch > 1, "
            "apply_rope_fusion, other devices, or a torch without torch.rope -- "
            "calls upstream unchanged."
        ),
        upstream=(
            "Megatron-Bridge 0.4.2/0.6.2/0.7.1 (v0.7.1 e5e4889) "
            "models/qwen_vl/modelling_qwen3_vl/rope.py:apply_rotary_pos_emb_absolute; "
            "Megatron-Core 0.19/0.20 rope_utils.py:_apply_rotary_pos_emb_bshd"
        ),
        remove_when=(
            "Remove when upstream dispatches to a fused kernel for this layout or "
            "torch.rope no longer beats the unfused path in the vision rope benchmark."
        ),
    ),
)


def _qwen_mrope_frequencies(original):
    import inspect

    if "kv_channels" not in inspect.signature(original).parameters:
        return None

    @functools.wraps(original)
    def init(
        self,
        kv_channels,
        rotary_percent=1.0,
        rotary_interleaved=False,
        seq_len_interpolation_factor=None,
        rotary_base=10000,
        cp_group=None,
    ):
        original(
            self,
            kv_channels,
            rotary_percent,
            rotary_interleaved,
            seq_len_interpolation_factor,
            rotary_base,
            cp_group,
        )
        if self.inv_freq.device.type == "musa":
            import torch

            # Match the FP32 initialization used by the HF checkpoint. Computing
            # pow and its reciprocal on MUSA introduces phase error at longer positions.
            dim = (
                int(kv_channels * rotary_percent)
                if rotary_percent < 1.0
                else kv_channels
            )
            exponent = torch.arange(0, dim, 2, dtype=torch.float32, device="cpu") / dim
            self.inv_freq = (1.0 / (rotary_base**exponent)).to(self.inv_freq.device)

    return init


PATCHES += (
    AttrPatch(
        id="megatron.bridge.qwen3-vl.rope.inv-freq",
        target=f"{_ROPE}:Qwen3VLMultimodalRotaryEmbedding.__init__",
        replace=_qwen_mrope_frequencies,
        # Audited on torch_musa 2.13.0.post1+ea6d1ac (Bridge 0.7 + torch_musa 2.13 stack):
        # FP32 power/reciprocal on S5000 still shows 5.96e-8 max diff vs CPU FP32.
        version_gates=("megatron-bridge >=0.7,<0.8", "torch_musa >=2.13,<2.14"),
        rationale="The FP32 S5000 frequency table differs from the HF initialization, exceeding the original Bridge phase tolerance at 1024 positions.",
        strategy="Construct the small inverse-frequency table once using CPU FP32 and copy it to the original MUSA ordinal. Keep Bridge forward, MRoPE sections, interpolation, packing and context parallelism.",
        upstream="Megatron-Bridge 0.7.1 Qwen3VLMultimodalRotaryEmbedding.__init__.",
        remove_when="The native device initializer matches the HF rotary reference across positions.",
    ),
)
