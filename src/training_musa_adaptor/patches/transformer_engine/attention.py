"""Attention backend selection for MUSA TE."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch


def _fa2_s5000_capability(original: Any) -> Any:
    """Allow TE 2.20's backend selector to admit FA2 on S5000 compute cap (3, 1)."""
    import inspect

    from ...backends import musa_available

    if not musa_available() or inspect.signature(original).parameters:
        return None
    import torch

    @functools.wraps(original)
    def get_device_compute_capability():
        cap = original()
        if cap == (3, 1) and torch.musa.get_device_capability() == (3, 1):
            # sm80 satisfies the FA2 >= (8, 0) gate while keeping FA3 (==9,0),
            # FA4 (>=(9,0)) and Hopper/Blackwell paths disabled.
            return (8, 0)
        return cap

    return get_device_compute_capability


def _softmax_kernel_unavailable_on_musa(original: Any) -> Any:
    """Avoid NVRTC-compiled scaled masked softmax kernels on MUSA TE 2.20."""
    import inspect

    from ...backends import musa_available

    if not musa_available() or tuple(inspect.signature(original).parameters) != (
        "self",
        "mask",
        "b",
        "np",
        "sq",
        "sk",
    ):
        return None

    @functools.wraps(original)
    def is_kernel_available(self, mask, b, np, sq, sk):
        if (
            mask is None
            or getattr(getattr(mask, "device", None), "type", None) == "musa"
        ):
            return False
        return original(self, mask, b, np, sq, sk)

    return is_kernel_available


PATCHES = (
    AttrPatch(
        id="transformer_engine.attention.fa2-capability.s5000",
        target="transformer_engine.pytorch.attention.dot_product_attention.utils:get_device_compute_capability",
        replace=_fa2_s5000_capability,
        # Audited on MUSA TE 2.20.2+14b44a12: dpa/utils.py:640 disables FA2 when
        # compute capability < (8, 0) even though line 1035 admits (3, 1).
        # <2.21 is a conservative unaudited-release boundary.
        version_gates=("transformer_engine >=2.20,<2.21",),
        rationale="TE 2.20.2's attention backend selector disables FlashAttention-2 whenever compute capability is below (8, 0), excluding S5000 (3, 1) despite its working FA2 MUSA backend.",
        strategy="Within dot_product_attention.utils only, map S5000 capability (3, 1) to (8, 0) so FA2 is eligible while FA3, FA4 and Hopper/Blackwell paths remain off. Other TE modules keep the true capability.",
        upstream="MUSA TE 2.20.2+14b44a12 transformer_engine/pytorch/attention/dot_product_attention/utils.py:get_attention_backend (lines 546, 640, 1035).",
        remove_when="Vendor TE's get_attention_backend admits MUSA (3, 1) for FA2 without requiring sm80.",
    ),
    AttrPatch(
        id="transformer_engine.softmax.kernel-availability.musa",
        target="transformer_engine.pytorch.attention.dot_product_attention.softmax:FusedScaleMaskSoftmax.is_kernel_available",
        replace=_softmax_kernel_unavailable_on_musa,
        # Audited on MUSA TE 2.20.2+14b44a12: tex.scaled_masked_softmax_forward
        # aborts with "NVRTC compilation is unavailable in this MUSA build".
        # <2.21 is a conservative unaudited-release boundary.
        version_gates=("transformer_engine >=2.20,<2.21",),
        rationale="TE 2.20.2's FusedScaleMaskSoftmax claims its fused kernel is available for BF16/FP16 inputs, but the MUSA build lacks NVRTC and crashes inside scaled_masked_softmax_forward.",
        strategy="Report the fused softmax kernel unavailable for MUSA inputs (including causal/unmasked calls with mask=None) so TE uses its native forward_torch_softmax path.",
        upstream="MUSA TE 2.20.2+14b44a12 transformer_engine/pytorch/attention/dot_product_attention/softmax.py:FusedScaleMaskSoftmax.is_kernel_available.",
        remove_when="MUSA TE provides precompiled or runtime-compiled scaled masked softmax kernels and UnfusedDotProductAttention passes on BF16/FP16.",
    ),
)
