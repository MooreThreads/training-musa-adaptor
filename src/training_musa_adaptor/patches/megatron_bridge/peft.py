"""Bridge 0.7.1 grouped expert LoRA on the S5000 PyTorch stack."""

from __future__ import annotations

import functools

from ..._engine import AttrPatch

# Audited on torch_musa 2.13.0.post1+ea6d1ac: PyTorch 2.13 exposes
# nn.functional.grouped_mm natively while Bridge 0.7.1 _can_use_grouped_mm
# still checks sm >= (8, 0).
_ELIGIBILITY_GATES = ("megatron-bridge >=0.7,<0.8", "torch_musa >=2.13,<2.14")
_MODULE = "megatron.bridge.peft.utils"


def _grouped_mm_eligible(original):
    import inspect

    if tuple(inspect.signature(original).parameters) != ("self", "x"):
        return None

    import torch

    module = inspect.unwrap(original).__globals__

    @functools.wraps(original)
    def can_use(self, x):
        if getattr(module["nn"].functional, "grouped_mm", None) is None:
            return False
        if (
            type(x) is not torch.Tensor
            or x.device.type != "musa"
            or torch.musa.get_device_capability(x.device) != (3, 1)
        ):
            return original(self, x)
        w_in, w_out = self.linear_in.weight, self.linear_out.weight
        return (
            x.ndim == 2
            and w_in.ndim == w_out.ndim == 3
            and x.device == w_in.device == w_out.device
            and x.dtype == w_in.dtype == w_out.dtype == torch.bfloat16
            and x.is_contiguous()
            and w_in.is_contiguous()
            and w_out.is_contiguous()
            and all(size % 8 == 0 for size in (*w_in.shape[-2:], *w_out.shape[-2:]))
        )

    return can_use


PATCHES = (
    AttrPatch(
        id="megatron.bridge.peft.grouped-mm-eligibility",
        target=_MODULE + ":GroupedExpertLinearAdapter._can_use_grouped_mm",
        replace=_grouped_mm_eligible,
        version_gates=_ELIGIBILITY_GATES,
        rationale="Bridge's BF16 grouped GEMM capability test assumes a CUDA architecture number of at least 8.0.",
        strategy="Select the vendor operation for contiguous co-located BF16 tensors with the matrix dimensions aligned to 16 bytes, after verifying module nn.functional.grouped_mm is present.",
        upstream="Megatron Bridge 0.7.1 peft/utils.py GroupedExpertLinearAdapter._can_use_grouped_mm.",
        remove_when="Bridge directly recognizes the S5000's grouped matmul and its autograd implementation.",
    ),
)
