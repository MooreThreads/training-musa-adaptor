"""Bridge 0.7.1 grouped expert LoRA on the S5000 PyTorch stack."""

from __future__ import annotations

import functools

from ..._engine import AttrPatch
from ...backends import musa_available

_NAMESPACE_GATES = ("megatron-bridge >=0.7,<0.8", "torch_musa >=2.9,<2.10")
# Audited on torch_musa 2.9.0.post1 and 2.13.0.post1+ea6d1ac: PyTorch 2.13
# exposes nn.functional.grouped_mm natively (so grouped-mm-namespace stays
# <2.10), while Bridge 0.7.1 _can_use_grouped_mm still checks sm >= (8, 0).
_ELIGIBILITY_GATES = ("megatron-bridge >=0.7,<0.8", "torch_musa >=2.9,<2.14")
_MODULE = "megatron.bridge.peft.utils"
_SCHEMA = "aten::_grouped_mm(Tensor self, Tensor mat2, Tensor? offs=None, Tensor? bias=None, ScalarType? out_dtype=None) -> Tensor"


class _ModuleView:
    def __init__(self, original, name, value):
        self._original = original
        setattr(self, name, value)

    def __getattr__(self, name):
        return getattr(self._original, name)


def _grouped_mm_nn(original):
    import torch

    if (
        original is not torch.nn
        or hasattr(original.functional, "grouped_mm")
        or not musa_available()
        or torch.musa.get_device_capability() != (3, 1)
        or not callable(getattr(torch, "_grouped_mm", None))
        or str(torch.ops.aten._grouped_mm.default._schema) != _SCHEMA
    ):
        return None
    functional = _ModuleView(original.functional, "grouped_mm", torch._grouped_mm)
    return _ModuleView(original, "functional", functional)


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
        id="megatron.bridge.peft.grouped-mm-namespace",
        target=_MODULE + ":nn",
        replace=_grouped_mm_nn,
        version_gates=_NAMESPACE_GATES,
        rationale="The vendor PyTorch build supplies ATen's grouped matmul but omits the functional name used by Bridge.",
        strategy="Expose the verified ATen callable through Bridge PEFT's module-local nn.functional binding.",
        upstream="Megatron Bridge 0.7.1 peft/utils.py GroupedExpertLinearAdapter._forward_grouped_projection and PyTorch 2.9 aten::_grouped_mm.",
        remove_when="The public PyTorch grouped_mm entry supports the original Bridge expert-adapter forward and backward on S5000.",
    ),
    AttrPatch(
        id="megatron.bridge.peft.grouped-mm-eligibility",
        target=_MODULE + ":GroupedExpertLinearAdapter._can_use_grouped_mm",
        replace=_grouped_mm_eligible,
        version_gates=_ELIGIBILITY_GATES,
        rationale="Bridge's BF16 grouped GEMM capability test assumes a CUDA architecture number of at least 8.0.",
        strategy="Select the vendor operation for contiguous co-located BF16 tensors with the matrix dimensions aligned to 16 bytes, after verifying module nn.functional.grouped_mm is present (either native on 2.13+ or shimmed by grouped-mm-namespace on 2.9).",
        upstream="Megatron Bridge 0.7.1 peft/utils.py GroupedExpertLinearAdapter._can_use_grouped_mm.",
        remove_when="Bridge directly recognizes the S5000's grouped matmul and its autograd implementation.",
    ),
)
