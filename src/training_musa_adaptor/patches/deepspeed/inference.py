"""DeepSpeed inference-v2 BLAS linear."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch


def replace_blas_lib_linear(original: Any) -> Any:
    import math

    import torch

    from ..._engine.compat import has_positional_signature

    init = vars(original).get("__init__") if isinstance(original, type) else None
    if (
        not hasattr(torch, "musa")
        or getattr(torch._C, "_has_cuda", False)
        or init is None
        or not hasattr(original, "supported_dtypes")
        or not has_positional_signature(init, ("self", "fp_dtype"))
        or not has_positional_signature(
            original.__call__, ("self", "output", "hidden_states", "weights")
        )
        # The subclass supplies kernel(); the inherited call must use it.
        or "kernel" not in original.__call__.__code__.co_names
    ):
        return None

    from deepspeed.accelerator import get_accelerator
    from deepspeed.inference.v2.inference_utils import DtypeEnum

    class BlasLibLinear(original):
        def __init__(self, fp_dtype):
            if torch.device(get_accelerator().current_device_name()).type != "musa":
                super().__init__(fp_dtype)
                return
            dtype = DtypeEnum(fp_dtype)
            if dtype not in original.supported_dtypes:
                raise ValueError(
                    f"Unsupported data type: {dtype}, supported_dtypes are {original.supported_dtypes}"
                )
            self._tma_blas_dtype = dtype

        def __getattr__(self, name):
            # The native handle remains accessible to callers that explicitly
            # request it. Normal MUSA GEMMs use only the inherited __call__.
            if name == "inf_module" and "_tma_blas_dtype" in self.__dict__:
                self.inf_module = original(self._tma_blas_dtype).inf_module
                return self.inf_module
            raise AttributeError(name)

        def kernel(self, output, hidden_states, weights, /):
            if hidden_states.device.type != "musa":
                return self.inf_module.blas_linear(output, hidden_states, weights)
            if output.device != hidden_states.device or weights.device != output.device:
                raise RuntimeError("BLAS linear tensors must be on the same device")
            if output.dtype != hidden_states.dtype or output.dtype != weights.dtype:
                raise RuntimeError("BLAS linear tensors must have the same scalar type")
            if output.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                raise ValueError("BLAS linear requires fp16, bf16 or fp32")
            if weights.ndim != 2 or hidden_states.ndim < 2 or output.ndim < 2:
                raise ValueError(
                    "BLAS linear expects matrix weights and inputs of rank >= 2"
                )
            rows = math.prod(hidden_states.shape[:-1])
            if (
                hidden_states.size(-1) != weights.size(1)
                or output.size(-1) != weights.size(0)
                or math.prod(output.shape[:-1]) != rows
            ):
                raise ValueError(
                    "incompatible BLAS linear input, output and weight shapes"
                )
            # view refuses layouts that would require a temporary output; the
            # caller owns this storage. Native inference does not build a graph.
            with torch.no_grad():
                torch.mm(
                    hidden_states.view(rows, weights.size(1)),
                    weights.t(),
                    out=output.view(rows, weights.size(0)),
                )

    functools.update_wrapper(BlasLibLinear.__init__, init)
    BlasLibLinear.__module__ = original.__module__
    BlasLibLinear.__qualname__ = original.__qualname__
    BlasLibLinear.__doc__ = original.__doc__
    return BlasLibLinear


# The supported DS 0.19 integration starts at .3. Target/caller comparisons
# and the conservative release-line ceiling are recorded in the ledger.
PATCHES = (
    AttrPatch(
        id="deepspeed.inference-v2.musa-blas-linear",
        target="deepspeed.inference.v2.kernels.core_ops.blas_kernels.blas_linear:BlasLibLinear",
        replace=replace_blas_lib_linear,
        version_gates=("deepspeed >=0.19.3,<0.21",),
        rationale="The vendor BLAS linear wrapper eagerly builds unrelated CUDA inference kernels on MUSA.",
        strategy="For MUSA inference use torch.mm into the supplied flattened output view, preserving transposed weights and the inherited return contract.",
        upstream="DeepSpeed BlasLibLinear, blas.h and BlasFPLinear; see the DS 0.19 source audit in PATCH_LEDGER. Upper bound widened to <0.21 on 2026-12-15: inference/blas_linear.py is byte-identical across the five audited sources.",
        remove_when="Native InferenceCoreBuilder on MUSA passes the direct linear layout and dtype cases.",
    ),
)
