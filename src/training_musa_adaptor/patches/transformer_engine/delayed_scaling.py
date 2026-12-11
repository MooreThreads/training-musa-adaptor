"""Delayed tensorwise FP8 on the S5000 muDNN GEMM / TE cast-transpose stack."""

import functools
from contextvars import ContextVar

from ..._engine import AttrPatch
from ..._engine.compat import has_positional_signature

_entering = ContextVar("te_musa_delayed_scaling_enter", default=False)
_GATES = ("transformer-engine >=2.20,<2.21", "torch_musa >=2.13,<2.14")


def _matches(original, names):
    import torch
    from transformer_engine import common

    return (
        hasattr(torch, "musa")
        and not getattr(torch._C, "_has_cuda", False)
        # The loaded TE core exports this C API only with its muDNN provider.
        and callable(
            getattr(
                getattr(common, "_TE_LIB_CTYPES", None), "nvte_grouped_mudnn_gemm", None
            )
        )
        and has_positional_signature(original, names)
    )


@functools.lru_cache(maxsize=16)
def _verified_device(index):
    import torch

    props = torch.musa.get_device_properties(index)
    return "S5000" in props.name.split() and (props.major, props.minor) == (3, 1)


def replace_support(original):
    if not _matches(original, ()):
        return None

    @functools.wraps(original)
    def check_fp8_support():
        if _entering.get():
            return True, ""
        return original()

    return check_fp8_support


def replace_autocast_enter(original):
    import torch

    if not _matches(original, ("self",)):
        return None
    from transformer_engine.common.recipe import DelayedScaling, Format

    @functools.wraps(original)
    def enter(self):
        recipe = self._recipe
        supported = (
            self._enabled
            and not self._graph
            and type(recipe) is DelayedScaling
            and recipe.fp8_format in (Format.HYBRID, Format.E4M3)
            and not recipe.fp8_dpa
            and not recipe.fp8_mha
            and recipe.backward_override is None
            and not torch.compiler.is_compiling()
            and torch.musa.is_available()
            and not torch.musa.is_current_stream_capturing()
            and _verified_device(torch.musa.current_device())
        )
        if not supported and not _entering.get():
            return original(self)
        token = _entering.set(supported)
        try:
            return original(self)
        finally:
            _entering.reset(token)

    return enter


def replace_delayed_quantize(original):
    import torch

    if not _matches(original, ("self", "tensor")):
        return None
    from transformer_engine.pytorch.constants import DType
    from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer

    @functools.wraps(original)
    def quantize_impl(self, tensor):
        if (
            type(self) is not Float8Quantizer
            or type(tensor) not in (torch.Tensor, torch.nn.Parameter)
            or tensor.device.type != "musa"
            or tensor.layout != torch.strided
            or tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            or self.dtype not in (DType.kFloat8E4M3, DType.kFloat8E5M2)
            or self.rowwise_usage == self.columnwise_usage
            or not _verified_device(tensor.device.index)
        ):
            return original(self, tensor)
        # copy() shares scale and amax; only the requested physical layouts
        # differ. TE's dual-output kernel consumes and updates those once.
        both = self.copy()
        both.set_usage(rowwise=True, columnwise=True)
        out = original(both, tensor)
        out.update_usage(
            rowwise_usage=self.rowwise_usage, columnwise_usage=self.columnwise_usage
        )
        if out._quantizer is not None:
            out._quantizer = self.copy()
        return out

    return quantize_impl


def replace_bgrad(original):
    import torch

    if not _matches(original, ("ctx", "grad_output", "row_parallel_mode", "quantizer")):
        return None
    from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer

    @functools.wraps(original)
    def grad_output_preprocess(ctx, grad_output, row_parallel_mode, quantizer):
        if (
            type(quantizer) is Float8Quantizer
            and type(grad_output) is torch.Tensor
            and grad_output.device.type == "musa"
            and ctx.fp8
            and ctx.use_bias
            and not ctx.debug
            and ctx.backward_override is None
            and not (row_parallel_mode and ctx.sequence_parallel)
            and _verified_device(grad_output.device.index)
        ):
            flattened = grad_output.reshape(-1, grad_output.size(-1)).contiguous()
            return quantizer(flattened), flattened.sum(dim=0)
        return original(ctx, grad_output, row_parallel_mode, quantizer)

    return grad_output_preprocess


def replace_gemm_input(original):
    if not _matches(original, ("tensor", "usage")):
        return None
    from transformer_engine.pytorch.tensor.float8_tensor import (
        Float8Quantizer,
        Float8Tensor,
        Float8TensorStorage,
    )

    @functools.wraps(original)
    def unwrap_tensor(tensor, usage):
        operand = original(tensor, usage)
        if (
            usage == "columnwise"
            and type(operand) in (Float8TensorStorage, Float8Tensor)
            and type(operand._quantizer) is Float8Quantizer
            and operand._data is None
            and not operand._transpose_invalid
            and operand._transpose is not None
            and operand._transpose.device.type == "musa"
            and _verified_device(operand._transpose.device.index)
        ):
            # muDNN get_gemm_info reads the row buffer for per-tensor scaling
            # even in the transposed layouts. Restore bytes, without requantizing.
            metadata = operand.get_metadata()
            metadata["data"] = operand._transpose.movedim(0, -1).contiguous()
            return Float8TensorStorage(**metadata)
        return operand

    return unwrap_tensor


PATCHES = (
    AttrPatch(
        id="transformer_engine.fp8.delayed-support",
        target="transformer_engine.pytorch.quantization:check_fp8_support",
        replace=replace_support,
        version_gates=_GATES,
        rationale="TE checks CUDA SM versions twice inside an explicit delayed-scaling autocast region.",
        strategy="Recognize only the context-local audited S5000 recipe entry. Leave the public capability query and other recipes on the original path.",
        upstream="TE 2.20.2 quantization.py check_recipe_support and autocast_enter; vendor ce2766ea.",
        remove_when="Native TE recognizes S5000 delayed scaling without widening other recipe checks.",
    ),
    AttrPatch(
        id="transformer_engine.fp8.delayed-autocast",
        target="transformer_engine.pytorch.quantization:autocast.__enter__",
        replace=replace_autocast_enter,
        version_gates=_GATES,
        requires=("transformer_engine.fp8.delayed-support",),
        rationale="MUSA implements E4M3/E5M2 GEMM but the explicit tensorwise delayed recipe is rejected before any operator.",
        strategy="Scope both upstream checks to the supported eager recipe entry and restore context on every exit; retain native state bookkeeping.",
        upstream="TE v2.20.2 autocast and FP8GlobalStateManager; MUSA fork ce2766ea.",
        remove_when="Native delayed autocast with S5000 passes the DeepSpeed FP8 training cases.",
    ),
    AttrPatch(
        id="transformer_engine.fp8.tensorwise-quantize",
        target="transformer_engine.pytorch.tensor.float8_tensor:Float8Quantizer.quantize_impl",
        replace=replace_delayed_quantize,
        version_gates=_GATES,
        rationale="The MUSA build excludes the row-only cast provider and rejects column-only delayed casts.",
        strategy="Use the native dual-output cast-transpose with shared amax/scale, release the unrequested representation and preserve the original quantizer settings.",
        upstream="TE Float8Quantizer.copy/quantize_impl, cast/dispatch/quantize.cuh in vendor ce2766ea.",
        remove_when="The native MUSA quantizer supports both single-layout requests and matches scale history and byte controls.",
    ),
    AttrPatch(
        id="transformer_engine.fp8.tensorwise-bias-gradient",
        target="transformer_engine.pytorch.module.base:TransformerEngineBaseModule.grad_output_preprocess",
        replace=replace_bgrad,
        version_gates=_GATES,
        rationale="Fused bgrad_quantize reaches an unsupported CUDA launch in delayed FP8 backward.",
        strategy="For plain local bias gradients, reduce the original gradient and use the caller's quantizer once; retain the TP gather/debug paths.",
        upstream="TE 2.20.2 Linear._linear_backward_impl -> grad_output_preprocess, vendor cast_transpose_fusion.cu.",
        remove_when="The vendor fused bias gradient/cast supports this MUSA path and matches independent gradients.",
    ),
    AttrPatch(
        id="transformer_engine.fp8.tensorwise-gemm-input",
        target="transformer_engine.pytorch.cpp_extensions.gemm:_unwrap_tensor",
        replace=replace_gemm_input,
        version_gates=_GATES,
        skip_when=lambda module: (
            None
            if hasattr(module, "_unwrap_tensor")
            else "no native GEMM input unwrapping boundary"
        ),
        rationale="muDNN per-tensor GEMM reads row data even when TE supplied only transposed bytes for wgrad.",
        strategy="For a valid transposed-only delayed operand, reconstruct its row-major byte layout in temporary storage sharing the original scale-inverse.",
        upstream="TE 2.20.2 gemm._unwrap_tensor and mudnn_gemm.cpp get_gemm_info.",
        remove_when="muDNN consumes column-only TE storage correctly for NN/NT GEMM.",
    ),
)
