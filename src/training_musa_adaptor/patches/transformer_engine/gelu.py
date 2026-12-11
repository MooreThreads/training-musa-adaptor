"""BF16 forward and backward for TE GELU."""

from __future__ import annotations

import functools

from ..._engine import AttrPatch


def _bf16_gelu_extension(extension):
    import sys

    from ...backends import musa_available

    module = sys.modules.get("transformer_engine.pytorch.ops.basic.activation")
    gelu = getattr(module, "GELU", None)
    if gelu is None or not musa_available():
        return None
    if not callable(getattr(extension, "gelu", None)) or not callable(
        getattr(extension, "dgelu", None)
    ):
        return None

    import torch
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager

    def bind(native, backward):
        @functools.wraps(native)
        def call(*args, **kwargs):
            if kwargs or len(args) != (3 if backward else 2) or args[-1] is not None:
                return native(*args, **kwargs)
            value = args[-2]
            if (
                type(value) is not torch.Tensor
                or value.device.type != "musa"
                or value.dtype != torch.bfloat16
                or not 2 <= value.ndim <= 4
                or not value.numel()
                or not value.is_contiguous()
                or torch.compiler.is_compiling()
                or torch.musa.is_current_stream_capturing()
                or torch.musa.get_device_capability(value.device) != (3, 1)
                or FP8GlobalStateManager.is_fp8_enabled()
            ):
                return native(*args, **kwargs)
            if backward:
                grad_output = args[0]
                if (
                    type(grad_output) is not torch.Tensor
                    or grad_output.device != value.device
                    or grad_output.shape != value.shape
                    or grad_output.dtype != value.dtype
                    or not grad_output.is_contiguous()
                ):
                    return native(*args, **kwargs)
                return torch.ops.aten.gelu_backward.default(
                    grad_output, value, approximate="tanh"
                )
            return torch.nn.functional.gelu(value, approximate="tanh")

        return call

    class ActivationExtension:
        gelu = staticmethod(bind(extension.gelu, False))
        dgelu = staticmethod(bind(extension.dgelu, True))

        def __getattr__(self, name):
            return getattr(extension, name)

    return ActivationExtension()


PATCHES = (
    AttrPatch(
        id="transformer_engine.ops.gelu.bf16",
        target="transformer_engine.pytorch.ops.basic.activation:tex",
        replace=_bf16_gelu_extension,
        # Audited on TE 2.13.0+496599c8 / torch_musa 2.9.0.post1 and
        # TE 2.20.2+14b44a12 / torch_musa 2.13.0.post1: te.ops.GELU() on BF16
        # MUSA fails in quantize.cuh:117 ("Rowwise-only FP8 quantization
        # provider is not enabled on MUSA") on TE 2.20.2 as well.
        version_gates=("transformer_engine >=2.13,<2.21", "torch_musa >=2.9,<2.14"),
        rationale="On S5000 the operation-based TE GELU fails or returns non-reproducible BF16 activations/gradients on non-quantized MLP calls.",
        strategy="Use the device ATen tanh-approximate GELU and its matching derivative at the reviewed TE activation boundary. The original TE fuser, linear layers, parameter hooks and bias reduction still run.",
        upstream="MUSA TE 2.13.0+496599c8 and 2.20.2+14b44a12 pytorch/ops/basic/activation.py GELU and _ActivationOperation, used by Core 0.20.1 TEFusedMLP.",
        remove_when="The vendor's GELU and dGELU match the tanh formula and the original fused MLP repeats its result and gradients under stream contention.",
    ),
)
