"""MUSA block FP8 linear with audited dynamic/static v4 contracts."""

from __future__ import annotations

import functools
import inspect
from typing import Any

from ..._engine import AttrPatch


def _replace_linear(original: Any, *, static: bool, tensor_wide: bool = False) -> Any:
    import torch

    namespace = getattr(inspect.unwrap(original), "__globals__", {})
    loader = namespace.get("load_finegrained_fp8_kernel")
    if not callable(loader) or "_FINEGRAINED_FP8" not in namespace:
        return None
    plain = (torch.Tensor, torch.nn.Parameter)

    class BlockMatmul(torch.autograd.Function):
        @staticmethod
        def forward(ctx, input, weight, scales, activation_scale, block_n, block_k):
            # The upstream opaque triton_op has no core backward formula.
            # Keep bias outside this boundary so bias-only gradients still work.
            with torch.autocast("musa", enabled=False):
                rows = input.reshape(-1, input.shape[-1]).float()
                static_scale = activation_scale.reshape(()).float() if static else None
                output = torch.zeros(
                    (*input.shape[:-1], weight.shape[0]),
                    device=input.device,
                    dtype=torch.float32,
                )
                flat_output = output.view(-1, weight.shape[0])
                row_scale = rows.abs().amax(-1) / 448.0 if tensor_wide else None
                for start in range(0, weight.shape[1], block_k):
                    values = rows[:, start : start + block_k]
                    if static:
                        # CUDA v4 uses cvt.rn.satfinite.e4m3: overflow saturates,
                        # whereas a raw Torch E4M3 cast would produce NaN.
                        quantized = (
                            (values / static_scale)
                            .clamp(-448, 448)
                            .to(torch.float8_e4m3fn)
                            .float()
                        )
                    else:
                        if row_scale is not None:
                            raw_scale = row_scale
                        else:
                            raw_scale = values.abs().amax(-1) / 448.0
                        quantized = (
                            (values / raw_scale.clamp_min(1e-12)[:, None])
                            .to(torch.float8_e4m3fn)
                            .float()
                        )
                    for column in range(0, weight.shape[0], block_n):
                        block = weight[
                            column : column + block_n, start : start + block_k
                        ]
                        product = quantized @ block.float().t()
                        if not static and not tensor_wide:
                            product = product * raw_scale[:, None]
                        if not tensor_wide:
                            product = (
                                product * scales[column // block_n, start // block_k]
                            )
                        flat_output[:, column : column + block_n].add_(product)
                if row_scale is not None:
                    flat_output.mul_(row_scale[:, None]).mul_(scales.reshape(()))
                if static_scale is not None:
                    output.mul_(static_scale)
                return output.to(input.dtype)

        @staticmethod
        def backward(ctx, grad_output):
            raise RuntimeError(
                "MUSA finegrained FP8 block matmul has no registered autograd formula"
            )

    @functools.wraps(original)
    def linear(
        input,
        weight,
        weight_scale_inv,
        block_size=None,
        bias=None,
        activation_scale=None,
        output_dtype=None,
    ):
        supported = (
            namespace.get("load_finegrained_fp8_kernel") is loader
            and namespace.get("_FINEGRAINED_FP8") is None
            and all(
                type(tensor) in plain for tensor in (input, weight, weight_scale_inv)
            )
            and all(
                tensor.layout == torch.strided and not tensor.is_nested
                for tensor in (input, weight, weight_scale_inv)
            )
            and input.device.type == "musa"
            and weight.device == input.device == weight_scale_inv.device
            and input.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and weight.dtype == torch.float8_e4m3fn
            and weight_scale_inv.dtype == torch.float32
            and input.ndim >= 2
            and weight.ndim == 2
            and input.shape[-1] == weight.shape[-1]
            and input.numel() > 0
            and weight.numel() > 0
            and input.is_contiguous()
            and weight.is_contiguous()
            and (
                (
                    type(activation_scale) in plain
                    and activation_scale.device == input.device
                    and activation_scale.layout == torch.strided
                    and not activation_scale.is_nested
                    and activation_scale.dtype
                    in (torch.float16, torch.bfloat16, torch.float32)
                    and activation_scale.numel() == 1
                )
                if static
                else activation_scale is None
            )
        )
        if supported:
            if tensor_wide:
                supported = (
                    activation_scale is None
                    and weight_scale_inv.numel() == 1
                    and (
                        block_size is None
                        or (
                            type(block_size) in (tuple, list)
                            and len(block_size) == 2
                            and all(type(size) is int for size in block_size)
                            and tuple(block_size) == tuple(weight.shape)
                        )
                    )
                )
            else:
                supported = (
                    type(block_size) in (tuple, list)
                    and len(block_size) == 2
                    and all(
                        type(size) is int and size in (32, 64, 128, 256)
                        for size in block_size
                    )
                    and tuple(block_size) != tuple(weight.shape)
                    and weight_scale_inv.shape
                    == (
                        (weight.shape[0] + block_size[0] - 1) // block_size[0],
                        (weight.shape[1] + block_size[1] - 1) // block_size[1],
                    )
                )
        if not supported:
            return original(
                input,
                weight,
                weight_scale_inv,
                block_size,
                bias,
                activation_scale,
                output_dtype,
            )
        tile = (128, 128) if tensor_wide else block_size
        output = BlockMatmul.apply(
            input, weight, weight_scale_inv, activation_scale, *tile
        )
        if bias is not None:
            output.add_(bias)
        # HF 5.16.1 deliberately ignores the deprecated output_dtype argument.
        return output

    return linear


def replace_linear(original: Any) -> Any:
    return _replace_linear(original, static=False)


def replace_static_linear(original: Any) -> Any:
    return _replace_linear(original, static=True)


PATCHES: tuple[AttrPatch, ...] = (
    AttrPatch(
        id="transformers.fp8.dynamic-block-musa",
        target="transformers.integrations.finegrained_fp8:finegrained_fp8_linear",
        replace=replace_linear,
        version_gates=(
            "transformers ==5.16.1",
            "torch ==2.7.1",
            "torch_musa ==2.7.1",
            "kernels ==0.16.2",
        ),
        rationale="The current Hub v4 has no MUSA build for block FP8 linear, although MUSA supports the constituent E4M3 casts and FP32 matrix operations.",
        strategy="Select before execution for plain contiguous MUSA activations/E4M3 weights with FP32 dynamic block scales, supported power-of-two blocks and no loaded/overridden provider. Quantize activations per row/K block, accumulate scaled FP32 products, cast before bias addition. Keep core backward rejection and bias-only autograd; delegate other formats, providers, layouts and tensor-wide/static routes. No retry after execution failure.",
        upstream="HF finegrained_fp8_linear/loader audited 5.15.1/5.16.1/5.17.0; kernel v4 3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8 dynamic block quantization; source audit and independent reference in FP8 kernel assessment.",
        remove_when="Remove when the supported stack provides a validated MUSA kernel; verify activation quantization, output/bias ordering, provider ownership, core backward rejection, bias gradients, AMP and original linear cases without this decomposition.",
    ),
)


PATCHES += (
    AttrPatch(
        id="transformers.fp8.static-block-musa",
        target="transformers.integrations.finegrained_fp8:finegrained_fp8_linear",
        replace=replace_static_linear,
        version_gates=(
            "transformers ==5.16.1",
            "torch ==2.7.1",
            "torch_musa ==2.7.1",
            "kernels ==0.16.2",
        ),
        rationale="The missing MUSA Hub build also blocks calibrated static-activation FP8 linears; static quantization differs from the dynamic block formula.",
        strategy="Select plain MUSA E4M3/block-FP32 inputs and a single FP16/BF16/FP32 activation scale before execution, respecting loaded/replaced providers. Saturate normalized activations to finite E4M3 range, accumulate per-block weight-scaled FP32 products, then multiply the static scale once before output casting and external bias. Preserve core backward rejection, bias gradients and unsupported-route delegation; no retry.",
        upstream="HF 5.15.1/5.16.1/5.17.0 linear/loader audit; finegrained-fp8 v3/v4 static block implementation and Triton 3.2 NVIDIA satfinite E4M3 lowering; source evidence in FP8 static record.",
        remove_when="Remove when a native MUSA static block kernel passes saturation, zero/nonfinite scales, output/bias ordering, ownership and gradient-boundary tests without this composition.",
    ),
)


def replace_tensor_linear(original: Any) -> Any:
    return _replace_linear(original, static=False, tensor_wide=True)


PATCHES += (
    AttrPatch(
        id="transformers.fp8.tensor-scale-musa",
        target="transformers.integrations.finegrained_fp8:finegrained_fp8_linear",
        replace=replace_tensor_linear,
        version_gates=(
            "transformers ==5.16.1",
            "torch ==2.7.1",
            "torch_musa ==2.7.1",
            "kernels ==0.16.2",
        ),
        rationale="The unavailable MUSA Hub build also blocks E4M3 linear layers with a single weight scale and per-token activation quantization.",
        strategy="For the audited plain MUSA inputs, one FP32 weight scale and None/full-weight block size without explicit activation_scale, quantize each full activation row once semantically, accumulate raw FP32 products in bounded weight tiles, then apply row and weight scales once. Preserve loaded/replaced providers, output/bias ordering and backward boundaries. Explicit activation scales and other formats delegate without retry.",
        upstream="HF 5.15.1/5.16.1/5.17.0 target audit; official kernel v4 3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8 matmul_2d, tensor-dynamic matmul and fp8_act_quant(A,K), compared with v3.",
        remove_when="Remove when native MUSA tensor-scale FP8 preserves full-row quantization, scalar-scale/output ordering and gradient/provider contracts; static per-tensor and other formats are outside this patch.",
    ),
)
