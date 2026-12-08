"""Per-tensor FP8 buffer and GEMM compatibility for MUSA TE 2.13 on S5000."""

from __future__ import annotations

import functools

from .._engine import AttrPatch

_GATES = (
    "transformer_engine >=2.13,<2.14",
    "torch_musa >=2.9,<2.10",
)


def _row_only(quantizer, tensor):
    if quantizer is None or tensor.device.type != "musa":
        return False
    import torch
    from transformer_engine.pytorch.tensor.float8_tensor import (
        Float8CurrentScalingQuantizer,
        Float8Quantizer,
    )
    from transformer_engine_torch import DType

    return (
        type(quantizer) in (Float8Quantizer, Float8CurrentScalingQuantizer)
        and quantizer.rowwise_usage
        and not quantizer.columnwise_usage
        and quantizer.dtype in (DType.kFloat8E4M3, DType.kFloat8E5M2)
        and tensor.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and tensor.ndim >= 2
        and tensor.numel() > 0
        and torch.musa.get_device_capability(tensor.device) == (3, 1)
    )


def _dual_layout(quantizer):
    # The vendor copy shares scale, amax, reduction group and recipe settings.
    dual = quantizer.copy()
    dual.set_usage(rowwise=True, columnwise=True)
    return dual


def _keep_row(value):
    value.update_usage(rowwise_usage=True, columnwise_usage=False)
    if value._quantizer is not None:
        value._quantizer.set_usage(rowwise=True, columnwise=False)
    return value


def _dequantize_row(original):

    @functools.wraps(original)
    def forward(ctx, tensor, dtype):
        import torch
        from transformer_engine_torch import DType

        data, scale = tensor._data, tensor._scale_inv
        if (
            type(data) is torch.Tensor
            and data.device.type == "musa"
            and data.dtype == torch.uint8
            and data.numel() > 0
            and type(scale) is torch.Tensor
            and scale.device == data.device
            and scale.dtype == torch.float32
            and scale.numel() == 1
            and dtype in (torch.bfloat16, torch.float16, torch.float32)
            and tensor._fp8_dtype in (DType.kFloat8E4M3, DType.kFloat8E5M2)
            and torch.musa.get_device_capability(data.device) == (3, 1)
        ):
            encoding = (
                torch.float8_e4m3fn
                if tensor._fp8_dtype == DType.kFloat8E4M3
                else torch.float8_e5m2
            )
            # Keep the logical strides and apply the inverse scale in FP32.
            # The outer TE autograd function retains its straight-through gradient.
            factor = scale.reshape((1,) if data.ndim else ())
            return (data.view(encoding).float() * factor).to(dtype)
        return original(ctx, tensor, dtype)

    return forward


def _quantize_row(original):

    @functools.wraps(original)
    def quantize(self, tensor):
        if _row_only(self, tensor):
            return _keep_row(original(_dual_layout(self), tensor))
        return original(self, tensor)

    return quantize


def _normalized_row(original):

    @functools.wraps(original)
    def normalize(
        inputmat,
        ln_out,
        ln_weight,
        ln_bias,
        eps,
        output_quantizer,
        output_dtype,
        normalization,
        fwd_ln_sm_margin,
        zero_centered_gamma,
    ):
        dual = ln_out is None and _row_only(output_quantizer, inputmat)
        result = original(
            inputmat,
            ln_out,
            ln_weight,
            ln_bias,
            eps,
            _dual_layout(output_quantizer) if dual else output_quantizer,
            output_dtype,
            normalization,
            fwd_ln_sm_margin,
            zero_centered_gamma,
        )
        if dual:
            output, mean, rsigma = result
            return _keep_row(output), mean, rsigma
        return result

    return normalize


def _delayed_bias_gradient(original):

    @functools.wraps(original)
    def preprocess(ctx, grad_output, row_parallel_mode, quantizer):
        import torch
        from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer
        from transformer_engine_torch import DType

        if (
            type(grad_output) is torch.Tensor
            and grad_output.device.type == "musa"
            and grad_output.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and grad_output.numel() > 0
            and type(quantizer) is Float8Quantizer
            and quantizer.dtype in (DType.kFloat8E4M3, DType.kFloat8E5M2)
            and ctx.fp8
            and ctx.use_bias
            and not ctx.debug
            and not (row_parallel_mode and ctx.sequence_parallel)
            and torch.musa.get_device_capability(grad_output.device) == (3, 1)
        ):
            # TE uses this same unfused bias reduction in its all-gather path.
            # The delayed quantizer still owns the scale, amax and requested layouts.
            flat = grad_output.reshape(-1, grad_output.shape[-1]).contiguous()
            grad_bias = flat.sum(dim=0)
            return quantizer(flat), grad_bias
        return original(ctx, grad_output, row_parallel_mode, quantizer)

    return preprocess


def _row_bytes_for_transpose(value):
    cached = value._transpose
    if cached is not None and not value._transpose_invalid:
        if cached.ndim < 2:
            return None
        # TE stores the input feature axis first, followed by every logical
        # token axis. Flatten those axes in their original order for GEMM.
        return cached if cached.ndim == 2 else cached.flatten(start_dim=1)
    data = value._data
    if data is None or data.ndim < 2:
        return None
    return data.flatten(end_dim=-2).transpose(0, 1)


def _fp8_wgrad(original):

    @functools.wraps(original)
    def gemm(
        A,
        B,
        out_dtype=None,
        quantization_params=None,
        gelu=False,
        gelu_in=None,
        alpha=1.0,
        beta=None,
        accumulate=False,
        layout="TN",
        out=None,
        bias=None,
        use_split_accumulator=False,
        grad=False,
        ub=None,
        ub_type=None,
        extra_output=None,
        bulk_overlap=False,
    ):
        if (
            layout == "NT"
            and grad
            and not gelu
            and not bulk_overlap
            and all(
                x is None
                for x in (quantization_params, gelu_in, bias, ub, ub_type, extra_output)
            )
        ):
            import torch
            from transformer_engine.pytorch.tensor.storage.float8_tensor_storage import (
                Float8TensorStorage,
            )
            from transformer_engine_torch import DType

            if (
                isinstance(A, Float8TensorStorage)
                and isinstance(B, Float8TensorStorage)
                and out_dtype in (torch.bfloat16, torch.float32)
                and all(
                    z._fp8_dtype in (DType.kFloat8E4M3, DType.kFloat8E5M2)
                    and z._scale_inv.numel() == 1
                    for z in (A, B)
                )
            ):
                left, right = _row_bytes_for_transpose(A), _row_bytes_for_transpose(B)
                if (
                    left is not None
                    and right is not None
                    and left.device.type == "musa"
                    and left.device == right.device
                    and torch.musa.get_device_capability(left.device) == (3, 1)
                ):
                    # The forward layout computes right @ left.T. Here the
                    # two logical inputs are X.T and dY.T, so the result is
                    # dY.T @ X with the original FP8 encodings and scales.
                    A = Float8TensorStorage(
                        data=left.contiguous(),
                        fp8_scale_inv=A._scale_inv,
                        fp8_dtype=A._fp8_dtype,
                    )
                    B = Float8TensorStorage(
                        data=right.contiguous(),
                        fp8_scale_inv=B._scale_inv,
                        fp8_dtype=B._fp8_dtype,
                    )
                    layout = "TN"
        return original(
            A,
            B,
            out_dtype,
            quantization_params,
            gelu,
            gelu_in,
            alpha,
            beta,
            accumulate,
            layout,
            out,
            bias,
            use_split_accumulator,
            grad,
            ub,
            ub_type,
            extra_output,
            bulk_overlap,
        )

    return gemm


def _fp8_expert_wgrad_inputs(A, B, out, sizes):
    import torch
    from transformer_engine.pytorch.tensor.storage.float8_tensor_storage import (
        Float8TensorStorage,
    )
    from transformer_engine_torch import DType

    if not (
        out
        and type(out[0]) is torch.Tensor
        and out[0].device.type == "musa"
        and torch.musa.get_device_capability(out[0].device) == (3, 1)
    ):
        return False
    for a, b, dst, tokens in zip(A, B, out, sizes, strict=True):
        if not (
            type(tokens) is int
            and tokens >= 0
            and tokens % 16 == 0
            and type(dst) is torch.Tensor
            and dst.device == out[0].device
            and dst.dtype == out[0].dtype
            and dst.dtype in (torch.float32, torch.bfloat16)
            and dst.ndim == 2
            and dst.is_contiguous()
            and all(
                isinstance(z, Float8TensorStorage)
                and z._fp8_dtype in (DType.kFloat8E4M3, DType.kFloat8E5M2)
                and z._scale_inv.numel() == 1
                and z._scale_inv.dtype == torch.float32
                and z._scale_inv.device == dst.device
                for z in (a, b)
            )
        ):
            return False
        x, dy = _row_bytes_for_transpose(a), _row_bytes_for_transpose(b)
        if not (
            x is not None
            and dy is not None
            and x.device == dy.device == dst.device
            and x.dtype == dy.dtype == torch.uint8
            and x.size(1) == dy.size(1) == tokens
            and x.size(0) > 0
            and dy.size(0) > 0
            and x.size(0) % 16 == dy.size(0) % 16 == 0
            and dst.shape == (dy.size(0), x.size(0))
        ):
            return False
    return True


def _grouped_fp8_wgrad(original):
    import torch

    @functools.wraps(original)
    def grouped(
        A,
        B,
        out,
        quantization_params,
        out_dtype,
        layout="TN",
        m_splits=None,
        gelu=False,
        grad=False,
        accumulate=False,
        bias=None,
        use_bias=False,
        use_split_accumulator=False,
        D_dtype=None,
        single_output=False,
    ):
        if (
            layout == "NT"
            and grad
            and not single_output
            and not use_bias
            and not gelu
            and D_dtype is None
            and all(
                isinstance(v, (list, tuple))
                for v in (A, B, out, quantization_params, m_splits)
            )
            and A
            and len(A)
            == len(B)
            == len(out)
            == len(m_splits)
            == len(quantization_params)
            and all(q is None for q in quantization_params)
            and not torch.compiler.is_compiling()
            and _fp8_expert_wgrad_inputs(A, B, out, m_splits)
            and not torch.musa.is_current_stream_capturing()
        ):
            # Preflight every partition before the first in-place destination write.
            # Single GEMM shares this module's registered NT-to-TN implementation.
            gemm = original.__globals__["general_gemm"]
            for x, dy, dst, rows in zip(A, B, out, m_splits, strict=True):
                if rows:
                    gemm(
                        x,
                        dy,
                        out_dtype=dst.dtype,
                        layout="NT",
                        out=dst,
                        grad=True,
                        accumulate=accumulate,
                        use_split_accumulator=use_split_accumulator,
                    )
                elif not accumulate:
                    dst.zero_()
            auxiliaries = [original.__globals__["_empty_tensor"]()] * len(A)
            return out, auxiliaries, auxiliaries
        return original(
            A,
            B,
            out,
            quantization_params,
            out_dtype,
            layout,
            m_splits,
            gelu,
            grad,
            accumulate,
            bias,
            use_bias,
            use_split_accumulator,
            D_dtype,
            single_output,
        )

    return grouped


def _grouped_split_quantize(extension):
    from ..backends import musa_available

    if not musa_available() or not callable(getattr(extension, "split_quantize", None)):
        return None

    import torch
    from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer
    from transformer_engine_torch import DType

    class GroupedLinearExtension:
        def __getattr__(self, name):
            return getattr(extension, name)

        def split_quantize(
            self, tensor, splits, quantizers, disable_bulk_allocation=False
        ):
            if (
                not disable_bulk_allocation
                and type(tensor) is torch.Tensor
                and tensor.device.type == "musa"
                and tensor.dtype in (torch.bfloat16, torch.float16, torch.float32)
                and tensor.ndim == 2
                and tensor.shape[1] > 0
                and tensor.is_contiguous()
                and isinstance(splits, (tuple, list))
                and isinstance(quantizers, (tuple, list))
                and splits
                and len(splits) == len(quantizers)
                and all(type(s) is int and s > 0 for s in splits)
                and sum(splits) == tensor.shape[0]
                and all(
                    type(q) is Float8Quantizer
                    and q.dtype in (DType.kFloat8E4M3, DType.kFloat8E5M2)
                    and q.rowwise_usage
                    and isinstance(q.scale, torch.Tensor)
                    and isinstance(q.amax, torch.Tensor)
                    and q.scale.device == q.amax.device == tensor.device
                    for q in quantizers
                )
                and not torch.compiler.is_compiling()
                and not torch.musa.is_current_stream_capturing()
                and torch.musa.get_device_capability(tensor.device) == (3, 1)
            ):
                return [
                    q.quantize(chunk)
                    for q, chunk in zip(quantizers, tensor.split(splits), strict=True)
                ]
            return extension.split_quantize(
                tensor,
                splits,
                quantizers,
                disable_bulk_allocation=disable_bulk_allocation,
            )

    return GroupedLinearExtension()


PATCHES = tuple(
    AttrPatch(
        id="transformer_engine.fp8.quantize-row." + mode,
        target="transformer_engine.pytorch.tensor.float8_tensor:"
        + cls
        + ".quantize_impl",
        replace=_quantize_row,
        version_gates=_GATES,
        rationale="The S5000 row-only cast leaves data and inverse scale uninitialized. The vendor dual-layout cast emits the reference E4M3 and E5M2 bytes.",
        strategy="Request both encodings through a copy sharing the same scaling state. Retain the requested row storage and its inverse scale.",
        upstream="MUSA TE 2.13.0+496599c8 per-tensor float8_tensor.py.",
        remove_when="Row-only casts match independent FP8 reference encodings and inverse scales on S5000.",
    )
    for mode, cls in (
        ("current", "Float8CurrentScalingQuantizer"),
        ("delayed", "Float8Quantizer"),
    )
) + (
    AttrPatch(
        id="transformer_engine.fp8.grouped-wgrad",
        target="transformer_engine.pytorch.cpp_extensions.gemm:general_grouped_gemm",
        rebind_prefixes=("transformer_engine.pytorch.module.grouped_linear",),
        requires=("transformer_engine.fp8.wgrad-tn",),
        replace=_grouped_fp8_wgrad,
        version_gates=_GATES,
        rationale="The S5000 per-tensor FP8 grouped NT kernel fails in muDNN RunLt in a real GroupedLinear backward with nonempty experts.",
        strategy="Use TE's single weight-gradient GEMM on each prevalidated aligned expert partition, retaining stored encodings, original destinations, empty-expert accumulation and auxiliary returns.",
        upstream="MUSA Transformer Engine 2.13.0+496599c8 cpp_extensions/gemm.py and module/grouped_linear.py.",
        remove_when="Native grouped FP8 NT agrees with the decoded FP64 reference, including uneven and empty partitions and output accumulation.",
    ),
    AttrPatch(
        id="transformer_engine.fp8.dequantize-row",
        target="transformer_engine.pytorch.tensor.storage.float8_tensor_storage:_FromFloat8Func.forward",
        replace=_dequantize_row,
        version_gates=_GATES,
        rationale="The native per-tensor dequantization returns unrelated storage values for finite E4M3 and E5M2 data on S5000.",
        strategy="Interpret the row bytes using their declared FP8 encoding and apply the stored inverse scale in FP32 on device before the requested cast. Keep TE's original backward.",
        upstream="MUSA TE 2.13.0+496599c8 tensor/storage/float8_tensor_storage.py.",
        remove_when="Native dequantization matches the reference across all 256 codes, both strided layouts, output dtypes and non-unit scales on S5000.",
    ),
    AttrPatch(
        id="transformer_engine.fp8.normalized-row",
        target="transformer_engine.pytorch.module._common:apply_normalization",
        rebind_prefixes=("transformer_engine.pytorch.module",),
        replace=_normalized_row,
        version_gates=_GATES,
        rationale="S5000 current-scaling LayerNormLinear produces nonfinite QKV on finite inputs in row-only inference.",
        strategy="Run the same native normalized cast with dual layouts and return the requested row buffer together with the original mean and reciprocal standard deviation.",
        upstream="MUSA TE 2.13.0+496599c8 pytorch/module/_common.py and layernorm_linear.py.",
        remove_when="Native fused row-only normalization matches the trained FP8 projection on S5000.",
    ),
    AttrPatch(
        id="transformer_engine.fp8.delayed-bgrad-quantize",
        target="transformer_engine.pytorch.module.base:TransformerEngineBaseModule.grad_output_preprocess",
        replace=_delayed_bias_gradient,
        version_gates=_GATES,
        rationale="The delayed-scaling FP8 Linear backward calls an unsupported fused bias-gradient and cast/transpose primitive on S5000.",
        strategy="For a plain BF16, FP16 or FP32 gradient with no sequence all-gather, use TE's unfused reduction and the supplied delayed quantizer with its own scaling state.",
        upstream="MUSA TE 2.13.0+496599c8 pytorch/module/base.py:TransformerEngineBaseModule.grad_output_preprocess.",
        remove_when="The vendor fused path supports bias, emits the reference bias gradient and quantized layouts, and passes Core's delayed-scaling replay.",
    ),
    AttrPatch(
        id="transformer_engine.fp8.wgrad-tn",
        target="transformer_engine.pytorch.cpp_extensions.gemm:general_gemm",
        rebind_prefixes=("transformer_engine.pytorch", "megatron"),
        replace=_fp8_wgrad,
        version_gates=_GATES,
        rationale="The native per-tensor FP8 weight-gradient GEMM fails in muDNN RunLt for the NT layout on S5000.",
        strategy="Feed the transposed FP8 representations and original inverse scales to the same native GEMM in its working TN layout. Retain gradient, split-accumulator and output options.",
        upstream="MUSA TE 2.13.0+496599c8 pytorch/cpp_extensions/gemm.py.",
        remove_when="The raw NT kernel executes with matching dW and destination accumulation on S5000.",
    ),
    AttrPatch(
        id="transformer_engine.fp8.grouped-split-quantize",
        target="transformer_engine.pytorch.module.grouped_linear:tex",
        replace=_grouped_split_quantize,
        version_gates=_GATES,
        rationale="The vendor grouped split_quantize leaves FP8 input bytes and inverse scales uninitialized for delayed-scaling expert partitions across feature widths on S5000.",
        strategy="Quantize each contiguous expert partition with its own original TE quantizer and scaling state. Keep the GroupedLinear GEMM, autocast, backward and output buffers.",
        upstream="MUSA TE 2.13 pytorch/module/grouped_linear.py _GroupedLinear.forward and backward.",
        remove_when="The vendor split_quantize writes FP8 bytes, inverse scales and amax in agreement with each expert's quantizer across widths on S5000.",
    ),
)
