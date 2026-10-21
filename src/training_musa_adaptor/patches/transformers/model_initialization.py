"""Scoped dtype repairs at audited eager model call sites.

Do not wrap torch.log globally: scripted consumers must retain the native
symbol. A temporary TorchFunctionMode handles only the arange feeding the
log in these eager model initializers, including Jamba's constructor.
"""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch

# Only the explicitly extended targets below were re-audited for the 2.9 image.
# Kernel-specific holdbacks and evidence: IMAGE_VERSION_GATE_AUDIT_2026-10-19.md.


def replace_log_arange_scope(original: Any) -> Any:
    import inspect

    import torch
    from torch.overrides import TorchFunctionMode

    musa: Any = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return None
    arange = torch._C._VariableFunctions.arange

    class PromoteLogInput(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if (
                func is arange
                and len(args) == 2
                and args[0] == 1
                and (kwargs or {}).get("dtype") is None
                and type(result) is torch.Tensor
                and result.device.type == "musa"
                and result.dtype in (torch.int32, torch.int64)
            ):
                # Cast the actual integer range, preserving its device and
                # exact integer generation. This is log's default promotion.
                return result.to(dtype=torch.get_default_dtype())
            return result

    # Shared by five _init_weights(self, module) methods and Jamba's
    # constructor(self, config, layer_idx); validate the captured target.
    signature = inspect.signature(original)

    @functools.wraps(original)
    def initialize(*args, **kwargs):
        signature.bind(*args, **kwargs)
        with PromoteLogInput():
            return original(*args, **kwargs)

    return initialize


def replace_fixed_point_double_round(original: Any) -> Any:
    """Keep IBERT rounding in float64 using the CPU kernel missing on MUSA."""

    import torch
    from torch.overrides import TorchFunctionMode

    musa: Any = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return None
    descriptor = original if isinstance(original, staticmethod) else None
    function = original.__func__ if descriptor is not None else original
    round_op = torch._C._VariableFunctions.round

    class DoubleRoundOnCPU(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            value = args[0] if args else kwargs.get("input")
            if (
                func is round_op
                and type(value) is torch.Tensor
                and value.device.type == "musa"
                and value.dtype == torch.float64
                and kwargs.get("out") is None
            ):
                # Casting to float32 first changes half-ties and large integers.
                # Retain double throughout this synchronous eager-only fallback.
                with musa.device(value.device):
                    if musa.is_current_stream_capturing():
                        raise RuntimeError(
                            "IBERT double round requires a CPU transfer outside graph capture"
                        )
                if args:
                    args = (value.to("cpu"), *args[1:])
                else:
                    kwargs = {**kwargs, "input": value.to("cpu")}
                return func(*args, **kwargs).to(value.device)
            return func(*args, **kwargs)

    @functools.wraps(function)
    def forward(
        ctx,
        pre_act,
        pre_act_scaling_factor,
        bit_num,
        z_scaling_factor,
        identity=None,
        identity_scaling_factor=None,
    ):
        with DoubleRoundOnCPU():
            return function(
                ctx,
                pre_act,
                pre_act_scaling_factor,
                bit_num,
                z_scaling_factor,
                identity,
                identity_scaling_factor,
            )

    return staticmethod(forward) if descriptor is not None else forward


def replace_fixed_point_residual_backward(original: Any) -> Any:
    """Return IBERT's existing residual STE gradient in the identity slot."""

    import torch

    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return None
    descriptor = original if isinstance(original, staticmethod) else None
    function = original.__func__ if descriptor is not None else original

    @functools.wraps(function)
    def backward(ctx, grad_output):
        gradients = function(ctx, grad_output)
        if (
            type(grad_output) is torch.Tensor
            and grad_output.device.type == "musa"
            and ctx.identity is not None
        ):
            # Audited forward has six inputs. Upstream returns seven entries,
            # placing identity_grad at index 5 (identity_scaling_factor)
            # instead of index 4 (identity). Keep the original STE arithmetic.
            if not isinstance(gradients, tuple) or len(gradients) != 7:
                raise RuntimeError("Unexpected IBERT FixedPointMul backward contract")
            return (*gradients[:4], gradients[5], gradients[6])
        return gradients

    return staticmethod(backward) if descriptor is not None else backward


def replace_double_exp_scope(original: Any) -> Any:
    """Keep OneFormer's scalar logit scale in double, including autograd."""

    import torch
    from torch.overrides import TorchFunctionMode

    musa: Any = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return None
    exp_ops = (torch.exp, torch.Tensor.exp)
    clamp_ops = (torch.clamp, torch.Tensor.clamp)

    class DoubleScalarOnCPU(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            value = args[0] if args else kwargs.get("input")
            if (
                (func in exp_ops or func in clamp_ops)
                and type(value) in (torch.Tensor, torch.nn.Parameter)
                and value.device.type == "musa"
                and value.dtype == torch.float64
                and value.ndim == 0
                and kwargs.get("out") is None
                and all(type(bound) in (int, float, type(None)) for bound in args[1:])
                and all(
                    type(kwargs.get(key)) in (int, float, type(None))
                    for key in ("min", "max")
                )
            ):
                with musa.device(value.device):
                    if musa.is_current_stream_capturing():
                        raise RuntimeError(
                            "OneFormer double scalar loss requires a CPU transfer outside graph capture"
                        )
                # Both copies remain in the autograd graph. Never replace or
                # detach the learnable parameter, or downcast its value.
                if args:
                    args = (value.to("cpu"), *args[1:])
                else:
                    kwargs = {**kwargs, "input": value.to("cpu")}
                return func(*args, **kwargs).to(value.device)
            return func(*args, **kwargs)

    @functools.wraps(original)
    def forward(self, contrastive_queries_logits, text_queries):
        with DoubleScalarOnCPU():
            return original(self, contrastive_queries_logits, text_queries)

    return forward


def replace_contrastive_cross_entropy_scope(original: Any) -> Any:
    """Materialize only OneFormer's transposed float32 contrastive logits."""

    import torch
    from torch.overrides import TorchFunctionMode

    musa: Any = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return None
    cross_entropy = torch.nn.functional.cross_entropy

    class ContiguousContrastiveLogits(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            value = args[0] if args else kwargs.get("input")
            if (
                func is cross_entropy
                and type(value) is torch.Tensor
                and value.device.type == "musa"
                and value.dtype == torch.float32
                and value.ndim == 2
                and not value.is_contiguous()
            ):
                # MUSA's fused CE has incorrect gradients for this layout.
                # A differentiable device copy preserves values and arguments.
                if args:
                    args = (value.contiguous(), *args[1:])
                else:
                    kwargs = {**kwargs, "input": value.contiguous()}
            return func(*args, **kwargs)

    @functools.wraps(original)
    def forward(self, contrastive_queries_logits, text_queries):
        with ContiguousContrastiveLogits():
            return original(self, contrastive_queries_logits, text_queries)

    return forward


def replace_silog_target(original: Any) -> Any:
    import torch

    integral = (
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    )

    @functools.wraps(original)
    def forward(self, pred, target):
        if (
            type(target) is torch.Tensor
            and target.device.type == "musa"
            and target.dtype in integral
        ):
            target = target.to(dtype=torch.get_default_dtype())
        return original(self, pred, target)

    return forward


# Native 2.9 integer log works, but torchada 0.1.97 still registers log_musa_impl
# with a floating-only TORCH_CHECK. Keep promotion at the HF consumer boundary.
_GATES = ("transformers >=5.16.1,<5.20", "torch_musa >=2.7.1,<2.9.1,!=2.8.*")

PATCHES = (
    (
        AttrPatch(
            id="transformers.ibert.quant.fixed-point-double-round",
            target="transformers.models.ibert.quant_modules:FixedPointMul.forward",
            replace=replace_fixed_point_double_round,
            version_gates=(
                "transformers >=5.16.1,<5.20",
                "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
            ),
            rationale="IBERT FixedPointMul performs its final fixed-point quantization with torch.round on a MUSA float64 intermediate; torch_musa 2.7.1 rejects that UnaryCall while the preceding float32 operations are supported.",
            strategy="Within the captured FixedPointMul.forward call only, intercept plain MUSA float64 torch.round and execute the original rounding on CPU in float64 and copy back to the original device, with synchronous transfer overhead and explicit graph-capture rejection. Preserve STE backward, identity branch, scaling factors, CPU/non-MUSA paths and explicit out variants.",
            upstream="FixedPointMul.forward/backward, batch_frexp and QuantAct.forward audited v5.15.1-v5.17.0; MUSA 2.7.1 UnaryCall(Round) failure at quant_modules.py:795/808.",
            remove_when="Remove when native MUSA Round accepts float64; verify IBERT forward, backward/STE, identity branch, deterministic output and CPU reference with patch disabled.",
        ),
        AttrPatch(
            id="transformers.ibert.quant.residual-gradient-slot",
            target="transformers.models.ibert.quant_modules:FixedPointMul.backward",
            replace=replace_fixed_point_residual_backward,
            version_gates=(
                "transformers >=5.16.1,<5.20",
                "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
            ),
            rationale="FixedPointMul.forward has six tensor/scalar inputs, but its backward returns seven entries with identity_grad at index 5, silently dropping the residual gradient and potentially assigning it to identity_scaling_factor.",
            strategy="For plain MUSA grad_output with an identity branch, call the captured backward and move its existing identity gradient from slot 5 to slot 4, returning six entries. Preserve the original STE arithmetic, scale non-gradients, CPU/subclass/no-identity paths and staticmethod descriptor. No host transfer or new kernel.",
            upstream="FixedPointMul.forward/backward and QuantAct.forward are identical in v5.15.1, v5.16.0, v5.16.1 and v5.17.0; original CPU and MUSA actual apply both lose identity.grad. See 2026-10-08 residual acceptance.",
            remove_when="Remove when upstream returns the identity gradient in the correct input slot; verify actual apply, broadcast residuals, scale gradients, accumulation and optimizer updates with the patch disabled.",
        ),
        AttrPatch(
            id="transformers.oneformer.loss.contiguous-cross-entropy",
            target="transformers.models.oneformer.modeling_oneformer:OneFormerLoss.loss_contrastive",
            replace=replace_contrastive_cross_entropy_scope,
            version_gates=("transformers >=5.16.1,<5.20", "torch_musa >=2.7.1,<2.7.2"),
            rationale="MUSA 2.7.1 fused cross_entropy returns incorrect input gradients for the transposed float32 contrastive logits despite matching the CPU forward loss.",
            strategy="Within loss_contrastive only, materialize noncontiguous plain 2D MUSA float32 cross_entropy input on the same device. Preserve all other arguments, gradient flow, original logits storage, CPU and other dtypes. Adds one batch-by-batch float32 copy for the image loss.",
            upstream="OneFormerLoss.loss_contrastive uses logits_per_text.t() for image CE; identical v5.15.1, v5.16.0, v5.16.1, v5.17.0. CPU/MUSA contiguous and transposed gradient diagnostics recorded in the 2026-10-08 precision report.",
            remove_when="Remove when native MUSA fused CE backward matches CPU for transposed logits; verify both contrastive branches and feature/logit-scale gradients without the patch.",
        ),
        AttrPatch(
            id="transformers.oneformer.loss.double-exp",
            target="transformers.models.oneformer.modeling_oneformer:OneFormerLoss.loss_contrastive",
            replace=replace_double_exp_scope,
            version_gates=(
                "transformers >=5.16.1,<5.20",
                "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
            ),
            rationale="OneFormer initializes its learnable contrastive logit scale as float64; MUSA 2.7.1 rejects UnaryCall(Exp) and Clamp for double although the surrounding loss supports the dtype.",
            strategy="Within loss_contrastive only, execute only scalar double MUSA exp and scalar-bound clamp on CPU in float64 with differentiable device copies. Preserve the parameter, autograd, logits, CPU and non-double paths; reject graph capture before host transfer.",
            upstream="OneFormerLoss.loss_contrastive audited v5.15.1-v5.17.0; MUSA 2.7.1 UnaryCall(Exp) failure at modeling_oneformer.py:448.",
            remove_when="Remove when native MUSA Exp accepts float64; compare OneFormer loss and gradients against CPU double and rerun universal segmentation nodes.",
        ),
    )
    + tuple(
        AttrPatch(
            id=f"transformers.{model}.initialize.log-arange-promotion",
            target=f"transformers.models.{model}.modeling_{model}:{owner}._init_weights",
            replace=replace_log_arange_scope,
            version_gates=_GATES,
            rationale="These SSM initializers feed an implicit integer arange to log, which the MUSA compatibility layer rejects rather than applying PyTorch's integer-to-default-float promotion.",
            strategy="Inside the captured eager initializer only, promote the actual plain MUSA integer arange starting at one before log. Keep original random draws, parameter guards, no-grad scope and all other operations. CPU/meta/explicit dtype ranges remain unchanged; torch.log stays untouched for TorchScript.",
            upstream=f"{owner}._init_weights audited unchanged v5.15.1-v5.19.0; the Jamba mixer constructor gained a 5.18.0 deprecation warning that the delegated call keeps; current device-tested release only, see model-zero source audit.",
            remove_when="Remove once integer log promotion works in native MUSA initialization; compare parameters, default dtype, RNG, checkpoint-loaded parameter guards and scripted model imports with the patch disabled.",
        )
        for model, owner in (
            ("bamba", "BambaPreTrainedModel"),
            ("falcon_h1", "FalconH1PreTrainedModel"),
            ("jamba", "JambaPreTrainedModel"),
            ("nemotron_h", "NemotronHPreTrainedModel"),
            ("zamba2", "Zamba2PreTrainedModel"),
        )
    )
    + (
        AttrPatch(
            id="transformers.jamba.construct.log-arange-promotion",
            target="transformers.models.jamba.modeling_jamba:JambaMambaMixer.__init__",
            replace=replace_log_arange_scope,
            version_gates=_GATES,
            rationale="Jamba constructs A_log from an integer arange before its model initializer can run, failing under an explicit MUSA default-device context.",
            strategy="Use the same narrowly scoped arange promotion only during Jamba mixer construction; preserve the parameter device, shape and original random draws, without rebuilding the constructor or changing torch.log.",
            upstream="JambaMambaMixer.__init__ and JambaPreTrainedModel._init_weights audited v5.15.1-v5.19.0; 5.18.0 prepends a use_mamba_kernels deprecation warning that the delegated constructor keeps, so only the arange scope is added.",
            remove_when="Remove when Jamba construction under MUSA/global-device contexts can create A_log directly; verify constructor parameters and subsequent checkpoint loading without this patch.",
        ),
        AttrPatch(
            id="transformers.glpn.silog.integer-target",
            target="transformers.models.glpn.modeling_glpn:SiLogLoss.forward",
            replace=replace_silog_target,
            version_gates=_GATES,
            rationale="Integer GLPN depth labels reach MUSA log without PyTorch's default floating-point promotion, although the prediction loss and gradients are otherwise supported.",
            strategy="Promote only plain MUSA integral labels to the current default floating dtype, then delegate the original valid-depth mask and loss. Preserve prediction gradients, invalid-depth filtering and all floating/CPU/subclass inputs.",
            upstream="SiLogLoss.forward and GLPNForDepthEstimation.forward identical v5.15.1-v5.19.0; tested release pinned in model-zero source audit.",
            remove_when="Remove when MUSA log accepts integer targets with native promotion; verify masked labels, default dtypes, autocast and prediction gradients against CPU.",
        ),
    )
)


def replace_half_constant_buffers(original: Any, *, names: tuple[str, ...]) -> Any:
    """Match FP32 initialization followed by half cast for named scalar buffers."""
    import inspect
    import math

    import torch
    from torch.overrides import TorchFunctionMode

    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return None
    fill: Any = torch.Tensor.fill_
    constant: Any = torch.nn.init.constant_
    initializer = getattr(inspect.unwrap(original), "__globals__", {}).get("init")
    hf_constant: Any = getattr(initializer, "constant_", None)

    @functools.wraps(original)
    def initialize(self, module):
        buffers = tuple(
            tensor
            for name in names
            if name in module._non_persistent_buffers_set
            and (tensor := module._buffers.get(name)) is not None
            and type(tensor) is torch.Tensor
            and tensor.dtype == torch.float16
            and tensor.ndim == 0
            and tensor.device.type in ("cpu", "musa")
        )
        if not buffers:
            return original(self, module)

        class CastConstant(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                options = kwargs or {}
                tensor: Any = args[0] if args else options.get("tensor")
                value: Any = args[1] if len(args) == 2 else options.get("val")
                if (
                    (func is fill or func is constant or func is hf_constant)
                    and (
                        len(args) == 2
                        and not options
                        or len(args) == 1
                        and set(options) == {"val"}
                        or not args
                        and set(options) == {"tensor", "val"}
                    )
                    and any(tensor is buffer for buffer in buffers)
                    and type(value) in (int, float)
                    and math.isfinite(value)
                    and abs(value) > torch.finfo(torch.float16).max
                ):
                    # constant_ participates in __torch_function__ itself;
                    # nested fill_ runs with this mode disabled. Pass a typed
                    # scalar to that original call to retain its no-grad scope.
                    scalar = torch.tensor(
                        value, dtype=torch.float32, device=tensor.device
                    )
                    operator: Any = func
                    return operator(tensor, scalar.to(dtype=torch.float16))
                return func(*args, **(kwargs or {}))

        with CastConstant():
            return original(self, module)

    return initialize


PATCHES += tuple(
    AttrPatch(
        id=f"transformers.{model}.initialize.half-constant-buffers",
        target=f"transformers.models.{model}.modeling_{model}:{owner}._init_weights",
        replace=functools.partial(replace_half_constant_buffers, names=names),
        version_gates=("transformers >=5.16.1,<5.20", "torch_musa >=2.7.1,<2.7.2"),
        rationale="Half checkpoint loading initializes nonpersistent scalar constants through fill_, which rejects values outside Half even though FP32 initialization followed by model.half() legitimately casts them to infinity.",
        strategy="Only inside the captured model initializer, intercept overflowing finite scalar fills of the named plain CPU/MUSA Half nonpersistent buffers. Copy a FP32-to-Half scalar cast in place, preserving buffer identity/dtype/device, original initialization and RNG. Leave other tensors, representable constants, BF16/FP32, public fill_ and exceptions untouched.",
        upstream="Gemma3n gradient_clipping and Reformer float32 mask buffers and _init_weights audited unchanged across HF v5.15.1/v5.16.0/v5.16.1/v5.17.0; runtime gate restricted to the tested stack.",
        remove_when="Remove when native model initialization supports Half loads with the same constants as FP32-then-Half, and original dtype-loading plus mask/clip gradient tests pass without the scope.",
    )
    for model, owner, names in (
        ("gemma3n", "Gemma3nPreTrainedModel", ("gradient_clipping",)),
        (
            "reformer",
            "ReformerPreTrainedModel",
            ("self_mask_value_float32", "mask_value_float32"),
        ),
    )
)
