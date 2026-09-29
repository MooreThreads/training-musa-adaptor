"""Local integer-to-float promotion at audited model log call sites.

Do not wrap torch.log globally: scripted consumers must retain the native
symbol. A temporary TorchFunctionMode handles only the arange feeding the
log in these eager model initializers, including Jamba's constructor.
"""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch


def replace_log_arange_scope(original: Any) -> Any:
    import torch
    from torch.overrides import TorchFunctionMode

    musa = getattr(torch, "musa", None)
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

    @functools.wraps(original)
    def initialize(*args, **kwargs):
        with PromoteLogInput():
            return original(*args, **kwargs)

    return initialize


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
    def forward(self, pred, target, *args, **kwargs):
        if (
            type(target) is torch.Tensor
            and target.device.type == "musa"
            and target.dtype in integral
        ):
            target = target.to(dtype=torch.get_default_dtype())
        return original(self, pred, target, *args, **kwargs)

    return forward


_GATES = ("transformers ==5.16.1", "torch_musa ==2.7.1")

PATCHES = tuple(
    AttrPatch(
        id=f"transformers.{model}.initialize.log-arange-promotion",
        target=f"transformers.models.{model}.modeling_{model}:{owner}._init_weights",
        replace=replace_log_arange_scope,
        version_gates=_GATES,
        rationale="These SSM initializers feed an implicit integer arange to log, which the MUSA compatibility layer rejects rather than applying PyTorch's integer-to-default-float promotion.",
        strategy="Inside the captured eager initializer only, promote the actual plain MUSA integer arange starting at one before log. Keep original random draws, parameter guards, no-grad scope and all other operations. CPU/meta/explicit dtype ranges remain unchanged; torch.log stays untouched for TorchScript.",
        upstream=f"{owner}._init_weights and mixer constructor audited unchanged v5.15.1/v5.16.0/v5.16.1/v5.17.0; current device-tested release only, see model-zero source audit.",
        remove_when="Remove once integer log promotion works in native MUSA initialization; compare parameters, default dtype, RNG, checkpoint-loaded parameter guards and scripted model imports with the patch disabled.",
    )
    for model, owner in (
        ("bamba", "BambaPreTrainedModel"),
        ("falcon_h1", "FalconH1PreTrainedModel"),
        ("jamba", "JambaPreTrainedModel"),
        ("nemotron_h", "NemotronHPreTrainedModel"),
        ("zamba2", "Zamba2PreTrainedModel"),
    )
) + (
    AttrPatch(
        id="transformers.jamba.construct.log-arange-promotion",
        target="transformers.models.jamba.modeling_jamba:JambaMambaMixer.__init__",
        replace=replace_log_arange_scope,
        version_gates=_GATES,
        rationale="Jamba constructs A_log from an integer arange before its model initializer can run, failing under an explicit MUSA default-device context.",
        strategy="Use the same narrowly scoped arange promotion only during Jamba mixer construction; preserve the parameter device, shape and original random draws, without rebuilding the constructor or changing torch.log.",
        upstream="JambaMambaMixer.__init__ and JambaPreTrainedModel._init_weights identical across the four audited HF releases; current vendor gate only.",
        remove_when="Remove when Jamba construction under MUSA/global-device contexts can create A_log directly; verify constructor parameters and subsequent checkpoint loading without this patch.",
    ),
    AttrPatch(
        id="transformers.glpn.silog.integer-target",
        target="transformers.models.glpn.modeling_glpn:SiLogLoss.forward",
        replace=replace_silog_target,
        version_gates=_GATES,
        rationale="Integer GLPN depth labels reach MUSA log without PyTorch's default floating-point promotion, although the prediction loss and gradients are otherwise supported.",
        strategy="Promote only plain MUSA integral labels to the current default floating dtype, then delegate the original valid-depth mask and loss. Preserve prediction gradients, invalid-depth filtering and all floating/CPU/subclass inputs.",
        upstream="SiLogLoss.forward and GLPNForDepthEstimation.forward identical v5.15.1-v5.17.0; tested release pinned in model-zero source audit.",
        remove_when="Remove when MUSA log accepts integer targets with native promotion; verify masked labels, default dtypes, autocast and prediction gradients against CPU.",
    ),
)
