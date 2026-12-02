"""Use GEMM for Qwen vision patch projections on MUSA.

Qwen3-VL and Qwen3.5 VisionPatchEmbed flatten one complete temporal/spatial
patch window before calling a Conv3d whose kernel equals its stride.  That
operation is a linear projection.  The wrapper keeps the Conv3d module,
parameters, hooks and state dict, and only changes the eligible MUSA eager
forward calculation.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, cast

from ..._engine import AttrPatch
from ..._engine.compat import distribution_version


def _eligible_projection(module: Any) -> bool:
    import torch
    from torch import nn

    proj: Any = getattr(module, "proj", None)
    return (
        type(proj) is nn.Conv3d
        # Swift 4.5 already replaces Conv3d.forward with a GEMM on Torch 2.9.
        # A foreign forward owns its own computation; do not intercept it.
        and getattr(proj.forward, "__module__", None) == "torch.nn.modules.conv"
        and tuple(proj.stride) == tuple(proj.kernel_size)
        and tuple(proj.padding) == (0, 0, 0)
        and tuple(proj.dilation) == (1, 1, 1)
        and proj.groups == 1
        and proj.padding_mode == "zeros"
        and type(getattr(module, "in_channels", None)) is int
        and type(getattr(module, "temporal_patch_size", None)) is int
        and type(getattr(module, "patch_size", None)) is int
        and type(getattr(module, "embed_dim", None)) is int
        and torch.is_tensor(proj.weight)
        and proj.weight.ndim == 5
    )


def replace_patch_embed_forward(original: Any) -> Any:
    module_name = getattr(original, "__module__", "")
    if module_name not in {
        f"transformers.models.{name}.modeling_{name}" for name, _, _ in _TARGETS
    }:
        return None
    if any(
        distribution_version(name) is None for name in ("transformers", "torch-musa")
    ):
        return None
    parameters = tuple(
        inspect.signature(original, follow_wrapped=False).parameters.values()
    )
    if len(parameters) != 2 or any(
        parameter.name != name
        or parameter.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD
        or parameter.default is not inspect.Parameter.empty
        for parameter, name in zip(parameters, ("self", "hidden_states"), strict=True)
    ):
        return None

    import torch
    import torch.nn.functional as F
    from torch.overrides import TorchFunctionMode

    conv3d = F.conv3d
    linear = F.linear

    class WindowProjection(TorchFunctionMode):
        def __init__(self, proj):
            super().__init__()
            self.proj = proj

        def __torch_function__(self, func, types, args=(), kwargs=None):
            # nn.Conv3d._conv_forward passes exactly these seven positional
            # arguments. Inspect the actual input *after* module pre-hooks and
            # the actual parameters *after* any sharded-weight materialization.
            # No instance/class attributes or upstream globals are mutated.
            if func is conv3d and len(args) == 7 and not kwargs:
                x, weight, bias, stride, padding, dilation, groups = args
                if (
                    type(x) is torch.Tensor
                    and type(weight) in (torch.Tensor, torch.nn.Parameter)
                    and weight is self.proj.weight
                    and bias is self.proj.bias
                    and x.device.type == "musa"
                    and weight.device == x.device
                    and x.dtype == weight.dtype
                    and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
                    # Conv3d and GEMM have independent TF32 controls on MUSA.
                    # Never silently switch the user's fp32 precision policy.
                    and (
                        x.dtype != torch.float32
                        or cast(Any, torch.backends).mudnn.allow_tf32
                        == cast(Any, torch.backends).musa.matmul.allow_tf32
                    )
                    and x.ndim == 5
                    and weight.ndim == 5
                    and x.shape[0] > 0
                    and x.shape[1:] == weight.shape[1:]
                    and x.is_contiguous()
                    and weight.is_contiguous()
                    and tuple(stride) == tuple(weight.shape[2:])
                    and tuple(padding) == (0, 0, 0)
                    and tuple(dilation) == (1, 1, 1)
                    and groups == 1
                    and (
                        bias is None
                        or (
                            type(bias) in (torch.Tensor, torch.nn.Parameter)
                            and bias.device == x.device
                            and bias.dtype == x.dtype
                            and bias.shape == (weight.shape[0],)
                        )
                    )
                ):
                    result = linear(x.flatten(1), weight.flatten(1), bias)
                    return result.view(x.shape[0], weight.shape[0], 1, 1, 1)
            return func(*args, **(kwargs or {}))

    @functools.wraps(original)
    def forward(self, hidden_states):
        if (
            type(hidden_states) is not torch.Tensor
            or hidden_states.device.type != "musa"
            or not hidden_states.is_contiguous()
            or torch.compiler.is_compiling()
            or torch.jit.is_tracing()
            or not _eligible_projection(self)
        ):
            return original(self, hidden_states)
        with WindowProjection(self.proj):
            return original(self, hidden_states)

    return forward


_TARGETS = (
    ("qwen3_vl", "Qwen3VLVisionPatchEmbed", "qwen3-vl"),
    ("qwen3_vl_moe", "Qwen3VLMoeVisionPatchEmbed", "qwen3-vl-moe"),
    ("qwen3_5", "Qwen3_5VisionPatchEmbed", "qwen3_5"),
    ("qwen3_5_moe", "Qwen3_5MoeVisionPatchEmbed", "qwen3_5-moe"),
)


# Audited line: the four PatchEmbed.forward targets are text-equal across
# v5.16.1, v5.17.0 (installed site-packages), v5.18.0 and v5.19.0 published
# sources (block-level diff; see the ledger). The factory re-checks
# the exact two-parameter signature at apply time. <5.20 is a conservative
# re-check bound: 5.20+ sources are unaudited (PyPI tip 5.24.x unverified).
PATCHES = tuple(
    AttrPatch(
        id=f"transformers.{patch_name}.vision.patch-embed.linear",
        target=(
            f"transformers.models.{module_name}.modeling_{module_name}:"
            f"{class_name}.forward"
        ),
        replace=replace_patch_embed_forward,
        version_gates=("transformers >=5.16.0,<5.20",),
        rationale=(
            "Qwen vision patch embedding reshapes each complete temporal/spatial "
            "window into a Conv3d with kernel==stride and no padding. On MUSA "
            "the equivalent GEMM avoids the slow Conv3d weight-gradient path."
        ),
        strategy=(
            "Call the captured upstream forward under a local TorchFunctionMode; "
            "replace only its plain contiguous MUSA single-window Conv3d op with "
            "F.linear, after module hooks. Preserve parameters, module identity "
            "and state dict. Require matching Conv3d/GEMM TF32 policy for fp32. "
            "Unknown layouts, tensor subclasses and compile/tracing use upstream. "
            "Kernel errors are not retried through Conv3d."
        ),
        upstream=(
            f"Transformers models/{module_name}/modeling_{module_name}.py:"
            f"{class_name}.forward; source contract audited against the four "
            "Qwen vision patch embed classes, text-equal v5.16.1..v5.19.0 "
            "(block-level diff; 5.17.0 from installed site-packages)."
        ),
        remove_when=(
            "Remove when the audited MUSA Conv3d forward/backward matches the "
            "GEMM path, or upstream expresses this projection as a linear layer."
        ),
    )
    for module_name, class_name, patch_name in _TARGETS
)
