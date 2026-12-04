"""Scalar group-norm aggregation on the captured MUSA FP64 stack."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

from ..._engine import AttrPatch
from ...backends import automodel_support as _support

if TYPE_CHECKING:
    import torch

_PATCH_ID = "automodel.training.combine-norms.musa-fp64"


COMBINE_NORMS_TARGET = "nemo_automodel.components.training.utils:_combine_norms"


def replace_combine_norms(original):
    if not _support.require_target(original, COMBINE_NORMS_TARGET):
        return None
    import torch

    if _support.musa_module(torch) is None:
        return None

    @functools.wraps(original)
    def combine_norms(
        norms: list[torch.Tensor], norm_type: float, target_device: torch.device
    ) -> torch.Tensor:
        if target_device is None or torch.device(target_device).type != "musa":
            return original(norms, norm_type, target_device)
        # Only the small group-norm vector crosses to CPU. Retain the exact
        # captured upstream FP64 reduction, empty/Inf semantics and autograd.
        return original(
            [norm.cpu() for norm in norms], norm_type, torch.device("cpu")
        ).to(target_device)

    return combine_norms


CLIP_SCALAR_TARGET = "nemo_automodel.components.training.utils:_clip_grad_norm_impl"


def replace_clip_scalar(original):
    """Preserve the reduction and clipping algorithm, binding scalar operations locally.

    This is deliberately not a global torch patch. The captured clip function
    retains its formula, foreach behavior and in-place gradient ownership; only
    its scalar total_norm crosses to CPU, as in the historical source hunk.
    """
    if not _support.require_target(original, CLIP_SCALAR_TARGET):
        return None
    import inspect

    body = inspect.unwrap(original)
    torch = body.__globals__["torch"]
    if _support.musa_module(torch) is None:
        return None
    original_clip = torch.nn.utils.clip_grads_with_norm_

    def clip_grads_with_norm_(parameters, max_norm, total_norm, foreach=None):
        norm = total_norm.cpu() if total_norm.device.type == "musa" else total_norm
        return original_clip(parameters, max_norm, norm, foreach)

    def _to_cpu(value):
        return value.cpu() if isinstance(value, torch.Tensor) else value

    def scalar_where(condition, x, y):
        for value in (x, y):
            if (
                isinstance(value, torch.Tensor)
                and value.device.type == "musa"
                and value.dtype == torch.float64
                and value.ndim == 0
            ):
                operands = (condition, x, y)
                if all(
                    not isinstance(t, torch.Tensor)
                    or (t.ndim == 0 and t.device == value.device)
                    for t in operands
                ):
                    return torch.where(*(_to_cpu(t) for t in operands)).to(value.device)
        return torch.where(condition, x, y)

    scoped_utils = _support.ScopedAttributes(
        torch.nn.utils, clip_grads_with_norm_=clip_grads_with_norm_
    )
    scoped_torch = _support.ScopedAttributes(
        torch,
        where=scalar_where,
        nn=_support.ScopedAttributes(torch.nn, utils=scoped_utils),
    )
    bound = _support.bind_function_globals(original, torch=scoped_torch)
    return torch.no_grad()(bound)


PATCHES = (
    AttrPatch(
        id=_PATCH_ID,
        target=COMBINE_NORMS_TARGET,
        replace=replace_combine_norms,
        version_gates=_support.VERSION_GATES,
        rationale="The captured MUSA runtime cannot execute the FP64 where used by NeMo's scalar norm aggregation.",
        strategy="For target_device.type=musa, copy scalar group norms to CPU, call the captured original FP64 aggregation, and transfer the scalar back. Other devices delegate unchanged. Adds scalar synchronization; no throughput claim.",
        upstream="NeMo Automodel 8f2b3517 components/training/utils.py:_combine_norms; callers _local_te_l2_norm and _clip_grad_norm_impl; native_recipe_s5000.patch compact baseline",
        remove_when="Remove after disabling this patch and passing empty/finite/Inf norm, gradient-clipping and native compact train/fresh-resume tests on a vendor stack with equivalent FP64 operations.",
    ),
    AttrPatch(
        id="automodel.training.clip-scalar.musa-fp64",
        target=CLIP_SCALAR_TARGET,
        replace=replace_clip_scalar,
        requires=(_PATCH_ID,),
        version_gates=_support.VERSION_GATES,
        rationale="The vendor MUSA ternary operator rejects the FP64 scalar selected during global gradient norm calculation.",
        strategy="Preserve group reductions, no_grad and the original FP64 coefficient. Execute scalar selection and coefficient clipping on CPU; gradient tensors stay on their device.",
        upstream="NeMo 8f2b3517 training/utils.py:_clip_grad_norm_impl; historical native-recipe scalar hunk",
        remove_when="The native vendor clamp supports the same scalar semantics and native train/fresh resume passes without this patch.",
    ),
)
