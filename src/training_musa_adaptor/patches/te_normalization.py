"""Zero-centered RMSNorm missing from the audited MUSA TE extension branch."""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any

from .._engine import AttrPatch


def _plain_matrix(torch, input, weight):
    plain = (torch.Tensor, torch.nn.Parameter)
    return (
        type(input) in plain
        and type(weight) in plain
        and input.device.type == "musa"
        and weight.device == input.device
        and input.layout == weight.layout == torch.strided
        and input.dtype == weight.dtype
        and input.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and input.ndim == 2
        and weight.ndim == 1
        and input.shape[-1] == weight.numel()
        and input.numel() > 0
    )


def replace_rmsnorm_forward(original: Any) -> Any:
    import torch

    torch_c: Any = torch._C

    @functools.wraps(original)
    def rmsnorm_fwd(
        input, weight, eps, ln_out, quantizer, otype, sm_margin, zero_centered_gamma
    ):
        if not (
            zero_centered_gamma is True
            and quantizer is None
            and _plain_matrix(torch, input, weight)
            and type(eps) in (int, float)
            and eps >= 0
            and type(sm_margin) is int
        ):
            return original(
                input,
                weight,
                eps,
                ln_out,
                quantizer,
                otype,
                sm_margin,
                zero_centered_gamma,
            )
        from transformer_engine_torch import DType

        dtypes = {
            DType.kFloat32: torch.float32,
            DType.kFloat16: torch.float16,
            DType.kBFloat16: torch.bfloat16,
        }
        dtype = dtypes.get(otype)
        if dtype is None or (
            ln_out is not None
            and not (
                type(ln_out) is torch.Tensor
                and ln_out.device == input.device
                and ln_out.dtype == dtype
                and ln_out.shape == input.shape
                and ln_out.layout == torch.strided
                and ln_out.is_contiguous()
                and not torch_c._is_alias_of(ln_out, input)
                and not torch_c._is_alias_of(ln_out, weight)
            )
        ):
            return original(
                input,
                weight,
                eps,
                ln_out,
                quantizer,
                otype,
                sm_margin,
                zero_centered_gamma,
            )
        # The extension is called inside TE's own autograd Function. As with
        # the native entry point, these tensors must not create a second graph.
        with torch.no_grad():
            x = input.float()
            inv = torch.rsqrt(x.square().mean(-1) + eps)
            y = (x * inv.unsqueeze(-1) * (weight.float() + 1)).to(dtype)
            if ln_out is not None:
                ln_out.copy_(y)
                y = ln_out
            return [y, None, inv]

    return rmsnorm_fwd


def replace_rmsnorm_backward(original: Any) -> Any:
    import torch

    # The native pybind declaration has no py::arg names: all six arguments
    # are positional-only. Keep its rejection of keyword calls.
    @functools.wraps(original)
    def rmsnorm_bwd(dz, x, rsigma, gamma, sm_margin, zero_centered_gamma, /):
        if not (
            zero_centered_gamma is True
            and _plain_matrix(torch, x, gamma)
            and type(dz) is torch.Tensor
            and dz.device == x.device
            and dz.dtype == x.dtype
            and dz.shape == x.shape
            and dz.layout == torch.strided
            and type(rsigma) is torch.Tensor
            and rsigma.device == x.device
            and rsigma.dtype == torch.float32
            and rsigma.layout == torch.strided
            and rsigma.shape == (x.shape[0],)
            and type(sm_margin) is int
        ):
            return original(dz, x, rsigma, gamma, sm_margin, zero_centered_gamma)
        with torch.no_grad():
            xf, dy = x.float(), dz.float()
            inv = rsigma.unsqueeze(-1)
            weighted = dy * (gamma.float() + 1)
            dx = inv * (
                weighted - xf * inv.square() * (weighted * xf).mean(-1, keepdim=True)
            )
            dw = (dy * xf * inv).sum(0)
            return [dx.to(x.dtype), dw.to(gamma.dtype)]

    return rmsnorm_bwd


_GATES = (
    "transformer_engine ==2.13.0+213a232e",
    "torch >=2.9.0,<2.9.1",
    "torch_musa >=2.9.0,<2.9.1",
)
_UPSTREAM = (
    "MUSA TE 213a232e pytorch/csrc/extensions/normalization.cpp forwards zero_centered_gamma "
    "on its CUDA branch but omits it in both FusedRMSNormForwardOut and FusedRMSNormBackward "
    "MUSA branches. TE v2.0 and upstream CUDA normalization kernels apply gamma+1. "
    "The 213a232e pybind signatures and basic RMSNorm/module apply_normalization callers "
    "are audited; the exact vendor build gate intentionally excludes other 2.13 builds."
)
PATCHES: tuple[AttrPatch, ...] = (
    AttrPatch(
        id="transformer_engine.rmsnorm.zero-centered-forward.musa",
        target="transformer_engine.pytorch.cpp_extensions:rmsnorm_fwd",
        replace=replace_rmsnorm_forward,
        version_gates=_GATES,
        rationale="The vendor MUSA RMSNorm branch ignores zero_centered_gamma, corrupting Qwen3.5 Megatron normalization before its first optimizer update.",
        strategy="For plain MUSA FP32/FP16/BF16 matrices with zero-centered gamma and no quantizer, compute RMS normalization and gamma+1 in FP32, preserving output dtype, explicit output identity and the [output, None, inverse-RMS] return. Keep TE's autograd, saved-tensor, recompute and fused-linear paths; unsupported calls delegate without retry.",
        upstream=_UPSTREAM,
        remove_when="Native vendor zero-centered RMSNorm forward/backward, standalone and fused linear/MLP callers agree with independent references and all affected Qwen training modes pass without both normalization IDs.",
    ),
    AttrPatch(
        id="transformer_engine.rmsnorm.zero-centered-backward.musa",
        target="transformer_engine.pytorch.cpp_extensions:rmsnorm_bwd",
        replace=replace_rmsnorm_backward,
        version_gates=_GATES,
        rationale="The vendor RMSNorm backward also ignores zero-centered gamma when computing input gradients; correcting forward alone leaves incorrect gradients.",
        strategy="Use saved inverse RMS with FP32 analytic input and gamma gradients for audited plain MUSA zero-centered calls. Preserve parameter dtype, positional-only pybind API, list return, and all non-target calls. Do not change weights or sanitize nonfinite values.",
        upstream=_UPSTREAM,
        remove_when="Retire with zero-centered-forward after vendor gradients and original full-parameter Qwen training/checkpoint validation pass without either patch.",
    ),
)

# TE loads its binary through spec.loader.exec_module directly, bypassing the
# normal finder boundary. Patch the two real Python consumer modules instead:
# fused norm-linear/MLP use cpp_extensions; standalone RMSNorm imports the raw
# extension's functions into its own module. Neither mutates the binary module.
PATCHES += tuple(
    replace(
        patch,
        id=f"{patch.id}.standalone",
        target=f"transformer_engine.pytorch.ops.basic.rmsnorm:{patch.attr_name}",
    )
    for patch in PATCHES
)
