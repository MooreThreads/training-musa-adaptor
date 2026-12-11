"""MUSA LayerNorm forward and backward for the TE extension."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import HookPatch
from ...backends.transformer_engine import torch_dtype as _torch_dtype


def _layernorm_tensors(x: Any, weight: Any, bias: Any) -> bool:
    import torch

    if not (
        isinstance(x, torch.Tensor)
        and isinstance(weight, torch.Tensor)
        and x.device.type == "musa"
        and x.ndim >= 1
        and weight.ndim == 1
        and x.shape[-1] == weight.numel()
        and x.device == weight.device
        and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and weight.dtype in (torch.float32, torch.float16, torch.bfloat16)
    ):
        return False
    if bias is not None and not (
        isinstance(bias, torch.Tensor)
        and bias.ndim == 1
        and bias.numel() == weight.numel()
        and bias.device == x.device
        and bias.dtype in (torch.float32, torch.float16, torch.bfloat16)
    ):
        return False
    return True


def _layernorm_fwd_musa(original: Any) -> Any:
    """FP32-accumulated LayerNorm forward when TE 2.20 lacks NVRTC norm kernels."""
    from ...backends import musa_available

    if not musa_available():
        return None
    import torch

    @functools.wraps(original)
    def layernorm_fwd(
        input,
        weight,
        bias,
        eps,
        ln_out,
        quantizer,
        otype,
        sm_margin,
        zero_centered_gamma,
    ):
        if quantizer is None and _layernorm_tensors(input, weight, bias):
            dtype = _torch_dtype(otype)
            if dtype is not None and (
                ln_out is None
                or (
                    isinstance(ln_out, torch.Tensor)
                    and ln_out.shape == input.shape
                    and ln_out.dtype == dtype
                    and ln_out.device == input.device
                )
            ):
                inner = weight.numel()
                outer = input.numel() // inner if inner > 0 else 0
                with torch.no_grad():
                    if outer == 0:
                        mu = torch.empty(0, device=input.device, dtype=torch.float32)
                        rsigma = torch.empty(
                            0, device=input.device, dtype=torch.float32
                        )
                        y = (
                            ln_out
                            if ln_out is not None
                            else torch.empty(
                                input.shape, device=input.device, dtype=dtype
                            )
                        )
                        return [y, mu, rsigma]
                    x = input.float().reshape(outer, inner)
                    mu = x.mean(-1)
                    centered = x - mu.unsqueeze(-1)
                    rsigma = torch.rsqrt(centered.square().mean(-1) + float(eps))
                    scale = (
                        weight.float() + 1.0 if zero_centered_gamma else weight.float()
                    )
                    y = centered * rsigma.unsqueeze(-1) * scale
                    if bias is not None:
                        y = y + bias.float()
                    y = y.reshape(input.shape).to(dtype)
                    if ln_out is not None:
                        ln_out.copy_(y)
                        y = ln_out
                return [y, mu, rsigma]
        return original(
            input,
            weight,
            bias,
            eps,
            ln_out,
            quantizer,
            otype,
            sm_margin,
            zero_centered_gamma,
        )

    return layernorm_fwd


def _layernorm_bwd_musa(original: Any) -> Any:
    """Matching FP32-accumulated LayerNorm backward for TE 2.20 on MUSA."""
    from ...backends import musa_available

    if not musa_available():
        return None
    import torch

    @functools.wraps(original)
    def layernorm_bwd(dz, x, mu, rsigma, gamma, sm_margin, zero_centered_gamma, /):
        if (
            _layernorm_tensors(x, gamma, None)
            and isinstance(dz, torch.Tensor)
            and isinstance(mu, torch.Tensor)
            and isinstance(rsigma, torch.Tensor)
            and dz.shape == x.shape
            and dz.device == x.device
            and mu.device == x.device
            and rsigma.device == x.device
        ):
            inner = gamma.numel()
            outer = x.numel() // inner if inner > 0 else 0
            if mu.shape == (outer,) and rsigma.shape == (outer,):
                with torch.no_grad():
                    if outer == 0:
                        return [
                            torch.empty_like(x),
                            torch.zeros_like(gamma),
                            torch.zeros_like(gamma),
                        ]
                    xf = x.float().reshape(outer, inner)
                    dy = dz.float().reshape(outer, inner)
                    inv = rsigma.float().unsqueeze(-1)
                    xhat = (xf - mu.float().unsqueeze(-1)) * inv
                    scale = (
                        gamma.float() + 1.0 if zero_centered_gamma else gamma.float()
                    )
                    dy_scaled = dy * scale
                    dx = inv * (
                        dy_scaled
                        - dy_scaled.mean(-1, keepdim=True)
                        - xhat * (dy_scaled * xhat).mean(-1, keepdim=True)
                    )
                    dgamma = (dy * xhat).sum(0)
                    dbeta = dy.sum(0)
                return [
                    dx.reshape(x.shape).to(x.dtype),
                    dgamma.to(gamma.dtype),
                    dbeta.to(gamma.dtype),
                ]
        return original(dz, x, mu, rsigma, gamma, sm_margin, zero_centered_gamma)

    return layernorm_bwd


_layernorm_owned: dict[tuple[Any, str], tuple[Any, Any]] = {}
_LAYERNORM_ENTRY_POINTS = (
    ("layernorm_fwd", _layernorm_fwd_musa),
    ("layernorm_bwd", _layernorm_bwd_musa),
)


def _install_layernorm_musa() -> bool:
    """Rebind TE's LayerNorm C++ entry points after load_framework_extension."""
    import sys

    from ...backends import musa_available

    tex = sys.modules.get("transformer_engine_torch")
    if _layernorm_owned or tex is None or not musa_available():
        return False
    originals = {
        name: vars(tex).get(name)
        for name, _ in _LAYERNORM_ENTRY_POINTS
        if callable(vars(tex).get(name))
    }
    if len(originals) != len(_LAYERNORM_ENTRY_POINTS):
        return False
    wrappers = {
        name: factory(originals[name]) for name, factory in _LAYERNORM_ENTRY_POINTS
    }
    if any(wrapper is None for wrapper in wrappers.values()):
        return False
    try:
        for module_name, module in list(sys.modules.items()):
            if module is None or not (
                module_name == "transformer_engine_torch"
                or module_name.startswith("transformer_engine.")
            ):
                continue
            for name, original in originals.items():
                if vars(module).get(name) is original:
                    setattr(module, name, wrappers[name])
                    _layernorm_owned[(module, name)] = (original, wrappers[name])
    except BaseException:
        _uninstall_layernorm_musa()
        raise
    return bool(_layernorm_owned)


def _uninstall_layernorm_musa() -> None:
    """Restore each original LayerNorm binding while this hook still owns it."""
    for (module, name), (original, wrapper) in list(_layernorm_owned.items()):
        if vars(module).get(name) is wrapper:
            setattr(module, name, original)
        _layernorm_owned.pop((module, name), None)


PATCHES = (
    HookPatch(
        id="transformer_engine.layernorm.functional.musa",
        # load_framework_extension("torch") populates sys.modules["transformer_engine_torch"]
        # directly before transformer_engine.pytorch imports .module, so this
        # boundary intercepts before cpp_extensions or ops.basic.layer_norm copy
        # layernorm_fwd/layernorm_bwd (same pattern as rmsnorm.zero-centered-gamma).
        trigger="transformer_engine.pytorch.module",
        run=_install_layernorm_musa,
        undo=_uninstall_layernorm_musa,
        # Audited on MUSA TE 2.20.2+14b44a12: RMSNorm works natively, whereas
        # all LayerNorm entry points (te.LayerNorm, LayerNormLinear, LayerNormMLP,
        # ops.LayerNorm) invoke tex.layernorm_fwd/bwd and crash on missing NVRTC.
        # <2.21 is a conservative unaudited-release boundary.
        version_gates=("transformer_engine >=2.20,<2.21",),
        rationale="MUSA TE 2.20.2 does not compile LayerNorm kernels (NVRTC unavailable), crashing te.LayerNorm, LayerNormLinear(LayerNorm), LayerNormMLP(LayerNorm) and ops.LayerNorm.",
        strategy="Atomically wrap layernorm_fwd and layernorm_bwd in transformer_engine_torch (and any already-loaded TE submodule holding them) with FP32-accumulated non-quantized MUSA implementations matching TE's exact signatures and contracts (ND inputs, empty rows, bias=None, ln_out, zero_centered_gamma). Quantized and non-MUSA calls delegate unchanged; native RMSNorm is untouched.",
        upstream="MUSA TE 2.20.2+14b44a12 csrc/extensions/normalization.cpp:layernorm_fwd/bwd, module/_common.py, module/layernorm_linear.py, module/layernorm_mlp.py, ops/basic/layer_norm.py.",
        remove_when="MUSA TE ships working native LayerNorm forward/backward kernels and te.LayerNorm / LayerNormLinear / LayerNormMLP pass without this patch.",
    ),
)
