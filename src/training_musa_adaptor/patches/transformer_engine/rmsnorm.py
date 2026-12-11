"""Zero-centered gamma on MUSA TE RMSNorm kernels."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import HookPatch
from ...backends.transformer_engine import torch_dtype as _torch_dtype

#: (module, attribute) -> original binding replaced by the RMSNorm hook.
_rmsnorm_owned: dict[tuple[Any, str], Any] = {}
#: device -> whether the installed RMSNorm kernel drops zero_centered_gamma there.
_rmsnorm_drops_flag: dict[Any, bool] = {}


def _rmsnorm_drops_zero_centered(fwd: Any, device: Any) -> bool:
    """Measure once per device: does ``fwd(w=0, zero_centered_gamma=True)`` return 0?

    Honoring the flag scales the normalized input by ``1 + 0``; dropping it
    scales by ``0``. During graph capture the probe cannot run (it allocates and
    synchronizes), so the measured vendor behavior is assumed and not cached.
    """
    cached = _rmsnorm_drops_flag.get(device)
    if cached is not None:
        return cached
    import torch

    stream_api = getattr(torch, device.type, None)
    capturing = getattr(stream_api, "is_current_stream_capturing", None)
    if capturing is not None and capturing():
        return True
    x = torch.ones(1, 64, device=device, dtype=torch.bfloat16)
    w = torch.zeros(64, device=device, dtype=torch.bfloat16)
    y = fwd(x, w, 1e-6, None, None, _bf16_otype(), 0, True)[0]
    drops = bool(y.float().abs().max().item() < 0.5)
    _rmsnorm_drops_flag[device] = drops
    return drops


def _bf16_otype() -> Any:
    import torch
    from transformer_engine.pytorch.constants import TE_DType

    return TE_DType[torch.bfloat16]


def _one_plus(gamma: Any) -> Any:
    """``1 + gamma`` in fp32, stored back in gamma's dtype (the kernel needs it)."""
    return (gamma.float() + 1).to(gamma.dtype)


def _rows(x: Any, gamma: Any) -> bool:
    """A [tokens, hidden] floating input normalized by a [hidden] gamma."""
    import torch

    return (
        isinstance(x, torch.Tensor)
        and isinstance(gamma, torch.Tensor)
        and x.ndim == 2
        and gamma.ndim == 1
        and x.shape[1] == gamma.numel()
        and x.device == gamma.device
        and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and gamma.dtype in (torch.float32, torch.float16, torch.bfloat16)
    )


def _rmsnorm_fwd_fp32(input, weight, eps, ln_out, dtype):
    # Same [output, mu=None, rsigma(fp32, [tokens])] contract as the kernel.
    # Called inside TE's autograd Functions, so no second graph is recorded.
    import torch

    with torch.no_grad():
        x = input.float()
        rsigma = torch.rsqrt(x.square().mean(-1) + eps)
        y = (x * rsigma.unsqueeze(-1) * (weight.float() + 1)).to(dtype)
        if ln_out is not None:
            ln_out.copy_(y)
            y = ln_out
    return [y, None, rsigma]


def _rmsnorm_bwd_fp32(dz, x, rsigma, gamma):
    import torch

    with torch.no_grad():
        xf, dy = x.float(), dz.float()
        inv = rsigma.float().unsqueeze(-1)
        weighted = dy * (gamma.float() + 1)
        dx = inv * (
            weighted - xf * inv.square() * (weighted * xf).mean(-1, keepdim=True)
        )
        dgamma = (dy * xf * inv).sum(0)
    return dx, dgamma


def _rmsnorm_bwd_rows(dz, x, rsigma, gamma) -> bool:
    return (
        _rows(x, gamma)
        and dz.shape == x.shape
        and dz.device == x.device
        and rsigma.shape == (x.shape[0],)
    )


def _rmsnorm_fwd_zero_centered(original: Any, fwd: Any) -> Any:
    @functools.wraps(original)
    def rmsnorm_fwd(
        input, weight, eps, ln_out, quantizer, otype, sm_margin, zero_centered_gamma
    ):
        if zero_centered_gamma and _rmsnorm_drops_zero_centered(fwd, weight.device):
            dtype = _torch_dtype(otype) if _rows(input, weight) else None
            if (
                quantizer is None
                and dtype is not None
                and (
                    ln_out is None
                    or (ln_out.shape == input.shape and ln_out.dtype == dtype)
                )
            ):
                return _rmsnorm_fwd_fp32(input, weight, eps, ln_out, dtype)
            # Quantized or unusual layouts keep the fused kernel, with 1 + gamma
            # rounded to gamma's dtype.
            weight, zero_centered_gamma = _one_plus(weight), False
        return original(
            input, weight, eps, ln_out, quantizer, otype, sm_margin, zero_centered_gamma
        )

    return rmsnorm_fwd


def _rmsnorm_bwd_zero_centered(original: Any, fwd: Any) -> Any:
    @functools.wraps(original)
    def rmsnorm_bwd(dz, x, rsigma, gamma, sm_margin, zero_centered_gamma, /):
        if zero_centered_gamma and _rmsnorm_drops_zero_centered(fwd, gamma.device):
            if _rmsnorm_bwd_rows(dz, x, rsigma, gamma):
                dx, dgamma = _rmsnorm_bwd_fp32(dz, x, rsigma, gamma)
                return [dx.to(x.dtype), dgamma.to(gamma.dtype)]
            gamma, zero_centered_gamma = _one_plus(gamma), False
        return original(dz, x, rsigma, gamma, sm_margin, zero_centered_gamma)

    return rmsnorm_bwd


def _rmsnorm_bwd_add_zero_centered(original: Any, fwd: Any) -> Any:
    @functools.wraps(original)
    def rmsnorm_bwd_add(dz, x, add, rsigma, gamma, sm_margin, zero_centered_gamma, /):
        if zero_centered_gamma and _rmsnorm_drops_zero_centered(fwd, gamma.device):
            if _rmsnorm_bwd_rows(dz, x, rsigma, gamma) and add.shape == x.shape:
                dx, dgamma = _rmsnorm_bwd_fp32(dz, x, rsigma, gamma)
                return [(dx + add.float()).to(x.dtype), dgamma.to(gamma.dtype)]
            gamma, zero_centered_gamma = _one_plus(gamma), False
        return original(dz, x, add, rsigma, gamma, sm_margin, zero_centered_gamma)

    return rmsnorm_bwd_add


_RMSNORM_ENTRY_POINTS = (
    ("rmsnorm_fwd", _rmsnorm_fwd_zero_centered),
    ("rmsnorm_bwd", _rmsnorm_bwd_zero_centered),
    ("rmsnorm_bwd_add", _rmsnorm_bwd_add_zero_centered),
)


def _install_rmsnorm_zero_centered() -> bool | None:
    """Rebind every TE holder of the three RMSNorm entry points, or decline.

    TE reaches them through ``transformer_engine_torch`` attribute lookups
    (LayerNormLinear/LayerNormMLP backward, fused backward-add), the
    ``cpp_extensions`` star re-export (``module._common.apply_normalization``)
    and names imported into ``ops.basic.rmsnorm`` (``te.pytorch.RMSNorm``), so
    each module-level copy of an original is replaced. At the trigger boundary
    only the extension holds them, so every later ``from
    transformer_engine_torch import ...`` copies the wrapper.
    """
    import sys

    from ...backends import musa_available

    tex = sys.modules.get("transformer_engine_torch")
    if _rmsnorm_owned or tex is None or not musa_available():
        return False
    originals = {
        name: vars(tex).get(name)
        for name, _ in _RMSNORM_ENTRY_POINTS
        if callable(vars(tex).get(name))
    }
    fwd = originals.get("rmsnorm_fwd")
    if fwd is None:
        return False
    wrappers = {
        name: factory(originals[name], fwd)
        for name, factory in _RMSNORM_ENTRY_POINTS
        if name in originals
    }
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
                    _rmsnorm_owned[(module, name)] = original
    except BaseException:
        _uninstall_rmsnorm_zero_centered()
        raise
    return None if _rmsnorm_owned else False


def _uninstall_rmsnorm_zero_centered() -> None:
    """Restore each original while this hook still owns the binding."""
    for (module, name), original in list(_rmsnorm_owned.items()):
        current = vars(module).get(name)
        if getattr(current, "__wrapped__", None) is original:
            setattr(module, name, original)
        _rmsnorm_owned.pop((module, name), None)
    _rmsnorm_drops_flag.clear()


PATCHES = (
    HookPatch(
        id="transformer_engine.rmsnorm.zero-centered-gamma",
        # Hooks run before the trigger executes: transformer_engine.pytorch
        # loads transformer_engine_torch and then imports .module first, so at
        # this boundary the extension exists and no TE module has copied the
        # three names yet (cpp_extensions, ops.basic.rmsnorm import later).
        trigger="transformer_engine.pytorch.module",
        # Measured on vendor TE 2.13.0+213a232e (RC5): tex.rmsnorm_fwd/_bwd
        # route to muDNN FusedRMSNorm and drop zero_centered_gamma, while
        # tex.layernorm_fwd/_bwd honor it. The 2.0 line is served by the
        # unfused layer-norm patches (gated <2.1), which add 1 themselves.
        version_gates=("transformer_engine >=2.13,<2.14",),
        run=_install_rmsnorm_zero_centered,
        undo=_uninstall_rmsnorm_zero_centered,
        rationale=(
            "On the MUSA TE 2.13 fork, tex.rmsnorm_fwd/rmsnorm_bwd ignore "
            "zero_centered_gamma=True and scale by gamma instead of 1 + gamma "
            "(te.RMSNorm with gamma=0.5 returns rms 0.5, expected 1.5; "
            "LayerNormLinear RMSNorm with gamma=0 returns exactly 0). "
            "Qwen3.5 / Qwen3.8 set layernorm_zero_centered_gamma, so at random "
            "initialization every norm, every TELayerNormColumnParallelLinear "
            "and the logits are exactly zero (first-step loss = ln(vocab), "
            "grad norm 0.1), and with HF weights every norm uses the wrong "
            "scale (first-step SFT loss ~11-12 on RC5)."
        ),
        strategy=(
            "Wrap the three RMSNorm entry points in every transformer_engine "
            "module that holds them (the fused LayerNormLinear/LayerNormMLP "
            "backward calls transformer_engine_torch directly). A zero-centered "
            "[tokens, hidden] call without a quantizer is computed in fp32 with "
            "gamma + 1, as the CUDA kernel does, keeping the kernel's return "
            "contract (output dtype, explicit output, fp32 rsigma) and its "
            "analytic gradients; rmsnorm_bwd_add adds the residual gradient. "
            "Quantized or other layouts keep the fused kernel with 1 + gamma "
            "rounded to gamma's dtype and the flag off (the kernel rejects an "
            "fp32 gamma for bf16 input). Only after a one-time per-device probe "
            "(gamma=0, flag on) shows the kernel drops the flag; a kernel that "
            "honors it, non-centered calls and LayerNorm reach TE untouched. "
            "Declines without a live MUSA device; undo restores only bindings "
            "this hook still owns."
        ),
        upstream=(
            "TransformerEngine pytorch/module/_common.py:apply_normalization, "
            "module/layernorm_linear.py and layernorm_mlp.py backward, "
            "ops/basic/rmsnorm.py, ops/fused/backward_add_rmsnorm.py "
            "(vendor 2.13 213a232e). The fp32 forward/backward formulas follow "
            "the former te_normalization patch, which bound only cpp_extensions "
            "and ops.basic.rmsnorm. Native rmsnorm_bwd_add also returns "
            "non-finite values for non-centered calls on RC5 (not used by "
            "Megatron or HF Qwen paths; not patched here)."
        ),
        remove_when=(
            "Remove when the vendor RMSNorm kernel honors zero_centered_gamma: "
            "disable this id, re-run tests/te_rmsnorm_zero_centered_smoke.py "
            "and a Qwen3.5 random-init first step (loss must exceed ln(vocab), "
            "not equal it)."
        ),
    ),
)
