"""Serve 256-wide MUSA SDPA from the local FA3 provider.

Coverage: the exclusive Flash backend context, where native MUSA SDPA
rejects 256-wide GQA although the local provider executes it; and, on
torch_musa release lines >= 2.13, default-context width-256 calls that
need gradients, whose native muDNN flash backward SIGFPEs. An explicit
mask has no local FA3 path, so that same gradient-bearing shape is served
by one math-backend call instead of the native flash backward.
"""

from __future__ import annotations

import functools
import inspect
import math
import re
from typing import Any

from ..._engine import AttrPatch
from ..._engine.compat import module_source_contains

_RELEASE_LINE_RE = re.compile(r"(\d+)\.(\d+)")


def _torch_musa_release_line():
    """Installed torch_musa release line as a (major, minor) tuple, or None.

    A lazy capability probe for the default-context rescue in
    ``replace_sdpa``: an absent or unparseable torch_musa means the line is
    unknown and the rescue stays off (native behavior is kept).
    """
    try:
        import torch_musa
    except Exception:
        return None
    match = _RELEASE_LINE_RE.match(str(getattr(torch_musa, "__version__", "")))
    if match is None:
        return None
    return (int(match.group(1)), int(match.group(2)))


def _plain_bool_mask(query, attn_mask) -> bool:
    """True for the 4D bool mask this training path hands to SDPA.

    ``create_causal_mask`` returns ``None`` for an unpadded causal sequence
    and a plain ``(batch, 1, q, kv)`` bool tensor once any token is padded.
    Other ranks, dtypes and devices are not this fault and stay delegated.
    """
    import torch

    return (
        type(attn_mask) is torch.Tensor
        and attn_mask.dtype is torch.bool
        and attn_mask.ndim == 4
        and attn_mask.layout == torch.strided
        and not attn_mask.is_nested
        and attn_mask.device == query.device
        and attn_mask.numel() > 0
    )


def replace_sdpa(original: Any) -> Any:
    import torch

    if (
        module_source_contains(
            "flash_attn_3.interface",
            "from mate.mha_interface import (",
            "return mate_flash_attn_varlen_func(",
        )
        is not True
    ):
        return None
    provider = None
    provider_module = None
    varlen_provider = None
    broken_line = None

    def broken_release_line():
        nonlocal broken_line
        if broken_line is None:
            line = _torch_musa_release_line()
            broken_line = line is not None and line >= (2, 13)
        return broken_line

    @functools.wraps(original)
    def sdpa(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        *,
        scale=None,
        enable_gqa=False,
    ):
        nonlocal provider, provider_module, varlen_provider
        tensors = (query, key, value)
        supported = (
            all(type(t) in (torch.Tensor, torch.nn.Parameter) for t in tensors)
            and all(
                t.layout == torch.strided and not t.is_nested and t.ndim == 4
                for t in tensors
            )
            and query.device.type == "musa"
            and all(
                t.device == query.device and t.dtype == query.dtype for t in tensors
            )
            and query.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and all(
                t.shape[-1] == 256 and t.stride(-1) == 1 and t.numel() > 0
                for t in tensors
            )
            and query.shape[0] == key.shape[0] == value.shape[0]
            and key.shape[1:3] == value.shape[1:3]
            and type(enable_gqa) is bool
            and query.shape[1] % key.shape[1] == 0
            and (
                attn_mask is None
                or (
                    _plain_bool_mask(query, attn_mask)
                    and query.dtype in (torch.float16, torch.bfloat16)
                    and torch.is_grad_enabled()
                    and (
                        query.requires_grad or key.requires_grad or value.requires_grad
                    )
                    and broken_release_line()
                )
            )
            and type(dropout_p) in (int, float)
            and dropout_p == 0
            and type(is_causal) is bool
            and (not is_causal or query.shape[-2] == key.shape[-2])
            and (
                scale is None
                or (type(scale) in (int, float) and math.isfinite(scale) and scale > 0)
            )
            and torch.backends.cuda.flash_sdp_enabled()
            and (
                not torch.backends.cuda.math_sdp_enabled()
                and not torch.backends.cuda.mem_efficient_sdp_enabled()
                and not torch.backends.cuda.cudnn_sdp_enabled()
                or (
                    torch.is_grad_enabled()
                    and (
                        query.requires_grad or key.requires_grad or value.requires_grad
                    )
                    and broken_release_line()
                )
            )
            and not torch.are_deterministic_algorithms_enabled()
        )
        dtype = (
            torch.get_autocast_dtype("musa")
            if supported and torch.is_autocast_enabled("musa")
            else query.dtype if supported else None
        )
        if not supported or dtype not in (torch.float16, torch.bfloat16):
            return original(
                query,
                key,
                value,
                attn_mask,
                dropout_p,
                is_causal,
                scale=scale,
                enable_gqa=enable_gqa,
            )
        if attn_mask is not None:
            # The local FA3 provider has no arbitrary-mask entry. On
            # torch_musa >= 2.13 this exact call (width 256, bf16/fp16, plain
            # 4D bool mask, gradient required) reaches the muDNN flash
            # backward and SIGFPEs. One math-backend call is the verified
            # route; the context restores the previous backends on exit, so
            # the no-mask path and later calls stay on flash.
            from torch.nn.attention import SDPBackend, sdpa_kernel

            with sdpa_kernel(backends=[SDPBackend.MATH]):
                return original(
                    query,
                    key,
                    value,
                    attn_mask,
                    dropout_p,
                    is_causal,
                    scale=scale,
                    enable_gqa=enable_gqa,
                )

        def delegate():
            return original(
                query,
                key,
                value,
                attn_mask,
                dropout_p,
                is_causal,
                scale=scale,
                enable_gqa=enable_gqa,
            )

        if (
            provider_module is not None
            and provider_module.flash_attn_func is not provider
        ):
            return delegate()
        if provider is None:
            musa = getattr(torch, "musa", None)
            if musa is None:
                return delegate()
            if musa.is_current_stream_capturing():
                raise RuntimeError(
                    "MUSA 256-wide Flash SDPA requires provider warmup before graph capture"
                )
            from flash_attn_3 import interface

            candidate = interface.flash_attn_func
            if (
                not inspect.isfunction(candidate)
                or candidate.__module__ != "flash_attn_3.interface"
                or candidate.__name__ != "flash_attn_func"
                or inspect.unwrap(candidate) is not candidate
            ):
                return delegate()
            provider_module, provider = interface, candidate
        with torch.autocast("musa", enabled=False):
            q, k, v = (t.to(dtype).transpose(1, 2) for t in tensors)
            from ...ops.attention import (
                mate_dense_needs_varlen,
                run_mate_dense_as_varlen,
            )

            if mate_dense_needs_varlen(q, k, v):
                candidate = provider_module.flash_attn_varlen_func
                if varlen_provider is None:
                    if (
                        not inspect.isfunction(candidate)
                        or candidate.__module__ != "flash_attn_3.interface"
                        or candidate.__name__ != "flash_attn_varlen_func"
                        or inspect.unwrap(candidate) is not candidate
                    ):
                        return delegate()
                    varlen_provider = candidate
                if candidate is not varlen_provider:
                    return delegate()
                result = run_mate_dense_as_varlen(
                    varlen_provider, q, k, v, softmax_scale=scale, causal=is_causal
                )
            else:
                result = provider(q, k, v, softmax_scale=scale, causal=is_causal)
        return result.transpose(1, 2)

    return sdpa


PATCHES = (
    AttrPatch(
        id="torch.ops.sdpa.flash-head256-local-fa3",
        target="torch.nn.functional:scaled_dot_product_attention",
        replace=replace_sdpa,
        version_gates=(
            "torch_musa >=2.7.1,<2.14",
            "flash-attn-3 >=0.2.4,<0.2.9",
            "mate >=0.2.4,<0.2.9",
        ),
        rationale="Native MUSA Flash-only SDPA rejects 256-wide GQA although the installed local FA3 provider can execute its forward and backward; on torch_musa >= 2.13 the native muDNN flash backward SIGFPEs for width-256 gradient-bearing calls in the default backend context. Unmasked calls are served by the local FA3 provider. The same shape with a plain 4D bool mask has no local FA3 path and is served by one math-backend call, because that mask still selects the muDNN flash backward and SIGFPEs there.",
        strategy="Preflight plain same-device 4D tensors, width 256, FP16/BF16 effective autocast dtype, integral head ratio (with or without enable_gqa), no dropout, noncausal or square causal, deterministic off, and either an exclusively enabled Flash backend or, on torch_musa >= 2.13, a default context where the call needs a backward (native muDNN flash backward SIGFPEs there; grad enabled plus any input requiring grad, release line lazily probed once and cached per factory). A None mask converts BHLD to BLHD and calls the lazily imported native FA3 provider, preserving scale, gradients and autocast output dtype. A plain 4D bool mask on that same gradient-bearing bf16/fp16 shape is not an FA3 input: wrap the original call in torch.nn.attention.sdpa_kernel([SDPBackend.MATH]) for that call only, which restores the previous backends on exit. Other masks, no-grad and pre-2.13 default-context calls, flash-disabled calls, deterministic mode and preexisting/replaced provider functions delegate. Verify provider identity before reusing its cached handle. No retry; graph capture requires prior provider/kernel warmup.",
        upstream="PyTorch v2.6.0/v2.7.1/v2.8.0 SDPA schemas are identical; flash_attn_3 0.2.3-0.2.6+musa and MATE 0.2.3-0.2.6 source/independent FP64 forward-backward probes audited (installed 0.2.3 exposes flash_attn_func(q,k,v,softmax_scale=,causal=)). flash_attn_3 0.2.8+musa / MATE 0.2.8 re-audited on Torch/MUSA 2.9.0.post1: interface markers unchanged, independent FP64 256-wide GQA forward/backward correct, native Flash-only SDPA still rejects width 256. Torch/MUSA 2.13.0.post1: the unpatched Flash-only head256 SDPA path hard-crashes (SIGFPE, exit 136, before any case output; recorded in the full-suite baseline), so the patch remains required on 2.13; <2.14 is the audited conservative upper boundary of the torch_musa window. 2026-12-09 default-context probes (torch_musa 2.13.0.post1): width-256 bf16 backward SIGFPEs without an exclusive flash context too (transformers 5.17 sdpa_attention calls F.sdpa in the default backend context); masked width-256 calls crash natively in all four forms (none/4D-bool/2D-bool/float-additive) and the local provider has no arbitrary-mask support; native SDPA auto-repeats integral GQA without enable_gqa, so the preflight accepts integral ratios regardless of the flag. 2026-12-25 Qwen3.5 SP=4 SFT (head dim 256, bf16, gathered query (1, 6, 32, 256), key/value (1, 1, 32, 256)): padding makes create_causal_mask return a plain 4D bool mask (513 true of 1024 for a 27-of-32 row), sdpa_attention_forward passes it through with is_causal False, and the muDNN flash backward SIGFPEs in libmudnn_xmma.so. The same call under sdpa_kernel([SDPBackend.MATH]) finishes with finite output and all three gradients. Head dim <= 128, the rejected dim-192 path, fp32, no-grad and non-bool or non-4D masks stay delegated. The math context restores the previous backends on exit.",
        remove_when="Remove when native MUSA Flash-only head256 SDPA passes original GQA, independent forward/backward, autocast, layout and graph regressions without local FA3 dispatch, and default-context gradient-required calls on the >= 2.13 release line pass natively, including a plain 4D bool mask.",
    ),
)
