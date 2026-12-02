"""Serve the missing 256-wide MUSA Flash-only SDPA path with local FA3."""

from __future__ import annotations

import functools
import inspect
import math
from typing import Any

from ..._engine import AttrPatch
from ..._engine.compat import module_source_contains

# 2.7.1 and 2.9.0.post1 targets/callers audited; no torch_musa 2.8 line.
# <2.9.1 is an unaudited-release boundary, not a known incompatibility.
# Evidence: docs/PATCH_LEDGER.md, image version-gate audit round.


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
            and (
                query.shape[1] % key.shape[1] == 0
                if enable_gqa
                else query.shape[1] == key.shape[1]
            )
            and attn_mask is None
            and type(dropout_p) in (int, float)
            and dropout_p == 0
            and type(is_causal) is bool
            and (not is_causal or query.shape[-2] == key.shape[-2])
            and (
                scale is None
                or (type(scale) in (int, float) and math.isfinite(scale) and scale > 0)
            )
            and torch.backends.cuda.flash_sdp_enabled()
            and not torch.backends.cuda.math_sdp_enabled()
            and not torch.backends.cuda.mem_efficient_sdp_enabled()
            and not torch.backends.cuda.cudnn_sdp_enabled()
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
            "flash-attn-3 >=0.2.4,<0.2.9,!=0.2.7",
            "mate >=0.2.4,<0.2.9,!=0.2.7",
        ),
        rationale="Native MUSA Flash-only SDPA rejects 256-wide GQA although the installed local FA3 provider can execute its forward and backward.",
        strategy="Preflight plain same-device 4D tensors, width256, FP16/BF16 effective autocast dtype, integral GQA, no mask/dropout, noncausal or square causal, and exclusively enabled Flash backend. Convert BHLD to BLHD and call the lazily imported native FA3 provider; preserve scale, gradients and autocast output dtype. Unsupported requests, deterministic mode and preexisting/replaced provider functions delegate. Verify provider identity before reusing its cached handle. No math fallback or retry; graph capture requires prior provider/kernel warmup.",
        upstream="PyTorch v2.6.0/v2.7.1/v2.8.0 SDPA schemas are identical; flash_attn_3 0.2.3-0.2.6+musa and MATE 0.2.3-0.2.6 source/independent FP64 forward-backward probes audited (installed 0.2.3 exposes flash_attn_func(q,k,v,softmax_scale=,causal=)). flash_attn_3 0.2.8+musa / MATE 0.2.8 re-audited on Torch/MUSA 2.9.0.post1: interface markers unchanged, independent FP64 256-wide GQA forward/backward correct, native Flash-only SDPA still rejects width 256. 0.2.7 was never audited and stays excluded. Torch/MUSA 2.13.0.post1: the unpatched Flash-only head256 SDPA path hard-crashes (SIGFPE, exit 136, before any case output; recorded in the full-suite baseline), so the patch remains required on 2.13; <2.14 is the audited conservative upper boundary of the torch_musa window.",
        remove_when="Remove when native MUSA Flash-only head256 SDPA passes original GQA, independent forward/backward, autocast, layout and graph regressions without local FA3 dispatch.",
    ),
)
