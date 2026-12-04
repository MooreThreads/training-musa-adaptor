"""Preserve FA2 attention semantics using supported native MUSA layouts."""

from __future__ import annotations

import functools
import math
import sys
from importlib.util import find_spec
from pathlib import Path
from types import CodeType, FunctionType
from typing import Any

from ..._engine import AttrPatch


def _unwrap_local(function):
    # Inspect only code identities of our known wrappers. The optional public
    # FA module is already loaded if it supplied a wrapper: do not import it or
    # depend on its installation state. Unwrapping is for provider validation
    # only; calls still go through the captured, fully wrapped functions.
    factories: list[Any] = [
        replace_dense,
        replace_feature_dense,
        replace_feature_varlen,
    ]
    public = sys.modules.get("training_musa_adaptor.patches.flash_attn")
    if public is not None:
        factories.append(getattr(public, "replace_dense_gqa", None))
    owners = [
        (factory.__globals__, code)
        for factory in factories
        if type(factory) is FunctionType
        for code in factory.__code__.co_consts
        if isinstance(code, CodeType)
    ]
    seen = set()
    while type(function) is FunctionType and id(function) not in seen:
        if not any(
            function.__globals__ is namespace and function.__code__ is code
            for namespace, code in owners
        ):
            break
        seen.add(id(function))
        function = getattr(function, "__wrapped__", function)
    return function


def _code_contract(code):
    return (
        code.co_code,
        code.co_names,
        code.co_varnames,
        code.co_freevars,
        code.co_cellvars,
        code.co_argcount,
        code.co_posonlyargcount,
        code.co_kwonlyargcount,
        code.co_flags,
        tuple(
            _code_contract(value) if isinstance(value, CodeType) else value
            for value in code.co_consts
        ),
    )


def native_provider(dense, varlen) -> bool:
    dense, varlen = _unwrap_local(dense), _unwrap_local(varlen)
    if (
        type(dense) is not FunctionType
        or type(varlen) is not FunctionType
        or getattr(dense, "__module__", None) != "flash_attn.flash_attn_interface"
        or getattr(dense, "__name__", None) != "flash_attn_func"
        or getattr(varlen, "__module__", None) != dense.__module__
        or getattr(varlen, "__name__", None) != "flash_attn_varlen_func"
    ):
        return False
    backend = dense.__globals__.get("flash_attn_musa")
    if backend is None or backend is not varlen.__globals__.get("flash_attn_musa"):
        return False
    for name in ("dense_fwd", "dense_bwd", "varlen_fwd", "varlen_bwd"):
        function = getattr(backend, name, None)
        if type(function) is not FunctionType or function.__globals__ is not vars(
            backend
        ):
            return False
    path = Path(getattr(backend, "__file__", ""))
    if not path.is_file():
        return False
    source = path.read_bytes()
    # Compare the runtime backend bodies with the file's compiled code to
    # reject same-module monkeypatches without executing or importing it.
    module_code = compile(source, str(path), "exec", dont_inherit=True)
    codes = {
        code.co_name: code
        for code in module_code.co_consts
        if isinstance(code, CodeType)
    }
    return all(
        name in codes
        and _code_contract(getattr(backend, name).__code__)
        == _code_contract(codes[name])
        for name in ("dense_fwd", "dense_bwd", "varlen_fwd", "varlen_bwd")
    )


def replace_dense(dense: Any, varlen: Any) -> Any:
    import torch
    import torch.nn.functional as functional

    @functools.wraps(dense)
    def flash_attn_func(
        q,
        k,
        v,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        softcap=0.0,
        alibi_slopes=None,
        deterministic=False,
        return_attn_probs=False,
    ):
        options = dict(
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            deterministic=deterministic,
            return_attn_probs=return_attn_probs,
        )
        if (
            type(causal) is not bool
            or type(deterministic) is not bool
            or type(return_attn_probs) is not bool
            or type(dropout_p) not in (int, float)
            or type(softcap) not in (int, float)
            or (softmax_scale is not None and type(softmax_scale) not in (int, float))
            or (
                window_size is not None
                and (
                    type(window_size) is not tuple
                    or len(window_size) != 2
                    or any(type(bound) is not int for bound in window_size)
                )
            )
        ):
            return dense(q, k, v, **options)
        plain = (torch.Tensor, torch.nn.Parameter)
        if (
            any(
                type(t) not in plain
                or t.layout != torch.strided
                or t.is_nested
                or t.ndim != 4
                for t in (q, k, v)
            )
            or q.device.type != "musa"
            or k.device != q.device
            or v.device != q.device
            or q.dtype not in (torch.float16, torch.bfloat16)
            or k.dtype != q.dtype
            or v.dtype != q.dtype
            or not all(t.numel() for t in (q, k, v))
            or q.shape[0] != k.shape[0]
            or k.shape != v.shape
            or q.shape[-1] != k.shape[-1]
            or q.shape[-2] % k.shape[-2]
            or q.shape[-1] not in (4, 8, 12, 16, 32, 48, 64, 128)
            # Equal-length square calls keep the native kernel only for
            # muDNN-supported widths: the vendor dense workspace validation
            # accepts head dims that are multiples of 8 (verified 8..128 on
            # flash-attn 2.8.3.post4 / muDNN v3500) and rejects 4 and 12 in
            # both MHA and GQA shapes. Narrower equal-length heads route
            # through the same pad-to-64 normalization as unequal calls.
            or (q.shape[1] == k.shape[1] and q.shape[-1] % 8 == 0)
            or q.shape[0] * max(q.shape[1], k.shape[1]) >= 2**31
            or dropout_p != 0.0
            or softcap != 0.0
            or alibi_slopes is not None
            or window_size not in ((-1, -1), None)
            or return_attn_probs
        ):
            return dense(q, k, v, **options)
        # The audited native provider and these metadata-only layout transforms
        # support capture after warmup, including backward. Keep the same route
        # during capture so unequal inputs do not revert to the rejecting dense
        # entry point. Do not probe kernels or change backend policy in the graph.
        batch, q_len, heads, width = q.shape
        k_len, kv_heads = k.shape[1:3]
        scale = width**-0.5 if softmax_scale is None else softmax_scale
        padded_width = max(64, width)
        if width < 64:
            q, k, v = (functional.pad(t, (0, 64 - width)) for t in (q, k, v))
        if not causal or q_len == 1:
            # One bottom-right causal query sees every key. The noncausal
            # varlen route avoids materializing k_len dummy queries for decode.
            cq = torch.arange(batch + 1, device=q.device, dtype=torch.int32) * q_len
            ck = torch.arange(batch + 1, device=q.device, dtype=torch.int32) * k_len
            output = varlen(
                q.reshape(batch * q_len, heads, padded_width).contiguous(),
                k.reshape(batch * k_len, kv_heads, padded_width).contiguous(),
                v.reshape(batch * k_len, kv_heads, padded_width).contiguous(),
                cq,
                ck,
                q_len,
                k_len,
                dropout_p=0.0,
                softmax_scale=scale,
                causal=False,
                window_size=window_size,
                softcap=softcap,
                alibi_slopes=alibi_slopes,
                deterministic=deterministic,
                return_attn_probs=False,
            ).reshape(batch, q_len, heads, padded_width)
        else:
            # Align Q to K: dummy leading queries are discarded, or fully
            # masked leading queries are omitted and restored as zero outputs.
            aligned = (
                functional.pad(q, (0, 0, 0, 0, k_len - q_len, 0))
                if q_len < k_len
                else q[:, q_len - k_len :].contiguous()
            )
            output = dense(
                aligned,
                k,
                v,
                dropout_p=0.0,
                softmax_scale=scale,
                causal=True,
                window_size=window_size,
                softcap=softcap,
                alibi_slopes=alibi_slopes,
                deterministic=deterministic,
                return_attn_probs=False,
            )
            output = (
                output[:, k_len - q_len :]
                if q_len < k_len
                else functional.pad(output, (0, 0, 0, 0, q_len - k_len, 0))
            )
        return output[..., :width].contiguous()

    return flash_attn_func


def replace_imports(original: Any) -> Any:
    import torch

    if not hasattr(torch, "musa") or torch.version.cuda is not None:
        return None

    @functools.wraps(original)
    def load(implementation, attention_wrapper=None, allow_all_kernels=False):
        result = original(
            implementation, attention_wrapper, allow_all_kernels=allow_all_kernels
        )
        if implementation != "flash_attention_2" or attention_wrapper is not None:
            return result
        if type(result) is not tuple or len(result) != 5:
            return result
        dense, varlen, kv, pad, unpad = result
        if not native_provider(dense, varlen):
            return result
        return replace_dense(dense, varlen), varlen, kv, pad, unpad

    return load


def _feature_options(dropout, scale, causal, window, cap, alibi, deterministic, aux):
    return (
        type(dropout) in (int, float)
        and dropout == 0
        and (scale is None or (type(scale) in (int, float) and math.isfinite(scale)))
        and type(causal) is bool
        and type(window) is tuple
        and len(window) == 2
        and all(type(bound) is int and -1 <= bound < 2**31 for bound in window)
        and type(cap) in (int, float)
        and math.isfinite(cap)
        and cap >= 0
        and alibi is None
        and type(deterministic) is bool
        and aux is False
    )


def _feature_tensors(torch, q, k, v, rank):
    plain = (torch.Tensor, torch.nn.Parameter)
    return (
        all(
            type(t) in plain
            and t.layout == torch.strided
            and not t.is_nested
            and t.ndim == rank
            and 0 < t.numel() < 2**31
            for t in (q, k, v)
        )
        and q.device.type == "musa"
        and q.device == k.device == v.device
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.dtype == k.dtype == v.dtype
        and k.shape == v.shape
        and q.shape[-1] == k.shape[-1]
        and 1 <= q.shape[-1] <= 256
        and q.shape[-2] % k.shape[-2] == 0
        and (rank == 3 or q.shape[0] == k.shape[0])
    )


def replace_feature_dense(original, apply):
    import torch

    @functools.wraps(original)
    def flash_attn_func(
        q,
        k,
        v,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        softcap=0.0,
        alibi_slopes=None,
        deterministic=False,
        return_attn_probs=False,
    ):
        options = dict(
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            deterministic=deterministic,
            return_attn_probs=return_attn_probs,
        )
        window = (-1, -1) if window_size is None else window_size
        if (
            not _feature_options(
                dropout_p,
                softmax_scale,
                causal,
                window,
                softcap,
                alibi_slopes,
                deterministic,
                return_attn_probs,
            )
            or not _feature_tensors(torch, q, k, v, 4)
            or (softcap == 0 and window == (-1, -1))
        ):
            return original(q, k, v, **options)
        batch, nq, heads, width = q.shape
        nk, kv_heads = k.shape[1:3]
        cq = torch.arange(batch + 1, device=q.device, dtype=torch.int32) * nq
        ck = torch.arange(batch + 1, device=q.device, dtype=torch.int32) * nk
        return apply(
            q.reshape(batch * nq, heads, width),
            k.reshape(batch * nk, kv_heads, width),
            v.reshape(batch * nk, kv_heads, width),
            cq,
            ck,
            nq,
            nk,
            width**-0.5 if softmax_scale is None else softmax_scale,
            softcap,
            causal,
            *window,
        ).reshape(batch, nq, heads, width)

    return flash_attn_func


def replace_feature_varlen(original, apply):
    import torch

    @functools.wraps(original)
    def flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        softcap=0.0,
        alibi_slopes=None,
        deterministic=False,
        return_attn_probs=False,
        block_table=None,
    ):
        options = dict(
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            deterministic=deterministic,
            return_attn_probs=return_attn_probs,
            block_table=block_table,
        )
        window = (-1, -1) if window_size is None else window_size
        plain = (torch.Tensor, torch.nn.Parameter)
        if (
            not _feature_options(
                dropout_p,
                softmax_scale,
                causal,
                window,
                softcap,
                alibi_slopes,
                deterministic,
                return_attn_probs,
            )
            or not _feature_tensors(torch, q, k, v, 3)
            or block_table is not None
            or not all(
                type(c) in plain
                and c.layout == torch.strided
                and not c.is_nested
                and c.ndim == 1
                and c.dtype == torch.int32
                and c.device == q.device
                and c.is_contiguous()
                and c.numel() >= 2
                for c in (cu_seqlens_q, cu_seqlens_k)
            )
            or cu_seqlens_q.shape != cu_seqlens_k.shape
            or not all(
                type(n) is int and 0 < n < 2**31 for n in (max_seqlen_q, max_seqlen_k)
            )
            or (not causal and softcap == 0 and window == (-1, -1))
        ):
            return original(
                q,
                k,
                v,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                **options,
            )
        # Native FA2's packed contract requires valid cumulative offsets and
        # maximum lengths. Selection reads only metadata, never offsets on CPU.
        return apply(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale,
            softcap,
            causal,
            *window,
        )

    return flash_attn_varlen_func


def replace_feature_imports(original):
    import torch

    if (
        not hasattr(torch, "musa")
        or torch.version.cuda is not None
        or torch.version.hip is not None
        or find_spec("triton") is None
    ):
        return None
    from triton.backends import backends

    if "mtgpu" not in backends:
        return None
    from ...backends.flash_attention import TiledFlash

    @functools.wraps(original)
    def load(implementation, attention_wrapper=None, allow_all_kernels=False):
        result = original(
            implementation, attention_wrapper, allow_all_kernels=allow_all_kernels
        )
        if (
            implementation != "flash_attention_2"
            or attention_wrapper is not None
            or type(result) is not tuple
            or len(result) != 5
        ):
            return result
        dense, varlen, kv, pad, unpad = result
        if not native_provider(dense, varlen):
            return result
        return (
            replace_feature_dense(dense, TiledFlash.apply),
            replace_feature_varlen(varlen, TiledFlash.apply),
            kv,
            pad,
            unpad,
        )

    return load


PATCHES = (
    AttrPatch(
        id="transformers.flash-attention.fa2-dense-unequal.musa",
        target="transformers.modeling_flash_attention_utils:_lazy_imports",
        replace=replace_imports,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "flash-attn >=2.8.3,<2.9",
        ),
        rationale="The audited FA2 providers reject unequal dense Q/K, including one-token generation. 2.8.3.post2 adds a native bottom-right mask for head dims that are multiples of 8: on 2.8.3.post4 unequal h=64 dense succeeds through that route while narrower widths still fail from the muDNN layer (RuntimeError 'RunFlash MUDNN failed' after 'Validate bhsd dense dim' in GetFlashFwdWorkspaceSizeV2). Equal-length square-causal calls are rejected at the same checkpoint for heads that are not multiples of 8 (4 and 12; MHA and GQA alike), so HF 5.17 tiny-config prefill (aria d=4, longcat d=12) hits the same boundary without attention_mask varlen packing. This route pads narrow heads to 64.",
        strategy="Keep native flash kernels: noncausal and single-query causal use true packed noncausal FA2; other causal calls align only Q to equal K length and restore bottom-right zero rows. Preserve original scale when padding narrow heads; multi-query causal Q<K adds dummy queries and can approach K-squared work. Use the same route during warmed-up native graph capture. Equal lengths delegate when the vendor kernel supports the width (multiples of 8) and route through the same padding for narrower heads; unsupported features, other devices/providers and all remaining loader slots delegate unchanged; no kernel-error retry.",
        upstream="HF v5.16.1-v5.19.0 loader calling/return contract audited with the existing FA2 bridge. Vendor flash-attn 2.8.3.post4: unequal h=64 dense succeeds through the native bottom-right mask while narrow-width, softcap and window calls still raise, matching the audited post2/post1 defect surface. Equal-length square-causal width sweep on 2026-12-03 (S5000, muDNN v3500): 8/16/32/64/128 pass, 4 and 12 raise the muDNN validation error in MHA and GQA shapes; padding those widths to 64 reproduces native output bit-exactly at a supported width (d=16) and fp32-eager tolerances with correct gradients at 4/12. native_provider accepts the vendor backend only when its four dense/varlen functions match the file's compiled code.",
        remove_when="Remove when native FA2 serves unequal dense Q/K for every width this route accepts (post4 still rejects narrow widths from the muDNN layer; multiples of 8 already pass natively, including equal-length square calls) with bottom-right causal values/gradients, GQA, narrow-head scale and generation parity; separately validate softcap/window/auxiliary and capture capabilities.",
    ),
    AttrPatch(
        id="transformers.flash-attention.fa2-features.musa",
        target="transformers.modeling_flash_attention_utils:_lazy_imports",
        replace=replace_feature_imports,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "flash-attn >=2.8.3,<2.9",
            "triton_musa >=3.2,<3.3",
        ),
        rationale="The audited MUSA FA2 provider rejects softcap/window and unequal packed causal; MATE backward does not implement these contracts correctly on this build.",
        strategy="Use local tiled online-softmax forward and deterministic non-atomic GQA backward for dense softcap/window or packed causal/softcap/window. Preserve bottom-right masking, scale, dtype and gradients; unsupported options and unknown providers delegate before execution, with no retry. No full attention matrix or CPU offsets transfer.",
        upstream="HF v5.16.1-v5.19 loader contract and vendor FA2 2.8.3.post4 signatures audited with the dense unequal patch; post4 still rejects dense softcap/window with live NotImplementedError. The tiled Triton kernel is validated on the Torch/MUSA 2.9.0 line with the MTGPU Triton 3.2.0 compiler; bounds exclude unverified later compiler/provider builds.",
        remove_when="Retire after native MUSA FA2 provides validated softcap/window and unequal packed causal forward/backward, deterministic GQA, checkpoint and capture behavior.",
    ),
)
