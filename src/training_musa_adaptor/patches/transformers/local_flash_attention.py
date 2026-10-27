"""A bounded FA2 calling convention for the installed MATE MUSA kernels.

This serves ordinary dense/true-packed attention and, on the ``<=5.18`` line,
the ``paged|flash_attention_2`` read/write-index path. It does not provide a
fused KV-cache update kernel, relabel FA3, or register a remote kernel.
Explicit feature arguments remain visible to HF's signature introspection:
unsupported dropout/sinks/auxiliary outputs are rejected before execution.

Line boundary: 5.19.0 deletes ``split_attention_implementation`` and the
``paged|`` implementation prefix; paged FA2 now runs through
``flash_attention_forward(cache=PagedAttentionCache)`` and the loader's
``flash_attn_with_kvcache`` slot, which MATE does not provide. The bridge keeps
advertising ``None`` there, so paged FA2 stays unsupported on 5.19.0 instead of
being claimed.
"""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch
from ..._engine.compat import module_source_contains

# HF targets/callers match v5.16.1; public Torch operations and unchanged
# DeepSpeed partitioner re-audited on the 2.9.0.post1 image. <2.9.1 remains
# a conservative review boundary; see IMAGE_VERSION_GATE_AUDIT_2026-10-19.md.


def _validate(q, k, v, *, packed, dropout_p, return_attn_probs, s_aux, paged=False):
    import torch

    if dropout_p != 0:
        raise NotImplementedError(
            "Local MUSA FA2 bridge: MATE does not support dropout_p != 0"
        )
    if return_attn_probs or s_aux is not None:
        raise NotImplementedError(
            "Local MUSA FA2 bridge: attention probabilities/sinks are not verified"
        )
    rank = 3 if packed else 4
    tensors = (q, k, v)
    if any(type(t) not in (torch.Tensor, torch.nn.Parameter) for t in tensors):
        raise NotImplementedError("Local MUSA FA2 bridge requires plain tensors")
    if any(t.device != q.device or t.device.type != "musa" for t in tensors):
        raise NotImplementedError("Local MUSA FA2 bridge requires one MUSA device")
    if q.dtype not in (torch.float16, torch.bfloat16) or any(
        t.dtype != q.dtype for t in tensors
    ):
        raise NotImplementedError(
            "Local MUSA FA2 bridge requires matching fp16/bf16 tensors"
        )
    if any(t.ndim != rank or t.numel() == 0 for t in tensors):
        raise NotImplementedError(
            "Local MUSA FA2 bridge requires nonempty dense/packed tensors"
        )
    if q.shape[-1] not in (4, 8, 12, 16, 32, 48, 64, 128) or any(
        t.shape[-1] != q.shape[-1] for t in tensors
    ):
        raise NotImplementedError(
            "Local MUSA FA2 bridge: equal head widths 4/8/12/16/32/48/64/128 only"
        )
    if k.shape != v.shape or q.shape[-2] % k.shape[-2]:
        raise ValueError(
            "Local MUSA FA2 bridge requires matching K/V and integral GQA groups"
        )
    if not packed and q.shape[0] != k.shape[0]:
        raise ValueError("Local MUSA FA2 bridge requires matching batch sizes")
    if paged and q.shape[-1] not in (64, 128):
        raise NotImplementedError("Local paged FA2 requires head width 64 or 128")
    musa = getattr(torch, "musa", None)
    if (
        musa is not None
        and musa.is_current_stream_capturing()
        and not (paged and not torch.is_grad_enabled())
    ):
        raise NotImplementedError(
            "Local MUSA FA2 bridge is validated for eager execution only"
        )


def _run_mate(fn, q, k, v, *, softmax_scale, **kwargs):
    width = q.shape[-1]
    # MATE's backward for narrow heads is evaluated at the same 64-wide
    # contract as the native flash repair. Preserve the original QK scale.
    if softmax_scale is None:
        softmax_scale = width**-0.5
    if width < 64:
        import torch.nn.functional as F

        q, k, v = (F.pad(t, (0, 64 - width)) for t in (q, k, v))
    from ...ops.attention import (
        _mate_explicit_backends,
        mate_dense_needs_varlen,
        run_mate_dense_as_varlen,
    )

    # MATE 0.2.8 "auto" may select MUBIN kernels whose pinned download 404s.
    kwargs.update(_mate_explicit_backends())
    if mate_dense_needs_varlen(q, k, v):
        result = run_mate_dense_as_varlen(
            fn, q, k, v, softmax_scale=softmax_scale, **kwargs
        )
    else:
        result = fn(q, k, v, softmax_scale=softmax_scale, **kwargs)
    if result.requires_grad:
        # Reductions can deliver a zero-stride gradient; MATE's backward
        # requires a contiguous feature dimension. Preserve gradient values.
        result.register_hook(lambda grad: grad.contiguous())
    return result[..., :width].contiguous() if width < 64 else result


def replace_local_fa2_imports(original: Any) -> Any:
    import importlib

    import torch

    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available() or torch.version.cuda is not None:
        return None
    namespace = original.__globals__
    pad, unpad = namespace["_pad_input"], namespace["_unpad_input"]

    @functools.wraps(original)
    def load(implementation, attention_wrapper=None, allow_all_kernels=False):
        paged = implementation == "paged|flash_attention_2"
        if paged and attention_wrapper is not None:
            from transformers.integrations.flash_paged import paged_attention_forward

            if attention_wrapper is not paged_attention_forward:
                return original(
                    implementation,
                    attention_wrapper,
                    allow_all_kernels=allow_all_kernels,
                )
        elif not paged and (
            implementation != "flash_attention_2" or attention_wrapper is not None
        ):
            return original(
                implementation, attention_wrapper, allow_all_kernels=allow_all_kernels
            )
        # Complete ordinary FA2 implementations keep their entire native tuple.
        # Only the audited RC5 paged wrapper needs MATE; the older incomplete
        # mate-flash-attention shim also needs the local implementation.
        # Broken dependencies/ABI imports propagate; no execution retry.
        complete = native_shim = False
        try:
            package = importlib.import_module("flash_attn")
        except ModuleNotFoundError as exc:
            if exc.name != "flash_attn":
                raise
        else:
            complete = all(
                callable(getattr(package, name, None))
                for name in (
                    "flash_attn_func",
                    "flash_attn_varlen_func",
                    "flash_attn_with_kvcache",
                )
            )
            native_shim = (
                module_source_contains(
                    "flash_attn.backends.musa",
                    "_MAX_MUSA_DIM = 192",
                    'dense_bwd_op = _resolve_extension_op("dense_bwd")',
                )
                is True
            )
            if complete and (not native_shim or not paged):
                return original(
                    implementation,
                    attention_wrapper,
                    allow_all_kernels=allow_all_kernels,
                )
        native = (
            original(
                implementation, attention_wrapper, allow_all_kernels=allow_all_kernels
            )
            if complete and native_shim
            else None
        )
        from mate import flash_attn_varlen_func

        def dense(
            q,
            k,
            v,
            dropout_p=0.0,
            softmax_scale=None,
            causal=False,
            window_size=(-1, -1),
            softcap=0.0,
            deterministic=False,
            return_attn_probs=False,
            s_aux=None,
        ):
            if q.device.type != "musa":
                return original(
                    implementation,
                    attention_wrapper,
                    allow_all_kernels=allow_all_kernels,
                )[0](
                    q,
                    k,
                    v,
                    dropout_p=dropout_p,
                    softmax_scale=softmax_scale,
                    causal=causal,
                    window_size=window_size,
                    softcap=softcap,
                    deterministic=deterministic,
                    return_attn_probs=return_attn_probs,
                    **({"s_aux": s_aux} if s_aux is not None else {}),
                )
            if native is not None and (
                q.shape[-1] not in (4, 8, 12, 16, 32, 48, 64, 128)
                or dropout_p != 0
                or return_attn_probs
                or s_aux is not None
            ):
                return native[0](
                    q,
                    k,
                    v,
                    dropout_p=dropout_p,
                    softmax_scale=softmax_scale,
                    causal=causal,
                    window_size=window_size,
                    softcap=softcap,
                    deterministic=deterministic,
                    return_attn_probs=return_attn_probs,
                    **({"s_aux": s_aux} if s_aux is not None else {}),
                )
            _validate(
                q,
                k,
                v,
                packed=False,
                dropout_p=dropout_p,
                return_attn_probs=return_attn_probs,
                s_aux=s_aux,
            )
            return _run_mate(
                flash_attn_varlen_func,
                q,
                k,
                v,
                softmax_scale=softmax_scale,
                causal=causal,
                window_size=window_size,
                softcap=softcap,
                deterministic=deterministic
                or torch.are_deterministic_algorithms_enabled(),
            )

        def varlen(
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
            deterministic=False,
            return_attn_probs=False,
            s_aux=None,
        ):
            if q.device.type != "musa":
                return original(
                    implementation,
                    attention_wrapper,
                    allow_all_kernels=allow_all_kernels,
                )[1](
                    q,
                    k,
                    v,
                    cu_seqlens_q,
                    cu_seqlens_k,
                    max_seqlen_q,
                    max_seqlen_k,
                    dropout_p=dropout_p,
                    softmax_scale=softmax_scale,
                    causal=causal,
                    window_size=window_size,
                    softcap=softcap,
                    deterministic=deterministic,
                    return_attn_probs=return_attn_probs,
                    **({"s_aux": s_aux} if s_aux is not None else {}),
                )
            if native is not None and (
                q.shape[-1] not in (4, 8, 12, 16, 32, 48, 64, 128)
                or dropout_p != 0
                or return_attn_probs
                or s_aux is not None
            ):
                return native[1](
                    q,
                    k,
                    v,
                    cu_seqlens_q,
                    cu_seqlens_k,
                    max_seqlen_q,
                    max_seqlen_k,
                    dropout_p=dropout_p,
                    softmax_scale=softmax_scale,
                    causal=causal,
                    window_size=window_size,
                    softcap=softcap,
                    deterministic=deterministic,
                    return_attn_probs=return_attn_probs,
                    **({"s_aux": s_aux} if s_aux is not None else {}),
                )
            _validate(
                q,
                k,
                v,
                packed=True,
                dropout_p=dropout_p,
                return_attn_probs=return_attn_probs,
                s_aux=s_aux,
                paged=paged,
            )
            for offsets in (cu_seqlens_q, cu_seqlens_k):
                if (
                    type(offsets) is not torch.Tensor
                    or offsets.ndim != 1
                    or offsets.dtype != torch.int32
                    or offsets.device != q.device
                ):
                    raise ValueError(
                        "Local MUSA FA2 bridge requires 1-D int32 MUSA cu_seqlens"
                    )
            if cu_seqlens_q.numel() != cu_seqlens_k.numel() or cu_seqlens_q.numel() < 2:
                raise ValueError(
                    "Local MUSA FA2 bridge requires matching cu_seqlens batch sizes"
                )
            if paged and (
                window_size != (-1, -1)
                or softcap != 0.0
                or type(max_seqlen_q) is not int
                or type(max_seqlen_k) is not int
            ):
                raise NotImplementedError(
                    "Local paged FA2 requires full attention, no softcap and Python maximum lengths"
                )
            same_max = max_seqlen_q is max_seqlen_k
            # HF's position-id path supplies scalar tensors. MATE's JIT
            # launch parameters require Python integers; one sync per unique
            # scalar is necessary, never a scan or copy of training tensors.
            max_q = int(max_seqlen_q)
            max_k = max_q if same_max else int(max_seqlen_k)
            if max_q <= 0 or max_k <= 0:
                raise NotImplementedError(
                    "Local MUSA FA2 bridge requires positive maximum lengths"
                )
            return _run_mate(
                flash_attn_varlen_func,
                q,
                k,
                v,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_q,
                max_seqlen_k=max_k,
                softmax_scale=softmax_scale,
                causal=causal,
                window_size=window_size,
                softcap=softcap,
                deterministic=deterministic
                or torch.are_deterministic_algorithms_enabled(),
            )

        return dense, varlen, None, pad, unpad

    return load


PATCHES: tuple[AttrPatch, ...] = (
    AttrPatch(
        id="transformers.flash-attention.fa2-local-mate",
        target="transformers.modeling_flash_attention_utils:_lazy_imports",
        replace=replace_local_fa2_imports,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
            "mate >=0.2.4,<0.2.9,!=0.2.7",
        ),
        rationale="The installed mate-flash-attention shim shadows flash_attn, lacks dense FA2 and passes an incompatible keyword; the Hub FA2 repository has no MUSA build.",
        strategy="Serve ordinary explicit FA2 dense/true-packed calls with local MATE, HF padding and explicit feature validation; preserve original scale for narrow-head padding, reject nonzero dropout/sinks, and on <=5.18 serve the standard paged FA2 read/write-index wrapper for full-attention head64/128 with Python lengths and prewarmed no-grad graph capture. Advertise no fused KV updater (5.19.0 replaces that deprecated wrapper with the kvcache slot, which stays None), keep FA3/custom wrappers/repositories and automatic implementation selection upstream, and never retry kernel errors.",
        upstream='Transformers v5.15.1/v5.16.0/v5.16.1/v5.17.0/v5.18.0/v5.19.0 modeling_flash_attention_utils loader, kwargs processor and forward: 5.17.0 restructures the branch order, 5.19.0 drops split_attention_implementation/paged| and moves paged FA2 to the flash_attn_with_kvcache slot; the audited kwargs names and the five-element return are unchanged. Installed MATE 0.2.3 (0.2.6 was the device-verified wheel) exposes the same varlen kwargs the bridge passes; the runtime probe still decides; see local-kernel assessment. MATE 0.2.8 keeps those varlen kwargs and adds backend/bwd_backend, passed explicitly as mutlass/tilelang because "auto" can select MUBIN kernels whose pinned download 404s; flash-attn 2.8.3.post2 still carries the RC5 shim fingerprint, so paged FA2 keeps the MATE path (device paged replay/generation pass).',
        remove_when="Remove when a compatible local FA2 package or MUSA Hub build provides the complete required contract; rerun output/gradient, padding, packed, dropout rejection, checkpoint and model tests with the bridge disabled.",
    ),
)


def prefer_local_fa3(original: Any) -> Any:
    """Admit the verified MATE-backed FA3 API for sink-attention models."""
    import torch

    from ..._engine.compat import module_source_contains

    musa = getattr(torch, "musa", None)
    if (
        musa is None
        or not musa.is_available()
        or torch.version.cuda is not None
        or type(original) is not list
        or not original
        or original[0] != "kernels-community/vllm-flash-attn3"
        or "flash_attention_3" in original
    ):
        return None
    if (
        module_source_contains(
            "flash_attn_3.interface",
            "from mate.mha_interface import (",
            "learnable_sink=resolved_sink",
        )
        is not True
    ):
        return None
    # Original model policy still decides whether a request is auto-corrected.
    # Explicit Hub/FA4 entries remain present and are never replaced at load time.
    return ["flash_attention_3", *original]


_LOCAL_FA3_GATES = (
    "transformers >=5.16.1,<5.20",
    "torch >=2.7.1,<2.9.1,!=2.8.*",
    "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
    "mate >=0.2.3,<0.3",
    "flash-attn-3 >=0.2.3,<0.3",
)

PATCHES += (
    AttrPatch(
        id="transformers.granite-swa.local-fa3-compatibility",
        target="transformers.models.granite_swa.modeling_granite_swa:GraniteSWAPreTrainedModel._compatible_flash_implementations",
        replace=prefer_local_fa3,
        version_gates=_LOCAL_FA3_GATES,
        rationale="Granite SWA lists only Hub FA3 and FA4 for attention sinks, even though the verified local MATE-backed FA3 implements its BF16 sink/window calls.",
        strategy="On the audited MUSA-only stack, prepend local flash_attention_3 to a fresh compatibility list. Preserve explicit Hub/FA4 choices and upstream validation/auto-correction; do not substitute after failures. Full training also uses the separately selectable MATE sink-gradient repair.",
        upstream="Granite SWA compatibility list, attention.forward and PreTrainedModel._check_and_adjust_attn_implementation audited at HF v5.15.1/v5.16.0/v5.16.1/v5.17.0/v5.18.0/v5.19.0 (5.18.0 appends aiter-flash-attn to the list, which the captured-list prepend keeps); local FA3 0.2.3-0.2.6+musa source calls MATE and carries the audited interface markers. See TRANSFORMERS_MUSA_LOCAL_FA3_MODELS_2026-10-10.md.",
        remove_when="Remove when upstream lists the equivalent local FA3 provider on MUSA and original continuation plus sink/window training tests pass without the patch.",
    ),
    AttrPatch(
        id="transformers.granitemoe-swa.local-fa3-compatibility",
        target="transformers.models.granitemoe_swa.modeling_granitemoe_swa:GraniteMoeSWAPreTrainedModel._compatible_flash_implementations",
        replace=prefer_local_fa3,
        version_gates=_LOCAL_FA3_GATES,
        rationale="GraniteMoE SWA excludes the verified local MATE-backed FA3 and routes nominal FA2/FA3 requests to a Hub build unavailable on MUSA.",
        strategy="Prepend the source-verified local FA3 provider on the exact MUSA stack, preserving the original list, explicit repository/FA4 requests and all loader errors. Full training retains the independent MATE sink-gradient patch.",
        upstream="GraniteMoE SWA compatibility list and sink/sliding-window call contract audited in HF v5.15.1/v5.16.0/v5.16.1/v5.17.0/v5.18.0/v5.19.0 (5.18.0 list extension inherited); exact device-tested runtime only.",
        remove_when="Remove when upstream admits local FA3 on MUSA and continuation plus MoE sink-training regressions pass without this list repair.",
    ),
    AttrPatch(
        id="transformers.gpt-oss.local-fa3-compatibility",
        target="transformers.models.gpt_oss.modeling_gpt_oss:GptOssPreTrainedModel._compatible_flash_implementations",
        replace=prefer_local_fa3,
        version_gates=_LOCAL_FA3_GATES,
        rationale="GPT-OSS selects Hub FA3 despite the verified local MATE-backed FA3 exposing its sink-attention API on MUSA.",
        strategy="Add local FA3 as the first compatible implementation on the exact MUSA stack; retain the existing Hub/FA4/Metal entries and their explicit selection. Do not alter masks, sink values, trust checks or retry backend failures. Training uses the independent MATE sink-gradient patch.",
        upstream="GPT-OSS compatibility list, attention.forward and HF auto-correction audited at v5.15.1/v5.16.0/v5.16.1/v5.17.0/v5.18.0/v5.19.0 (5.18.0 list extension inherited); local provider source and BF16 device validation recorded separately.",
        remove_when="Remove when GPT-OSS's upstream MUSA compatibility list accepts this local FA3 provider and original generation and sink-training checks pass without the patch.",
    ),
)
