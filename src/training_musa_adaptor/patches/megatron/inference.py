"""Paged KV writes and causal prefill for Core's dynamic inference context."""

from __future__ import annotations

import functools

from ..._engine import AttrPatch, compat

__all__ = ["PATCHES"]


def _paged_kv_append(original):
    import inspect

    if len(inspect.signature(original).parameters) != 8:
        return None
    from megatron.core.inference.contexts import fused_kv_append_kernel as ops

    if not ops.HAVE_TRITON:
        return None

    @functools.wraps(original)
    def append(
        layer_number,
        key,
        value,
        memory_buffer,
        padded_active_token_count,
        token_to_block_idx,
        token_to_local_position_within_kv_block,
        dummy_block_idx,
    ):
        if key.device.type != "musa":
            return original(
                layer_number,
                key,
                value,
                memory_buffer,
                padded_active_token_count,
                token_to_block_idx,
                token_to_local_position_within_kv_block,
                dummy_block_idx,
            )
        if not (value.device == memory_buffer.device == key.device):
            raise ValueError("KV tensors must share a device")
        if not (key.size(1) == value.size(1) == 1):
            raise ValueError("Expected one sequence element per token")
        n_tokens = padded_active_token_count
        if n_tokens == 0:
            return
        if not (
            token_to_block_idx.device
            == token_to_local_position_within_kv_block.device
            == key.device
        ):
            raise ValueError("KV cache indices must share the key device")
        key = key[:n_tokens, 0]
        value = value[:n_tokens, 0]
        key_cache = memory_buffer[0, layer_number]
        value_cache = memory_buffer[1, layer_number]
        blocks = token_to_block_idx[:n_tokens].contiguous()
        positions = token_to_local_position_within_kv_block[:n_tokens].contiguous()
        if not (key.ndim == 3 and key.shape == value.shape):
            raise ValueError("KV tensors must be 3D with matching shapes")
        if not (
            n_tokens > 0
            and key.size(0) == blocks.numel() == positions.numel() == n_tokens
        ):
            raise ValueError("KV active token count must match slice lengths")
        _, heads, width = key.shape
        if not (key_cache.ndim == 4 and key_cache.shape[-2:] == (heads, width)):
            raise ValueError("KV cache shape must match (num_heads, head_dim)")
        ops._append_kv_cache_kernel[n_tokens, heads](
            key,
            value,
            key_cache,
            value_cache,
            blocks,
            positions,
            *key.stride(),
            *value.stride(),
            *key_cache.stride(),
            n_tokens=n_tokens,
            num_heads=heads,
            H_DIM=width,
            dummy_block_idx=dummy_block_idx,
            BLOCK_SIZE_H=ops.triton.next_power_of_2(width),
        )

    return append


def _paged_buffers(q, k, v, table, widths):
    import torch

    return (
        q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.device == k.device == v.device == table.device
        and table.ndim == 2
        and table.dtype == torch.int32
        and table.size(0) > 0
        and table.size(1) > 0
        and k.ndim == 4
        and k.shape == v.shape
        and k.size(1) == 256
        and k.size(2) > 0
        and q.size(-2) > 0
        and q.size(-2) % k.size(2) == 0
        and q.size(-1) == k.size(-1)
        and q.size(-1) in widths
    )


def _paged_window(window):
    return (
        isinstance(window, (tuple, list))
        and len(window) == 2
        and window[0] >= -1
        and window[1] in (-1, 0)
    )


def _mate_paged(
    q, k, v, cu_q, key_lengths, max_q, max_k, table, scale, window, need_lse, check_tail
):
    import torch
    from mate.mha_interface import flash_attn_varlen_func

    # The query allocation may have an inactive tail beyond the last offset.
    result = flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_q,
        seqused_k=key_lengths,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        page_table=table,
        softmax_scale=scale,
        causal=True,
        window_size=window,
        backend="mutlass",
        out=torch.zeros_like(q),
        return_softmax_lse=need_lse,
    )
    if check_tail and torch.musa.get_device_capability(q.device) == (3, 1):
        from ...ops.paged_attention import repair_nonfinite

        out, lse = result if need_lse else (result, None)
        repair_nonfinite(q, k, v, cu_q, key_lengths, table, out, lse, scale, window[0])
    return result


def _paged_prefill(original):
    if (
        original is None
        or compat.module_source_contains(
            "flash_attn.backends.musa", 'feature="paged KV cache block_table"'
        )
        is not True
    ):
        return None
    if (
        compat.module_source_contains(
            "mate.mha_interface",
            "page_table: Optional[torch.Tensor]",
            "seqused_k: Optional[torch.Tensor]",
        )
        is not True
    ):
        return None
    import torch

    from ...activation import ENGINE
    from ...ops.attention import NoCompatibleImplementation

    widths = (8, 16, 32, 64, 128)

    @functools.wraps(original)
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
        alibi_slopes=None,
        deterministic=False,
        return_attn_probs=False,
        block_table=None,
    ):
        paged_musa = block_table is not None and q.device.type == "musa"
        forced = None
        if paged_musa:
            selection = ENGINE.config.config.attention()
            if selection.policy == "upstream":
                return original(
                    q,
                    k,
                    v,
                    cu_seqlens_q,
                    cu_seqlens_k,
                    max_seqlen_q,
                    max_seqlen_k,
                    dropout_p,
                    softmax_scale,
                    causal,
                    window_size,
                    softcap,
                    alibi_slopes,
                    deterministic,
                    return_attn_probs,
                    block_table,
                )
            forced = (
                selection.implementations[0] if selection.policy == "force" else None
            )
        if (
            paged_musa
            and forced in (None, "mate")
            and (
                torch.is_inference_mode_enabled()
                or not (
                    q.requires_grad
                    or getattr(k, "requires_grad", False)
                    or getattr(v, "requires_grad", False)
                )
            )
            and q.ndim == 3
            and _paged_buffers(q, k, v, block_table, widths)
            and cu_seqlens_q is not None
            and cu_seqlens_k is not None
            and cu_seqlens_q.device == cu_seqlens_k.device == q.device
            and cu_seqlens_q.dtype == cu_seqlens_k.dtype == torch.int32
            and cu_seqlens_q.ndim == cu_seqlens_k.ndim == 1
            and cu_seqlens_q.numel() == cu_seqlens_k.numel() == block_table.shape[0] + 1
            and causal
            and _paged_window(window_size)
            and dropout_p == 0
            and softcap == 0
            and alibi_slopes is None
            and not deterministic
        ):
            lengths = cu_seqlens_k[1:] - cu_seqlens_k[:-1]
            value = _mate_paged(
                q,
                k,
                v,
                cu_seqlens_q,
                lengths,
                max_seqlen_q,
                max_seqlen_k,
                block_table,
                softmax_scale,
                window_size,
                return_attn_probs,
                check_tail=True,
            )
            if not return_attn_probs:
                return value
            out, lse = value
            # MUTLASS computes log-sum-exp only for actual queries. The vendor
            # FA2 zero-dropout route returns no S_dmask; Core consumes the LSE.
            tail = (
                torch.arange(q.size(0), device=q.device, dtype=torch.int32)
                >= cu_seqlens_q[-1]
            )
            return out, lse.masked_fill(tail[None, :], float("inf")).contiguous(), None
        if paged_musa and forced is not None:
            raise NoCompatibleImplementation(
                "megatron.inference.paged-prefill.mate",
                f"dtype={q.dtype}, shape={tuple(q.shape)}",
                [
                    (
                        forced,
                        "no paged kernel for the requested provider and call arguments",
                    )
                ],
            )
        return original(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            dropout_p,
            softmax_scale,
            causal,
            window_size,
            softcap,
            alibi_slopes,
            deterministic,
            return_attn_probs,
            block_table,
        )

    return varlen


def _paged_decode(original):
    import inspect

    import torch

    from ...activation import ENGINE
    from ...ops.attention import NoCompatibleImplementation

    if (
        not inspect.isfunction(original)
        or inspect.unwrap(original) is not original
        or original.__globals__.get("flash_attn_cuda", False) is not None
    ):
        return None

    @functools.wraps(original)
    def decode(
        q,
        k_cache,
        v_cache,
        k=None,
        v=None,
        rotary_cos=None,
        rotary_sin=None,
        cache_seqlens=None,
        cache_batch_idx=None,
        cache_leftpad=None,
        block_table=None,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        softcap=0.0,
        rotary_interleaved=True,
        alibi_slopes=None,
        num_splits=0,
        return_softmax_lse=False,
    ):
        paged = block_table is not None and q.device.type == "musa"
        forced = None
        if paged:
            selection = ENGINE.config.config.attention()
            if selection.policy == "upstream":
                return original(
                    q,
                    k_cache,
                    v_cache,
                    k,
                    v,
                    rotary_cos,
                    rotary_sin,
                    cache_seqlens,
                    cache_batch_idx,
                    cache_leftpad,
                    block_table,
                    softmax_scale,
                    causal,
                    window_size,
                    softcap,
                    rotary_interleaved,
                    alibi_slopes,
                    num_splits,
                    return_softmax_lse,
                )
            forced = (
                selection.implementations[0] if selection.policy == "force" else None
            )
        if (
            paged
            and forced in (None, "mate")
            and torch.is_inference_mode_enabled()
            and q.ndim == 4
            and q.size(0) > 0
            and q.size(1) > 0
            and _paged_buffers(q, k_cache, v_cache, block_table, (8, 16, 32, 64, 128))
            and k_cache.stride(-1) == v_cache.stride(-1) == 1
            and isinstance(cache_seqlens, torch.Tensor)
            and cache_seqlens.device == q.device
            and cache_seqlens.dtype == torch.int32
            and cache_seqlens.shape == (q.size(0),)
            and block_table.size(0) == q.size(0)
            and causal
            and _paged_window(window_size)
            and num_splits == 0
            and softcap == 0
            and all(
                value is None
                for value in (
                    k,
                    v,
                    rotary_cos,
                    rotary_sin,
                    cache_batch_idx,
                    cache_leftpad,
                    alibi_slopes,
                )
            )
        ):
            batch, steps, heads, width = q.shape
            cu_q = torch.arange(batch + 1, dtype=torch.int32, device=q.device) * steps
            result = _mate_paged(
                q.reshape(-1, heads, width),
                k_cache,
                v_cache,
                cu_q,
                cache_seqlens,
                steps,
                block_table.size(1) * k_cache.size(1),
                block_table,
                softmax_scale,
                window_size,
                return_softmax_lse,
                check_tail=True,
            )
            # A fixed decode bucket includes empty requests. For speculative
            # decoding the bottom-right causal mask can also empty a row.
            valid = (
                cache_seqlens[:, None]
                + torch.arange(steps, dtype=torch.int32, device=q.device)
                >= steps
            )
            if return_softmax_lse:
                out, lse = result
                lse = lse.reshape(heads, batch, steps).transpose(0, 1)
                return (
                    out.reshape_as(q).masked_fill_(~valid[:, :, None, None], 0),
                    lse.masked_fill(~valid[:, None, :], float("inf")).contiguous(),
                )
            return result.reshape_as(q).masked_fill_(~valid[:, :, None, None], 0)
        if paged and forced is not None:
            raise NoCompatibleImplementation(
                "megatron.inference.paged-decode.mate",
                f"dtype={q.dtype}, shape={tuple(q.shape)}",
                [
                    (
                        forced,
                        "no paged decode kernel for the requested provider and arguments",
                    )
                ],
            )
        return original(
            q,
            k_cache,
            v_cache,
            k,
            v,
            rotary_cos,
            rotary_sin,
            cache_seqlens,
            cache_batch_idx,
            cache_leftpad,
            block_table,
            softmax_scale,
            causal,
            window_size,
            softcap,
            rotary_interleaved,
            alibi_slopes,
            num_splits,
            return_softmax_lse,
        )

    return decode


PATCHES = (
    AttrPatch(
        id="megatron.inference.paged-kv-append.musa",
        target="megatron.core.inference.contexts.fused_kv_append_kernel:triton_append_key_value_cache",
        rebind_prefixes=("megatron.core.inference",),
        version_gates=("megatron-core >=0.20,<0.21",),
        replace=_paged_kv_append,
        rationale="Core 0.20's Python launcher rejects MUSA tensors before its paged KV append kernel.",
        strategy="Launch the same Triton kernel with native tensor strides, active-token bounds, cache layer, and dummy-block write mask.",
        upstream="Core 0.20.0/.1 inference/contexts/fused_kv_append_kernel.py (SHA256 34f8637fdebcc3718d4b6c4ec2badc6e994d7efc406c823113bb8bd385acf31b).",
        remove_when="The upstream paged KV launcher supports the native MUSA device.",
    ),
    AttrPatch(
        id="megatron.inference.paged-decode.mate",
        target="megatron.core.transformer.attention:flash_attn_with_kvcache",
        version_gates=(
            "megatron-core >=0.20,<0.21",
            "flash-attn >=2.8,<2.9",
            "mate >=0.2.8,<0.3",
        ),
        replace=_paged_decode,
        rationale="Core's FA2 dynamic decode calls fwd_kvcache on a missing CUDA extension in the reviewed MUSA build.",
        strategy="Read the existing physical pages with MATE MUTLASS, preserving per-request lengths, bottom-right causal windows, scale, grouped heads and optional BHS log-sum-exp. Repair nonfinite S5000 rows by loading only their visible slots into an FP32 online softmax. Core has already appended new keys and values.",
        upstream="Core 0.20.1 Attention.flash_decode_and_prefill and MUSA FA2 2.8.3.post4 flash_attn_with_kvcache.",
        remove_when="The vendor FA2 binding supports paged MUSA decode, including empty requests and speculative query rows.",
    ),
    AttrPatch(
        id="megatron.inference.paged-prefill.mate",
        target="flash_attn.flash_attn_interface:flash_attn_varlen_func",
        rebind_prefixes=("flash_attn", "megatron.core.transformer.attention"),
        version_gates=(
            "megatron-core >=0.20,<0.21",
            "flash-attn >=2.8,<2.9",
            "mate >=0.2.8,<0.3",
        ),
        replace=_paged_prefill,
        rationale="The MUSA FA2 shim rejects block_table in Core's dynamic prefill path and direct flash_attn.flash_attn_varlen_func paged-KV callers.",
        strategy="Target flash_attn.flash_attn_interface:flash_attn_varlen_func and rebind both flash_attn and megatron.core.transformer.attention so direct flash_attn callers and Megatron's imported reference share one paged prefill repair. Run supported BF16 causal prefill on MATE's paged MUTLASS kernel with actual key lengths, scale and window, and a zeroed output for inactive query storage when in inference_mode or when q/k/v require no grad. For the reviewed 0.20.1 stack, handle narrow heads and return packed log-sum-exp for sink softmax on zero-dropout calls. On S5000 recompute nonfinite rows with the causal and window mask applied before KV loads. Preserve gradient-requiring calls, non-paged calls and dropout paths.",
        upstream="Core 0.20.0/.1 transformer/attention.py prefill FA2 call, tests/unit_tests/inference/contexts/test_dynamic_context*.py direct flash_attn.flash_attn_varlen_func calls, flash-attn 2.8.3.post4 flash_attn_interface.py, and MATE 0.2.8.post2 mha_interface.flash_attn_varlen_func.",
        remove_when="The native FA2 shim supports paged prefill and passes independent cross-page and padded-query comparisons.",
    ),
)
