# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Sparse DSA TileLang kernels adapted from Megatron-Core 0.20.1 and TileLang
# examples/dsa_sparse_finetune/indexer_bwd.py (4956b5835fa554af6c03d4a6289cad44bf310869),
# examples/deepseek_v32/sparse_mla_fwd.py (e666d2d3cc483829c57618c9ebf2e4f4ada0819d),
# and examples/deepseek_v32/sparse_mla_bwd.py (4ff81c7d40803d269569e157e847623e84553f78).
"""Megatron Core 0.20.x DSA (DeepSeek Sparse Attention) S5000 patches.

Note: this module deliberately omits ``from __future__ import annotations`` so
that TileLang's ``@T.prim_func`` evaluates ``T.Tensor(...)`` parameter
annotations directly in the enclosing lazy kernel-builder scope rather than
re-resolving stringified annotations in module globals.
"""

import functools
from typing import Any

from ..._engine import AttrPatch
from ...backends import musa_available as _musa_live

__all__ = ["PATCHES"]


@functools.lru_cache(maxsize=1)
def _normalized_hadamard():
    """Lazily define the normalized Walsh-Hadamard autograd.Function."""
    import torch

    class NormalizedHadamard(torch.autograd.Function):
        @staticmethod
        def forward(x):
            """Apply the normalized Sylvester matrix along the final dimension in FP32."""
            width = x.size(-1)
            values = x.float()
            step = 1
            while step < width:
                left, right = values.reshape(-1, 2, step).unbind(dim=1)
                values = torch.stack((left + right, left - right), dim=1)
                step *= 2
            return (values.reshape(x.shape) * (width**-0.5)).to(x.dtype)

        @staticmethod
        def setup_context(ctx, inputs, output):
            pass

        @staticmethod
        def backward(ctx, grad):
            # The Sylvester matrix is symmetric. Normalize once after summation in
            # both directions to avoid rounding every input gradient before addition.
            return NormalizedHadamard.apply(grad)

    return NormalizedHadamard


def _dsa_hadamard_rotation(original):
    if not _musa_live() or original.__globals__.get("hadamard_transform") is not None:
        return None
    import torch

    @functools.wraps(original)
    def rotate_activation(x):
        if (
            type(x) is torch.Tensor
            and x.device.type == "musa"
            and x.dtype == torch.bfloat16
            and x.ndim > 0
            and x.size(-1) in (16, 32, 64, 128, 256)
            and torch.musa.get_device_capability(x.device) == (3, 1)
        ):
            return _normalized_hadamard().apply(x)
        return original(x)

    return rotate_activation


def _run_sparse_target(kernel, query, key, indices):
    import torch
    import torch.nn.functional as F

    padded_key = F.pad(key, (0, 64))
    if query.size(1) == 128 and indices.size(1) == 1024 and query.size(0) > 32:
        # The PH1 wide target faults at the full launch size. Materialize a
        # separately padded input for each row tile and preserve the key table.
        outputs = []
        for start in range(0, query.size(0), 32):
            rows = slice(start, start + 32)
            outputs.append(
                kernel(F.pad(query[rows], (0, 64)), padded_key, indices[rows])
            )
        return torch.cat(outputs, dim=0)
    return kernel(F.pad(query, (0, 64)), padded_key, indices)


def _wide_sparse_target(query, key, indices, scale):
    """Sum each head's probability on its selected keys, in query-row order."""
    import torch

    result = []
    with torch.autocast(query.device.type, enabled=False):
        for start in range(0, query.size(0), 8):
            rows = slice(start, start + 8)
            ids = indices[rows]
            valid = (ids >= 0) & (ids < key.size(0))
            selected = key[ids.clamp(0, key.size(0) - 1).long()].float()
            logits = torch.bmm(query[rows].float(), selected.transpose(1, 2)) * scale
            mask = ~valid[:, None, :]
            # Softmax on a fully masked row is NaN. That row has no target mass.
            probs = logits.masked_fill(mask, float("-inf")).softmax(-1)
            result.append(probs.masked_fill(mask, 0.0).sum(1))
    return torch.cat(result, dim=0)


def _dsa_sparse_target(original):
    if not _musa_live():
        return None
    get_kernel = original.__globals__.get("_get_target_kernel")
    import torch

    @functools.wraps(original)
    def target(query, key, topk_indices, softmax_scale):
        if (
            type(query) is torch.Tensor
            and query.device.type == "musa"
            and type(key) is torch.Tensor
            and type(topk_indices) is torch.Tensor
            and query.device == key.device == topk_indices.device
            and query.layout == key.layout == topk_indices.layout == torch.strided
            and query.dtype == key.dtype == torch.bfloat16
            and topk_indices.dtype == torch.int32
            and query.ndim == 3
            and key.ndim == topk_indices.ndim == 2
            and query.size(2) == key.size(1) == 576
            and query.size(0) == topk_indices.size(0) > 0
            and query.size(1) > 0
            and key.size(0) > 0
            and topk_indices.size(1) > 0
            and topk_indices.size(1) % 64 == 0
            and topk_indices.is_contiguous()
            and torch.musa.get_device_capability(query.device) == (3, 1)
        ):
            with torch.musa.device(query.device):
                original.__globals__["require_tilelang"]()
                if (
                    query.size(1) == 128
                    and topk_indices.size(1) in (1024, 2048)
                    and type(softmax_scale) is float
                    and not torch._C._are_functorch_transforms_active()
                    and torch.autograd.forward_ad._current_level < 0
                    and (
                        not torch.is_grad_enabled()
                        or not (query.requires_grad or key.requires_grad)
                    )
                ):
                    return _wide_sparse_target(query, key, topk_indices, softmax_scale)
                # PH1 swizzles BF16 rows in 128-column chunks. Zero columns
                # preserve every QK dot product and the model's supplied scale.
                kernel = get_kernel(
                    query.size(1),
                    query.size(2) + 64,
                    topk_indices.size(1),
                    softmax_scale,
                    block_h=16,
                    block_i=32,
                    num_stages=1,
                    threads=128,
                )
                return _run_sparse_target(kernel, query, key, topk_indices)
        return original(query, key, topk_indices, softmax_scale)

    return target


@functools.lru_cache(maxsize=1)
def _indexer_backward_builder():
    """S5000 version of Core 0.20.1's sparse DSA indexer training kernel.

    The three GEMMs use different operand orientations. Separate shared tiles
    allow TileLang to select the PH1 layout required by each use.
    """
    from megatron.core.transformer.experimental_attention_variant.ops.tilelang_indexer_bwd import (
        BF16,
        FP32,
        INT32,
        T,
        pass_configs,
        require_tilelang,
        tilelang_jit,
        tl,
    )

    @tilelang_jit(pass_configs=pass_configs)
    def indexer_backward(  # pragma: no cover
        heads: int,
        dim: int,
        topk: int,
        block_I: int = 32,
        num_stages: int = 0,
        num_threads: int = 128,
        use_relu: bool = True,
    ):
        """Give each PH1 GEMM operand a shared tile with its own major layout."""
        require_tilelang()
        assert num_stages == 0
        assert topk == tl.math.next_power_of_2(topk)
        assert topk % block_I == 0
        assert heads <= 64 and heads % 8 == 0
        seq_len = T.symbolic("seq_len")
        q_seq_len = T.symbolic("q_seq_len")

        dtype: str = BF16
        accum_dtype: str = FP32
        index_q_shape = [q_seq_len, heads, dim]
        weights_shape = [q_seq_len, heads]
        index_k_shape = [seq_len, dim]
        shape_p = [q_seq_len, topk]
        topk_indices_shape = [q_seq_len, topk]

        pad_heads = heads
        if heads < 16:
            pad_heads = 16

        @T.prim_func
        def tl_indexer_bwd_kernel(
            IndexQ: T.Tensor(index_q_shape, dtype),  # type: ignore[valid-type]
            IndexK: T.Tensor(index_k_shape, dtype),  # type: ignore[valid-type]
            Weights: T.Tensor(weights_shape, FP32),  # type: ignore[valid-type]
            TopkIndices: T.Tensor(topk_indices_shape, INT32),  # type: ignore[valid-type]
            OGrad: T.Tensor(shape_p, FP32),  # type: ignore[valid-type]
            dIndexQ: T.Tensor(index_q_shape, dtype),  # type: ignore[valid-type]
            dWeights: T.Tensor(weights_shape, FP32),  # type: ignore[valid-type]
            dIndexK: T.Tensor(index_k_shape, FP32),  # type: ignore[valid-type]
        ):
            with T.Kernel(q_seq_len, threads=num_threads) as (bx):
                index_q_shared = T.alloc_shared([pad_heads, dim], dtype=FP32)
                q_gradk = T.alloc_shared([pad_heads, dim], dtype=FP32)
                k_gradq = T.alloc_shared([block_I, dim], dtype=FP32)
                deriv_gradk = T.alloc_shared([block_I, pad_heads], dtype=FP32)
                weights_shared = T.alloc_shared([pad_heads], dtype=FP32)
                index_k_shared = T.alloc_shared([block_I, dim], dtype=FP32)
                indices_shared = T.alloc_shared([block_I], dtype=INT32)
                d_index_q_frag = T.alloc_fragment([pad_heads, dim], dtype=accum_dtype)
                d_weights_frag = T.alloc_fragment([pad_heads], dtype=accum_dtype)
                d_index_k_frag = T.alloc_fragment([block_I, dim], dtype=accum_dtype)
                logits = T.alloc_fragment((block_I, pad_heads), dtype=accum_dtype)
                _logits = T.alloc_shared((block_I, pad_heads), dtype=accum_dtype)
                grad = T.alloc_shared([block_I], dtype=FP32)

                num_blocks = T.ceildiv(topk, block_I)
                for i, j in T.Parallel(pad_heads, dim):
                    index_q_shared[i, j] = T.if_then_else(
                        i < heads, IndexQ[bx, i, j], 0
                    )
                T.copy(index_q_shared, q_gradk)
                for i in T.Parallel(heads):
                    weights_shared[i] = Weights[bx, i]

                T.fill(d_index_q_frag, 0)
                T.fill(d_weights_frag, 0)

                for bi_i in T.serial(num_blocks):
                    for i in T.Parallel(block_I):
                        if bi_i * block_I + i < topk:
                            indices_shared[i] = TopkIndices[bx, bi_i * block_I + i]
                            grad[i] = OGrad[bx, bi_i * block_I + i]

                    T.sync_threads()
                    for i, j in T.Parallel(block_I, dim):
                        index_k_shared[i, j] = T.if_then_else(
                            indices_shared[i] > -1 and indices_shared[i] < seq_len,
                            IndexK[indices_shared[i], j],
                            0,
                        )

                    T.copy(index_k_shared, k_gradq)
                    T.sync_threads()
                    T.gemm(
                        index_k_shared,
                        index_q_shared,
                        logits,
                        transpose_A=False,
                        transpose_B=True,
                        clear_accum=True,
                    )
                    d_weights_i = T.alloc_fragment((block_I, pad_heads), accum_dtype)
                    for i, j in T.Parallel(block_I, heads):
                        d_weights_i[i, j] = grad[i] * (
                            T.max(logits[i, j], 0) if use_relu else logits[i, j]
                        )
                    T.reduce_sum(d_weights_i, d_weights_frag, dim=0, clear=False)

                    for i, j in T.Parallel(block_I, pad_heads):
                        _logits[i, j] = T.if_then_else(
                            (logits[i, j] > 0 if use_relu else True) and j < heads,
                            grad[i] * weights_shared[j],
                            0,
                        )
                    T.copy(_logits, deriv_gradk)
                    T.sync_threads()
                    T.gemm(
                        _logits,
                        k_gradq,
                        d_index_q_frag,
                        transpose_A=True,
                        transpose_B=False,
                        clear_accum=False,
                    )

                    T.gemm(
                        deriv_gradk,
                        q_gradk,
                        d_index_k_frag,
                        transpose_A=False,
                        transpose_B=False,
                        clear_accum=True,
                    )

                    for i, j in T.Parallel(block_I, dim):
                        if indices_shared[i] > -1 and indices_shared[i] < seq_len:
                            T.atomic_add(
                                dIndexK[indices_shared[i], j], d_index_k_frag[i, j]
                            )

                T.copy(d_index_q_frag[:heads, :], dIndexQ[bx, :, :])
                T.copy(d_weights_frag[:heads], dWeights[bx, :])

        return tl_indexer_bwd_kernel

    return indexer_backward


def _dsa_indexer_backward(original):
    from collections import OrderedDict
    from threading import Lock
    from types import FunctionType

    if not _musa_live():
        return None
    namespace = original.__globals__
    if not namespace.get("HAVE_TILELANG"):
        return None
    import torch

    cached = namespace["_get_cached_kernel"]
    kernels: OrderedDict[Any, Any] = OrderedDict()
    lock = Lock()

    def get_kernel(heads, dim, topk, use_relu=True):
        indexer_backward = _indexer_backward_builder()

        return cached(
            kernels,
            lock,
            (heads, dim, topk, use_relu),
            lambda: indexer_backward(
                heads, dim, topk, num_threads=128, use_relu=use_relu
            ),
        )

    local = FunctionType(
        original.__code__,
        {**namespace, "_get_indexer_bwd_kernel": get_kernel},
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )

    @functools.wraps(original)
    def backward(index_q, weights, index_k, topk_indices, grad_scores, use_relu=True):
        if (
            type(index_q) is torch.Tensor
            and index_q.device.type == "musa"
            and all(
                type(x) is torch.Tensor
                and x.device == index_q.device
                and x.layout == torch.strided
                for x in (weights, index_k, topk_indices, grad_scores)
            )
            and index_q.layout == torch.strided
            and index_q.ndim == 3
            and index_q.dtype == index_k.dtype == torch.bfloat16
            and weights.dtype == grad_scores.dtype == torch.float32
            and topk_indices.dtype == torch.int32
            and index_k.ndim == 2
            and index_k.shape[1] == index_q.shape[2]
            and index_k.size(0) > 0
            and weights.shape == index_q.shape[:2]
            and topk_indices.ndim == 2
            and grad_scores.shape == topk_indices.shape
            and topk_indices.size(0) == index_q.size(0) > 0
            and topk_indices.size(1) > 0
            and (
                index_q.shape[1:] in ((8, 16), (16, 64), (32, 128))
                or (
                    index_q.shape[1:] == (64, 128)
                    and (topk_indices.size(1) <= 1024 or topk_indices.size(1) == 2048)
                )
            )
            and torch.musa.get_device_capability(index_q.device) == (3, 1)
            and not torch.musa.is_current_stream_capturing()
        ):
            with torch.musa.device(index_q.device):
                return local(
                    index_q, weights, index_k, topk_indices, grad_scores, use_relu
                )
        return original(index_q, weights, index_k, topk_indices, grad_scores, use_relu)

    return backward


def _sparse_mla_inputs(torch, q, kv, indices, sm_scale):
    import math

    return (
        type(q) is torch.Tensor
        and q.device.type == "musa"
        and all(
            type(t) is torch.Tensor
            and t.device == q.device
            and t.layout == torch.strided
            for t in (kv, indices)
        )
        and q.layout == torch.strided
        and q.dtype == kv.dtype == torch.bfloat16
        and indices.dtype == torch.int32
        and q.ndim in (3, 4)
        and kv.ndim == indices.ndim == q.ndim
        and q.shape[-1] == kv.shape[-1] == 576
        and (q.shape[-2], kv.shape[-2])
        in ((16, 1), (32, 1), (64, 1), (128, 1), (64, 2))
        and kv.shape[-2] == indices.shape[-2]
        and q.numel() > 0
        and kv.numel() > 0
        and indices.size(-1) > 0
        and indices.shape[:-2] == q.shape[:-2]
        and kv.shape[:-3] == q.shape[:-3]
        and all(t.is_contiguous() for t in (q, kv, indices))
        and (
            sm_scale is None
            or (type(sm_scale) in (float, int) and 0 < sm_scale < math.inf)
        )
        and torch.musa.get_device_capability(q.device) == (3, 1)
    )


@functools.lru_cache(maxsize=1)
def _sparse_mla_forward_builder():
    """MUSA layouts for the Core 0.20.1 sparse MLA forward kernel."""
    from megatron.core.transformer.experimental_attention_variant.ops.tilelang_sparse_mla_fwd import (
        _SPARSE_MLA_FWD_PASS_CONFIGS,
        T,
        require_tilelang,
        tilelang,
        tilelang_jit,
    )

    @tilelang_jit(out_idx=[-2, -1], pass_configs=_SPARSE_MLA_FWD_PASS_CONFIGS)
    def sparse_mla_forward(  # pragma: no cover
        heads,
        dim,
        tail_dim,
        topk,
        kv_group=1,
        sm_scale=None,
        block_I=64,
        num_stages=2,
        threads=256,
    ):
        """Build the sparse attention kernel with PH1-compatible shared operand layouts."""
        require_tilelang()
        assert dim == tilelang.math.next_power_of_2(
            dim
        ), f"dim must be a power of two, got dim={dim}"
        assert tail_dim == tilelang.math.next_power_of_2(
            tail_dim
        ), f"tail_dim must be a power of two, got tail_dim={tail_dim}"
        assert (
            topk % block_I == 0
        ), "otherwise will load some index=0 thus causing wrong kv to be loaded"
        if sm_scale is None:
            sm_scale = (1.0 / (dim + tail_dim)) ** 0.5 * 1.44269504  # log2(e)
        else:
            sm_scale = sm_scale * 1.44269504  # log2(e)

        batch = T.dynamic("batch")
        seq_len = T.dynamic("seq_len")
        seq_len_kv = T.dynamic("seq_len_kv")

        head_kv = heads // kv_group
        q_shape = [batch, seq_len, heads, dim + tail_dim]
        kv_shape = [batch, seq_len_kv, kv_group, dim + tail_dim]
        o_shape = [batch, seq_len, heads, dim]
        indices_shape = [batch, seq_len, kv_group, topk]
        lse_shape = [batch, seq_len, heads]
        indices_dtype = T.int32
        dtype = T.bfloat16
        accum_dtype = T.float32

        H = head_kv
        padded_H = max(tilelang.math.next_power_of_2(head_kv), 16)
        if padded_H != H:
            assert kv_group == 1, (
                "here we solve the H padding automatically, otherwise handle Q/Output copy with "
                "your own mask (for kv_group==1, g_i*padded_H:(g_i+1)*padded_H is handled)"
            )
        BI = block_I
        NI = tilelang.cdiv(topk, block_I)
        D = dim
        D_tail = tail_dim

        if head_kv > 64:
            assert head_kv % 64 == 0, "head_kv should be a multiple of 64"
            REPLICATE_H = head_kv // 64
        else:
            REPLICATE_H = 1

        H_per_block = padded_H if REPLICATE_H == 1 else 64

        @T.prim_func
        def main(
            Q: T.Tensor(q_shape, dtype),  # type: ignore
            KV: T.Tensor(kv_shape, dtype),  # type: ignore
            Indices: T.Tensor(indices_shape, indices_dtype),  # type: ignore
            Output: T.Tensor(o_shape, dtype),  # type: ignore
            Lse: T.Tensor(lse_shape, accum_dtype),  # type: ignore
        ):
            with T.Kernel(seq_len * REPLICATE_H, batch, kv_group, threads=threads) as (
                bx,
                by,
                bz,
            ):
                Q_shared = T.alloc_shared([H_per_block, D], dtype)
                # K is transposed for QK; V uses its own non-transposed GEMM layout.
                V_shared = T.alloc_shared([BI, D], dtype)
                Q_tail_shared = T.alloc_shared([H_per_block, D_tail], dtype)
                KV_shared = T.alloc_shared([BI, D], dtype)
                K_tail_shared = T.alloc_shared([BI, D_tail], dtype)
                mask = T.alloc_fragment([BI], "bool")

                acc_o = T.alloc_fragment([H_per_block, D], accum_dtype)
                acc_s = T.alloc_fragment([H_per_block, BI], accum_dtype)
                S_shared = T.alloc_shared([H_per_block, BI], dtype)
                # Broadcast between softmax and output GEMM fragments through shared memory.
                sumexp = T.alloc_shared([H_per_block], accum_dtype)
                sumexp_i = T.alloc_fragment([H_per_block], accum_dtype)
                alpha = T.alloc_shared([H_per_block], accum_dtype)
                m_i = T.alloc_fragment([H_per_block], accum_dtype)
                m_i_prev = T.alloc_shared([H_per_block], accum_dtype)

                T.fill(acc_o, 0)
                T.fill(sumexp, 0)
                T.fill(m_i, -(2**30))  # avoid -inf - inf to cause nan

                b_i, g_i = by, bz
                s_i = bx if REPLICATE_H == 1 else (bx // REPLICATE_H)

                H0 = g_i * padded_H + (
                    0 if REPLICATE_H == 1 else (bx % REPLICATE_H) * 64
                )
                H1 = H0 + H_per_block

                T.copy(Q[b_i, s_i, H0:H1, :D], Q_shared)
                T.copy(Q[b_i, s_i, H0:H1, D:], Q_tail_shared)

                for i_i in T.Pipelined(NI, num_stages=num_stages):
                    for bi_i in T.Parallel(BI):
                        # Changed here for thd
                        mask[bi_i] = Indices[b_i, s_i, g_i, i_i * BI + bi_i] != -1

                    for bi_i, d_i in T.Parallel(BI, D):
                        idx = Indices[b_i, s_i, g_i, i_i * BI + bi_i]
                        safe_idx = T.max(idx, 0)
                        KV_shared[bi_i, d_i] = KV[b_i, safe_idx, g_i, d_i]
                        V_shared[bi_i, d_i] = KV[b_i, safe_idx, g_i, d_i]
                    for bi_i, d_i in T.Parallel(BI, D_tail):
                        idx = Indices[b_i, s_i, g_i, i_i * BI + bi_i]
                        safe_idx = T.max(idx, 0)
                        K_tail_shared[bi_i, d_i] = KV[b_i, safe_idx, g_i, D + d_i]

                    for h_i, bi_i in T.Parallel(H_per_block, BI):
                        acc_s[h_i, bi_i] = T.if_then_else(
                            mask[bi_i], 0, -T.infinity(acc_s.dtype)
                        )
                    T.gemm(
                        Q_shared,
                        KV_shared,
                        acc_s,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    T.gemm(
                        Q_tail_shared,
                        K_tail_shared,
                        acc_s,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    T.copy(m_i, m_i_prev)
                    T.reduce_max(acc_s, m_i, dim=1, clear=False)
                    for h_i in T.Parallel(H_per_block):
                        m_i[h_i] = T.max(m_i[h_i], m_i_prev[h_i])
                    for h_i in T.Parallel(H_per_block):
                        alpha[h_i] = T.exp2((m_i_prev[h_i] - m_i[h_i]) * sm_scale)
                    for h_i, bi_i in T.Parallel(H_per_block, BI):
                        acc_s[h_i, bi_i] = T.exp2(
                            acc_s[h_i, bi_i] * sm_scale - m_i[h_i] * sm_scale
                        )
                    # Reduce the current tile; the online softmax accumulation happens below.
                    T.reduce_sum(acc_s, sumexp_i, dim=1)
                    for h_i in T.Parallel(H_per_block):
                        sumexp[h_i] = sumexp[h_i] * alpha[h_i] + sumexp_i[h_i]
                    for h_i, d_i in T.Parallel(H_per_block, D):
                        acc_o[h_i, d_i] = acc_o[h_i, d_i] * alpha[h_i]

                    T.copy(acc_s, S_shared)
                    T.gemm(S_shared, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)

                # Rescale. Packed THD can produce sentinel-only rows; define those rows as zero
                # output/LSE instead of dividing by a zero softmax denominator.
                for h_i, d_i in T.Parallel(H_per_block, D):
                    acc_o[h_i, d_i] = T.if_then_else(
                        sumexp[h_i] > 0, acc_o[h_i, d_i] / sumexp[h_i], 0
                    )
                for h_i in T.Parallel(H_per_block):
                    sumexp[h_i] = T.if_then_else(
                        sumexp[h_i] > 0, T.log2(sumexp[h_i]) + m_i[h_i] * sm_scale, 0
                    )

                T.copy(acc_o, Output[b_i, s_i, H0:H1, :])
                T.copy(sumexp, Lse[b_i, s_i, H0:H1])

        return main

    return sparse_mla_forward


@functools.lru_cache(maxsize=1)
def _sparse_mla_backward_builder():
    """MUSA operand layouts for the Core 0.20.1 sparse MLA backward kernel."""
    from megatron.core.transformer.experimental_attention_variant.ops.tilelang_sparse_mla_bwd import (
        _SPARSE_MLA_BWD_PASS_CONFIGS,
        HAVE_TILELANG,
        T,
        _normalize_block_h,
        require_tilelang,
        tilelang,
        tilelang_jit,
    )

    @tilelang_jit(out_idx=[-2], pass_configs=_SPARSE_MLA_BWD_PASS_CONFIGS)
    def sparse_mla_backward(  # pragma: no cover
        H,
        D,
        D_tail,
        topk,
        kv_group=1,
        sm_scale=None,
        block_size=32,
        max_block_h=32,
        num_stages=2,
        threads=128,
        indices_dtype=T.int32 if HAVE_TILELANG else None,
        dtype=T.bfloat16 if HAVE_TILELANG else None,
        accum_dtype=T.float32 if HAVE_TILELANG else None,
    ):
        """Build sparse-MLA backward kernel."""
        require_tilelang()
        assert (
            topk % block_size == 0
        ), "otherwise will load some index=0 thus causing wrong kv to be loaded"
        assert dtype == T.bfloat16
        assert accum_dtype == T.float32
        assert indices_dtype == T.int32

        if sm_scale is None:
            sm_scale = (D + D_tail) ** (-0.5)
        sm_scale_mul_reciprocal_log2 = sm_scale * 1.44269504  # log2(e)

        batch = T.dynamic("batch")
        seq_len = T.dynamic("seq_len")
        seq_len_kv = T.dynamic("seq_len_kv")

        H_kv = H // kv_group
        q_shape = [batch, seq_len, H, D + D_tail]
        k_shape = [batch, seq_len_kv, kv_group, D + D_tail]
        o_shape = [batch, seq_len, H, D]
        indices_shape = [batch, seq_len, kv_group, topk]
        delta_shape = [batch, seq_len, H]
        lse_shape = [batch, seq_len, H]
        assert indices_dtype == T.int32
        assert dtype == T.bfloat16
        assert accum_dtype == T.float32

        padded_H = max(tilelang.math.next_power_of_2(H_kv), 16)
        block_H = min(_normalize_block_h(max_block_h), padded_H)
        assert padded_H % block_H == 0
        NH = padded_H // block_H
        BS = block_size
        NS = tilelang.cdiv(topk, block_size)

        split_store = 2

        @T.prim_func
        def sparse_mla_bwd_kernel(
            Q: T.Tensor(q_shape, dtype),  # type: ignore[valid-type]
            KV: T.Tensor(k_shape, dtype),  # type: ignore[valid-type]
            dO: T.Tensor(o_shape, dtype),  # type: ignore[valid-type]
            Indices: T.Tensor(indices_shape, indices_dtype),  # type: ignore[valid-type]
            Lse: T.Tensor(lse_shape, accum_dtype),  # type: ignore[valid-type]
            Delta: T.Tensor(delta_shape, accum_dtype),  # type: ignore[valid-type]
            dQ: T.Tensor(q_shape, dtype),  # type: ignore[valid-type]
            dKV: T.Tensor(k_shape, accum_dtype),  # type: ignore[valid-type]
        ):
            with T.Kernel(seq_len, batch, kv_group * NH, threads=threads) as (
                s_i,
                by,
                bz,
            ):
                # PH1 assigns different shared-memory layouts to transposed and
                # direct operands. Give each derivative GEMM its own operand view.
                Q_shared = T.alloc_shared([block_H, D], dtype)
                q_for_dkv = T.alloc_shared([block_H, D], dtype)
                Q_tail_shared = T.alloc_shared([block_H, D_tail], dtype)
                q_tail_for_dkv = T.alloc_shared([block_H, D_tail], dtype)
                KV_shared = T.alloc_shared([BS, D], dtype)
                kv_for_dq = T.alloc_shared([BS, D], dtype)
                KV_tail_shared = T.alloc_shared([BS, D_tail], dtype)
                kv_tail_for_dq = T.alloc_shared([BS, D_tail], dtype)
                dO_shared = T.alloc_shared([block_H, D], dtype)
                dout_for_dkv = T.alloc_shared([block_H, D], dtype)
                mask = T.alloc_fragment([BS], "bool")

                P_shared_cast = T.alloc_shared([block_H, BS], dtype)
                dP_shared_cast = T.alloc_shared([block_H, BS], dtype)
                dp_for_dkv = T.alloc_shared([block_H, BS], dtype)
                dQ_shared = T.alloc_shared([block_H, D], dtype)
                dQ_tail_shared = T.alloc_shared([block_H, D_tail], dtype)

                acc_p = T.alloc_fragment([block_H, BS], accum_dtype)
                acc_dp = T.alloc_fragment([block_H, BS], accum_dtype)
                acc_dq = T.alloc_fragment([block_H, D], accum_dtype)
                acc_dq_tail = T.alloc_fragment([block_H, D_tail], accum_dtype)
                acc_dkv = T.alloc_fragment([BS, D], accum_dtype)
                acc_dkv_tail = T.alloc_fragment([BS, D_tail], accum_dtype)
                acc_dkv_shared = T.alloc_shared([BS // split_store, D], accum_dtype)
                acc_dkv_tail_shared = T.alloc_shared(
                    [BS // split_store, D_tail], accum_dtype
                )

                T.copy(Q[by, s_i, bz * block_H : (bz + 1) * block_H, :D], Q_shared)
                T.copy(Q_shared, q_for_dkv)
                T.copy(Q[by, s_i, bz * block_H : (bz + 1) * block_H, D:], Q_tail_shared)
                T.copy(Q_tail_shared, q_tail_for_dkv)
                T.copy(dO[by, s_i, bz * block_H : (bz + 1) * block_H, :D], dO_shared)
                T.copy(dO_shared, dout_for_dkv)

                T.clear(acc_dq)
                T.clear(acc_dq_tail)

                # Process each block of indices
                for i_i in T.Pipelined(NS, num_stages=num_stages):
                    # Check which indices are valid
                    for bi_i in T.Parallel(BS):
                        # Changed here for thd
                        mask[bi_i] = Indices[by, s_i, bz // NH, i_i * BS + bi_i] != -1

                    # Compute attention scores
                    for h_i, bi_i in T.Parallel(block_H, BS):
                        acc_p[h_i, bi_i] = T.if_then_else(
                            mask[bi_i], 0, -T.infinity(acc_p.dtype)
                        )

                    # Load KV, V for this block of indices
                    for bi_i, d_i in T.Parallel(BS, D):
                        idx = Indices[by, s_i, bz // NH, i_i * BS + bi_i]
                        safe_idx = T.max(idx, 0)
                        KV_shared[bi_i, d_i] = KV[by, safe_idx, bz // NH, d_i]
                        kv_for_dq[bi_i, d_i] = KV[by, safe_idx, bz // NH, d_i]

                    T.gemm(
                        Q_shared,
                        KV_shared,
                        acc_p,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )

                    for bi_i, d_i in T.Parallel(BS, D_tail):
                        idx = Indices[by, s_i, bz // NH, i_i * BS + bi_i]
                        safe_idx = T.max(idx, 0)
                        KV_tail_shared[bi_i, d_i] = KV[by, safe_idx, bz // NH, D + d_i]
                        kv_tail_for_dq[bi_i, d_i] = KV[by, safe_idx, bz // NH, D + d_i]
                    T.gemm(
                        Q_tail_shared,
                        KV_tail_shared,
                        acc_p,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )

                    for h_i, bi_i in T.Parallel(block_H, BS):
                        acc_p[h_i, bi_i] = T.exp2(
                            acc_p[h_i, bi_i] * sm_scale_mul_reciprocal_log2
                            - Lse[by, s_i, bz * block_H + h_i]
                        )

                    T.copy(acc_p, P_shared_cast)

                    T.gemm(
                        dO_shared,
                        KV_shared,
                        acc_dp,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullCol,
                        clear_accum=True,
                    )

                    for h_i, bi_i in T.Parallel(block_H, BS):
                        acc_dp[h_i, bi_i] = (
                            acc_p[h_i, bi_i]
                            * (acc_dp[h_i, bi_i] - Delta[by, s_i, bz * block_H + h_i])
                            * sm_scale
                        )

                    T.copy(acc_dp, dP_shared_cast)
                    T.copy(dP_shared_cast, dp_for_dkv)
                    T.gemm(
                        dP_shared_cast,
                        kv_for_dq,
                        acc_dq,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    T.gemm(
                        dP_shared_cast,
                        kv_tail_for_dq,
                        acc_dq_tail,
                        policy=T.GemmWarpPolicy.FullCol,
                    )

                    T.gemm(
                        dp_for_dkv,
                        q_for_dkv,
                        acc_dkv,
                        transpose_A=True,
                        policy=T.GemmWarpPolicy.FullCol,
                        clear_accum=True,
                    )
                    T.gemm(
                        P_shared_cast,
                        dout_for_dkv,
                        acc_dkv,
                        transpose_A=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )

                    T.clear(acc_dkv_tail)
                    T.gemm(
                        dp_for_dkv,
                        q_tail_for_dkv,
                        acc_dkv_tail,
                        transpose_A=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )

                    for s in range(split_store):
                        for bi_i, d_i in T.Parallel(BS, D):
                            if bi_i < BS // split_store:
                                acc_dkv_shared[bi_i, d_i] = acc_dkv[
                                    bi_i + s * (BS // split_store), d_i
                                ]

                        for bi_i, d_i in T.Parallel(BS, D_tail):
                            if bi_i < BS // split_store:
                                acc_dkv_tail_shared[bi_i, d_i] = acc_dkv_tail[
                                    bi_i + s * (BS // split_store), d_i
                                ]

                        for bi_i, d_i in T.Parallel(BS // split_store, D // 4):
                            idx = Indices[
                                by,
                                s_i,
                                bz // NH,
                                i_i * BS + bi_i + s * (BS // split_store),
                            ]
                            if idx >= 0:
                                T.atomic_addx4(
                                    dKV[by, idx, bz // NH, d_i * 4],
                                    acc_dkv_shared[bi_i, d_i * 4],
                                )

                        # Atomically update dKV, dKV_tail tensors
                        for bi_i, d_i in T.Parallel(BS // split_store, D_tail // 4):
                            idx = Indices[
                                by,
                                s_i,
                                bz // NH,
                                i_i * BS + bi_i + s * (BS // split_store),
                            ]
                            if idx >= 0:
                                T.atomic_addx4(
                                    dKV[by, idx, bz // NH, D + d_i * 4],
                                    acc_dkv_tail_shared[bi_i, d_i * 4],
                                )

                # Store the accumulated dQ
                T.copy(acc_dq, dQ_shared)
                T.copy(acc_dq_tail, dQ_tail_shared)

                T.copy(dQ_shared, dQ[by, s_i, bz * block_H : (bz + 1) * block_H, :D])
                T.copy(
                    dQ_tail_shared, dQ[by, s_i, bz * block_H : (bz + 1) * block_H, D:]
                )

        return sparse_mla_bwd_kernel

    return sparse_mla_backward


def _dsa_sparse_mla_forward(original):
    from collections import OrderedDict
    from threading import Lock
    from types import FunctionType

    if not _musa_live():
        return None
    namespace = original.__globals__
    if not namespace.get("HAVE_TILELANG"):
        return None
    import torch

    kernels: OrderedDict[Any, Any] = OrderedDict()
    lock = Lock()
    cached = namespace["_get_cached_kernel"]
    normalize = namespace["_normalize_sm_scale"]

    def get_kernel(
        heads, dim, tail_dim, topk, kv_group, sm_scale, block_I, num_stages, threads
    ):
        sparse_mla_forward = _sparse_mla_forward_builder()

        key = (heads, dim, tail_dim, topk, kv_group, normalize(sm_scale))
        return cached(
            kernels,
            lock,
            key,
            lambda: sparse_mla_forward(
                heads,
                dim,
                tail_dim,
                topk,
                kv_group,
                sm_scale,
                block_I=32,
                num_stages=1,
                threads=128,
            ),
        )

    local = FunctionType(
        original.__code__,
        {**namespace, "_get_sparse_mla_fwd_kernel": get_kernel},
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )

    @functools.wraps(original)
    def forward(
        q, kv, indices, sm_scale=None, d_v=512, block_I=64, num_stages=2, threads=256
    ):
        if (
            _sparse_mla_inputs(torch, q, kv, indices, sm_scale)
            and d_v == 512
            and (block_I, num_stages, threads) in ((64, 2, 256), (32, 1, 128))
        ):
            return local(q, kv, indices, sm_scale, d_v, block_I, num_stages, threads)
        return original(q, kv, indices, sm_scale, d_v, block_I, num_stages, threads)

    return forward


def _dsa_sparse_mla_backward(original):
    from collections import OrderedDict
    from threading import Lock
    from types import FunctionType

    if not _musa_live():
        return None
    namespace = original.__globals__
    if not namespace.get("HAVE_TILELANG"):
        return None
    import torch

    kernels: OrderedDict[Any, Any] = OrderedDict()
    lock = Lock()
    cached = namespace["_get_cached_kernel"]
    normalize = namespace["_normalize_sm_scale"]

    def get_kernel(H, D, D_tail, topk, kv_group, sm_scale, max_block_h):
        sparse_mla_backward = _sparse_mla_backward_builder()

        if max_block_h not in (16, 32):
            return namespace["_get_bwd_kernel"](
                H, D, D_tail, topk, kv_group, sm_scale, max_block_h
            )
        key = (H, D, D_tail, topk, kv_group, normalize(sm_scale))
        return cached(
            kernels,
            lock,
            key,
            lambda: sparse_mla_backward(
                H,
                D,
                D_tail,
                topk,
                kv_group,
                sm_scale,
                block_size=16,
                max_block_h=16,
                num_stages=1,
                threads=128,
            ),
        )

    local = FunctionType(
        original.__code__,
        {**namespace, "_get_bwd_kernel": get_kernel},
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )

    @functools.wraps(original)
    def backward(q, kv, o, do, indices, lse, sm_scale=None, delta=None):
        if (
            _sparse_mla_inputs(torch, q, kv, indices, sm_scale)
            and all(
                type(x) is torch.Tensor
                and x.device == q.device
                and x.layout == torch.strided
                for x in (do, lse, o, delta)
                if x is not None
            )
            and do is not None
            and do.dtype == q.dtype
            and do.shape == (*q.shape[:-1], 512)
            and lse is not None
            and lse.dtype == torch.float32
            and lse.shape == q.shape[:-1]
            and lse.is_contiguous()
            and (o is None or (o.dtype == do.dtype and o.shape == do.shape))
            and (
                delta is None or (delta.dtype == lse.dtype and delta.shape == lse.shape)
            )
        ):
            return local(q, kv, o, do, indices, lse, sm_scale, delta)
        return original(q, kv, o, do, indices, lse, sm_scale, delta)

    return backward


PATCHES: tuple[AttrPatch, ...] = (
    AttrPatch(
        id="megatron.dsa.hadamard-rotation",
        target="megatron.core.transformer.experimental_attention_variant.dsa:rotate_activation",
        # Audited on torch_musa 2.13.0.post1+ea6d1ac (Core 0.20 + torch_musa 2.13 stack):
        # fast_hadamard_transform remains absent on the MUSA stack.
        version_gates=("megatron-core >=0.20,<0.21", "torch_musa >=2.13,<2.14"),
        replace=_dsa_hadamard_rotation,
        rationale="Core's BF16 DSA indexer requires a normalized Hadamard rotation. The optional accelerator extension is missing in the S5000 environment.",
        strategy="Compute the Sylvester butterflies in FP32 on the input device and cast the normalized result back to BF16. Preserve native autograd and retain an installed upstream transform.",
        upstream="Core 0.20.1 transformer/experimental_attention_variant/dsa.py rotate_activation.",
        remove_when="A fast-hadamard-transform build supplies the tested forward and gradient on MUSA.",
    ),
    AttrPatch(
        id="megatron.dsa.tilelang-sparse-target",
        target="megatron.core.transformer.experimental_attention_variant.ops.tilelang_indexer_loss:sparse_indexer_target_interface",
        rebind_prefixes=("megatron.core.transformer.experimental_attention_variant",),
        version_gates=(
            "megatron-core >=0.20,<0.21",
            "tilelang-musa >=0.1.12,<0.2",
        ),
        replace=_dsa_sparse_target,
        rationale="The PH1 BF16 swizzle rejects the 576-column Q/K rows used by the upstream DSA sparse indexer target.",
        strategy="For constant H128 targets with 1024 or 2048 selected positions, gather selected keys and compute FP32 batched dot products and masked probabilities eight query rows at a time. Other supported calls keep the zero-padded 640-column TileLang path and original scale.",
        upstream="Core 0.20.1 experimental_attention_variant/ops/tilelang_indexer_loss.py sparse_indexer_target_interface and _get_target_kernel.",
        remove_when="The native 576-column kernel compiles and reproduces the sparse attention probabilities and raw model parity on S5000.",
    ),
    AttrPatch(
        id="megatron.dsa.tilelang-indexer-backward",
        target="megatron.core.transformer.experimental_attention_variant.ops.tilelang_indexer_bwd:indexer_bwd_interface",
        rebind_prefixes=("megatron.core.transformer.experimental_attention_variant",),
        version_gates=(
            "megatron-core >=0.20,<0.21",
            "tilelang-musa >=0.1.12,<0.2",
        ),
        replace=_dsa_indexer_backward,
        rationale="The three sparse-indexer backward GEMMs impose conflicting major layouts on the same shared Q, K and logit operands in the PH1 compiler.",
        strategy="Keep Core's padding and gradient allocation, use separate shared operand tiles and run the original three products at 128 threads. Preserve both score activations and repeated key indices.",
        upstream="Core 0.20.1 experimental_attention_variant/ops/tilelang_indexer_bwd.py.",
        remove_when="The original TileLang kernel compiles on S5000 and its three gradients match an independent reference.",
    ),
    AttrPatch(
        id="megatron.dsa.tilelang-sparse-mla-forward",
        target="megatron.core.transformer.experimental_attention_variant.ops.tilelang_sparse_mla_fwd:sparse_mla_fwd_interface",
        rebind_prefixes=("megatron.core.transformer.experimental_attention_variant",),
        version_gates=(
            "megatron-core >=0.20,<0.21",
            "tilelang-musa >=0.1.12,<0.2",
        ),
        replace=_dsa_sparse_mla_forward,
        rationale="PH1 cannot assign both GEMM operand layouts to the same sparse K/V tile or share softmax fragments across inconsistent thread layouts.",
        strategy="Give the value GEMM a separate shared tile and transfer the online softmax rescaling terms through shared memory. Use Core's original bucketing, mask, QK and probability-value products.",
        upstream="Core 0.20.1 experimental_attention_variant/ops/tilelang_sparse_mla_fwd.py.",
        remove_when="The original fused kernel compiles on S5000 and agrees with sparse attention and log-sum-exp references.",
    ),
    AttrPatch(
        id="megatron.dsa.tilelang-sparse-mla-backward",
        target="megatron.core.transformer.experimental_attention_variant.ops.tilelang_sparse_mla_bwd:sparse_mla_bwd",
        rebind_prefixes=("megatron.core.transformer.experimental_attention_variant",),
        version_gates=(
            "megatron-core >=0.20,<0.21",
            "tilelang-musa >=0.1.12,<0.2",
        ),
        replace=_dsa_sparse_mla_backward,
        rationale="PH1 requires distinct operand layouts for transposed and direct GEMMs in sparse MLA backward.",
        strategy="Use native TileLang GEMMs with separate shared operands and 16-row tiles. Keep Core's output reduction, optional delta preprocessing, bucketing and FP32 atomic accumulation for repeated sparse keys.",
        upstream="Core 0.20.1 experimental_attention_variant/ops/tilelang_sparse_mla_bwd.py.",
        remove_when="Core's original fused backward kernel passes the absorbed MLA sentinel tests and matches FP64 gradients on S5000.",
    ),
)
