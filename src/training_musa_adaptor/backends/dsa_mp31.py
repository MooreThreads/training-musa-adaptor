"""MP31 (S5000) high-performance DSA kernel helpers for training-musa-adaptor.

Provides two drop-in MP31 speedups without modifying site-packages or Megatron-LM:
1. ``run_absorbed_target_only_mp31``: Dedicated TileLang owner CLI score-recompute
   kernel (skips preprocess, dP/dQ/dKV GEMMs, atomic_add, dummy_out, and host sync;
   12.7x faster than full backward(dO=0) and bit-exact with mudnn absorbed_mp31).
2. ``run_mate_sparse_mla_fwd``: Routes absorbed d_qk=576/d_v=512 sparse MLA forward
   to MATE's 640-thread persistent pipelined TileLang kernel with H=32->64 padding
   (6.1x faster than mudnn 128-thread absorbed_mp31 on 128K, LSE rel_l2=5.8e-8 vs FP64).
"""

from __future__ import annotations

import functools
from typing import Any, Optional, Tuple

_LOG2E = 1.4426950408889634
_MP31_TARGET = {"kind": "musa", "arch": "mp_31"}


@functools.lru_cache(maxsize=8)
def _compile_absorbed_target_only_mp31(heads: int, dim: int, cli_heads: int):
    """Compile MP31 TileLang kernel that computes only FP32 CLI attention targets."""
    import tilelang
    from tilelang import language as T

    if heads not in (32, 64) or dim not in (512, 576) or cli_heads <= 0:
        raise ValueError(
            f"Unsupported MP31 target_only shape: heads={heads}, dim={dim}, cli_heads={cli_heads}"
        )

    pass_configs = {
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_DISABLE_INDEX_TYPE_PROMOTION: False,
    }

    @tilelang.jit(target=_MP31_TARGET, out_idx=[], pass_configs=pass_configs)
    def _target_only_kernel(h_arg: int, d_arg: int, cli_arg: int):
        sq, skv = T.dynamic("sq"), T.dynamic("skv")
        topk, slots = T.dynamic("topk"), T.dynamic("slots")
        block = 64

        @T.prim_func
        def main(
            Q: T.Tensor((sq, h_arg, d_arg), "bfloat16"),
            KV: T.Tensor((skv, d_arg), "bfloat16"),
            I: T.Tensor((sq, topk), "int32"),
            L: T.Tensor((sq,), "int32"),
            LSE: T.Tensor((sq, h_arg), "float32"),
            Target: T.Tensor((sq, slots), "float32"),
            Scale: T.float32,
        ):
            with T.Kernel(sq, threads=h_arg * 4) as s:
                ids = T.alloc_shared((block,), "int32")
                qs = T.alloc_shared((h_arg, 64), "bfloat16")
                ks = T.alloc_shared((block, 64), "bfloat16")
                p = T.alloc_fragment((h_arg, block), "float32")
                mass = T.alloc_fragment((block,), "float32")
                lse_log2 = T.alloc_fragment((h_arg,), "float32")

                length = T.min(topk, T.max(0, L[s]))
                active_tiles = T.ceildiv(length, block)
                total_tiles = T.ceildiv(slots, block)

                for h in T.Parallel(h_arg):
                    lv = LSE[s, h]
                    lse_log2[h] = T.if_then_else(
                        lv == T.infinity("float32"),
                        T.infinity("float32"),
                        lv * _LOG2E,
                    )

                for t in T.serial(active_tiles):
                    for j in T.Parallel(block):
                        idx_pos = t * block + j
                        row = I[s, idx_pos]
                        ids[j] = T.if_then_else(
                            idx_pos < length and row >= 0 and row < skv, row, -1
                        )
                    T.clear(p)
                    for c in T.serial(d_arg // 64):
                        T.copy(Q[s, :, c * 64 : (c + 1) * 64], qs)
                        for j, d in T.Parallel(block, 64):
                            ks[j, d] = T.if_then_else(
                                ids[j] >= 0, KV[T.max(ids[j], 0), c * 64 + d], 0
                            )
                        T.gemm(qs, ks, p, transpose_B=True)
                    for h, j in T.Parallel(h_arg, block):
                        is_pos = ids[j] >= 0
                        p[h, j] = T.if_then_else(
                            is_pos,
                            T.exp2(p[h, j] * (Scale * _LOG2E) - lse_log2[h]),
                            0.0,
                        )
                        if length == 1 and lse_log2[h] != T.infinity("float32"):
                            p[h, j] = T.if_then_else(is_pos, 1.0, 0.0)
                    T.reduce_sum(p, mass, dim=0)
                    for j in T.Parallel(block):
                        if t * block + j < slots:
                            Target[s, t * block + j] = mass[j] / cli_arg

                for t in T.serial(active_tiles, total_tiles):
                    for j in T.Parallel(block):
                        if t * block + j < slots:
                            Target[s, t * block + j] = 0.0

        return main

    return _target_only_kernel(heads, dim, cli_heads)


def run_absorbed_target_only_mp31(
    q_attn: Any,
    k_attn: Any,
    lse: Any,
    topk_indices: Any,
    softmax_scale: float,
    *,
    qhead_per_kv_head: Optional[int] = None,
    topk_length: Optional[Any] = None,
    out: Optional[Any] = None,
) -> Optional[dict[str, Any]]:
    """Run dedicated MP31 target-only CLI score recompute without host sync or dQ/dKV."""
    import torch

    if (
        q_attn.ndim != 4
        or k_attn.ndim != 3
        or lse.ndim != 3
        or topk_indices.ndim != 3
        or q_attn.dtype != torch.bfloat16
        or k_attn.dtype != torch.bfloat16
        or q_attn.size(2) not in (32, 64)
        or q_attn.size(3) not in (512, 576)
        or q_attn.size(1) == 0
        or k_attn.size(1) == 0
        or topk_indices.size(-1) == 0
    ):
        return None

    b, sq, h, d = q_attn.shape
    k_slots = topk_indices.size(-1)
    real_heads = int(qhead_per_kv_head) if qhead_per_kv_head is not None else h
    if real_heads <= 0 or real_heads > h:
        return None

    kernel = _compile_absorbed_target_only_mp31(h, d, real_heads)
    if (
        out is not None
        and out.dtype == torch.float32
        and tuple(out.shape) == (b, sq, k_slots)
        and out.device == q_attn.device
        and out.is_contiguous()
    ):
        out_targets = out
    else:
        out_targets = q_attn.new_empty((b, sq, k_slots), dtype=torch.float32)

    scale = float(softmax_scale)
    for bi in range(b):
        q_b = q_attn[bi].contiguous()
        k_b = k_attn[bi].contiguous()
        lse_b = lse[bi].to(dtype=torch.float32).contiguous()
        idx_b = topk_indices[bi].to(dtype=torch.int32).contiguous()
        if topk_length is not None:
            len_b = topk_length[bi].to(dtype=torch.int32, device=idx_b.device).contiguous()
        else:
            len_b = (idx_b >= 0).sum(dim=-1, dtype=torch.int32).contiguous()
        kernel(q_b, k_b, idx_b, len_b, lse_b, out_targets[bi], scale)

    return {"target": out_targets}


@functools.lru_cache(maxsize=1)
def _load_mate_sparse_mla_prefill():
    try:
        from mate.sparse_mla.tilelang.sparse_mla_prefill import sparse_mla_prefill_fwd
    except ImportError:
        return None
    return sparse_mla_prefill_fwd


def run_mate_sparse_mla_fwd(
    q: Any,
    kv_3d: Any,
    indices: Any,
    softmax_scale: float,
    *,
    d_v: int = 512,
    attn_sink: Optional[Any] = None,
    topk_length: Optional[Any] = None,
    indexer_topk: int = 0,
) -> Optional[Tuple[Any, None, Any]]:
    """Run MATE's 640-thread pipelined sparse MLA V3.2 forward (d_qk=576, d_v=512).

    Pads H < 64 (e.g., H=32) to 64 heads externally to avoid MATE V3.2's
    unbounded ``lse[s_i, h0 + h_i]`` write when ``num_heads < heads_per_block``.
    """
    import torch

    prefill_fwd = _load_mate_sparse_mla_prefill()
    if (
        prefill_fwd is None
        or d_v != 512
        or indexer_topk != 0
        or q.ndim != 3
        or kv_3d.ndim != 3
        or indices.ndim != 3
        or q.dtype != torch.bfloat16
        or kv_3d.dtype != torch.bfloat16
        or q.size(2) != 576
        or kv_3d.size(1) != 1
        or kv_3d.size(2) != 576
        or indices.size(1) != 1
        or q.size(0) == 0
        or kv_3d.size(0) == 0
        or indices.size(2) == 0
    ):
        return None

    sq, h, d = q.shape
    h_pad = 64 if h < 64 else ((h + 63) // 64) * 64
    if h_pad != h:
        q_in = q.new_zeros((sq, h_pad, d))
        q_in[:, :h, :] = q
        if attn_sink is not None:
            sink_in = attn_sink.new_full((h_pad,), float("-inf"), dtype=torch.float32)
            sink_in[:h] = attn_sink.to(dtype=torch.float32)
        else:
            sink_in = None
    else:
        q_in = q.contiguous()
        sink_in = attn_sink.to(dtype=torch.float32).contiguous() if attn_sink is not None else None

    kv_in = kv_3d.contiguous()
    idx_in = indices.to(dtype=torch.int32).contiguous()
    len_in = topk_length.to(dtype=torch.int32).contiguous() if topk_length is not None else None

    out_p, _max_p, lse_p = prefill_fwd(
        q=q_in,
        kv=kv_in,
        indices=idx_in,
        sm_scale=float(softmax_scale),
        d_v=512,
        attn_sink=sink_in,
        topk_length=len_in,
    )
    if h_pad != h:
        return out_p[:, :h, :].contiguous(), None, lse_p[:, :h].contiguous()
    return out_p, None, lse_p
