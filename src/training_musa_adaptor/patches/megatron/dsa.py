"""MP31 (S5000) DeepSeek Sparse Attention adaptation backed by mudnn_frontend.

Routes Megatron-Core's native ``dsa_cudnn_kernels`` (``DSA_BACKEND=cudnn``,
including PR #6793/#9414/#9059 CLI and zigzag CP) and Warmup Dense KL
(``dsa_tilelang_kernels.run_fused_dense_indexer_loss``) directly to Moore
Threads' ``mudnn.DSA`` MP31 kernels, plus provides the BF16 normalized
Walsh-Hadamard transform when ``fast_hadamard_transform`` is unavailable.
"""

from __future__ import annotations

import functools
import inspect
import math
from typing import Any

from ..._engine import AttrPatch

_MEG = ">=0.19,<0.21"
_MUSA = ">=2.9,<2.14"


def _mp31_live() -> bool:
    import torch

    return (
        hasattr(torch, "musa")
        and torch.musa.is_available()
        and torch.musa.get_device_capability() == (3, 1)
    )


def _import_mudnn_dsa():
    try:
        from mudnn import DSA
    except ImportError:
        return None
    return DSA


# ---------------------------------------------------------------------------
# 1. Normalized Walsh-Hadamard transform (no NVIDIA fast_hadamard_transform)
# ---------------------------------------------------------------------------
def _fwht(x):
    n = x.size(-1)
    y = x.reshape(-1, n).float()
    step = 1
    while step < n:
        y = y.view(-1, n // (2 * step), 2, step)
        left, right = y[:, :, 0, :], y[:, :, 1, :]
        y = x.new_empty(y.shape, dtype=y.dtype)
        y[:, :, 0, :] = left + right
        y[:, :, 1, :] = left - right
        step *= 2
    return (y.reshape(x.shape) * (1.0 / math.sqrt(n))).to(x.dtype)


@functools.lru_cache(maxsize=1)
def _normalized_hadamard():
    import torch

    class _NormalizedHadamard(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return _fwht(x)

        @staticmethod
        def backward(ctx, grad_output):
            return _fwht(grad_output)

    return _NormalizedHadamard


def _dsa_hadamard_rotation(original):
    if not _mp31_live() or original.__globals__.get("hadamard_transform") is not None:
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


# ---------------------------------------------------------------------------
# 2. Thin mudnn.DSA <-> Megatron dsa_cudnn_kernels adapter (MP31)
# ---------------------------------------------------------------------------
class _MudnnDsaAdapter:
    """Adapt ``mudnn.DSA`` MP31 wrappers to Megatron's ``CudnnDsaInterface``."""

    def __init__(self, dsa_ns: Any) -> None:
        self._dsa = dsa_ns

    def __getattr__(self, name: str) -> Any:
        return getattr(self._dsa, name)

    def indexer_backward_wrapper(
        self,
        index_q,
        weights,
        index_k,
        attn_score,
        index_score,
        topk_indices,
        grad_loss=None,
        sm_scale: float = 1.0,
        loss_coeff: float = 1.0,
        block_I=None,
        topk_indices_global: bool = False,
        d_index_q=None,
        d_weights=None,
        d_index_k=None,
        stream=None,
        *,
        backend: str = "default",
    ):
        import torch

        orig_w_dtype = weights.dtype
        w_bf16 = weights if orig_w_dtype == index_q.dtype else weights.to(index_q.dtype)
        b = index_q.size(0)
        sk = index_k.size(1)

        # MP31 native indexer backward uses block_I=64 (default) and per-batch local IDs.
        # Note: dsa_cudnn_kernels sets invalid slots to 0 AFTER adding batch offsets, so
        # only subtract offsets where topk_indices >= offsets.
        if topk_indices_global and b > 1:
            offsets = (
                torch.arange(b, device=topk_indices.device, dtype=topk_indices.dtype)
                .view(b, 1, 1)
                .mul(sk)
            )
            local_ids = torch.where(
                topk_indices >= offsets, topk_indices - offsets, topk_indices
            ).contiguous()
        else:
            local_ids = topk_indices

        res = self._dsa.indexer_backward_wrapper(
            index_q,
            w_bf16,
            index_k,
            attn_score,
            index_score,
            local_ids,
            grad_loss=grad_loss,
            sm_scale=sm_scale,
            loss_coeff=loss_coeff,
            block_I=None,
            topk_indices_global=False,
            d_index_q=d_index_q,
            d_weights=d_weights,
            d_index_k=d_index_k,
            stream=stream,
            backend=backend,
        )
        if orig_w_dtype != w_bf16.dtype and "d_weights" in res:
            res = dict(res)
            res["d_weights"] = res["d_weights"].to(orig_w_dtype)
        return res

    def sparse_attn_score_recompute_wrapper(
        self,
        q_attn,
        k_attn,
        lse,
        topk_indices,
        softmax_scale: float,
        qhead_per_kv_head=None,
        topk_length=None,
        topk_indices_global: bool = False,
        out=None,
        stream=None,
    ):
        """Fast MP31 path: reuse absorbed sparse_attention_backward(dO=0) (~185x faster than PyTorch fallback)."""
        import torch

        if (
            q_attn.ndim == 4
            and k_attn.ndim == 3
            and q_attn.dtype == torch.bfloat16
            and k_attn.dtype == torch.bfloat16
            and q_attn.size(2) in (32, 64)
            and q_attn.size(3) in (512, 576)
            and not topk_indices_global
        ):
            b, sq, h, _d = q_attn.shape
            k_slots = topk_indices.size(-1)
            real_heads = int(qhead_per_kv_head) if qhead_per_kv_head is not None else h
            sink = q_attn.new_full((h,), float("-inf"), dtype=torch.float32)
            out_targets = q_attn.new_empty((b, sq, k_slots), dtype=torch.float32)
            dummy_out = q_attn.new_empty((sq, h, 512))
            zero_do = torch.zeros_like(dummy_out)
            for bi in range(b):
                idx_b = topk_indices[bi].contiguous()
                len_b = (
                    topk_length[bi].to(dtype=torch.int32, device=idx_b.device).contiguous()
                    if topk_length is not None
                    else (idx_b >= 0).sum(dim=-1, dtype=torch.int32).contiguous()
                )
                if bool((len_b > 0).all().item()):
                    res_b = self._dsa.sparse_attention_backward_wrapper(
                        q_attn[bi].contiguous(),
                        k_attn[bi].contiguous(),
                        dummy_out,
                        zero_do,
                        lse[bi].contiguous(),
                        sink,
                        idx_b,
                        softmax_scale=softmax_scale,
                        topk_length=len_b,
                        return_cli_target=True,
                        cli_target_head_count=real_heads,
                    )
                    out_targets[bi].copy_(res_b["cli_target"])
                else:
                    out_targets[bi].zero_()
                    valid_rows = torch.nonzero(len_b > 0, as_tuple=False).flatten()
                    if valid_rows.numel() > 0:
                        nv = valid_rows.numel()
                        res_b = self._dsa.sparse_attention_backward_wrapper(
                            q_attn[bi].index_select(0, valid_rows).contiguous(),
                            k_attn[bi].contiguous(),
                            dummy_out[:nv],
                            zero_do[:nv],
                            lse[bi].index_select(0, valid_rows).contiguous(),
                            sink,
                            idx_b.index_select(0, valid_rows).contiguous(),
                            softmax_scale=softmax_scale,
                            topk_length=len_b.index_select(0, valid_rows).contiguous(),
                            return_cli_target=True,
                            cli_target_head_count=real_heads,
                        )
                        out_targets[bi].index_copy_(0, valid_rows, res_b["cli_target"])
            return {"target": out_targets}
        return self._dsa.sparse_attn_score_recompute_wrapper(
            q_attn,
            k_attn,
            lse,
            topk_indices,
            softmax_scale,
            qhead_per_kv_head=qhead_per_kv_head,
            topk_length=topk_length,
            topk_indices_global=topk_indices_global,
            out=out,
            stream=stream,
        )


def _patch_missing_cudnn_dsa_deps(original):
    if not _mp31_live() or _import_mudnn_dsa() is None:
        return None

    @functools.wraps(original)
    def _missing_cudnn_dsa_kernel_dependencies():
        return []

    return _missing_cudnn_dsa_kernel_dependencies


def _patch_ensure_dsa_namespace(original):
    dsa_ns = _import_mudnn_dsa()
    if not _mp31_live() or dsa_ns is None:
        return None
    ns = original.__globals__
    adapter = _MudnnDsaAdapter(dsa_ns)

    @functools.wraps(original)
    def _ensure_dsa_namespace():
        if ns.get("_cudnn_dsa") is None:
            ns["_cudnn_dsa"] = adapter

    return _ensure_dsa_namespace


def _patch_cudnn_frontend_version(original):
    if not _mp31_live() or _import_mudnn_dsa() is None:
        return None

    @functools.wraps(original)
    def _cudnn_frontend_version():
        return (1, 33)

    return _cudnn_frontend_version


def _patch_device_sm(original):
    if not _mp31_live() or _import_mudnn_dsa() is None:
        return None

    @functools.wraps(original)
    def _device_sm(device_index: int):
        return (9, 0)

    return _device_sm


def _patch_cli_support(original):
    dsa_ns = _import_mudnn_dsa()
    if not _mp31_live() or dsa_ns is None:
        return None

    @functools.wraps(original)
    def supports_fused_cli_target_in_attention_backward() -> bool:
        try:
            params = inspect.signature(dsa_ns.sparse_attention_backward_wrapper).parameters
        except (AttributeError, TypeError, ValueError):
            return False
        return "return_cli_target" in params and "cli_target_head_count" in params

    return supports_fused_cli_target_in_attention_backward


def _patch_ensure_flash_mla(original):
    dsa_ns = _import_mudnn_dsa()
    if not _mp31_live() or dsa_ns is None:
        return None
    ns = original.__globals__

    def _mudnn_flash_mla_sparse_fwd(
        q,
        kv_3d,
        indices,
        softmax_scale,
        *,
        d_v: int = 512,
        attn_sink=None,
        topk_length=None,
        indexer_topk: int = 0,
    ):
        res = dsa_ns.sparse_attention_forward_wrapper(
            q,
            kv_3d.squeeze(1).contiguous(),
            indices.squeeze(1).contiguous(),
            softmax_scale=softmax_scale,
            topk_length=topk_length,
            attn_sink=attn_sink,
            indexer_topk=indexer_topk,
        )
        return res["out"], None, res["lse"]

    @functools.wraps(original)
    def _ensure_flash_mla():
        if ns.get("_flash_mla_sparse_fwd") is None:
            ns["_flash_mla_sparse_fwd"] = _mudnn_flash_mla_sparse_fwd

    return _ensure_flash_mla


def _patch_flash_mla_head_padding(original):
    if not _mp31_live() or _import_mudnn_dsa() is None:
        return None

    @functools.wraps(original)
    def _flash_mla_head_padding(num_heads: int):
        if num_heads in (32, 64):
            return num_heads
        return original(num_heads)

    return _flash_mla_head_padding


def _patch_pad_attn_target_heads(original):
    if not _mp31_live() or _import_mudnn_dsa() is None:
        return None

    @functools.wraps(original)
    def _pad_attn_target_heads(q_attn_bshd, lse):
        actual_heads = q_attn_bshd.size(2)
        if actual_heads in (32, 64):
            return q_attn_bshd.contiguous(), lse.contiguous(), actual_heads
        return original(q_attn_bshd, lse)

    return _pad_attn_target_heads


def _patch_pad_indexer_heads_for_backward(original):
    if not _mp31_live() or _import_mudnn_dsa() is None:
        return None

    @functools.wraps(original)
    def _pad_indexer_heads_for_backward(q_bshd, w_bsh):
        actual_heads = q_bshd.size(2)
        if actual_heads >= 8 and actual_heads % 8 == 0:
            return q_bshd.contiguous(), w_bsh.contiguous(), actual_heads
        return original(q_bshd, w_bsh)

    return _pad_indexer_heads_for_backward


# ---------------------------------------------------------------------------
# 3. Warmup Dense KL -> mudnn.DSA.dense_indexer_kl_loss_wrapper
# ---------------------------------------------------------------------------
def _patch_warmup_dense_indexer_loss(original):
    dsa_ns = _import_mudnn_dsa()
    if not _mp31_live() or dsa_ns is None or not hasattr(dsa_ns, "dense_indexer_kl_loss_wrapper"):
        return None

    @functools.wraps(original)
    def run_fused_dense_indexer_loss(
        q,
        k,
        weights,
        starts,
        ends,
        query,
        key,
        softmax_scale: float,
        loss_coeff: float,
        pg_collection,
        query_valid_rows=None,
        calculate_per_token_loss: bool = False,
        use_relu: bool = True,
    ):
        from megatron.core.transformer.experimental_attention_variant import dsa_kernels
        from megatron.core.utils import get_pg_size

        if get_pg_size(pg_collection.tp) > 1:
            return original(
                q=q,
                k=k,
                weights=weights,
                starts=starts,
                ends=ends,
                query=query,
                key=key,
                softmax_scale=softmax_scale,
                loss_coeff=loss_coeff,
                pg_collection=pg_collection,
                query_valid_rows=query_valid_rows,
                calculate_per_token_loss=calculate_per_token_loss,
                use_relu=use_relu,
            )
        dsa_kernels.log_fused_kernel_hit_once(
            "mudnn", "dense_indexer_kl_loss", f"sq={q.size(0)},sk={k.size(0)},b={q.size(1)}"
        )
        return dsa_ns.dense_indexer_kl_loss_wrapper(
            q=q,
            k=k,
            weights=weights,
            starts=starts,
            ends=ends,
            query=query,
            key=key,
            softmax_scale=softmax_scale,
            loss_coeff=loss_coeff,
            pg_collection=pg_collection,
            query_valid_rows=query_valid_rows,
            calculate_per_token_loss=calculate_per_token_loss,
            use_relu=use_relu,
        )

    return run_fused_dense_indexer_loss


_MOD_UTILS = "megatron.core.utils"
_MOD_DSA = "megatron.core.transformer.experimental_attention_variant.dsa"
_MOD_CUDNN = "megatron.core.transformer.experimental_attention_variant.dsa_cudnn_kernels"
_MOD_TL = "megatron.core.transformer.experimental_attention_variant.dsa_tilelang_kernels"
_REBIND = ("megatron.core.transformer.experimental_attention_variant",)
_GATES = (f"megatron-core {_MEG}", f"torch_musa {_MUSA}")

PATCHES: tuple[AttrPatch, ...] = (
    AttrPatch(
        id="megatron.dsa.hadamard-rotation",
        target=f"{_MOD_DSA}:rotate_activation",
        rebind_prefixes=_REBIND,
        replace=_dsa_hadamard_rotation,
        rationale="BF16 normalized Walsh-Hadamard transform on MP31 when fast_hadamard_transform is absent.",
        strategy="Run FP32 Sylvester butterflies on device and cast back to BF16 while preserving autograd.",
        upstream="Megatron-Core 0.19.2 experimental_attention_variant/dsa.py rotate_activation.",
        remove_when="fast_hadamard_transform is shipped and verified on MUSA.",
        version_gates=_GATES,
    ),
    AttrPatch(
        id="megatron.dsa.mudnn-cudnn-deps",
        target=f"{_MOD_UTILS}:_missing_cudnn_dsa_kernel_dependencies",
        rebind_prefixes=("megatron.core",),
        replace=_patch_missing_cudnn_dsa_deps,
        rationale="Satisfy Megatron dsa_kernel_backend=cudnn dependency probe when mudnn.DSA is installed on MP31.",
        strategy="Return empty missing-dependency list on MP31 when mudnn.DSA is importable.",
        upstream="Megatron-Core 0.19.2 utils.py _missing_cudnn_dsa_kernel_dependencies.",
        remove_when="Megatron-Core recognizes mudnn.DSA in _missing_cudnn_dsa_kernel_dependencies.",
        version_gates=_GATES,
    ),
    AttrPatch(
        id="megatron.dsa.mudnn-cudnn-namespace",
        target=f"{_MOD_CUDNN}:_ensure_dsa_namespace",
        rebind_prefixes=_REBIND,
        replace=_patch_ensure_dsa_namespace,
        rationale="Bind Megatron dsa_cudnn_kernels._cudnn_dsa to mudnn.DSA on MP31.",
        strategy="Inject thin _MudnnDsaAdapter adapting MP31 indexer_backward and sparse_attn_score_recompute.",
        upstream="Megatron-Core 0.19.2 experimental_attention_variant/dsa_cudnn_kernels.py _ensure_dsa_namespace.",
        remove_when="Megatron-Core discovers mudnn.DSA natively.",
        version_gates=_GATES,
    ),
    AttrPatch(
        id="megatron.dsa.mudnn-cudnn-version",
        target=f"{_MOD_CUDNN}:_cudnn_frontend_version",
        rebind_prefixes=_REBIND,
        replace=_patch_cudnn_frontend_version,
        rationale="Report compatible cuDNN FE version (1, 33) for mudnn.DSA on MP31.",
        strategy="Enable bottom-right q_causal_offsets alignment supported natively by mudnn.DSA.",
        upstream="Megatron-Core 0.19.2 experimental_attention_variant/dsa_cudnn_kernels.py _cudnn_frontend_version.",
        remove_when="Megatron-Core queries mudnn version directly.",
        version_gates=_GATES,
    ),
    AttrPatch(
        id="megatron.dsa.mudnn-device-sm",
        target=f"{_MOD_CUDNN}:_device_sm",
        rebind_prefixes=_REBIND,
        replace=_patch_device_sm,
        rationale="Route MP31 mudnn.DSA through SM90 capability branch in dsa_cudnn_kernels.",
        strategy="Return (9, 0) on MP31 when mudnn.DSA is installed.",
        upstream="Megatron-Core 0.19.2 experimental_attention_variant/dsa_cudnn_kernels.py _device_sm.",
        remove_when="Megatron-Core recognizes MP31 capability in dsa_cudnn_kernels.",
        version_gates=_GATES,
    ),
    AttrPatch(
        id="megatron.dsa.mudnn-cli-support",
        target=f"{_MOD_CUDNN}:supports_fused_cli_target_in_attention_backward",
        rebind_prefixes=_REBIND,
        replace=_patch_cli_support,
        rationale="Enable PR #9414 fused CLI target emission via mudnn.DSA on MP31.",
        strategy="Check mudnn.DSA.sparse_attention_backward_wrapper return_cli_target signature.",
        upstream="Megatron-Core PR #9414 dsa_cudnn_kernels.py supports_fused_cli_target_in_attention_backward.",
        remove_when="Megatron-Core checks backend CLI capability without hardcoded SM90 gate.",
        version_gates=_GATES,
    ),
    AttrPatch(
        id="megatron.dsa.mudnn-flash-mla",
        target=f"{_MOD_CUDNN}:_ensure_flash_mla",
        rebind_prefixes=_REBIND,
        replace=_patch_ensure_flash_mla,
        rationale="Route flash_mla_sparse_fwd to mudnn.DSA.sparse_attention_forward_wrapper on MP31.",
        strategy="Return (out, None, lse) matching FlashMLA sparse forward tuple.",
        upstream="Megatron-Core 0.19.2 experimental_attention_variant/dsa_cudnn_kernels.py _ensure_flash_mla.",
        remove_when="Megatron-Core dispatches sparse MLA forward via mudnn.DSA directly.",
        version_gates=_GATES,
    ),
    AttrPatch(
        id="megatron.dsa.mudnn-native-heads",
        target=f"{_MOD_CUDNN}:_flash_mla_head_padding",
        rebind_prefixes=_REBIND,
        replace=_patch_flash_mla_head_padding,
        rationale="Use MP31 native H=32/64 without SM90 64-head padding overhead.",
        strategy="Return num_heads unchanged for 32 and 64.",
        upstream="Megatron-Core 0.19.2 experimental_attention_variant/dsa_cudnn_kernels.py _flash_mla_head_padding.",
        remove_when="Megatron-Core queries native head support from backend.",
        version_gates=_GATES,
    ),
    AttrPatch(
        id="megatron.dsa.mudnn-native-target-heads",
        target=f"{_MOD_CUDNN}:_pad_attn_target_heads",
        rebind_prefixes=_REBIND,
        replace=_patch_pad_attn_target_heads,
        rationale="Avoid 32->64 padding in owner attention target recompute on MP31.",
        strategy="Keep H=32/64 contiguous without head padding.",
        upstream="Megatron-Core 0.19.2 experimental_attention_variant/dsa_cudnn_kernels.py _pad_attn_target_heads.",
        remove_when="Megatron-Core queries native head support from backend.",
        version_gates=_GATES,
    ),
    AttrPatch(
        id="megatron.dsa.mudnn-native-indexer-heads",
        target=f"{_MOD_CUDNN}:_pad_indexer_heads_for_backward",
        rebind_prefixes=_REBIND,
        replace=_patch_pad_indexer_heads_for_backward,
        rationale="Avoid 32->64 padding in MP31 SQMMA indexer backward.",
        strategy="Keep H>=8 multiples of 8 contiguous without padding.",
        upstream="Megatron-Core 0.19.2 experimental_attention_variant/dsa_cudnn_kernels.py _pad_indexer_heads_for_backward.",
        remove_when="Megatron-Core queries native indexer head support from backend.",
        version_gates=_GATES,
    ),
    AttrPatch(
        id="megatron.dsa.mudnn-warmup-dense-kl",
        target=f"{_MOD_TL}:run_fused_dense_indexer_loss",
        rebind_prefixes=_REBIND,
        replace=_patch_warmup_dense_indexer_loss,
        rationale="Route 021 Warmup Dense KL to mudnn.DSA.dense_indexer_kl_loss_wrapper on MP31.",
        strategy="Delegate TP=1 dense warmup KL directly to mudnn.DSA.dense_indexer_kl_loss_wrapper.",
        upstream="021-dsa-warmup-4b4acac9a.patch dsa_tilelang_kernels.py run_fused_dense_indexer_loss.",
        remove_when="Megatron-Core supports mudnn.DSA warmup dense KL natively.",
        version_gates=_GATES,
    ),
)
