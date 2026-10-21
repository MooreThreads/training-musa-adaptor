"""Select audited native MATE paths for MUSA FlashAttention calls."""

from __future__ import annotations

import functools
from typing import Any

from .._engine import AttrPatch
from .._engine.compat import distribution_version, module_source_contains


def replace_dense_gqa(original: Any) -> Any:
    if any(
        distribution_version(name) is None
        for name in ("flash-attn", "mate", "torch", "torch-musa")
    ):
        return None
    if (
        module_source_contains(
            "flash_attn.flash_attn_interface",
            "from flash_attn.backends import musa as flash_attn_musa",
            "return flash_attn_musa.dense_fwd(",
        )
        is not True
    ):
        return None
    if (
        module_source_contains(
            "mate.mha_interface",
            "if q.dim() == 4:",
            "use_tilelang_bwd = headdim == v.shape[-1] and headdim in (128, 256)",
        )
        is not True
    ):
        return None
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
        if (
            all(type(t) is torch.Tensor for t in (q, k, v))
            and all(t.layout == torch.strided and t.ndim == 4 for t in (q, k, v))
            and q.device.type == "musa"
            and k.device == v.device == q.device
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and q.shape[0] == k.shape[0] == v.shape[0]
            and q.shape[0] > 0
            and q.shape[1] == k.shape[1] == v.shape[1]
            and q.shape[1] > 0
            and q.shape[-1] == k.shape[-1] == v.shape[-1]
            and q.shape[-1] == 256
            and k.shape[2] == v.shape[2]
            and k.shape[2] > 0
            and q.shape[2] > k.shape[2]
            and q.shape[2] % k.shape[2] == 0
            and dropout_p == 0.0
            and softcap == 0.0
            and alibi_slopes is None
            and (window_size == (-1, -1) or (causal is True and window_size == (-1, 0)))
            and return_attn_probs is False
        ):
            # Both 256-wide muDNN GQA and its equal-head MHA workaround produced
            # NaN dK/dV in real training with finite Q/K/V, dO, output and LSE.
            # MATE accepts dense BSHD directly and owns native GQA backward.
            # Choose before execution, equally in no_grad and recompute.
            from mate.mha_interface import flash_attn_varlen_func as mate_attention

            return mate_attention(
                q,
                k,
                v,
                softmax_scale=softmax_scale,
                causal=causal,
                window_size=(-1, -1),
                deterministic=deterministic,
            )
        return original(
            q,
            k,
            v,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            deterministic=deterministic,
            return_attn_probs=return_attn_probs,
        )

    return flash_attn_func


def replace_causal_varlen_window(original: Any) -> Any:
    if distribution_version("mate") is None or (
        module_source_contains(
            "flash_attn.backends.musa",
            "def should_use_mate_varlen(",
            "window_size == (-1, -1)",
        )
        is not True
    ):
        return None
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
        if (
            causal is True
            and window_size == (-1, 0)
            and dropout_p == 0.0
            and softcap == 0.0
            and alibi_slopes is None
            and return_attn_probs is False
            and block_table is None
            and all(type(t) is torch.Tensor for t in (q, k, v))
            and all(t.ndim == 3 and t.shape[-1] == 256 for t in (q, k, v))
            and q.device.type == "musa"
            and q.device == k.device == v.device
            and q.dtype == k.dtype == v.dtype
            and q.dtype in (torch.bfloat16, torch.float16)
        ):
            # TE expresses full causal attention as (-1, 0). With causal=True,
            # (-1, -1) has the identical mask, and reaches the vendor MATE route.
            # This also holds in no_grad/checkpoint's initial forward.
            window_size = (-1, -1)
        return original(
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
            alibi_slopes=alibi_slopes,
            deterministic=deterministic,
            return_attn_probs=return_attn_probs,
            block_table=block_table,
        )

    return flash_attn_varlen_func


PATCHES = (
    AttrPatch(
        id="flash-attn.dense-gqa.native-mate.musa",
        target="flash_attn.flash_attn_interface:flash_attn_func",
        replace=replace_dense_gqa,
        rebind_prefixes=("transformer_engine.pytorch", "transformers", "flash_attn"),
        version_gates=(
            "flash-attn ==2.8.3.post1",
            "mate ==0.2.4",
            "torch >=2.9.0,<2.9.1",
            "torch_musa >=2.9.0,<2.9.1",
        ),
        rationale="MUSA 256-wide dense flash GQA backward corrupts gradients; even equal-head expansion still produces NaN dK/dV inside native muDNN backward with finite inputs during real DPO training.",
        strategy="For plain BF16 MUSA dense equal-length 256-wide GQA without dropout/sliding-window/softcap/alibi/aux outputs, select MATE native dense GQA before execution. Preserve scale, causal, deterministic, no_grad/recompute and original K/V gradients; canonicalize the equivalent full causal window. Unsupported calls delegate, vendor errors propagate without retry. 128-wide calls retain their original SDK path; MATE 128-wide asynchronous distributed training faults are excluded. MATE TileLang compiler compatibility remains separately selectable.",
        upstream="FlashAttention v2.7.4.post1/v2.8.2/v2.8.3 public BSHD contract; installed 2.8.3.post1 MUSA dense dispatcher. MATE v0.2.3-v0.2.6 public signatures and backward sources audited: 0.2.4 extends TileLang backward from 256 to 128/256 and forwards deterministic; only installed 0.2.4 is enabled, with source fingerprints and known metadata required. TE 2.13 imports this callable by value. See SWIFT_NEXTVIDEO_FIX_2026-10-20.md for revisions and captures.",
        remove_when="Native 256-wide muDNN GQA forward and all gradients match independent references across real Qwen inputs and allocation histories, and original SFT/CPT/DPO scripts pass with this ID disabled.",
    ),
    AttrPatch(
        id="flash-attn.varlen-causal-window.musa",
        target="flash_attn.flash_attn_interface:flash_attn_varlen_func",
        replace=replace_causal_varlen_window,
        rebind_prefixes=("transformer_engine.pytorch", "transformers", "flash_attn"),
        version_gates=(
            "flash-attn ==2.8.3.post1",
            "mate ==0.2.4",
            "torch >=2.9.0,<2.9.1",
            "torch_musa >=2.9.0,<2.9.1",
        ),
        rationale="TE's full causal (-1,0) window misses the vendor MATE selector, sending 256-wide THD attention to muDNN which rejects that head dimension.",
        strategy="Only for plain half/bfloat16 MUSA 256-wide THD with causal=True and no extra features, canonicalize (-1,0) to the exactly equivalent (-1,-1) and call the captured public varlen function. Retain native MATE, offsets, gradients, no_grad/recompute, scale and deterministic behavior. Do not alter actual sliding windows, read offsets on host or retry errors.",
        upstream="FlashAttention v2.7.4.post1/v2.8.2/v2.8.3 varlen signature and causal/window semantics; installed MUSA should_use_mate_varlen requires (-1,-1). TE 2.13 check_set_window_size maps padding_causal to (-1,0). The original 35B CPT reaches muDNN's head-dimension rejection at its first forward.",
        remove_when="The vendor MATE selector accepts equivalent full causal windows natively; verify original TE padding-free CPT and no_grad/recompute against independent packed references with this patch disabled.",
    ),
)
