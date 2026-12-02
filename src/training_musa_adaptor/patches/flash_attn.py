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
            'bwd_backend: str = "auto"',
            'if bwd_backend not in ("auto", "mubin", "tilelang"):',
        )
        is not True
        or module_source_contains(
            "mate.flash_attention.backward",
            "q.ndim == 4",
            "return tilelang_backward(*args, **kwargs)",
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
                # Explicit: the measured mutlass forward and TileLang backward,
                # never the downloadable MUBIN kernels selected by "auto".
                backend="mutlass",
                bwd_backend="tilelang",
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


PATCHES = (
    AttrPatch(
        id="flash-attn.dense-gqa.native-mate.musa",
        target="flash_attn.flash_attn_interface:flash_attn_func",
        replace=replace_dense_gqa,
        rebind_prefixes=("transformer_engine.pytorch", "transformers", "flash_attn"),
        version_gates=(
            "flash-attn >=2.8.3,<2.9",
            "mate >=0.2.8,<0.2.9",
            "torch_musa >=2.9.0,<2.14",
        ),
        rationale="MUSA 256-wide dense flash GQA backward corrupts gradients; even equal-head expansion still produces NaN dK/dV inside native muDNN backward with finite inputs during real DPO training.",
        strategy="For plain BF16 MUSA dense equal-length 256-wide GQA without dropout/sliding-window/softcap/alibi/aux outputs, select MATE native dense GQA before execution. Preserve scale, causal, deterministic, no_grad/recompute and original K/V gradients; canonicalize the equivalent full causal window; request MATE's mutlass forward and TileLang backward explicitly. Unsupported calls delegate, vendor errors propagate without retry. 128-wide calls retain their original SDK path; MATE 128-wide asynchronous distributed training faults are excluded.",
        upstream="FlashAttention v2.7.4.post1/v2.8.2/v2.8.3 public BSHD contract; vendor 2.8.3.post2 MUSA dense dispatcher (flash_attn_interface identical to post1; post2 still corrupts 256-wide GQA dQ/dK/dV). MATE 0.2.8 mha_interface/backward audited: dense BSHD input is accepted, backend='auto' may pick downloadable MUBIN kernels (not for D256), backward 'tilelang' is explicit; the 0.2.8 release line is gate-enabled, with factory source fingerprints and known metadata required. TE 2.13 imports this callable by value. See SWIFT_NEXTVIDEO_FIX_2026-10-20.md for revisions and captures. Torch/MUSA 2.13.0.post1: flash-attn 2.8.3.post4 flash_attn_func BSHD signature audited identical to 2.8.3.post2; native 256-wide dense remains defective on 2.13 — small-shape GQA returns clean numerics but the first equal-head MHA S=512 case hard-crashes (SIGFPE, exit 136, before any case output; the 2.9-era NaN dK/dV corruption persists in aggravated form), so <2.14 is the audited conservative upper boundary of the torch_musa window.",
        remove_when="Native 256-wide muDNN GQA forward and all gradients match independent references across real Qwen inputs and allocation histories, and original SFT/CPT/DPO scripts pass with this ID disabled.",
    ),
)
