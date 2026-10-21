"""Wider-V FlashAttention repair and verified MiMo local FA3 policy."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch

# HF targets/callers match v5.16.1; public Torch operations and unchanged
# DeepSpeed partitioner re-audited on the 2.9.0.post1 image. <2.9.1 remains
# a conservative review boundary; see IMAGE_VERSION_GATE_AUDIT_2026-10-19.md.


_MISSING = object()


def replace_wide_value_head(original: Any) -> Any:
    """Preserve wider V heads instead of letting negative padding crop them."""
    import inspect

    import torch
    import torch.nn.functional as F

    # 5.19.0 declares the paged-cache argument before **kwargs; earlier lines do
    # not know it, so it is only forwarded when the captured target declares it.
    forwards_cache = "cache" in inspect.signature(original).parameters

    def invoke(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout,
        scaling,
        sliding_window,
        softcap,
        is_causal,
        s_aux,
        kwargs,
        cache=_MISSING,
    ):
        if (
            all(
                type(t) in (torch.Tensor, torch.nn.Parameter)
                for t in (query, key, value)
            )
            and query.device.type == "musa"
            and query.device == key.device == value.device
            and query.dtype == key.dtype == value.dtype
            and query.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and query.ndim == key.ndim == value.ndim == 4
            and query.shape[0] == key.shape[0] == value.shape[0]
            and key.shape[:3] == value.shape[:3]
            and query.shape[-1] == key.shape[-1]
            and value.shape[-1] > query.shape[-1] > 0
            and all(t.numel() > 0 for t in (query, key, value))
        ):
            width = query.shape[-1]
            query = F.pad(query, (0, value.shape[-1] - width))
            key = F.pad(key, (0, value.shape[-1] - width))
            if scaling is None:
                scaling = width**-0.5
        call_kwargs = {
            "dropout": dropout,
            "scaling": scaling,
            "sliding_window": sliding_window,
            "softcap": softcap,
            "is_causal": is_causal,
            "s_aux": s_aux,
            **kwargs,
        }
        if cache is not _MISSING:
            call_kwargs["cache"] = cache
        return original(
            module,
            query,
            key,
            value,
            attention_mask,
            **call_kwargs,
        )

    if forwards_cache:

        @functools.wraps(original)
        def forward(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=0.0,
            scaling=None,
            sliding_window=None,
            softcap=None,
            is_causal=None,
            s_aux=None,
            cache=None,
            **kwargs,
        ):
            return invoke(
                module,
                query,
                key,
                value,
                attention_mask,
                dropout,
                scaling,
                sliding_window,
                softcap,
                is_causal,
                s_aux,
                kwargs,
                cache,
            )

    else:

        @functools.wraps(original)
        def forward(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=0.0,
            scaling=None,
            sliding_window=None,
            softcap=None,
            is_causal=None,
            s_aux=None,
            **kwargs,
        ):
            return invoke(
                module,
                query,
                key,
                value,
                attention_mask,
                dropout,
                scaling,
                sliding_window,
                softcap,
                is_causal,
                s_aux,
                kwargs,
            )

    return forward


def prefer_mimo_local_fa3(original: Any) -> Any:
    import torch

    from ..._engine.compat import module_source_contains

    musa = getattr(torch, "musa", None)
    if (
        musa is None
        or not musa.is_available()
        or torch.version.cuda is not None
        or type(original) is not list
        or original != ["flash_attention_4"]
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
    return ["flash_attention_3", *original]


PATCHES: tuple[AttrPatch, ...] = (
    AttrPatch(
        id="transformers.flash-attention.wide-value-head",
        target="transformers.integrations.flash_attention:flash_attention_forward",
        replace=replace_wide_value_head,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "torch >=2.7.1,<2.9.1,!=2.8.*",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="HF negatively pads and crops V when its head is wider than Q/K, losing channels and breaking MiMo's output projection.",
        strategy="For plain compatible MUSA 4D FP32/half/BF16 inputs with wider V, zero-pad Q/K to V width and preserve the original QK scale before the captured integration function. Preserve V, mask, sinks, kwargs, backend, dtype and gradients; forward the 5.19.0 paged-cache argument only when the captured target declares it, and delegate other calls.",
        upstream="HF flash_attention_forward and MiMo attention audited at v5.15.1/v5.16.0/v5.16.1/v5.17.0/v5.18.0/v5.19.0; 5.19.0 adds the cache=PagedAttentionCache argument and its pre-transpose cache.update call, which the wrapper declares and forwards only on that line. See TRANSFORMERS_MUSA_MIMO_FA3_2026-10-10.md.",
        remove_when="Remove when native HF preserves all wider V channels and asymmetric forward/backward checks pass without this repair.",
    ),
    AttrPatch(
        id="transformers.mimo-v2-flash.local-fa3-compatibility",
        target="transformers.models.mimo_v2_flash.modeling_mimo_v2_flash:MiMoV2FlashPreTrainedModel._compatible_flash_implementations",
        replace=prefer_mimo_local_fa3,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "torch >=2.7.1,<2.9.1,!=2.8.*",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
            "mate >=0.2.3,<0.3",
            "flash-attn-3 >=0.2.3,<0.3",
        ),
        rationale="MiMo lists only FA4 although the audited local MATE-backed FA3 serves its BF16 sink/sliding attention once wider-V integration is repaired.",
        strategy="Prepend local FA3 to a fresh exact FA4-only policy on the verified MUSA stack. Keep explicit FA4 requests and original validation/errors; full training also retains the independent wide-V and MATE sink-gradient repairs.",
        upstream="MiMo compatibility list and attention constructor/forward audited at HF v5.15.1/v5.16.0/v5.16.1/v5.17.0/v5.18.0/v5.19.0 (the FA4-only list is unchanged). Local FA3 provider source audited at MATE v0.2.3/v0.2.5/v0.2.6; exact installed runtime only.",
        remove_when="Remove when upstream admits the equivalent local FA3 provider and original continuation plus asymmetric sink/window training pass without this policy repair.",
    ),
)
