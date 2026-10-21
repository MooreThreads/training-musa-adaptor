"""Materialize singleton pooling queries before their existing projection."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch


def _query_layout_mode(query: Any) -> Any:
    import torch
    from torch.overrides import TorchFunctionMode

    expand = torch.Tensor.expand

    class QueryLayout(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if (
                func is expand
                and args
                and args[0] is query
                and type(query) in (torch.Tensor, torch.nn.Parameter)
                and type(result) is torch.Tensor
                and result.device.type == "musa"
                and result.dtype in (torch.float32, torch.float16, torch.bfloat16)
                and result.ndim == 3
                and result.shape[0] > 1
                and result.shape[1] == 1
                and result.stride(0) == 0
            ):
                return result.contiguous()
            return result

    return QueryLayout()


def replace_videoprism_pool_query(original: Any) -> Any:
    @functools.wraps(original)
    def forward(self, hidden_states, attention_mask=None, **kwargs):
        with _query_layout_mode(self.pooling_attention_query):
            return original(self, hidden_states, attention_mask, **kwargs)

    return forward


def replace_timm_pool_query(original: Any) -> Any:
    @functools.wraps(original)
    def forward(self, x, attn_mask=None):
        with _query_layout_mode(self.latent):
            return original(self, x, attn_mask)

    return forward


PATCHES = (
    AttrPatch(
        id="transformers.videoprism.pool-query.contiguous",
        target="transformers.models.videoprism.modeling_videoprism:VideoPrismMultiheadAttentionPoolingHead.forward",
        replace=replace_videoprism_pool_query,
        version_gates=("transformers>=5.16.1,<5.20", "torch_musa>=2.9.0,<2.9.1"),
        rationale="The singleton pooling query expands to batch stride zero; MUSA 2.9 linear projection fails in MmCall for this layout.",
        strategy="Scope expand interception to this exact query object and copy only plain MUSA floating singleton queries with batch>1 and zero batch stride. Preserve the original forward, projection module hooks, parameters and autograd.",
        upstream="VideoPrism pooling class audited in v5.15.1, v5.16.1 and v5.19.0; device validation is limited to 5.16.1 on MUSA 2.9.",
        remove_when="Native expanded singleton query projection passes forward/backward and original VideoPrism nodes without this patch.",
    ),
    AttrPatch(
        id="timm.attention-pool.query.contiguous",
        target="timm.layers.attention_pool:AttentionPoolLatent.forward",
        replace=replace_timm_pool_query,
        version_gates=("timm==1.0.16", "torch_musa>=2.9.0,<2.9.1"),
        rationale="PE video encoders use timm latent singleton pooling queries whose zero batch stride causes MUSA MmCall failures.",
        strategy="Materialize only the exact expanded latent query inside the original pooling forward; keep q module invocation, hooks, dropout, masks and gradients unchanged. No global Linear replacement.",
        upstream="AttentionPoolLatent.forward compared across timm v1.0.15/v1.0.16/v1.0.17; deployment stays pinned to the device-tested 1.0.16.",
        remove_when="Native singleton expanded query projection passes numeric and gradient checks plus original PE video/audio-video failures.",
    ),
)
