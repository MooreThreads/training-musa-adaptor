"""Use the supported stream-context form for compiled MUSA cache prefetch."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch


def replace_prefetch(original: Any) -> Any:
    if (
        getattr(original, "__module__", None) != "transformers.cache_utils"
        or getattr(original, "__qualname__", None) != "Cache.prefetch"
        or "_is_torch_greater_or_equal_than_2_7"
        not in getattr(getattr(original, "__code__", None), "co_names", ())
    ):
        return None
    import torch

    torch_runtime: Any = torch  # MUSA namespace is supplied by the vendor at runtime.

    @functools.wraps(original)
    def prefetch(self, layer_idx: int, only_non_sliding: bool = True):
        if not torch.compiler.is_compiling():
            return original(self, layer_idx, only_non_sliding)
        # Keep native next-layer selection, including its ValueError when no
        # layer is eligible. Only the context spelling changes for MUSA.
        is_offloaded = [
            not linear and not (only_non_sliding and sliding)
            for linear, sliding in zip(self.is_linear, self.is_sliding)  # noqa: B905
        ]
        try:
            selected = layer_idx + is_offloaded[layer_idx:].index(True)
        except ValueError:
            selected = is_offloaded.index(True)
        layer = self.layers[selected]
        if getattr(getattr(layer, "device", None), "type", None) != "musa":
            return original(self, layer_idx, only_non_sliding)
        with torch_runtime.musa.stream(self.prefetch_stream):
            layer.prefetch()

    return prefetch


PATCHES: tuple[AttrPatch, ...] = (
    AttrPatch(
        id="transformers.cache.musa-prefetch-stream-context",
        target="transformers.cache_utils:Cache.prefetch",
        replace=replace_prefetch,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "torch >=2.9.0,<2.9.1",
            "torch_musa >=2.9.0,<2.9.1",
        ),
        rationale="HF uses direct with Stream on Torch >=2.7; local Dynamo rejects that context while supporting the backend stream(stream) context form.",
        strategy="During compilation, preserve native wraparound/linear/sliding layer selection and use torch.musa.stream for the selected MUSA layer. Preserve eager and non-MUSA execution, original stream identity, transfers, errors and synchronization; never replace default streams with current streams.",
        upstream="Cache.prefetch is AST-identical in HF v5.15.1 through v5.19.0; vendor MUSA StreamContext and Torch StreamContextVariable reviewed. Current device validation is limited to HF 5.16.1 and the 2.9 vendor build.",
        remove_when="Remove when direct Stream contexts compile natively with equivalent prefetch selection, asynchronous transfers, restoration and exception semantics.",
    ),
)


def replace_bart_cross_cache(original: Any) -> Any:
    if (
        getattr(original, "__module__", None)
        != "transformers.models.bart.modeling_bart"
        or getattr(original, "__qualname__", None) != "BartAttention.forward"
        or "cross_attention_cache"
        not in getattr(getattr(original, "__code__", None), "co_names", ())
    ):
        return None
    import torch
    from transformers.cache_utils import EncoderDecoderCache

    torch_runtime: Any = torch

    @functools.wraps(original)
    def forward(
        self,
        hidden_states,
        key_value_states=None,
        past_key_values=None,
        attention_mask=None,
        **kwargs,
    ):
        cross = None
        if (
            type(hidden_states) is torch.Tensor
            and hidden_states.device.type == "musa"
            and not torch.is_grad_enabled()
            and type(key_value_states) is torch.Tensor
            and isinstance(past_key_values, EncoderDecoderCache)
            and past_key_values.is_updated.get(self.layer_idx)
        ):
            candidate = past_key_values.cross_attention_cache
            if (
                candidate.offloading
                and not candidate.is_linear[self.layer_idx]
                and not candidate.is_sliding[self.layer_idx]
            ):
                cross = candidate
                # Reuse bypasses Cache.update, so it must own the same transfer
                # and wait lifecycle explicitly. Never recompute encoder K/V.
                cross.prefetch(self.layer_idx, only_non_sliding=False)
                torch_runtime.musa.default_stream(hidden_states.device).wait_stream(
                    cross.prefetch_stream
                )
        try:
            return original(
                self,
                hidden_states,
                key_value_states=key_value_states,
                past_key_values=past_key_values,
                attention_mask=attention_mask,
                **kwargs,
            )
        finally:
            if cross is not None:
                cross.offload(self.layer_idx, only_non_sliding=False)

    return forward


PATCHES += (
    AttrPatch(
        id="transformers.bart.cross-cache.offload-reuse",
        target="transformers.models.bart.modeling_bart:BartAttention.forward",
        replace=replace_bart_cross_cache,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "torch >=2.9.0,<2.9.1",
            "torch_musa >=2.9.0,<2.9.1",
        ),
        rationale="Bart reuses cross-cache layer keys/values directly after is_updated, bypassing Cache.update's prefetch/offload cycle. An offloaded layer remains on CPU and compiled MUSA matmul rejects the device mismatch.",
        strategy="For no-grad plain MUSA inputs reusing an offloaded non-sliding cross layer, prefetch that layer, wait on the actual default stream, call native attention unchanged, then offload it again. Preserve cache objects, projections, kwargs, initial fill, gradients and other devices/layout policies.",
        upstream="BartAttention.forward is AST-identical in HF v5.15.1/v5.16.1/v5.17.0/v5.18.0/v5.19.0; direct is_updated cache access bypasses the unchanged Cache.update transfer lifecycle. Device validation is limited to the local HF 5.16.1/Torch-MUSA 2.9 build.",
        remove_when="Remove when upstream cross-attention cache reads correctly prefetch/wait/offload on reuse, verified by compiled full-output generation and retained-cache ownership.",
    ),
)
