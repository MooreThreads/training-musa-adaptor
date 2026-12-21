"""Opt-in public torch comparison patch. Register only for the biased torch profile."""

from __future__ import annotations

import functools
import inspect
from contextvars import ContextVar
from typing import Any

from ..._engine import AttrPatch
from ...backends import automodel_support as _support
from ...ops.moe_routes import empty_route_row_matmul, zero_edges

FORWARD_TARGET = "nemo_automodel.components.moe.experts:GroupedExperts.forward"
_GROUPED_MM_TARGET = (
    "nemo_automodel.components.moe.experts:GroupedExperts._forward_grouped_mm"
)
_ID = "automodel.moe.public-torch-bias-edges"


def replace_forward(original: Any) -> Any:
    if not _support.require_target(original, FORWARD_TARGET):
        return None
    upstream = original.__globals__
    grouped_mm_orig = inspect.unwrap(upstream["GroupedExperts"]._forward_grouped_mm)
    if not _support.require_target(grouped_mm_orig, _GROUPED_MM_TARGET):
        return None
    accepts_per_expert = "per_expert_output" in inspect.signature(original).parameters
    grouped_accepts_per_expert = (
        "per_expert_output" in inspect.signature(grouped_mm_orig).parameters
    )
    if accepts_per_expert != grouped_accepts_per_expert:
        raise RuntimeError(
            "GroupedExperts.forward and _forward_grouped_mm disagree on per_expert_output"
        )
    if accepts_per_expert and not callable(upstream.get("_apply_per_expert_output")):
        raise RuntimeError(
            "_apply_per_expert_output is unavailable; unsupported AutoModel snapshot"
        )
    torch = upstream["torch"]
    route = upstream["_permute_tokens_for_grouped_mm"]
    permutation: ContextVar[Any] = ContextVar("automodel_bias_permutation")

    def _cached_layout(
        _indices: Any,
        _weights: Any,
        _token_mask: Any,
        _n_local_experts: Any,
        _experts_start_idx: Any,
        *,
        return_slot_ids: bool = False,
    ) -> Any:
        del return_slot_ids
        return permutation.get()

    grouped_forward = _support.bind_function_globals(
        grouped_mm_orig,
        _permute_tokens_for_grouped_mm=_cached_layout,
        torch=_support.ScopedAttributes(torch, matmul=empty_route_row_matmul),
    )

    def _run_forward(
        self: Any,
        x: Any,
        token_mask: Any,
        weights: Any,
        indices: Any,
        post_expert_output: Any,
        per_expert_output: Any,
    ) -> Any:
        extra = (per_expert_output,) if accepts_per_expert else ()
        if x.device.type != "musa" or not self.expert_bias or not self.use_torch_mm:
            return original(
                self, x, token_mask, weights, indices, post_expert_output, *extra
            )

        def grouped(
            x: Any,
            mask: Any,
            weights: Any,
            indices: Any,
            gate: Any,
            down: Any,
            gate_bias: Any,
            down_bias: Any,
            n_local_experts: Any,
            experts_start_idx: Any,
            post: Any,
            per_expert: Any = None,
        ) -> Any:
            layout = route(
                indices,
                weights,
                mask,
                n_local_experts,
                experts_start_idx,
                return_slot_ids=True,
            )
            empty = layout[0].numel() == 0
            rows = x.shape[0]
            local_x, local_weights = x, weights
            if rows == 0:
                # The upstream empty-branch matmuls save tensors for block AC.
                # Keep that graph on all peers, even if no sender had a row.
                # Padding is private to the local compute, after EP gathering.
                local_x = torch.cat((x, x.new_zeros((1, x.shape[1]))))
                local_weights = torch.cat(
                    (weights, weights.new_zeros((1, weights.shape[1])))
                )
            grouped_extra = (
                (None if empty else per_expert,) if accepts_per_expert else ()
            )
            token = permutation.set(layout)
            try:
                y = grouped_forward(
                    self,
                    local_x,
                    mask,
                    local_weights,
                    indices,
                    gate,
                    down,
                    gate_bias,
                    down_bias,
                    n_local_experts,
                    experts_start_idx,
                    None if empty else post,
                    *grouped_extra,
                )
            finally:
                permutation.reset(token)
            if not empty:
                return y
            # A biased post-transform must consume zero real routed rows.
            transformed = post(x[:0]) if post is not None else None
            per_expert_transformed = (
                upstream["_apply_per_expert_output"](per_expert, x[:0], layout[3])
                if per_expert is not None
                else None
            )
            return zero_edges(
                y[:rows], gate_bias, down_bias, transformed, per_expert_transformed
            )

        owner = _support.ScopedAttributes(self, _forward_grouped_mm=grouped)
        return original(
            owner, x, token_mask, weights, indices, post_expert_output, *extra
        )

    if accepts_per_expert:

        @functools.wraps(original)
        def _forward_with_per_expert(
            self: Any,
            x: Any,
            token_mask: Any,
            weights: Any,
            indices: Any,
            post_expert_output: Any = None,
            per_expert_output: Any = None,
        ) -> Any:
            return _run_forward(
                self,
                x,
                token_mask,
                weights,
                indices,
                post_expert_output,
                per_expert_output,
            )

        _forward_with_per_expert.__dict__["_tma_public_torch_bias"] = True
        return _forward_with_per_expert

    @functools.wraps(original)
    def _forward_legacy(
        self: Any,
        x: Any,
        token_mask: Any,
        weights: Any,
        indices: Any,
        post_expert_output: Any = None,
    ) -> Any:
        return _run_forward(
            self, x, token_mask, weights, indices, post_expert_output, None
        )

    _forward_legacy.__dict__["_tma_public_torch_bias"] = True
    return _forward_legacy


PATCHES = (
    AttrPatch(
        id=_ID,
        target=FORWARD_TARGET,
        replace=replace_forward,
        version_gates=_support.VERSION_GATES,
        rationale="Missing bias gradients on an empty FSDP peer can silently misalign the expert reduce-scatter.",
        strategy="Keep local zero edges on torch grouped-MM bias, safely handle globally empty gathered inputs, and promote MUSA 1D empty-route dummy matmul to 2D for Triton activations and selective AC.",
        upstream="NeMo AutoModel 85ba620e GroupedExperts.forward and _forward_grouped_mm",
        remove_when="Remove when all supported torch expert biases agree with per-shard reductions on asymmetric routes.",
    ),
)
