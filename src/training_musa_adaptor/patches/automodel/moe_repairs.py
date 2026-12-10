"""MUSA empty-gather and empty expert-LoRA receive graph repairs."""

from __future__ import annotations

import functools
import inspect
from typing import Any

from ..._engine import AttrPatch
from ...backends import automodel_support as _support
from ...ops.moe_routes import empty_route_output, zero_edges

TORCH_GROUPED_TARGET = (
    "nemo_automodel.components.moe.experts:GroupedExperts._forward_grouped_mm"
)
TORCH_LORA_GROUPED_TARGET = (
    "nemo_automodel.components._peft.lora_experts:"
    "GroupedExpertsLoRA._forward_grouped_mm_lora"
)
LORA_DEEPEP_TARGET = (
    "nemo_automodel.components._peft.lora_experts:GroupedExpertsDeepEPLoRA.forward"
)

_TORCH_EMPTY_ID = "automodel.moe.torch-empty-gather"
_TORCH_LORA_ID = "automodel.moe.lora-empty-matmul"
_LORA_ID = "automodel.moe.lora-empty-receive"


def _row_matmul(lhs: Any, rhs: Any) -> Any:
    return lhs.unsqueeze(0).mm(rhs).squeeze(0)


def _checkpoint_safe_matmul(lhs: Any, rhs: Any) -> Any:
    import torch

    # aten::matmul(vector, matrix) squeezes its mm result in place. SAC may
    # cache that result when LoRA rank equals the number of routed experts.
    if lhs.device.type == "musa" and lhs.ndim == 1 and rhs.ndim == 2:
        return _row_matmul(lhs, rhs)
    return torch.matmul(lhs, rhs)


def _run_empty_gather(
    x: Any,
    token_mask: Any,
    weights: Any,
    indices: Any,
    post_expert_output: Any,
    run_padded: Any,
    *,
    per_expert_output: Any = None,
    n_local_experts: int = 0,
    apply_per_expert: Any = None,
) -> Any:
    import torch

    # Keep the upstream dummy matmuls and their saved tensors for AC. The
    # private row is fully masked and never participates in communication.
    padded_x = torch.cat((x, x.new_zeros((1, x.shape[1]))))
    padded_weights = torch.cat((weights, weights.new_zeros((1, weights.shape[1]))))
    padded_indices = indices.new_zeros((1, indices.shape[1]))
    padded_mask = token_mask.new_zeros((1,))
    y = run_padded(padded_x, padded_mask, padded_weights, padded_indices)[:0]
    per_expert_edge = None
    if per_expert_output is not None:
        empty_counts = indices.new_zeros((n_local_experts,), dtype=torch.long)
        if callable(apply_per_expert):
            per_expert_edge = apply_per_expert(per_expert_output, x[:0], empty_counts)
        else:
            per_expert_edge = per_expert_output(x[:0], empty_counts)
    return zero_edges(
        y,
        weights,
        post_expert_output(x[:0]) if post_expert_output is not None else None,
        per_expert_edge,
    )


def replace_torch_grouped(original: Any) -> Any:
    if not _support.require_target(original, TORCH_GROUPED_TARGET):
        return None
    accepts_per_expert = "per_expert_output" in inspect.signature(original).parameters
    apply_per_expert = original.__globals__.get("_apply_per_expert_output")
    if accepts_per_expert and not callable(apply_per_expert):
        raise RuntimeError(
            "_apply_per_expert_output is unavailable; unsupported AutoModel snapshot"
        )

    def _run_grouped(
        self: Any,
        x: Any,
        token_mask: Any,
        weights: Any,
        indices: Any,
        gate_and_up_projs: Any,
        down_projs: Any,
        gate_up_proj_bias: Any,
        down_proj_bias: Any,
        n_local_experts: Any,
        experts_start_idx: Any,
        post_expert_output: Any,
        per_expert_output: Any,
    ) -> Any:
        extra = (per_expert_output,) if accepts_per_expert else ()
        if x.device.type != "musa" or x.shape[0]:
            return original(
                self,
                x,
                token_mask,
                weights,
                indices,
                gate_and_up_projs,
                down_projs,
                gate_up_proj_bias,
                down_proj_bias,
                n_local_experts,
                experts_start_idx,
                post_expert_output,
                *extra,
            )
        padded_extra = (None,) if accepts_per_expert else ()
        return _run_empty_gather(
            x,
            token_mask,
            weights,
            indices,
            post_expert_output,
            lambda px, pm, pw, pi: original(
                self,
                px,
                pm,
                pw,
                pi,
                gate_and_up_projs,
                down_projs,
                gate_up_proj_bias,
                down_proj_bias,
                n_local_experts,
                experts_start_idx,
                None,
                *padded_extra,
            ),
            per_expert_output=per_expert_output,
            n_local_experts=n_local_experts,
            apply_per_expert=apply_per_expert,
        )

    if accepts_per_expert:

        @functools.wraps(original)
        def _grouped_mm_with_per_expert(
            self: Any,
            x: Any,
            token_mask: Any,
            weights: Any,
            indices: Any,
            gate_and_up_projs: Any,
            down_projs: Any,
            gate_up_proj_bias: Any,
            down_proj_bias: Any,
            n_local_experts: Any,
            experts_start_idx: Any,
            post_expert_output: Any,
            per_expert_output: Any,
        ) -> Any:
            return _run_grouped(
                self,
                x,
                token_mask,
                weights,
                indices,
                gate_and_up_projs,
                down_projs,
                gate_up_proj_bias,
                down_proj_bias,
                n_local_experts,
                experts_start_idx,
                post_expert_output,
                per_expert_output,
            )

        return _grouped_mm_with_per_expert

    @functools.wraps(original)
    def _grouped_mm_legacy(
        self: Any,
        x: Any,
        token_mask: Any,
        weights: Any,
        indices: Any,
        gate_and_up_projs: Any,
        down_projs: Any,
        gate_up_proj_bias: Any,
        down_proj_bias: Any,
        n_local_experts: Any,
        experts_start_idx: Any,
        post_expert_output: Any,
    ) -> Any:
        return _run_grouped(
            self,
            x,
            token_mask,
            weights,
            indices,
            gate_and_up_projs,
            down_projs,
            gate_up_proj_bias,
            down_proj_bias,
            n_local_experts,
            experts_start_idx,
            post_expert_output,
            None,
        )

    return _grouped_mm_legacy


def replace_torch_lora_grouped(original: Any) -> Any:
    if not _support.require_target(original, TORCH_LORA_GROUPED_TARGET):
        return None
    accepts_per_expert = "per_expert_output" in inspect.signature(original).parameters
    apply_per_expert = original.__globals__.get("_apply_per_expert_output")
    if accepts_per_expert and not callable(apply_per_expert):
        raise RuntimeError(
            "_apply_per_expert_output is unavailable; unsupported AutoModel snapshot"
        )
    torch = original.__globals__["torch"]
    # Only the upstream empty branch in this verified function uses torch.matmul.
    compute = _support.bind_function_globals(
        original, torch=_support.ScopedAttributes(torch, matmul=_checkpoint_safe_matmul)
    )

    def _run_lora_grouped(
        self: Any,
        x: Any,
        token_mask: Any,
        weights: Any,
        indices: Any,
        gate_and_up_projs: Any,
        down_projs: Any,
        lora_gate_and_up_A: Any,
        lora_gate_and_up_B: Any,
        lora_down_A: Any,
        lora_down_B: Any,
        n_local_experts: Any,
        experts_start_idx: Any,
        post_expert_output: Any,
        per_expert_output: Any,
    ) -> Any:
        extra = (per_expert_output,) if accepts_per_expert else ()
        if x.device.type != "musa" or x.shape[0]:
            return compute(
                self,
                x,
                token_mask,
                weights,
                indices,
                gate_and_up_projs,
                down_projs,
                lora_gate_and_up_A,
                lora_gate_and_up_B,
                lora_down_A,
                lora_down_B,
                n_local_experts,
                experts_start_idx,
                post_expert_output,
                *extra,
            )
        padded_extra = (None,) if accepts_per_expert else ()
        return _run_empty_gather(
            x,
            token_mask,
            weights,
            indices,
            post_expert_output,
            lambda px, pm, pw, pi: compute(
                self,
                px,
                pm,
                pw,
                pi,
                gate_and_up_projs,
                down_projs,
                lora_gate_and_up_A,
                lora_gate_and_up_B,
                lora_down_A,
                lora_down_B,
                n_local_experts,
                experts_start_idx,
                None,
                *padded_extra,
            ),
            per_expert_output=per_expert_output,
            n_local_experts=n_local_experts,
            apply_per_expert=apply_per_expert,
        )

    if accepts_per_expert:

        @functools.wraps(original)
        def _grouped_mm_lora_with_per_expert(
            self: Any,
            x: Any,
            token_mask: Any,
            weights: Any,
            indices: Any,
            gate_and_up_projs: Any,
            down_projs: Any,
            lora_gate_and_up_A: Any,
            lora_gate_and_up_B: Any,
            lora_down_A: Any,
            lora_down_B: Any,
            n_local_experts: Any,
            experts_start_idx: Any,
            post_expert_output: Any,
            per_expert_output: Any,
        ) -> Any:
            return _run_lora_grouped(
                self,
                x,
                token_mask,
                weights,
                indices,
                gate_and_up_projs,
                down_projs,
                lora_gate_and_up_A,
                lora_gate_and_up_B,
                lora_down_A,
                lora_down_B,
                n_local_experts,
                experts_start_idx,
                post_expert_output,
                per_expert_output,
            )

        return _grouped_mm_lora_with_per_expert

    @functools.wraps(original)
    def _grouped_mm_lora_legacy(
        self: Any,
        x: Any,
        token_mask: Any,
        weights: Any,
        indices: Any,
        gate_and_up_projs: Any,
        down_projs: Any,
        lora_gate_and_up_A: Any,
        lora_gate_and_up_B: Any,
        lora_down_A: Any,
        lora_down_B: Any,
        n_local_experts: Any,
        experts_start_idx: Any,
        post_expert_output: Any,
    ) -> Any:
        return _run_lora_grouped(
            self,
            x,
            token_mask,
            weights,
            indices,
            gate_and_up_projs,
            down_projs,
            lora_gate_and_up_A,
            lora_gate_and_up_B,
            lora_down_A,
            lora_down_B,
            n_local_experts,
            experts_start_idx,
            post_expert_output,
            None,
        )

    return _grouped_mm_lora_legacy


def replace_lora_forward(original: Any) -> Any:
    if not _support.require_target(original, LORA_DEEPEP_TARGET):
        return None
    g = original.__globals__
    experts_cls = g.get("GroupedExpertsDeepEPLoRA")
    if not callable(getattr(experts_cls, "_has_dispatched_rows", None)):
        raise RuntimeError(
            "GroupedExpertsDeepEPLoRA._has_dispatched_rows is unavailable; "
            "unsupported AutoModel snapshot"
        )
    accepts_per_expert = "per_expert_output" in inspect.signature(original).parameters
    if accepts_per_expert and not callable(g.get("_apply_per_expert_output")):
        raise RuntimeError(
            "_apply_per_expert_output is unavailable; unsupported AutoModel snapshot"
        )

    def _run_lora_forward(
        self: Any,
        x: Any,
        token_mask: Any,
        weights: Any,
        indices: Any,
        post_expert_output: Any,
        per_expert_output: Any,
    ) -> Any:
        extra = (per_expert_output,) if accepts_per_expert else ()
        if x.device.type != "musa" or self.dispatcher_backend != "deepep":
            return original(
                self, x, token_mask, weights, indices, post_expert_output, *extra
            )
        assert not isinstance(x, g["DTensor"])
        assert self.n_routed_experts % self.ep_size == 0
        dispatched = self._dispatch_tokens(x, token_mask, weights, indices)
        hidden, tokens_per_expert, probs = dispatched
        if self._has_dispatched_rows(hidden, tokens_per_expert):
            # The original positive branch consumes this same dispatch exactly
            # once, including during AC replay. No second transfer or sync.
            owner = _support.ScopedAttributes(
                self,
                _dispatch_tokens=lambda _x, _m, _w, _i: dispatched,
                _has_dispatched_rows=lambda _h, _t: True,
            )
            return original(
                owner, x, token_mask, weights, indices, post_expert_output, *extra
            )
        local = g["_to_local"]
        output = empty_route_output(
            hidden,
            local(self.gate_and_up_projs),
            local(self.down_projs),
            probs,
            local(self.lora_gate_and_up_A),
            local(self.lora_gate_and_up_B),
            local(self.lora_down_A),
            local(self.lora_down_B),
            *(
                local(b)
                for b in (self.gate_up_proj_bias, self.down_proj_bias)
                if b is not None and b.requires_grad
            ),
        )
        if post_expert_output is not None:
            output = post_expert_output(output)
        if per_expert_output is not None:
            output = g["_apply_per_expert_output"](
                per_expert_output, output, tokens_per_expert
            )
        if self.config.apply_router_weight_after_down:
            output = g["_apply_router_weight_fp32"](output, probs, x.dtype)
        return self.token_dispatcher.token_unpermutation(output)

    if accepts_per_expert:

        @functools.wraps(original)
        def _lora_forward_with_per_expert(
            self: Any,
            x: Any,
            token_mask: Any,
            weights: Any,
            indices: Any,
            post_expert_output: Any = None,
            per_expert_output: Any = None,
        ) -> Any:
            return _run_lora_forward(
                self,
                x,
                token_mask,
                weights,
                indices,
                post_expert_output,
                per_expert_output,
            )

        return _lora_forward_with_per_expert

    @functools.wraps(original)
    def _lora_forward_legacy(
        self: Any,
        x: Any,
        token_mask: Any,
        weights: Any,
        indices: Any,
        post_expert_output: Any = None,
    ) -> Any:
        return _run_lora_forward(
            self, x, token_mask, weights, indices, post_expert_output, None
        )

    return _lora_forward_legacy


PATCHES = (
    AttrPatch(
        id=_TORCH_EMPTY_ID,
        target=TORCH_GROUPED_TARGET,
        replace=replace_torch_grouped,
        version_gates=_support.VERSION_GATES,
        rationale="The torch grouped expert empty branch indexes x[0] even when every EP source sent zero physical rows.",
        strategy="Keep dummy computation local and return the original zero rows with the required backward edges.",
        upstream="NeMo AutoModel 85ba620e GroupedExperts._forward_grouped_mm",
        remove_when="Remove when upstream grouped experts preserve AC and gradients on empty gathered inputs.",
    ),
    AttrPatch(
        id=_TORCH_LORA_ID,
        target=TORCH_LORA_GROUPED_TARGET,
        replace=replace_torch_lora_grouped,
        version_gates=_support.VERSION_GATES,
        rationale="A vector-matrix multiply mutates the cached mm shape in an empty expert-LoRA branch under block AC.",
        strategy="Keep the 2-D mm value intact and squeeze its result out of place on MUSA.",
        upstream="NeMo AutoModel 85ba620e GroupedExpertsLoRA._forward_grouped_mm_lora",
        remove_when="Remove when upstream empty expert LoRA is safe under router-shaped SAC caching.",
    ),
    AttrPatch(
        id=_LORA_ID,
        target=LORA_DEEPEP_TARGET,
        replace=replace_lora_forward,
        version_gates=_support.VERSION_GATES,
        rationale="An empty expert-LoRA rank runs zero-row matmuls and must keep zero edges to all adapter tensors.",
        strategy="Reuse the dispatched hidden and keep zero edges to all trainable expert and adapter tensors.",
        upstream="NeMo AutoModel 85ba620e GroupedExpertsDeepEPLoRA.forward",
        remove_when="Remove when upstream handles empty expert LoRA dispatch cleanly on MUSA with detached probabilities.",
    ),
)
