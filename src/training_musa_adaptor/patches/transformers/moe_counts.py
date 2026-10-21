"""Deterministic integer expert counts at the HF grouped-experts boundary."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch

# MUSA 2.9.0.post1 still rejects deterministic histc; integer-count contract
# verified against the unchanged HF5.16.1 consumer (2026-10-19 image audit).


def grouped_with_integer_counts(
    linear, self, hidden_states, top_k_index, top_k_weights
):
    import torch

    num_tokens, hidden_dim = hidden_states.shape
    num_top_k = top_k_index.shape[-1]
    expert_ids, perm = torch.sort(top_k_index.reshape(-1))
    selected = hidden_states[perm // num_top_k]
    weights = top_k_weights.reshape(-1)[perm]

    # IDs are already sorted. Integer search boundaries replace histc+cumsum
    # without atomic counters, float conversion or a device-to-host scan.
    edges = torch.arange(
        self.num_experts + 1, device=expert_ids.device, dtype=expert_ids.dtype
    )
    boundaries = torch.searchsorted(expert_ids, edges, out_int32=True)
    offsets = boundaries[1:] - boundaries[0]
    # Expert-parallel sentinels only exist under expert parallelism: 5.18.0 gates
    # the mask and clamp on ``_is_expert_parallel``, while 5.16/5.17 always
    # applied them and never defined the attribute; the default keeps that line.
    sentinel = None
    if getattr(self, "_is_expert_parallel", True):
        sentinel = (expert_ids >= self.num_experts).unsqueeze(-1)
        expert_ids = expert_ids.clamp(max=self.num_experts - 1)
    if sentinel is not None:
        selected = selected.masked_fill(sentinel, 0.0)
    if self.has_gate:
        up_weight = self.gate_up_proj
        up_bias = self.gate_up_proj_bias[expert_ids] if self.has_bias else None
    else:
        up_weight = self.up_proj
        up_bias = self.up_proj_bias[expert_ids] if self.has_bias else None
    projected = linear(
        selected, up_weight, offsets, bias=up_bias, is_transposed=self.is_transposed
    )
    # v5.17 fixes uninitialized sentinel-tail rows before nonlinearities and
    # routing-weight gradients. Keep that mathematically inactive tail zero.
    if sentinel is not None:
        projected = projected.masked_fill(sentinel, 0.0)
    projected = self._apply_gate(projected) if self.has_gate else self.act_fn(projected)
    down_bias = self.down_proj_bias[expert_ids] if self.has_bias else None
    projected = linear(
        projected,
        self.down_proj,
        offsets,
        bias=down_bias,
        is_transposed=self.is_transposed,
    )
    if sentinel is not None:
        projected = projected.masked_fill(sentinel, 0.0)
    # Masking the projected rows already zeroes the weighted tail (5.18 removed
    # the redundant post-mask upstream), so only the valid rows are multiplied.
    weighted = projected * weights.unsqueeze(-1)
    inverse = torch.empty_like(perm)
    inverse[perm] = torch.arange(perm.numel(), device=perm.device)
    return (
        weighted[inverse]
        .view(num_tokens, num_top_k, hidden_dim)
        .sum(1)
        .to(hidden_states.dtype)
    )


def replace_grouped_forward(original: Any) -> Any:
    import torch

    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return None
    namespace = original.__globals__
    grouped = original
    linear = namespace["_grouped_linear"]
    plain = (torch.Tensor, torch.nn.Parameter)

    @functools.wraps(grouped)
    def forward(self, hidden_states, top_k_index, top_k_weights):
        values = (hidden_states, top_k_index, top_k_weights)
        if (
            not torch.are_deterministic_algorithms_enabled()
            or any(type(t) not in plain or t.device.type != "musa" for t in values)
            or any(t.device != hidden_states.device for t in values)
            or top_k_index.dtype not in (torch.int32, torch.int64)
            or top_k_index.ndim != 2
            or hidden_states.ndim != 2
            or top_k_index.shape != top_k_weights.shape
            or self.num_experts < 2
        ):
            return grouped(self, hidden_states, top_k_index, top_k_weights)
        return grouped_with_integer_counts(
            linear, self, hidden_states, top_k_index, top_k_weights
        )

    return forward


def replace_grouped_interface(original: Any) -> Any:
    # Explicit same-module requires guarantees the public function is wrapped.
    # The pre-existing registry still holds its original function by value.
    replacement = original.__globals__["grouped_mm_experts_forward"]
    previous = replacement.__wrapped__

    @functools.wraps(original)
    def get_interface(self, experts_implementation, default):
        selected = original(self, experts_implementation, default)
        return replacement if selected is previous else selected

    return get_interface


PATCHES = (
    AttrPatch(
        id="transformers.moe.grouped-experts.deterministic-counts",
        target="transformers.integrations.moe:grouped_mm_experts_forward",
        replace=replace_grouped_forward,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="HF grouped experts call histc under deterministic algorithms, but this MUSA histc implementation rejects that mode even for integer expert IDs.",
        strategy="For plain same-device MUSA inputs with deterministic algorithms enabled, count sorted integer IDs by searchsorted and retain grouped-linear/gating/bias/order/reduction semantics. Zero inactive sentinel tails before activation and routing gradients as in upstream 5.17+, gating mask and clamp on _is_expert_parallel when the audited 5.18+ attribute exists. Respect custom registry entries and delegate other devices/modes.",
        upstream="grouped_mm_experts_forward, ExpertsInterface, use_experts_implementation and GeneralInterface audited v5.15.1-v5.19.0; v5.17 adds sentinel-tail pre/post masks and v5.18 makes them expert-parallel-only via _is_expert_parallel (absent before 5.18); deployment pins reproduced 5.16.1/MUSA2.7.1 in model-zero source audit.",
        remove_when="Remove when native deterministic histogram/grouped experts preserve outputs and all gradients, including empty experts and inactive sentinel tails; verify unchanged deterministic flag and original NemotronH nodes with the patch disabled.",
    ),
    AttrPatch(
        id="transformers.moe.grouped-experts.registry-binding",
        target="transformers.integrations.moe:ExpertsInterface.get_interface",
        replace=replace_grouped_interface,
        requires=("transformers.moe.grouped-experts.deterministic-counts",),
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="ExpertsInterface captured the original grouped function in its registry before the module attribute patch; direct consumers and mock wrappers must also see the repaired public function.",
        strategy="Only replace registry lookups that resolve to the captured original grouped function with the explicitly required patched public function. Preserve custom/local/mock registrations and never mutate the shared mapping.",
        upstream="ExpertsInterface.get_interface, use_experts_implementation and GeneralInterface mapping semantics audited v5.15.1-v5.19.0 (unchanged); original Nemotron comparison tests mock the public grouped function.",
        remove_when="Remove with the deterministic-counts patch when the registry and direct public calls no longer need adaptation; verify independent enable/disable, custom overrides and mock-wrapped dispatch.",
    ),
)
