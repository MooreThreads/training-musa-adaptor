"""Zero-row graph helpers shared by full and LoRA AutoModel experts."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

__all__ = [
    "empty_route_output",
    "empty_route_row_matmul",
    "run_empty_gather",
    "zero_edges",
]


def empty_route_row_matmul(lhs: Any, rhs: Any) -> Any:
    """Promote MUSA 1D empty-route dummy matmul to 2D.

    Upstream ``GroupedExperts._forward_grouped_mm`` runs ``torch.matmul(x[0] * 0, W[0])``
    on empty local routes, producing a 1D tensor that bypasses 2D Triton expert
    activations and performs an in-place squeeze under selective checkpointing.
    """
    import torch

    if lhs.device.type == "musa" and lhs.ndim == 1 and rhs.ndim == 2:
        return lhs.unsqueeze(0).mm(rhs)
    return torch.matmul(lhs, rhs)


def zero_edges(output: torch.Tensor, *tensors: torch.Tensor | None) -> torch.Tensor:
    grad_tensors = [
        tensor for tensor in tensors if tensor is not None and tensor.requires_grad
    ]
    if not grad_tensors:
        return output
    import torch

    if not torch.is_grad_enabled():
        return output
    for tensor in grad_tensors:
        # A zero-length view gives a full zero gradient without reading the
        # parameter or evaluating inf * 0 in reduced precision.
        output = output + tensor.narrow(0, 0, 0).sum().to(output.dtype)
    return output


def empty_route_output(
    hidden: torch.Tensor,
    gate_and_up_projs: torch.Tensor,
    down_projs: torch.Tensor,
    probs: torch.Tensor | None,
    *extra: torch.Tensor | None,
) -> torch.Tensor:
    output = hidden.new_empty((0, down_projs.shape[-1]))
    return zero_edges(output, hidden, gate_and_up_projs, down_projs, probs, *extra)


def run_empty_gather(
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
