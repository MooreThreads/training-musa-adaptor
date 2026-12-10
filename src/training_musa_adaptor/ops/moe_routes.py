"""Zero-row graph helpers shared by full and LoRA AutoModel experts."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

__all__ = ["empty_route_output", "zero_edges"]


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
