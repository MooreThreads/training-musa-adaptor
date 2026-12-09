"""Deterministic BF16 word-embedding weight gradients on S5000."""

from __future__ import annotations

import functools
import inspect

from ..._engine import AttrPatch
from ...backends import musa_available
from ...ops.row_lookup import make_stable_row_lookup as _make_lookup

__all__ = ["PATCHES"]


def _replace_forward(original):
    if not musa_available() or hasattr(original, "__wrapped__"):
        return None
    if tuple(inspect.signature(original).parameters) != ("self", "input_"):
        return None
    bindings = original.__globals__
    required = (
        "InferenceMode",
        "reduce_scatter_to_sequence_parallel_region",
        "reduce_from_tensor_model_parallel_region",
    )
    if not all(name in bindings for name in required):
        return None

    import torch

    lookup = _make_lookup(torch)

    @functools.wraps(original)
    def forward(self, input_):
        weight = self.weight
        if (
            not self.training
            or not self.deterministic_mode
            or weight.device.type != "musa"
            or type(weight) not in (torch.nn.Parameter, torch.Tensor)
            or type(input_) is not torch.Tensor
            or input_.device != weight.device
            or input_.dtype not in (torch.int32, torch.int64)
            or weight.dtype != torch.bfloat16
            or not weight.requires_grad
            or not torch.is_grad_enabled()
            or bindings["InferenceMode"].is_active()
            or torch.musa.is_current_stream_capturing()
            or torch.musa.get_device_capability(weight.device) != (3, 1)
        ):
            return original(self, input_)

        group = self.tp_group
        distributed = group.size() > 1
        if distributed:
            outside = (input_ < self.vocab_start_index) | (
                input_ >= self.vocab_end_index
            )
            ids = (input_ - self.vocab_start_index).masked_fill_(outside, 0)
        else:
            ids = input_
        if self.gtp_remat_size > 1:
            from megatron.core.tensor_parallel.gtp_api import GTPEmbeddingWeight

            weight = GTPEmbeddingWeight.apply(weight)
        output = lookup(weight, ids, "index")
        if distributed:
            output[outside, :] = 0.0
        if self.reduce_scatter_embeddings:
            return bindings["reduce_scatter_to_sequence_parallel_region"](
                output.transpose(0, 1).contiguous(), group=group
            )
        if distributed:
            return bindings["reduce_from_tensor_model_parallel_region"](
                output, group=group
            )
        return output

    return forward


PATCHES = (
    AttrPatch(
        id="megatron.tensor-parallel.embedding.deterministic-weight-gradient",
        target="megatron.core.tensor_parallel.layers:VocabParallelEmbedding.forward",
        replace=_replace_forward,
        # Audited on torch_musa 2.13.0.post1+ea6d1ac (Core 0.20 + torch_musa 2.13 stack):
        # skewed BF16 index_select backward still shows >13.0 max error vs FP64.
        version_gates=("megatron-core >=0.20,<0.21", "torch_musa >=2.13,<2.14"),
        rationale="On S5000 repeated token gradients vary under BF16 indexing when deterministic_mode is enabled.",
        strategy="Only when deterministic_mode is True, keep indexing and TP collectives while summing observed rows in a stable order in FP32. Non-deterministic training retains upstream unaltered.",
        upstream="NVIDIA/Megatron-LM core_v0.20 VocabParallelEmbedding.forward.",
        remove_when="Native indexed BF16 gradients replay bit-for-bit for repeated and highly skewed tokens under deterministic mode.",
    ),
)
