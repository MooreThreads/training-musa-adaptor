"""Normalize frozen-linear singleton gradients before upstream matmul on MUSA."""

from __future__ import annotations

import functools

from ..._engine import AttrPatch, compat
from ...backends import musa_available

__all__ = ["PATCHES"]


def replace_backward(original):
    if any(
        compat.distribution_version(name) is None
        for name in ("megatron-core", "torch", "torch-musa")
    ):
        return None
    if not musa_available():
        return None

    import torch

    @functools.wraps(original)
    def backward(ctx, grad_output):
        if (
            type(grad_output) is torch.Tensor
            and grad_output.device.type == "musa"
            and grad_output.layout == torch.strided
            and grad_output.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and grad_output.ndim == 3
            and grad_output.shape[1] == 1
            and grad_output.numel() > 0
            and grad_output.is_contiguous()
            and grad_output.stride(0) != grad_output.stride(1)
        ):
            # A transpose of [1, S, V] remains contiguous but has strides
            # [V, S*V, 1]. ATen should_fold compares the first two strides
            # even though B=1, and falls through to broadcast BMM. MUSA's
            # BmmCall then materializes S copies of the frozen [V, H] weight.
            # These views retain shape, storage and values but use [V, V, 1],
            # so the captured backward folds to MM. Keep its AMP decorator,
            # saved-tensor unpacking, reduction and version-specific tuple.
            grad_output = grad_output.view(
                grad_output.shape[0], grad_output.shape[2]
            ).unsqueeze(1)
        return original(ctx, grad_output)

    return backward


PATCHES = (
    AttrPatch(
        id="megatron.tensor-parallel.frozen-linear.singleton-grad-stride",
        target="megatron.core.tensor_parallel.layers:LinearWithFrozenWeight.backward",
        replace=replace_backward,
        # The target first ships in core_v0.4.0 (d8858ee introduces it).
        # 0.7/0.13 add collective arguments/return slots, which remain native.
        # core_v0.19.0 includes 0f891a122's explicit 2D dgrad fix; exclude it.
        # Limit the vendor envelope to the reviewed Torch/MUSA 2.9 line;
        # device acceptance is on 2.9.0.post1, not every future vendor build.
        version_gates=(
            "megatron-core >=0.4,<0.19",
            "torch >=2.9,<2.10",
            "torch_musa >=2.9,<2.10",
        ),
        rationale=(
            "Frozen output projections with contiguous [S,1,V] gradients can have "
            "noncanonical singleton strides. ATen dispatches broadcast BMM and "
            "torch_musa materializes [S,V,H] weights, causing TB-scale OOM."
        ),
        strategy=(
            "Only normalize plain nonempty contiguous MUSA FP16/BF16/FP32 "
            "[S,1,V] gradients whose leading strides differ, using storage-sharing "
            "views. Call the captured backward without changing shape, dtype, "
            "AMP, saved tensors, collectives or return slots. Delegate other "
            "devices, subclasses and layouts unchanged; never retry errors."
        ),
        upstream=(
            "NVIDIA/Megatron-LM core_v0.4.0..core_v0.18.2 frozen linear and callers; "
            "0f891a122cf586d27e300ea046f405f533b821b9 fixes dgrad in core_v0.19.0. "
            "Torch 0fabc3ba ATen should_fold; torch_musa 08d66e77 BmmCall."
        ),
        remove_when=(
            "Drop when supported Megatron lines all include the 0.19 fix, or "
            "native MUSA broadcast BMM passes the original layout's bounded-memory "
            "backward and customer training with this patch disabled."
        ),
    ),
)
