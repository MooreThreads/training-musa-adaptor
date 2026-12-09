"""Keep resident TE weights out of activation-only offloading."""

from __future__ import annotations

import functools

from ..._engine import AttrPatch
from ...backends import musa_available

__all__ = ["PATCHES"]


def _activation_only(original):
    if not musa_available():
        return None

    @functools.wraps(original)
    def checker(self, tensor):
        import torch

        # MT-TE saves Parameters (and marks detached weight tensors using
        # weight_offloading), whereas this mcore handler only understands
        # offloading_activation. Copying resident weights cannot free them.
        if (
            tensor.device.type == "cpu"
            or isinstance(tensor, torch.nn.Parameter)
            or getattr(tensor, "weight_offloading", False)
        ):
            return False
        return original(self, tensor)

    return checker


def _offloadable_device_core20(original):
    import torch

    @functools.wraps(original)
    def can_manage(tensor):
        if getattr(getattr(tensor, "device", None), "type", None) != "musa":
            return original(tensor)
        return not isinstance(
            tensor,
            (
                torch.nn.Parameter,
                torch._subclasses.fake_tensor.FakeTensor,
                torch._subclasses.functional_tensor.FunctionalTensor,
            ),
        ) and not getattr(tensor, "weight_offloading", False)

    return can_manage


PATCHES = (
    AttrPatch(
        id="megatron.offloading.musa-activation-device",
        target="megatron.core.pipeline_parallel.fine_grained_activation_offload:ChunkOffloadHandler._can_manage_tensor_for_offload",
        version_gates=("megatron-core >=0.20,<0.21",),
        replace=_offloadable_device_core20,
        rationale="Core 0.20 only accepts tensors with device.type equal to cuda in its shared offload type predicate.",
        strategy="Accept real MUSA activations while excluding parameters, resident weights, fake and functional tensors. Upstream still applies storage, size and opt-out rules.",
        upstream="Core 0.20.0/.1 fine_grained_activation_offload.py:_can_manage_tensor_for_offload.",
        remove_when="Core's native offload checker accepts MUSA activations and excludes resident tensors.",
    ),
    AttrPatch(
        id="megatron.offloading.resident-parameters",
        rebind_prefixes=("megatron",),
        target="megatron.core.pipeline_parallel.fine_grained_activation_offload:ChunkOffloadHandler.tensor_need_offloading_checker",
        # ChunkOffloadHandler (fine_grained_activation_offload) exists from
        # core_v0.16.0 with the same checker signature through core_v0.19.0,
        # the newest release line in the checkout.
        version_gates=("megatron-core >=0.16,<0.20",),
        replace=_activation_only,
        rationale=(
            "MT-TE saves resident Parameters and weight_offloading-tagged tensors inside "
            "activation contexts. Mcore copies and counts them as releasable activations; "
            "expert_fc1 reports 280 MiB while only 56 MiB can be released."
        ),
        strategy=(
            "Exclude Parameters, vendor-tagged weights and CPU tensors from activation-only "
            "offloading. Keep them in the saved-tensor group for backward, retaining original "
            "activation filtering and statistics for tensors actually transferred."
        ),
        upstream="Megatron-LM fine_grained_activation_offload.py:ChunkOffloadHandler; MT-TE Linear/GroupedLinear",
        remove_when="Remove when TE/mcore activation offload excludes resident weights and memory tests pass.",
    ),
)
