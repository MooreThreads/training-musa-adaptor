"""Place native recipe counters on their MCCL group's MUSA device."""

from __future__ import annotations

import functools

from ..._engine import AttrPatch
from ...backends import automodel_support as _support

DP_ALLREDUCE_TARGET = "nemo_automodel.recipes.base_recipe:BaseRecipe._dp_allreduce"


def replace_dp_allreduce(original):
    if not _support.require_target(original, DP_ALLREDUCE_TARGET):
        return None
    import torch
    import torch.distributed as dist

    @functools.wraps(original)
    def _dp_allreduce(self, tensor, op=dist.ReduceOp.SUM, include_cp: bool = False):
        accelerator = _support.musa_module(torch)
        if accelerator is None:
            return original(self, tensor, op=op, include_cp=include_cp)
        group = self._get_dp_group(include_cp=include_cp)
        if getattr(self, "device_mesh", None) is not None and group is None:
            return tensor
        if group is None and not dist.is_initialized():
            return tensor
        if "mccl" not in str(dist.get_backend(group)).lower():
            return original(self, tensor, op=op, include_cp=include_cp)
        if tensor.device.type != "musa":
            tensor = tensor.to(torch.device("musa", accelerator.current_device()))
        dist.all_reduce(tensor, op=op, group=group)
        return tensor.cpu()

    return _dp_allreduce


PATCHES = (
    AttrPatch(
        id="automodel.recipe.dp-allreduce",
        target=DP_ALLREDUCE_TARGET,
        replace=replace_dp_allreduce,
        version_gates=_support.VERSION_GATES,
        upstream="NeMo 8f2b3517, 6f38857c and 85ba620e: BaseRecipe._dp_allreduce source",
        rationale="With real CUDA availability false, native CPU token counters reach MCCL and fail before the first update.",
        strategy="For MCCL only, transfer to the native MUSA device, preserve dtype/op/group/include_cp and CPU result; other backends retain upstream behavior.",
        remove_when="Native BaseRecipe places CPU counters on the selected accelerator backend and passes eight-rank recipe training.",
    ),
)
