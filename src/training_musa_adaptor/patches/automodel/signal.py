"""Collect signal flags on the device of the supplied process group."""

from __future__ import annotations

import functools

from ..._engine import AttrPatch
from ...backends import automodel_support as _support

ALL_GATHER_TARGET = "nemo_automodel.components.training.signal_handler:all_gather_item"


def replace_all_gather(original):
    if not _support.require_target(original, ALL_GATHER_TARGET):
        return None
    torch = original.__globals__["torch"]
    if _support.musa_module(torch) is None:
        return None

    @functools.wraps(original)
    def all_gather_item(item, dtype, group=None, async_op=False, local_rank=None):
        dist = torch.distributed
        if not dist.is_available() or not dist.is_initialized():
            return original(item, dtype, group, async_op, local_rank)
        backend = str(dist.get_backend(group)).lower()
        if backend == "gloo":
            device = torch.device("cpu")
        elif "mccl" in backend:
            index = torch.musa.current_device() if local_rank is None else local_rank
            device = torch.device("musa", index)
        else:
            return original(item, dtype, group, async_op, local_rank)
        tensor = torch.tensor([item], dtype=dtype, device=device)
        output = [torch.empty_like(tensor) for _ in range(dist.get_world_size(group))]
        work = dist.all_gather(output, tensor, group, async_op)
        if work is not None:
            work.wait()
        return torch.cat(output).cpu().tolist()

    return all_gather_item


PATCHES = (
    AttrPatch(
        id="automodel.signal.all-gather-group",
        target=ALL_GATHER_TARGET,
        replace=replace_all_gather,
        version_gates=_support.VERSION_GATES,
        rationale="Signal polling otherwise rejects MCCL or places a subgroup's flags on the default group's device.",
        strategy="Create one flag on the participating group device and wait for asynchronous reads before returning.",
        upstream="NeMo 8f2b3517 signal_handler.all_gather_item",
        remove_when="Upstream chooses the signal flag device by participating process group, including MCCL.",
    ),
)
