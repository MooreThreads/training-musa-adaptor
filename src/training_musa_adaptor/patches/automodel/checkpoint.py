"""Checkpoint lifecycle control tensor placement; no serialization changes."""

from __future__ import annotations

import functools

from ..._engine import AttrPatch
from ...backends import automodel_support as _support

PARTICIPANT_FLAG_TARGET = "nemo_automodel.components.checkpoint.lifecycle:CheckpointLifecycle._any_participant_reported"


def replace_participant_flag(original):
    if not _support.require_target(original, PARTICIPANT_FLAG_TARGET):
        return None
    torch = original.__globals__["torch"]

    @functools.wraps(original)
    def _any_participant_reported(self, reported):
        flag = torch.tensor([int(reported)], dtype=torch.int32)
        dist = torch.distributed
        if dist.is_initialized():
            backend = str(dist.get_backend(group=self.process_group)).lower()
            if "mccl" in backend:
                musa = _support.musa_module(torch)
                if musa is None:
                    raise RuntimeError(
                        "MCCL checkpoint control requires an available native MUSA device"
                    )
                flag = flag.to(torch.device("musa", musa.current_device()))
            elif "nccl" in backend and torch.cuda.is_available():
                flag = flag.cuda()
            dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=self.process_group)
        return bool(flag.item())

    return _any_participant_reported


PATCHES = (
    AttrPatch(
        id="automodel.checkpoint.participant-device",
        target=PARTICIPANT_FLAG_TARGET,
        replace=replace_participant_flag,
        version_gates=_support.VERSION_GATES,
        rationale="Checkpoint control tensors follow their actual participant group rather than global CUDA availability.",
        strategy="Preserve int32/MAX, participant group, result and lifecycle; place only MCCL control flags on MUSA.",
        upstream="NeMo 8f2b3517 checkpoint/lifecycle.py",
        remove_when="Native checkpoint lifecycle places MUSA control tensors correctly.",
    ),
)
