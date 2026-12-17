"""Local-rank device binding for MCCL process groups."""

from __future__ import annotations

import functools
import os

from ..._engine import AttrPatch


def replace_mccl_local_binding(original):
    import inspect
    from importlib import import_module

    import torch

    from ..._engine.compat import has_positional_signature

    if (
        not hasattr(torch, "musa")
        or getattr(torch._C, "_has_cuda", False)
        or "device_id"
        not in inspect.signature(torch.distributed.init_process_group).parameters
        or not has_positional_signature(
            original,
            ("self", "backend", "timeout", "init_method", "rank", "world_size"),
        )
    ):
        return None
    from deepspeed.accelerator import get_accelerator

    torch_backend = import_module("deepspeed.comm.torch")

    known_world_size = getattr(torch_backend, "known_world_size", None)
    if not callable(known_world_size):
        return None

    @functools.wraps(original)
    def init_process_group(self, backend, timeout, init_method, rank, world_size):
        if (
            not torch.distributed.is_initialized()
            and backend in ("mccl", "nccl")
            and "LOCAL_RANK" in os.environ
            and (known_world_size(world_size) or 0) > 1
            and get_accelerator().device_name() == "musa"
        ):
            torch.distributed.init_process_group(
                backend,
                timeout=timeout,
                init_method=init_method,
                rank=rank,
                world_size=world_size,
                device_id=torch.device("musa", int(os.environ["LOCAL_RANK"])),
            )
        # The original also adopts externally created groups and sets using_mpi.
        return original(self, backend, timeout, init_method, rank, world_size)

    return init_process_group


PATCHES = (
    AttrPatch(
        id="deepspeed.comm.mccl-local-rank-binding",
        target="deepspeed.comm.torch:TorchBackend.init_process_group",
        replace=replace_mccl_local_binding,
        version_gates=("deepspeed >=0.19.7,<0.21", "torch_musa >=2.13,<2.14"),
        rationale="A multi-host MCCL job with more visible cards than local workers can infer a different GPU from the global rank and hang in TP input validation.",
        strategy="For an explicit MCCL/NCCL request on translated MUSA with known multi-rank size, bind the launcher's LOCAL_RANK in the initial c10d call. Retain the single-rank exclusion and adopt previously initialized groups.",
        upstream="DS known_world_size policy introduced in 0.19.7; 0.19.7-9 TorchBackend still limits device_id to CUDA. See two-host verification in the ledger. Upper bound widened to <0.21 on 2026-12-15: TorchBackend.init_process_group and known_world_size are method-hash identical across the five audited sources (0.19.9/0.20.0/0.20.1/0.20.2/0.20.3).",
        remove_when="DS binds the correct MUSA device itself and inter-node TP+EP trains with more visible GPUs than local ranks.",
    ),
)
