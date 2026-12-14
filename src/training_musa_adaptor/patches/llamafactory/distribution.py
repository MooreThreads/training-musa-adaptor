"""LF v1: select the MUSA process-group backend and its supported FSDP2 reduction."""

from __future__ import annotations

from functools import wraps
from typing import Any

from ..._engine import AttrPatch, compat

_GATES = ("llamafactory >=0.9.5,<0.9.6", "torch-musa >=2.13,<2.14")


def _reviewed() -> bool:
    # The engine checks release lines. Unknown metadata is not a vendor build.
    return bool(
        compat.distribution_version("llamafactory")
        and compat.distribution_version("torch-musa")
    )


def replace_group_backend(original: Any) -> Any:
    if not _reviewed():
        return None
    import torch.distributed as dist

    mccl_available = getattr(dist, "is_mccl_available", None)
    if not callable(mccl_available) or not mccl_available():
        return None
    from llamafactory.v1.accelerator.helper import get_current_accelerator

    @wraps(original)
    def get_process_group_backend() -> str:
        return "mccl" if get_current_accelerator().type == "musa" else original()

    return get_process_group_backend


def replace_norm_warmup(original: Any) -> Any:
    if not _reviewed():
        return None
    from torch.distributed import get_backend
    from torch.distributed.fsdp import FSDPModule

    if not callable(getattr(FSDPModule, "set_force_sum_reduction_for_comms", None)):
        return None

    @wraps(original)
    def _warmup_grad_norm(self: Any, model: Any) -> None:
        mesh = self.fsdp_mesh
        if (
            mesh is not None
            and mesh.device_type == "musa"
            and all(get_backend(group) == "mccl" for group in mesh.get_all_groups())
        ):
            # FSDP2 implements MEAN via SUM with its own pre/post-division.
            # No global collective, hook or gradient scaling is replaced here.
            for shard in model.modules():
                if isinstance(shard, FSDPModule):
                    shard.set_force_sum_reduction_for_comms(True)
        return original(self, model)

    return _warmup_grad_norm


def replace_grad_norm_report(original: Any) -> Any:
    """Remove redundant diagnostic scaling only, after optimizer.step has run."""
    if (
        not _reviewed()
        or compat.module_source_contains(
            "llamafactory.v1.core.base_trainer",
            "grad_norm = grad_norm**2",
            "all_reduce(grad_norm, op=ReduceOp.SUM, dim=Dim.CP)",
        )
        is not True
    ):
        return None
    import math

    from torch.distributed.fsdp import FSDPModule

    @wraps(original)
    def _call(self: Any, event: str, args: Any, state: Any, **kwargs: Any) -> None:
        config = getattr(args, "dist_config", None) or {}
        cp_size = config.get("cp_size", 1)
        if (
            event in ("on_step_end", "on_log")
            and cp_size > 1
            and config.get("name") == "fsdp2"
            and config.get("mp_replicate_size", 1) == 1
            and isinstance(getattr(self.trainer, "model", None), FSDPModule)
        ):
            first = next(self.trainer.model.parameters(), None)
            mesh = getattr(first, "device_mesh", None)
            device = getattr(mesh, "device_type", None) or getattr(
                getattr(first, "device", None), "type", None
            )
            norm = getattr(state, "grad_norm", None)
            if device == "musa" and norm is not None:
                # LF already observed the scalar across its full-world sharded mesh;
                # summing its square across CP ranks counts identical norms cp_size times.
                step = getattr(state, "global_step", None)
                last = getattr(self, "_tma_cp_norm", None)
                if event == "on_step_end":
                    if not (
                        last
                        and last[0] is state
                        and last[1] == step
                        and last[3] is norm
                    ):
                        state.grad_norm = norm / math.sqrt(cp_size)
                        self._tma_cp_norm = (state, step, norm, state.grad_norm)
                elif (
                    last
                    and last[0] is state
                    and last[1] == step
                    and last[3] is norm
                    and (kwargs.get("logs") or {}).get("grad_norm") == last[2]
                ):
                    kwargs["logs"] = dict(kwargs["logs"], grad_norm=norm)
        return original(self, event, args, state, **kwargs)

    return _call


PATCHES = (
    AttrPatch(
        id="llamafactory.v1.cp.fsdp2-reported-grad-norm",
        target="llamafactory.v1.utils.callbacks.trainer_callback:CallbackHandler._call",
        replace=replace_grad_norm_report,
        version_gates=_GATES,
        rationale="LF squares an already global norm, then SUMs it over CP before publishing its square root. Identical global norms on the full-world FSDP2 mesh are reported sqrt(cp_size) times.",
        strategy="Correct only the observation of the completed step and its log entry on the MUSA fully sharded board. No change to forward, optimizer, gradients, clipping or collectives; other parallel layouts keep original reporting.",
        upstream="LF 7af9095 v1/core/base_trainer.py:282-321 and v1/utils/callbacks/trainer_callback.py:_call.",
        remove_when="Disable and compare CP1 and CP2 metrics if LF removes the extra CP reduction.",
    ),
    AttrPatch(
        id="llamafactory.v1.cp.mccl-process-group",
        target="llamafactory.v1.accelerator.helper:get_process_group_backend",
        replace=replace_group_backend,
        version_gates=_GATES,
        rationale="LF chooses Gloo for an actual MUSA accelerator. That group cannot all-gather the MUSA CP tensors.",
        strategy="Read LF’s selected device, not the mere presence of a MUSA installation. Select MCCL only for musa; retain original CUDA/NPU/CPU routing.",
        upstream="LF v0.9.5 7af9095 v1/accelerator/helper.py and DistributedInterface._init_distributed; torch_musa registers MCCL.",
        remove_when="Disable and run CP on an odd-length batch once LF selects mccl on MUSA.",
    ),
    AttrPatch(
        id="llamafactory.v1.cp.fsdp2-sum-reduction",
        target="llamafactory.v1.plugins.trainer_plugins.distributed.fsdp2:FSDP2Engine._warmup_grad_norm",
        replace=replace_norm_warmup,
        version_gates=_GATES,
        rationale="MCCL on the reviewed board rejects AVG during FSDP2 gradient reduction; PyTorch supports an equivalent SUM path.",
        strategy="Before the first warmup, select the documented pre/post-divided SUM path on this trainer’s MUSA FSDP modules and MCCL mesh only. The choice lives with those shards; uninstall does not mutate existing models.",
        upstream="LF v0.9.5 (7af9095) v1/plugins/trainer_plugins/distributed/fsdp2.py:shard_model; torch 2.13 FSDPModule.set_force_sum_reduction_for_comms.",
        remove_when="Disable on a new model and run finite CP1/CP2 loss and gradient parity when MCCL supports AVG natively.",
    ),
)
