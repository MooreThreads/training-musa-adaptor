"""Use the native MUSA process group and DeviceMesh in NeMo's launcher."""

from __future__ import annotations

import functools
import inspect

from ..._engine import AttrPatch
from ...backends import automodel_support as _support

DESTROY_TARGET = "nemo_automodel.components.distributed.init_utils:destroy_global_state"


def replace_destroy(original):
    if not _support.require_target(original, DESTROY_TARGET):
        return None
    torch = original.__globals__["torch"]
    musa = _support.musa_module(torch)
    if musa is None:
        return None
    return _support.bind_function_globals(
        original, torch=_support.ScopedAttributes(torch, cuda=musa)
    )


INITIALIZE_TARGET = (
    "nemo_automodel.components.distributed.init_utils:initialize_distributed"
)


def _has_musa_backend(dist):
    return "musa:mccl" in dist.get_backend_config().lower().split(",")


def replace_initialize(original):
    if not _support.require_target(original, INITIALIZE_TARGET):
        return None
    torch = original.__globals__["torch"]
    musa = _support.musa_module(torch)
    if musa is None:
        return None

    def device(kind, index=None):
        kind = "musa" if kind == "cuda" else kind
        return torch.device(kind) if index is None else torch.device(kind, index)

    dist = torch.distributed

    def require_musa_group():
        if not _has_musa_backend(dist):
            raise RuntimeError(
                "MUSA model requires a process group with a musa:mccl backend; "
                f"current group: {dist.get_backend_config()}"
            )

    def init_process_group(
        requested_backend, *, backend, world_size, rank, timeout, store
    ):
        # The pinned initializer selects Gloo for one worker, even when it
        # just bound that worker to a MUSA device.
        if (
            requested_backend in ("nccl", "mccl")
            and world_size == 1
            and backend == "gloo"
            and musa.device_count() > 0
        ):
            backend = "cpu:gloo,musa:mccl"
        dist.init_process_group(
            backend=backend,
            world_size=world_size,
            rank=rank,
            timeout=timeout,
            store=store,
        )
        if musa.device_count() > 0:
            try:
                require_musa_group()
            except Exception:
                dist.destroy_process_group()
                raise

    accepts_legacy_nccl = "legacy_nccl" in inspect.signature(original).parameters

    def _run_initialize(
        backend, timeout_minutes, *, legacy_nccl=False, forward_legacy_nccl=False
    ):
        if dist.is_initialized() and musa.device_count() > 0:
            require_musa_group()
        native = _support.bind_function_globals(
            original,
            torch=_support.ScopedAttributes(
                torch,
                cuda=musa,
                device=device,
                distributed=_support.ScopedAttributes(
                    dist,
                    init_process_group=functools.partial(init_process_group, backend),
                ),
            ),
        )
        effective_backend = "mccl" if backend == "nccl" else backend
        if forward_legacy_nccl:
            info = native(effective_backend, timeout_minutes, legacy_nccl=legacy_nccl)
        else:
            info = native(effective_backend, timeout_minutes)
        if info.device.type == "musa":
            info.backend = dist.get_backend()
        return info

    if accepts_legacy_nccl:

        @functools.wraps(original)
        def _initialize_with_legacy_nccl(
            backend, timeout_minutes=1, *, legacy_nccl=False
        ):
            return _run_initialize(
                backend,
                timeout_minutes,
                legacy_nccl=legacy_nccl,
                forward_legacy_nccl=True,
            )

        return _initialize_with_legacy_nccl

    @functools.wraps(original)
    def _initialize_legacy(backend, timeout_minutes=1):
        return _run_initialize(backend, timeout_minutes)

    return _initialize_legacy


MESH_DEVICE_TARGET = (
    "nemo_automodel.components.distributed.mesh_utils:_mesh_device_type"
)


def replace_mesh_device(original):
    if not _support.require_target(original, MESH_DEVICE_TARGET):
        return None
    g = original.__globals__
    if _support.musa_module(g["torch"]) is None:
        return None

    @functools.wraps(original)
    def _mesh_device_type() -> str:
        dist = g["dist"]
        if dist.is_available() and dist.is_initialized():
            return "musa" if _has_musa_backend(dist) else original()
        return "musa"

    return _mesh_device_type


PATCHES = (
    AttrPatch(
        id="automodel.distributed.destroy.musa",
        target=DESTROY_TARGET,
        replace=replace_destroy,
        version_gates=_support.VERSION_GATES,
        rationale="Synchronize the local MUSA device before releasing DeepEP and process groups.",
        strategy="Bind torch.cuda to torch.musa only inside the upstream cleanup function.",
        upstream="NeMo 8f2b3517 init_utils.destroy_global_state",
        remove_when="Upstream cleanup selects the active accelerator.",
    ),
    AttrPatch(
        id="automodel.distributed.initialize.musa",
        target=INITIALIZE_TARGET,
        replace=replace_initialize,
        requires=("automodel.distributed.destroy.musa",),
        rebind_prefixes=(
            "nemo_automodel.components.distributed",
            "nemo_automodel.recipes",
        ),
        version_gates=_support.VERSION_GATES,
        rationale="Initialize the local rank on MUSA and use MCCL for an NCCL request.",
        strategy="Run the native group, store, timeout and barrier lifecycle with a function-local device binding.",
        upstream="NeMo 8f2b3517 init_utils.initialize_distributed",
        remove_when="NeMo builds the MUSA device and accepts MCCL natively.",
    ),
    AttrPatch(
        id="automodel.mesh.device-type.musa",
        target=MESH_DEVICE_TARGET,
        replace=replace_mesh_device,
        version_gates=_support.VERSION_GATES,
        rationale="A native MCCL process group needs a MUSA DeviceMesh for sharding.",
        strategy="Choose the mesh device from the backend. PyTorch 2.13 supplies the mesh and its flattened axes.",
        upstream="NeMo 8f2b3517 mesh_utils._mesh_device_type",
        remove_when="Upstream selects the actual backend device for its meshes.",
    ),
)
