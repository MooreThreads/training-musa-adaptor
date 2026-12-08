"""MUSA process-group requests, including c10d aliases used by DeviceMesh.

Group constructors cover the audited 2.7.1/2.9.0 builds; the mesh shim stays
on 2.7.1 because 2.9 changes its signature and group storage. A CPU mesh must retain
Gloo; it must not create an accelerator group because CUDA availability was
bridged to MUSA. Unknown backend strings are delegated unchanged.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import sys
from typing import Any

from ..._engine import AttrPatch, HookPatch


def _musa_only() -> bool:
    import torch

    if getattr(torch._C, "_has_cuda", False) or not hasattr(torch, "musa"):
        return False
    is_available = getattr(torch.musa, "is_available", None)
    if callable(is_available):
        return bool(is_available())
    # torch_musa 2.13 registers torch.musa in _full.py and then imports
    # torch_musa.distributed (triggering distributed_c10d) before exporting
    # is_available from .core.device; _MUSAC is already loaded at that point.
    musac = getattr(sys.modules.get("torch_musa"), "_MUSAC", None)
    get_count = getattr(musac, "_musa_getDeviceCount", None)
    return callable(get_count) and get_count() > 0


_mccl_registration = None


def _mccl_plugin_with_options(previous, native):
    def create(info, options):
        if not isinstance(options, native.Options):
            return previous.creator_fn(
                info.store, info.group_rank, info.group_size, info.timeout
            )
        # Match c10d's timeout contract. Membership is maintained by c10d for
        # both the vendor's legacy factory and this extended one.
        options._timeout = info.timeout
        return native(info.store, info.group_rank, info.group_size, options)

    return type(previous)(creator_fn=create, extended_api=True)


def _install_mccl_options():
    global _mccl_registration
    if _mccl_registration is not None or not _musa_only():
        return False
    import torch.distributed as dist

    if hasattr(dist, "ProcessGroupNCCL"):
        return False
    native = getattr(dist, "ProcessGroupMCCL", None)
    plugins = getattr(dist.Backend, "_plugins", {})
    previous = plugins.get("MCCL")
    creator = getattr(previous, "creator_fn", None)
    extended_api = getattr(previous, "extended_api", None)
    if (
        getattr(native, "__module__", None) != "torch.distributed"
        or getattr(native, "__name__", None) != "ProcessGroupMCCL"
        or getattr(getattr(native, "Options", None), "__qualname__", None)
        != "ProcessGroupMCCL.Options"
        or extended_api not in (False, True)
        or not callable(creator)
    ):
        return False
    # torch_musa 2.13 already registers MCCL with extended_api=True, so only
    # the ProcessGroupNCCL alias is missing there; 2.9 also needs the extended
    # factory wrapper to forward Options.
    extended = (
        None if extended_api is True else _mccl_plugin_with_options(previous, native)
    )
    dist.ProcessGroupNCCL = native
    if extended is not None:
        try:
            plugins["MCCL"] = extended
        except BaseException:
            if dist.ProcessGroupNCCL is native:
                del dist.ProcessGroupNCCL
            raise
    _mccl_registration = (dist, native, plugins, previous, extended)
    return True


def _undo_mccl_options():
    global _mccl_registration
    if _mccl_registration is None:
        return
    dist, native, plugins, previous, extended = _mccl_registration
    if extended is not None and plugins.get("MCCL") is extended:
        plugins["MCCL"] = previous
    if getattr(dist, "ProcessGroupNCCL", None) is native:
        del dist.ProcessGroupNCCL
    _mccl_registration = None


def map_backend(backend: Any) -> Any:
    if not isinstance(backend, str):
        return backend
    if backend.lower() == "nccl":
        return "mccl"
    parts = backend.split(",")
    mapped = []
    for part in parts:
        device, separator, engine = part.partition(":")
        if separator and engine.lower() == "nccl" and device in ("cuda", "musa"):
            part = "musa:mccl"
        mapped.append(part)
    return ",".join(mapped)


def replace_group_creation(original: Any) -> Any:
    if not _musa_only():
        return None
    # init_process_group and new_group have distinct public parameter lists.
    # This shared mapper binds the exact captured constructor before rewriting.
    signature = inspect.signature(original)

    @functools.wraps(original)
    def create(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        backend = bound.arguments.get("backend")
        mapped = map_backend(backend)
        if mapped == backend:
            return original(*args, **kwargs)
        bound.arguments["backend"] = mapped
        return original(*bound.args, **bound.kwargs)

    return create


def replace_mesh_init(original: Any) -> Any:
    if not _musa_only():
        return None

    @functools.wraps(original)
    def init(self):
        if self.device_type == "cpu" and self.mesh.ndim == 1:
            ns = original.__globals__
            group = ns["_get_default_group"]()
            size = ns["get_world_size"]()
            if self.mesh.numel() == size and ns["get_backend"](group) == "gloo":
                self._dim_group_infos = [
                    (ns["_get_group_tag"](group), list(range(size)), group.group_name)
                ]
                return None
        return original(self)

    return init


def _is_mccl_group(c10d: Any, group: Any, torch_mod: Any) -> bool:
    if not c10d.is_initialized():
        return False
    target = c10d._get_default_group() if group is None else group
    try:
        backend = c10d.get_backend(target)
    except Exception:  # noqa: BLE001 - delegate invalid group errors to native c10d
        return False
    name = str(backend).lower()
    if "mccl" in name:
        return True
    if name == "undefined":
        # Composite process groups (e.g. DeviceMesh "cpu:gloo,musa:mccl")
        # report Backend.UNDEFINED from get_backend(); check the MUSA backend.
        get_dev_backend = getattr(target, "_get_backend", None)
        mccl_type = getattr(c10d, "ProcessGroupMCCL", None) or getattr(
            getattr(torch_mod, "distributed", None), "ProcessGroupMCCL", None
        )
        if callable(get_dev_backend) and isinstance(mccl_type, type):
            try:
                return isinstance(get_dev_backend(torch_mod.device("musa")), mccl_type)
            except Exception:  # noqa: BLE001
                return False
    return False


def _in_coalescing(c10d: Any, group: Any) -> bool:
    world = getattr(c10d, "_world", None)
    state = getattr(world, "pg_coalesce_state", None)
    if not state:
        return False
    target = c10d._get_default_group() if group is None else group
    return target in state


def _has_musa_tensor(value: Any, tensor_type: type[Any]) -> bool:
    if isinstance(value, tensor_type):
        return bool(getattr(getattr(value, "device", None), "type", None) == "musa")
    if isinstance(value, (list, tuple)):
        return any(_has_musa_tensor(item, tensor_type) for item in value)
    return False


_NON_TENSOR_COLLECTIVE_ARGS = frozenset(
    {
        "group",
        "async_op",
        "op",
        "src",
        "dst",
        "group_src",
        "group_dst",
        "output_split_sizes",
        "input_split_sizes",
        "device_ids",
        "timeout",
    }
)


def _load_c10d() -> Any:
    loaded = sys.modules.get("torch.distributed.distributed_c10d")
    if loaded is not None:
        return loaded
    import torch.distributed.distributed_c10d as c10d

    return c10d


def _cuda_build() -> bool:
    import torch

    return bool(getattr(torch._C, "_has_cuda", False))


def replace_mccl_sync_collective(original: Any) -> Any:
    """Keep synchronous MCCL collectives on ProcessGroupMCCL's internal stream.

    torch_musa 2.13 (commit 7a60f270) launches asyncOp=False collectives on the
    caller's current MUSA stream while asyncOp=True and coalesced P2P still run
    on ``mcclStreams_[key]``. On MCCL 2.30.4dev, concurrent launches on the
    same communicator across different MUSA streams have no implicit launch
    ordering (causing cross-step data corruption or GPU kernel timeouts), and
    ``MCCL_LAUNCH_ORDER_IMPLICIT=1`` fails at ``enqueue.cc:1827`` with
    ``Musa failure 1 'invalid argument'``. Promoting sync MCCL calls to
    ``async_op=True`` followed by ``work.wait()`` restores the single-stream
    FIFO ordering of torch_musa 2.9 using only a GPU-side event wait
    (``mcclEndEvent_->block(currentStream)``), with no extra host sync.
    """
    # distributed_c10d can be imported during `import torch` before torch_musa
    # finishes attaching `torch.musa`. Decline only on CUDA builds here; the
    # wrapper activates solely for live MCCL groups and MUSA tensors at call time.
    if _cuda_build():
        return None
    signature = inspect.signature(original)
    if "async_op" not in signature.parameters:
        return None

    import torch

    c10d = _load_c10d()

    tensor_type = torch.Tensor
    needs_tensor = getattr(original, "__name__", "") != "barrier"

    # Collective wrappers cover 14 distinct c10d signatures; bind the exact
    # captured signature before checking backend/device or rewriting async_op.
    @functools.wraps(original)
    def collective(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        if bound.arguments.get("async_op", False):
            return original(*args, **kwargs)
        group = bound.arguments.get("group")
        if not _is_mccl_group(c10d, group, torch) or _in_coalescing(c10d, group):
            return original(*args, **kwargs)
        if needs_tensor and not any(
            _has_musa_tensor(val, tensor_type)
            for key, val in bound.arguments.items()
            if key not in _NON_TENSOR_COLLECTIVE_ARGS
        ):
            return original(*args, **kwargs)
        bound.arguments["async_op"] = True
        work = original(*bound.args, **bound.kwargs)
        if work is not None:
            work.wait()
        return None

    return collective


def replace_mccl_coalescing_manager(original: Any) -> Any:
    """Keep synchronous ``_coalescing_manager`` dispatches on MCCL's stream."""
    if _cuda_build():
        return None

    import torch

    c10d = _load_c10d()

    @functools.wraps(original)
    @contextlib.contextmanager
    def coalescing_manager(group=None, device=None, async_ops=False):
        use_async = (
            not async_ops
            and (device is None or torch.device(device).type == "musa")
            and _is_mccl_group(c10d, group, torch)
        )
        if not use_async:
            with original(group=group, device=device, async_ops=async_ops) as cm:
                yield cm
            return
        with original(group=group, device=device, async_ops=True) as cm:
            yield cm
        cm.wait()
        works = getattr(cm, "works", None)
        if isinstance(works, list):
            works.clear()

    return coalescing_manager


_MCCL_SINGLE_STREAM_GATES = ("torch_musa >=2.13,<2.14",)
_MCCL_SYNC_COLLECTIVES = (
    "barrier",
    "broadcast",
    "all_reduce",
    "all_reduce_coalesced",
    "reduce",
    "all_gather",
    "all_gather_single",
    "all_gather_coalesced",
    "gather",
    "scatter",
    "reduce_scatter",
    "reduce_scatter_single",
    "all_to_all",
    "all_to_all_single",
)


# Bind each captured c10d signature; 2.9 adds no incompatible mapping semantics.
# DeviceMesh._init_process_groups adds backend_override and _dim_group_names,
# so the old mesh replacement must NOT inherit this extension.
# Evidence: IMAGE_VERSION_GATE_AUDIT_2026-10-19.md.
# Vendor Register.cpp registers "mccl"
# (extended_api, "musa") identically on 2.9.1 and 2.13.0.post1 with no "nccl"
# alias, and the native composite defect still reproduces on 2.13.0.post1
# (init_process_group/new_group with "cpu:gloo,cuda:nccl" or "nccl" fail:
# no NCCL in the build), while the patched path passes (composite init ->
# cpu:gloo,musa:mccl, nccl-alias new_group -> mccl, musa:mccl control
# unchanged). The group gates therefore extend to <2.14; no torch_musa
# 2.8/2.10/2.12 line exists and <2.14 is an unaudited-release boundary, not
# a proven incompatibility. The 2.7.1-only device-mesh shim below stays
# narrow. Evidence: docs/PATCH_LEDGER.md.
_GROUP_GATES = ("torch_musa >=2.7.1,<2.14",)
PATCHES = (
    tuple(
        AttrPatch(
            id=f"torch.distributed.{name}.musa-backend",
            target=f"torch.distributed.distributed_c10d:{name}",
            replace=replace_group_creation,
            rebind_prefixes=("torch.distributed.device_mesh", "torch.distributed"),
            version_gates=_GROUP_GATES,
            rationale="DeviceMesh binds c10d group constructors by value and requests composite CUDA/NCCL backends that bypass the public torchada wrappers.",
            strategy="In a MUSA-only build translate explicit NCCL and CUDA/NCCL composite components to MCCL/MUSA, preserve CPU Gloo and unknown components, and repair same-name distributed aliases. Delegate all other arguments and exceptions.",
            upstream=f"pytorch torch/distributed/distributed_c10d.py:{name}; device_mesh.py (vendor torch 2.7.1); source audit in round report",
            remove_when="Remove once the vendor constructors and DeviceMesh serve equivalent CPU/MUSA groups; rerun two-rank collectives, CPU mesh and PP tests with this patch disabled.",
        )
        for name in ("init_process_group", "new_group")
    )
    + (
        HookPatch(
            id="torch.distributed.mccl.process-group-options",
            trigger="megatron.core",
            run=_install_mccl_options,
            undo=_undo_mccl_options,
            # Audited on torch_musa 2.9.0.post1 and 2.13.0.post1+ea6d1ac: 2.13
            # registers MCCL with extended_api=True natively, but ProcessGroupNCCL
            # is still absent on torch.distributed while Core get_nccl_options reads it.
            version_gates=("torch_musa >=2.9,<2.14",),
            rationale="Core high-priority process groups request ProcessGroupNCCL.Options. On 2.9 the vendor MCCL plugin also uses the legacy 4-arg factory that discards Options; on 2.13 the extended plugin exists natively but ProcessGroupNCCL is still absent.",
            strategy="On a MUSA-only build, expose ProcessGroupMCCL as ProcessGroupNCCL, and when the MCCL plugin still uses the legacy factory also forward Options through an extended c10d factory. Preserve native extended_api=True plugins and caller-owned registrations on uninstall.",
            upstream="torch_musa 2.9/2.13 Register.cpp / ProcessGroupMCCL.cpp and Megatron Core parallel_state.get_nccl_options.",
            remove_when="The vendor exposes ProcessGroupMCCL.Options under the compatibility spelling and registers an extended c10d factory.",
        ),
        AttrPatch(
            id="torch.distributed.device-mesh.cpu-gloo",
            target="torch.distributed.device_mesh:DeviceMesh._init_process_groups",
            replace=replace_mesh_init,
            version_gates=("torch_musa >=2.7.1,<2.7.2",),
            rationale="The torch 2.7 world-mesh branch creates CUDA/NCCL groups even for CPU meshes when MUSA compatibility makes cuda.is_available true.",
            strategy="Reuse the existing world Gloo group for a full one-dimensional CPU mesh on the MUSA build. Preserve its tag, ranks and name; other meshes delegate without changing global device probes.",
            upstream="pytorch torch/distributed/device_mesh.py:DeviceMesh._init_process_groups; vendor 2.7.1 world mesh branch",
            remove_when="Remove when a CPU world mesh uses the Gloo group independently of accelerator availability; verify original PP nodes and group lifecycle.",
        ),
    )
    + tuple(
        AttrPatch(
            id=f"torch.distributed.{name}.mccl-single-stream",
            target=f"torch.distributed.distributed_c10d:{name}",
            replace=replace_mccl_sync_collective,
            rebind_prefixes=("torch.distributed",),
            # Audited on torch_musa 2.9.0.post1 vs 2.13.0.post1+ea6d1ac (commit
            # 7a60f270): 2.9 always launches collectives on mcclStreams_[key];
            # 2.13 switches asyncOp=False to getCurrentMUSAStream() while MCCL
            # 2.30.4dev neither serializes cross-stream launches on the same comm
            # by default nor accepts MCCL_LAUNCH_ORDER_IMPLICIT=1 (enqueue.cc:1827
            # Musa failure 1 'invalid argument'). <2.14 is an unaudited-release
            # boundary, not a proven incompatibility.
            version_gates=_MCCL_SINGLE_STREAM_GATES,
            rationale="torch_musa 2.13 commit 7a60f270 dispatches asyncOp=False collectives onto the caller's current MUSA stream while asyncOp=True and P2P stay on mcclStreams_[key]. MCCL 2.30.4dev lacks cross-stream launch ordering on the same communicator (and MCCL_LAUNCH_ORDER_IMPLICIT=1 errors at enqueue.cc:1827), causing cross-step broadcast data corruption and GPU launch timeouts in multi-stream MFSDP v2 and checkpoint broadcast tests.",
            strategy="For synchronous (async_op=False) calls targeting an MCCL process group with MUSA tensors (or barrier) outside an active coalescing context, bind the exact c10d signature, dispatch with async_op=True onto mcclStreams_[key], wait via work.wait() (GPU-side event wait, no extra host sync for data collectives), and return None. Gloo/CPU, async_op=True, and invalid calls delegate unchanged.",
            upstream=f"torch_musa 2.13 ProcessGroupMCCL.cpp:3538,3734 (commit 7a60f270); pytorch torch/distributed/distributed_c10d.py:{name}; MCCL 2.30.4dev enqueue.cc:1827",
            remove_when="Remove once MCCL provides safe cross-stream implicit launch ordering (or torch_musa serializes same-comm launches across streams) and the 8-rank broadcast_async, mfsdp_v2/*, and test_fully_parallel tests pass with these patches disabled.",
        )
        for name in _MCCL_SYNC_COLLECTIVES
    )
    + (
        AttrPatch(
            id="torch.distributed.coalescing-manager.mccl-single-stream",
            target="torch.distributed.distributed_c10d:_coalescing_manager",
            replace=replace_mccl_coalescing_manager,
            rebind_prefixes=("torch.distributed",),
            version_gates=_MCCL_SINGLE_STREAM_GATES,
            rationale="Synchronous _coalescing_manager exits with opts.asyncOp=False on torch_musa 2.13, dispatching coalesced collectives onto the caller's current MUSA stream instead of mcclStreams_[key] and exposing the same MCCL 2.30.4dev cross-stream race.",
            strategy="Preserve the exact (group=None, device=None, async_ops=False) signature. For synchronous MCCL/MUSA coalescing contexts, dispatch with async_ops=True onto mcclStreams_[key], call cm.wait() after exit, and clear cm.works to match the native sync state; Gloo/CPU and async_ops=True delegate unchanged.",
            upstream="torch_musa 2.13 ProcessGroupMCCL.cpp:3538,3734 (commit 7a60f270); pytorch torch/distributed/distributed_c10d.py:_coalescing_manager",
            remove_when="Remove together with the torch.distributed.*.mccl-single-stream patches once MCCL/torch_musa fixes cross-stream ordering on the same communicator.",
        ),
    )
)
