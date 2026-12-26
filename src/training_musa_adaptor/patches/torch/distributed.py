"""MUSA process-group requests, including c10d aliases used by DeviceMesh.

Group constructors cover the audited 2.9/2.13 builds. Unknown backend strings
are delegated unchanged.

Factories probe only the import-stage-stable stack form (torch.musa bound,
no real CUDA); device availability is a call-time question, so wrappers on
a MUSA-form stack without usable devices delegate each call unchanged.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import sys
from typing import Any

from ..._engine import AttrPatch, HookPatch


def _is_musa_form() -> bool:
    import torch

    return hasattr(torch, "musa") and not getattr(torch._C, "_has_cuda", False)


def _musa_device_available() -> bool:
    import torch

    is_available = getattr(getattr(torch, "musa", None), "is_available", None)
    return bool(callable(is_available) and is_available())


def _musa_only() -> bool:
    import torch

    if not _is_musa_form():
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
    if not _is_musa_form():
        return None
    # init_process_group and new_group have distinct public parameter lists.
    # This shared mapper binds the exact captured constructor before rewriting.
    signature = inspect.signature(original)

    @functools.wraps(original)
    def create(*args, **kwargs):
        if not _musa_device_available():
            return original(*args, **kwargs)
        bound = signature.bind(*args, **kwargs)
        backend = bound.arguments.get("backend")
        mapped = map_backend(backend)
        if mapped == backend:
            return original(*args, **kwargs)
        bound.arguments["backend"] = mapped
        return original(*bound.args, **bound.kwargs)

    return create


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


def _has_float_or_complex_musa_tensor(value: Any, tensor_type: type[Any]) -> bool:
    if isinstance(value, tensor_type):
        if getattr(getattr(value, "device", None), "type", None) != "musa":
            return False
        is_fp = getattr(value, "is_floating_point", None)
        is_cx = getattr(value, "is_complex", None)
        return bool((callable(is_fp) and is_fp()) or (callable(is_cx) and is_cx()))
    if isinstance(value, (list, tuple)):
        return any(
            _has_float_or_complex_musa_tensor(item, tensor_type) for item in value
        )
    return False


def _is_single_rank_group(c10d: Any, group: Any) -> bool:
    get_world_size = getattr(c10d, "get_world_size", None)
    if not callable(get_world_size):
        return False
    try:
        return bool(get_world_size(group) == 1)
    except Exception:  # noqa: BLE001 - delegate invalid group errors to native c10d
        return False


def _is_reduce_op_avg(c10d: Any, op: Any) -> bool:
    reduce_op = getattr(c10d, "ReduceOp", None)
    avg = getattr(reduce_op, "AVG", None)
    if avg is None or op is None:
        return False
    try:
        return bool(op == avg)
    except Exception:  # noqa: BLE001
        return False


def _mccl_version_is_2_30_4(torch_mod: Any) -> bool:
    musa = getattr(torch_mod, "musa", None)
    mccl = getattr(musa, "mccl", None)
    version_fn = getattr(mccl, "version", None)
    if not callable(version_fn):
        return True
    try:
        ver = version_fn()
    except Exception:  # noqa: BLE001
        return True
    return isinstance(ver, tuple) and ver[:3] == (2, 30, 4)


def replace_mccl_onerank_avg(original: Any) -> Any:
    """Rewrite 1-rank MCCL floating/complex ``ReduceOp.AVG`` to ``ReduceOp.SUM``.

    MCCL 2.30.4dev (bundled with torch_musa 2.13) fails in ``onerank.cu:44``
    with ``Musa failure 'invalid device function'`` (err 98, leaving a sticky
    MUSA error) when running ``all_reduce``, ``all_reduce_coalesced``, or
    ``reduce`` with ``ReduceOp.AVG`` on a single-rank communicator for floating
    and complex tensors (including inside ``_coalescing_manager`` and with
    ``async_op=True``). Integer dtypes, multi-rank groups, and ``SUM`` work;
    bool tensors raise ``TypeError`` on ``AVG`` and remain untouched. For a
    1-rank group, ``AVG`` and ``SUM`` are identical (verified bit-exact for
    fp16/bf16/fp32/fp64 including ``-0.0``, ``inf``, ``nan``).
    """
    if _cuda_build():
        return None
    signature = inspect.signature(original)
    if "op" not in signature.parameters:
        return None

    import torch

    if not _mccl_version_is_2_30_4(torch):
        return None

    c10d = _load_c10d()
    tensor_type = torch.Tensor
    reduce_op = getattr(c10d, "ReduceOp", None)
    sum_op = getattr(reduce_op, "SUM", None)
    if sum_op is None:
        return None

    # Covers all_reduce / all_reduce_coalesced / reduce (3 distinct signatures);
    # bind the exact captured signature before inspecting arguments.
    @functools.wraps(original)
    def collective_onerank_avg(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        if not _is_reduce_op_avg(c10d, bound.arguments.get("op")):
            return original(*args, **kwargs)
        group = bound.arguments.get("group")
        if not _is_mccl_group(c10d, group, torch) or not _is_single_rank_group(
            c10d, group
        ):
            return original(*args, **kwargs)
        if not any(
            _has_float_or_complex_musa_tensor(val, tensor_type)
            for key, val in bound.arguments.items()
            if key not in _NON_TENSOR_COLLECTIVE_ARGS
        ):
            return original(*args, **kwargs)
        bound.arguments["op"] = sum_op
        return original(*bound.args, **bound.kwargs)

    return collective_onerank_avg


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


def _mccl_backend_refuses_split(group: Any) -> bool:
    """True when the default group's accelerator backend is MCCL and cannot split.

    DeviceMesh calls ``split_group`` whenever the default group has a
    ``bound_device_id``. ProcessGroupMCCL hardcodes ``supportsSplitting()``
    to false, so that call raises. The check uses the same backend object
    DeviceMesh consults (``group._get_backend(current accelerator)``).
    """
    import torch

    accelerator = getattr(torch, "accelerator", None)
    current = getattr(accelerator, "current_accelerator", None)
    get_backend = getattr(group, "_get_backend", None)
    if not callable(current) or not callable(get_backend):
        return False
    try:
        device = current()
        backend = get_backend(device) if device is not None else None
    except Exception:  # noqa: BLE001 - a missing accelerator backend is not this bug
        return False
    name = getattr(backend, "name", None)
    try:
        label = name() if callable(name) else name
    except Exception:  # noqa: BLE001
        return False
    if str(label).lower() != "mccl":
        return False
    return getattr(backend, "supports_splitting", True) is False


_MESH_GROUP_PARAMS = (
    "sub_layout",
    "rank_map",
    "dim_name",
    "backend_override",
)


def replace_device_mesh_init_group(original: Any) -> Any:
    """Let DeviceMesh build MCCL subgroups with ``new_group``.

    The captured method is the unwrapped static function. Its body imports
    ``split_group`` by value, so wrapping c10d does not reach it. Clearing
    ``bound_device_id`` for the call is what selects the ``new_group``
    branch. The binding is restored before return, including on exception.
    A backend that can split, a non-MCCL parent, an unbound parent, and a
    method whose parameter list no longer matches are left untouched.
    ``new_group`` redirects to ``split_group`` only when
    ``torch.distributed.config.use_torchcomms`` is enabled. That flag
    defaults to false (``TORCH_DISTRIBUTED_USE_TORCHCOMMS``), so the branch
    this wrapper selects does not split again.
    """
    if not _is_musa_form():
        return None
    try:
        signature = inspect.signature(original)
    except (TypeError, ValueError):
        return None
    if tuple(signature.parameters) != _MESH_GROUP_PARAMS:
        return None

    @functools.wraps(original)
    def init_one_process_group(sub_layout, rank_map, dim_name, backend_override):
        if not _musa_device_available():
            return original(sub_layout, rank_map, dim_name, backend_override)
        c10d = sys.modules.get("torch.distributed.distributed_c10d")
        get_default = getattr(c10d, "_get_default_group", None)
        if not callable(get_default):
            return original(sub_layout, rank_map, dim_name, backend_override)
        try:
            parent = get_default()
        except Exception:  # noqa: BLE001 - an uninitialized world is not this bug
            return original(sub_layout, rank_map, dim_name, backend_override)
        if not _mccl_backend_refuses_split(parent):
            return original(sub_layout, rank_map, dim_name, backend_override)
        bound = getattr(parent, "bound_device_id", None)
        if bound is None:
            return original(sub_layout, rank_map, dim_name, backend_override)
        try:
            parent.bound_device_id = None
        except Exception:  # noqa: BLE001 - an immutable binding cannot take this path
            return original(sub_layout, rank_map, dim_name, backend_override)
        try:
            return original(sub_layout, rank_map, dim_name, backend_override)
        finally:
            parent.bound_device_id = bound

    return init_one_process_group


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
_MCCL_ONERANK_AVG_COLLECTIVES = (
    "all_reduce",
    "all_reduce_coalesced",
    "reduce",
)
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
# Evidence: IMAGE_VERSION_GATE_AUDIT_2026-10-19.md.
# Vendor Register.cpp registers "mccl"
# (extended_api, "musa") identically on 2.9.1 and 2.13.0.post1 with no "nccl"
# alias, and the native composite defect still reproduces on 2.13.0.post1
# (init_process_group/new_group with "cpu:gloo,cuda:nccl" or "nccl" fail:
# no NCCL in the build), while the patched path passes (composite init ->
# cpu:gloo,musa:mccl, nccl-alias new_group -> mccl, musa:mccl control
# unchanged). The group gates therefore extend to <2.14; no torch_musa
# 2.8/2.10/2.12 line exists and <2.14 is an unaudited-release boundary, not
# a proven incompatibility. Evidence: docs/PATCH_LEDGER.md.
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
    + tuple(
        AttrPatch(
            id=f"torch.distributed.{name}.mccl-onerank-avg",
            target=f"torch.distributed.distributed_c10d:{name}",
            replace=replace_mccl_onerank_avg,
            rebind_prefixes=("torch.distributed",),
            # Audited on torch_musa 2.13.0.post1+ea6d1ac (MCCL 2.30.4dev) and
            # PyTorch v2.13.0 (cf30153) distributed_c10d.py. MCCL 2.30.4dev
            # onerank.cu:44 fails with Musa failure 'invalid device function'
            # (err 98, sticky) on 1-rank AVG for fp16/bf16/fp32/fp64/cfloat.
            # Factory also probes torch.musa.mccl.version()[:3] == (2, 30, 4)
            # when available. <2.14 is a conservative re-check boundary.
            version_gates=_MCCL_SINGLE_STREAM_GATES,
            rationale="MCCL 2.30.4dev bundled with torch_musa 2.13 fails in onerank.cu:44 with 'invalid device function' (err 98, sticky) when all_reduce, all_reduce_coalesced, or reduce runs with ReduceOp.AVG on a 1-rank MCCL group for floating or complex MUSA tensors (e.g. DP=1 MTP metric all_reduce in Qwen3.8-27B PP=8 training).",
            strategy="Bind the exact c10d signature; when op is ReduceOp.AVG, the target group is a 1-rank MCCL (or composite MUSA/MCCL) group, and at least one input is a floating-point or complex MUSA tensor, rewrite op to ReduceOp.SUM before calling original (preserving async_op, coalescing, bool TypeError, integer dtypes, multi-rank AVG, and non-MUSA paths). Factory checks torch.musa.mccl.version()[:3] == (2, 30, 4) when callable.",
            upstream=f"pytorch v2.13.0 (cf30153) torch/distributed/distributed_c10d.py:{name}; torch_musa 2.13 (ea6d1acc) ProcessGroupMCCL.cpp:3618; MCCL 2.30.4dev onerank.cu:44",
            remove_when="Remove once MCCL ships a valid S5000 device kernel in onerank.cu for 1-rank floating/complex ReduceOp.AVG and 1-rank all_reduce/all_reduce_coalesced/reduce + Qwen3.8-27B TP1/PP8 pass with these patches disabled.",
        )
        for name in _MCCL_ONERANK_AVG_COLLECTIVES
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
        AttrPatch(
            id="torch.distributed.device-mesh.mccl-unbound-subgroup",
            target="torch.distributed.device_mesh:DeviceMesh._init_one_process_group",
            replace=replace_device_mesh_init_group,
            version_gates=_MCCL_SINGLE_STREAM_GATES,
            rationale="DeviceMesh calls split_group when the default process group has a bound_device_id. ProcessGroupMCCL hardcodes supportsSplitting() to false (ProcessGroupMCCL.h, 'TODO: Enable splitting later'), so sequence-parallel mesh init raises RuntimeError. DeepSpeed's MCCL local-rank binding is what sets that device id and must stay in place for multi-host rank selection.",
            strategy="On a MUSA-only build, and only when the captured static method still takes (sub_layout, rank_map, dim_name, backend_override) and the default group's accelerator backend is MCCL with supports_splitting false, set bound_device_id to None around the original call so the method takes its new_group branch, then restore the binding in finally. An unbound parent, a backend that can split, a non-MCCL parent, a signature drift, and a failed assignment delegate unchanged. Backend override, timeout, pg_options, group description, and the world-sized early return stay inside the original method. new_group redirects to split_group only when torch.distributed.config.use_torchcomms is set, which defaults to false.",
            upstream="pytorch torch/distributed/device_mesh.py DeviceMesh._init_one_process_group (vendor torch 2.13, staticmethod at device_mesh.py:499); torch_musa ProcessGroupMCCL.h supportsSplitting(); pytorch torch/csrc/distributed/c10d/init.cpp Backend.supports_splitting readonly.",
            remove_when="Remove once ProcessGroupMCCL.supportsSplitting() is true and DeviceMesh split_group succeeds on a device-bound default MCCL group, then rerun sequence-parallel mesh init with this patch disabled.",
        ),
    )
)
