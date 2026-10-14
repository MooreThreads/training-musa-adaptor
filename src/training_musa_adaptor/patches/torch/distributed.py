"""MUSA process-group requests, including c10d aliases used by DeviceMesh.

Only the vendor torch 2.7.1 build is enabled. A CPU world mesh must retain
Gloo; it must not create an accelerator group because CUDA availability was
bridged to MUSA. Unknown backend strings are delegated unchanged.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any

from ..._engine import AttrPatch


def _musa_only() -> bool:
    import torch

    return (
        hasattr(torch, "musa")
        and torch.musa.is_available()
        and not getattr(torch._C, "_has_cuda", False)
    )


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


_GATES = ("torch >=2.7.1,<2.7.2", "torch_musa >=2.7.1,<2.7.2")
PATCHES = tuple(
    AttrPatch(
        id=f"torch.distributed.{name}.musa-backend",
        target=f"torch.distributed.distributed_c10d:{name}",
        replace=replace_group_creation,
        rebind_prefixes=("torch.distributed.device_mesh", "torch.distributed"),
        version_gates=_GATES,
        rationale="DeviceMesh binds c10d group constructors by value and requests composite CUDA/NCCL backends that bypass the public torchada wrappers.",
        strategy="In a MUSA-only build translate explicit NCCL and CUDA/NCCL composite components to MCCL/MUSA, preserve CPU Gloo and unknown components, and repair same-name distributed aliases. Delegate all other arguments and exceptions.",
        upstream=f"pytorch torch/distributed/distributed_c10d.py:{name}; device_mesh.py (vendor torch 2.7.1); source audit in round report",
        remove_when="Remove once the vendor constructors and DeviceMesh serve equivalent CPU/MUSA groups; rerun two-rank collectives, CPU mesh and PP tests with this patch disabled.",
    )
    for name in ("init_process_group", "new_group")
) + (
    AttrPatch(
        id="torch.distributed.device-mesh.cpu-gloo",
        target="torch.distributed.device_mesh:DeviceMesh._init_process_groups",
        replace=replace_mesh_init,
        version_gates=_GATES,
        rationale="The torch 2.7 world-mesh branch creates CUDA/NCCL groups even for CPU meshes when MUSA compatibility makes cuda.is_available true.",
        strategy="Reuse the existing world Gloo group for a full one-dimensional CPU mesh on the MUSA build. Preserve its tag, ranks and name; other meshes delegate without changing global device probes.",
        upstream="pytorch torch/distributed/device_mesh.py:DeviceMesh._init_process_groups; vendor 2.7.1 world mesh branch",
        remove_when="Remove when a CPU world mesh uses the Gloo group independently of accelerator availability; verify original PP nodes and group lifecycle.",
    ),
)
