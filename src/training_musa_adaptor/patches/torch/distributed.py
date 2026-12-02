"""MUSA process-group requests, including c10d aliases used by DeviceMesh.

Group constructors cover the audited 2.7.1/2.9.0 builds; the mesh shim stays
on 2.7.1 because 2.9 changes its signature and group storage. A CPU mesh must retain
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
PATCHES = tuple(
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
) + (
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
