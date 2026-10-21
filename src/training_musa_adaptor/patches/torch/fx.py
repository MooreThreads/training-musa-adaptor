"""Preserve FX device literals when the public constructor is a MUSA proxy."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch

# 2.7.1 and 2.9.0.post1 targets/callers audited; no torch_musa 2.8 line.
# <2.9.1 is an unaudited-release boundary, not a known incompatibility.
# Evidence: docs/archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md.


def replace_fx_device_classification(original: Any) -> Any:
    import torch

    native_device = type(torch.device("cpu"))
    namespace = getattr(original, "__globals__", {})
    if not isinstance(namespace.get("_custom_builtins"), dict):
        return None

    @functools.wraps(original)
    def is_from_torch(obj):
        builtin = namespace.get("_custom_builtins", {}).get("device")
        if (
            obj is native_device
            and torch.device is not native_device
            and getattr(builtin, "obj", None) is native_device
        ):
            # Let add_global reserve and bind this builtin through its normal
            # namespace logic, including collisions with local node names.
            return False
        return original(obj)

    return is_from_torch


PATCHES = (
    AttrPatch(
        id="torch.fx.device-literal-binding",
        target="torch.fx.graph:_is_from_torch",
        replace=replace_fx_device_classification,
        version_gates=(
            "torch >=2.7.1,<2.9.1,!=2.8.*",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="FX caches the native device constructor before MUSA installs the public proxy. Its torch-origin fast path then omits the cached device global although generated literals still call device(...), causing NameError.",
        strategy="Only classify the exact native constructor as a registered external builtin when FX's device entry still owns it and the public constructor differs. Let original CodeGen bind and reserve the name. Preserve other objects, registry overrides and restored native constructors; do not mutate builtin tables or generated code.",
        upstream="PyTorch FX graph._is_from_torch, CodeGen.add_global and device custom builtin registration; source audit recorded for 2.6/2.7.1/2.8, runtime pinned to the tested 2.7.1 MUSA build.",
        remove_when="Remove when FX binds native device literals correctly with the public MUSA constructor proxy; verify import orders, local-node collisions and original non-strict cache export execution without the patch.",
    ),
)
