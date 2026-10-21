"""Preserve default-device queries after a native default-context reset."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch, compat


def replace_default_device_reset(original: Any) -> Any:
    import torch
    from torch.overrides import _get_current_function_mode_stack
    from torch.utils._device import DeviceContext

    if (
        compat.module_source_contains(
            "torch",
            'if hasattr(_GLOBAL_DEVICE_CONTEXT, "device_context"):',
            "device = _GLOBAL_DEVICE_CONTEXT.device_context.device",
        )
        is not True
    ):
        return None
    if (
        getattr(original, "__globals__", None) is not vars(torch)
        or getattr(original, "__name__", None) != "get_default_device"
        or getattr(getattr(original, "__code__", None), "co_filename", None)
        != torch.__file__
    ):
        return None
    missing = object()

    @functools.wraps(original)
    def get_default_device():
        context = getattr(torch._GLOBAL_DEVICE_CONTEXT, "device_context", missing)
        if context is None and not any(
            isinstance(mode, DeviceContext)
            for mode in _get_current_function_mode_stack()
        ):
            return torch.device("cpu")
        return original()

    return get_default_device


PATCHES = (
    AttrPatch(
        id="torch.default-device.none-context",
        target="torch._torch_docs:torch.get_default_device",
        replace=replace_default_device_reset,
        version_gates=("torch>=2.9.0,<2.9.1", "torch_musa>=2.9.0,<2.9.1"),
        rationale="Native Torch 2.9 sets device_context=None on set_default_device(None), but get_default_device then dereferences None instead of returning the default CPU device.",
        strategy="Only when the global context was explicitly reset and there is no active local DeviceContext, return CPU. Delegate every other state to the captured native query; preserve device indices, nested contexts and invalid-call behavior.",
        upstream="Torch v2.7.1 and vendor 2.9.0.post1 0fabc3ba both dereference the optional context; 2.9 additionally consults the local mode stack. This variant is gated only to the audited 2.9 contract and requires source markers.",
        remove_when="Native get_default_device works after set_default_device(None), including nested CPU/MUSA/meta contexts and TE import orders, with this patch disabled.",
    ),
)
