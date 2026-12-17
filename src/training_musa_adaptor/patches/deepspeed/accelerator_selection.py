"""Explicit MUSA selection through the DeepSpeed accelerator API."""

from __future__ import annotations

import functools
import os
import sys
from typing import Any

from ..._engine import AttrPatch


def replace_explicit_musa_accelerator(original: Any) -> Any:
    import torch

    from ..._engine.compat import has_positional_signature

    adapter = sys.modules.get("torchada")
    if (
        getattr(torch._C, "_has_cuda", False)
        or not hasattr(torch, "musa")
        or not getattr(adapter, "is_patched", lambda: False)()
        or torch.device("cuda").type != "musa"
        or hasattr(original, "__wrapped__")
        or not has_positional_signature(original, ())
    ):
        return None

    owner = sys.modules.get(original.__module__)
    if (
        owner is None
        or not hasattr(owner, "ds_accelerator")
        or not callable(getattr(owner, "set_accelerator", None))
    ):
        return None
    if "musa" in getattr(owner, "SUPPORTED_ACCELERATOR_LIST", ()):
        return None

    @functools.wraps(original)
    def get_accelerator():
        if owner.ds_accelerator is None and os.environ.get("DS_ACCELERATOR") == "musa":
            from deepspeed.accelerator.cuda_accelerator import CUDA_Accelerator

            owner.set_accelerator(CUDA_Accelerator())
        return original()

    return get_accelerator


def include_musa_accelerator(original: Any) -> Any:
    if type(original) is not list or "musa" in original:
        return None
    return [*original, "musa"]


PATCHES = (
    AttrPatch(
        id="deepspeed.accelerator.explicit-musa",
        target="deepspeed.accelerator.real_accelerator:get_accelerator",
        replace=replace_explicit_musa_accelerator,
        version_gates=("deepspeed >=0.19.3,<0.21",),
        rationale="An explicit DS_ACCELERATOR copied from device_name() rejects the translated musa identity in child processes.",
        strategy="Only on the active translated MUSA stack, initialize the explicit musa selection with the native CUDA_Accelerator through DS set_accelerator. Preserve prior selections and all other overrides.",
        upstream="DeepSpeed 0.19.2-0.19.9 real_accelerator get/set_accelerator, accelerator exports and builder_closure. Upper bound widened to <0.21 on 2026-12-15: real_accelerator.py is byte-identical across the five audited sources.",
        remove_when="DeepSpeed provides an explicit MUSA selector interoperable with device_name and op builders.",
    ),
    AttrPatch(
        id="deepspeed.accelerator.supported-musa",
        target="deepspeed.accelerator.real_accelerator:SUPPORTED_ACCELERATOR_LIST",
        replace=include_musa_accelerator,
        requires=("deepspeed.accelerator.explicit-musa",),
        version_gates=("deepspeed >=0.19.3,<0.21",),
        rationale="The supported-accelerator predicate looks up the active MUSA name in a list without its newly available selector.",
        strategy="Publish a new list including musa only after the explicit selector is installed. No change to compute capability or availability probes.",
        upstream="DeepSpeed 0.19.2-0.19.9 is_current_accelerator_supported uses device_name membership. Upper bound widened to <0.21 on 2026-12-15: real_accelerator.py is byte-identical across the five audited sources, keeping is_current_accelerator_supported (real_accelerator.py:47 in both trees) unchanged.",
        remove_when="The native selector recognizes the MUSA identity.",
    ),
)
