"""Expose the live MUSA initialization state to PyTorch checkpoint only.

Torch MUSA 2.7.1 imports a boolean snapshot into its public module. The live
state belongs to core._lazy_init and is exposed by is_initialized(). PyTorch
checkpoint consults the stale public boolean before saving device RNG.
"""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch

# 2.7.1 and 2.9.0.post1 targets/callers audited; no torch_musa 2.8 line.
# <2.9.1 is an unaudited-release boundary, not a known incompatibility.
# Evidence: docs/archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md.


class _CheckpointDeviceView:
    def __init__(self, module: Any):
        self._module = module

    @property
    def _initialized(self):
        return self._module.is_initialized()

    def __getattr__(self, name):
        return getattr(self._module, name)


def replace_checkpoint_device(original: Any) -> Any:
    import torch

    musa = getattr(torch, "musa", None)
    if musa is None or not callable(getattr(musa, "is_initialized", None)):
        return None

    @functools.wraps(original)
    def get_device_module(device="cuda"):
        module = original(device)
        if device == "musa" and module is musa:
            return _CheckpointDeviceView(module)
        return module

    return get_device_module


PATCHES = (
    AttrPatch(
        id="torch.checkpoint.musa-live-initialization",
        target="torch.utils.checkpoint:_get_device_module",
        replace=replace_checkpoint_device,
        version_gates=(
            "torch >=2.7.1,<2.9.1,!=2.8.*",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="torch_musa exports a stale _initialized=False snapshot, so checkpoint skips MUSA RNG capture and recomputes a different dropout mask even after the device is initialized.",
        strategy="Return a checkpoint-local device view whose _initialized property reads the vendor is_initialized() API; delegate every other attribute, preserve CPU/CUDA/meta modules, and never mutate global initialization flags or initialize a device.",
        upstream="torch/utils/checkpoint.py _get_device_module plus CheckpointFunction and nonreentrant callers in official v2.6.0/v2.7.1/v2.8.0; runtime vendor 2.7.1 and torch_musa core._lazy_init/init module source audit in the local-kernel report.",
        remove_when="Remove once checkpoint reads MUSA's live state without this view; verify reentrant/nonreentrant dropout gradients, optimizer updates, CPU/MUSA RNG restoration and preserve_rng_state=False with the patch disabled.",
    ),
)
