"""Prepare the device adapter before AutoModel's executable lazy root."""

from __future__ import annotations

import importlib.util
import os
import sys

from ..._engine import HookPatch
from ...backends import automodel_support as _support
from ...backends import torch_cuda

_SAMPLER_GUARD = "TORCHADA_DISABLE_OP_OVERRIDE_multinomial"


def prepare_device() -> bool:
    """Leave CUDA availability under the explicit TorchAda policy.

    The caller must set the existing torchada sampler switch before import.
    Its legacy multinomial kernel uses a process-global device counter, which
    cannot participate in the native checkpoint RNG lifecycle. A late switch
    cannot undo C++ dispatcher registration: reject an external early import.
    """
    if not _support.visible_musa():
        return False
    source = _support.at_root_boundary()
    if os.environ.get(_SAMPLER_GUARD) != "1":
        raise RuntimeError(
            f"AutoModel requires {_SAMPLER_GUARD}=1 before torchada registration"
        )
    owner = torch_cuda.availability_owner()
    if owner not in (None, "torchada"):
        raise RuntimeError(
            f"CUDA availability owner conflict: AutoModel requires torchada, current owner is {owner}"
        )
    if sys.modules.get("torchada") is not None:
        if not torch_cuda.is_applied():
            raise RuntimeError(
                "torchada was imported before the AutoModel device hook; "
                "start a new process with TMA as the device activation owner"
            )
    elif importlib.util.find_spec("torchada") is None:
        raise RuntimeError(
            "AutoModel source profile requires torchada; native fallback is not accepted"
        )
    ready = torch_cuda.ensure_cuda_compat_torchada()
    _support.activate(source, owns_device=ready)
    return True


def undo_device():
    if _support.owns_device():
        torch_cuda.unapply()
    _support.clear()


PATCHES = (
    HookPatch(
        id="automodel.import-boundary.device-compat",
        trigger="nemo_automodel",
        run=prepare_device,
        undo=undo_device,
        version_gates=_support.VERSION_GATES,
        rationale="NeMo's lazy root precedes consumers that capture CUDA device APIs; the legacy torchada sampler counter is outside checkpoint RNG state.",
        strategy="Probe native MUSA availability. With a visible device, verify the root import boundary and sampler guard before activating the TorchAda-owned compatibility layer. Undo restores only TMA bindings; torchada registrations remain process-wide.",
        upstream="NeMo Automodel 8f2b3517 __init__.py and components/training/utils.py; torchada 4e720797 csrc/musa_ops.mu multinomial counter; captured torch/torch-musa 2.13.0.post1 stack",
        remove_when="Remove when the native AutoModel stack covers the same device/import and checkpoint RNG contracts without these preparations, verified with fresh-process training and resume.",
    ),
)
