"""FP16 unfused optimizer gradient initialization."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch


def replace_unfused_initial_gradients(original: Any) -> Any:
    import torch

    from ..._engine.compat import has_positional_signature

    if (
        not hasattr(torch, "musa")
        or not has_positional_signature(original, ("self",))
        # Replacing an initializer that no longer takes a step would change
        # the optimizer state; a fork that already uses param.device needs no repair.
        or not {"step", "current_device_name"}.issubset(original.__code__.co_names)
    ):
        return None

    from deepspeed.accelerator import get_accelerator

    @functools.wraps(original)
    def initialize_optimizer_states(self):
        device = torch.device(get_accelerator().current_device_name())
        if device.type != "musa" or not (
            hasattr(self, "fp16_groups") and hasattr(self, "fp32_groups")
        ):
            return original(self)
        for groups in (self.fp16_groups, self.fp32_groups):
            for group in groups:
                for param in group:
                    param.grad = torch.zeros(
                        param.size(), dtype=param.dtype, device=param.device
                    )
        self.optimizer.step()
        for groups in (self.fp16_groups, self.fp32_groups):
            for group in groups:
                for param in group:
                    param.grad = None

    return initialize_optimizer_states


# The supported DS 0.19 integration starts at .3. Target/caller comparisons
# and the conservative release-line ceiling are recorded in the ledger.
PATCHES = (
    AttrPatch(
        id="deepspeed.fp16.musa-initial-gradient-device",
        target="deepspeed.runtime.fp16.unfused_optimizer:FP16_UnfusedOptimizer.initialize_optimizer_states",
        replace=replace_unfused_initial_gradients,
        version_gates=("deepspeed >=0.19.3,<0.20",),
        rationale="Assigning a current-device zero gradient fails for CPU or other-device parameters in the unfused optimizer.",
        strategy="In a MUSA accelerator context allocate zero gradients beside each parameter, preserving the initialization step, state updates and cleanup order.",
        upstream="DeepSpeed FP16_UnfusedOptimizer constructor and initialize_optimizer_states; checks the FP16/FP32 parameter groups and current-device initialization.",
        remove_when="Upstream initializes all gradients on the parameter device and the optimizer state and hysteresis regressions pass.",
    ),
)
