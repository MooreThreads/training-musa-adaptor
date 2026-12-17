"""Declarative patch suite for multimodal heterogeneous parallelism (Colocated MIMO).

Runtime scheduling, WinPlan, transport, offload, and finalize implementations
live in ``training_musa_adaptor.integrations.multi_modal_hetero`` and are
imported lazily by patch wrappers.
"""

from __future__ import annotations

from . import (
    bridge_mimo_data,
    bridge_mimo_model,
    bridge_mimo_train,
    bridge_qwen_vl,
    mcore_mimo,
)

SUITE_NAME = "multi_modal_hetero"

MODULES = (
    mcore_mimo,
    bridge_qwen_vl,
    bridge_mimo_model,
    bridge_mimo_data,
    bridge_mimo_train,
)

PATCHES = tuple(p for mod in MODULES for p in mod.PATCHES)
PATCH_SUITES = {p.id: SUITE_NAME for p in PATCHES}

__all__ = ["SUITE_NAME", "MODULES", "PATCHES", "PATCH_SUITES"]
