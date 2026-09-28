"""Gather ZeRO parameters at the HF module-initialization boundary.

Every rank enters the same context and executes upstream initialization; rank
zero is the authoritative modifier whose parameters are broadcast on exit.
Do not condition this protocol on local numel/status or skip empty shards.
"""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch, HookPatch


def replace_initialize_weights(original: Any) -> Any:
    import torch

    if getattr(original, "_tma_zero_initializer", False):
        return None
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        return None

    @functools.wraps(original)
    def initialize(self, module, *args, **kwargs):
        partitioned = [
            p for p in module.parameters(recurse=False) if hasattr(p, "ds_id")
        ]
        if not partitioned:
            return original(self, module, *args, **kwargs)
        import deepspeed

        with deepspeed.zero.GatheredParameters(partitioned, modifier_rank=0):
            return original(self, module, *args, **kwargs)

    initialize.__dict__["_tma_zero_initializer"] = True
    return initialize


PATCHES: tuple[AttrPatch | HookPatch, ...] = (
    AttrPatch(
        id="transformers.zero3.initialize.gather-parameters",
        target="transformers.modeling_utils:PreTrainedModel._initialize_weights",
        replace=replace_initialize_weights,
        version_gates=(
            "transformers ==5.16.1",
            "deepspeed ==0.19.7",
            "torch_musa ==2.7.1",
        ),
        rationale="HF initializes embedding padding rows after ZeRO has partitioned their storage, indexing a zero-length local weight instead of the full parameter.",
        strategy="Gather direct ZeRO parameters for every visited module on every rank, including locally initialized modules, execute the captured HF initializer, then broadcast rank-zero modifications and repartition through DeepSpeed. Preserve initialization flags, shared parameters, non-ZeRO behavior and original exceptions.",
        upstream="transformers/modeling_utils.py:PreTrainedModel._initialize_weights and _init_weights; deepspeed/runtime/zero/partition_parameters.py:GatheredParameters; pinned integration under test",
        remove_when="Remove after native ZeRO initialization, tied/untied resize and new-process optimizer/checkpoint resume pass with this patch disabled.",
    ),
)

# In pytest's framework-first order modeling_utils can already be executing
# when torch installs its import watcher. The partitioner is a later real exec
# boundary before ZeRO initialization. Never import/scan unrelated frameworks.
_late_owned: tuple[Any, Any, Any] | None = None


def install_before_partitioner() -> bool:
    import sys

    global _late_owned
    module = sys.modules.get("transformers.modeling_utils")
    if module is None or getattr(
        getattr(module, "__spec__", None), "_initializing", False
    ):
        return False
    owner = getattr(module, "PreTrainedModel", None)
    if owner is None or _late_owned is not None:
        return False
    original = owner._initialize_weights
    if getattr(original, "_tma_zero_initializer", False):
        return False
    replacement = replace_initialize_weights(original)
    if replacement is None:
        return False
    owner._initialize_weights = replacement
    _late_owned = (owner, original, replacement)
    return True


def undo_before_partitioner() -> None:
    global _late_owned
    if _late_owned is not None:
        owner, original, replacement = _late_owned
        if owner._initialize_weights is replacement:
            owner._initialize_weights = original
        _late_owned = None


PATCHES += (
    HookPatch(
        id="transformers.zero3.initialize.partitioner-boundary",
        trigger="deepspeed.runtime.zero.partition_parameters",
        run=install_before_partitioner,
        undo=undo_before_partitioner,
        version_gates=(
            "transformers ==5.16.1",
            "deepspeed ==0.19.7",
            "torch_musa ==2.7.1",
        ),
        rationale="Framework-first pytest imports can miss modeling_utils AttrPatch execution; the initialized HF class must be prepared before DeepSpeed starts partitioning it.",
        strategy="At the real partitioner pre-exec boundary inspect only an already-complete modeling_utils module, install the same initializer once if absent, and undo only the owned class binding. No eager framework import or registry scan.",
        upstream="deepspeed/runtime/zero/partition_parameters.py module exec; Transformers ModelTesterMixin imports and _deepspeed_zero3; observed pending AttrPatch in pytest setup",
        remove_when="Remove once all supported import orders reach the regular HF initializer patch before partitioning; verify framework-first and DeepSpeed-first activation without this hook.",
    ),
)
