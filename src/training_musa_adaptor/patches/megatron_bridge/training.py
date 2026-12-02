"""Megatron-Bridge training-side fixes carried from the MUSA 0.4.1 line."""

from __future__ import annotations

import functools
import sys
import types

from ..._engine import AttrPatch, HookPatch

# ---------------------------------------------------------------------------
# nvidia-resiliency-ext: annotation-only import in training/pretrain.py
# ---------------------------------------------------------------------------
_NVRX = "nvidia_resiliency_ext"
_NVRX_INPROCESS = "nvidia_resiliency_ext.inprocess"
_NVRX_MISSING = (
    "nvidia-resiliency-ext is not installed; training-musa-adaptor only provides "
    "the CallWrapper annotation placeholder that megatron/bridge/training/pretrain.py "
    "imports. In-process restart and other nvidia-resiliency-ext features need a "
    "real install."
)
#: The placeholder module this process installed, for ownership-checked undo.
_installed_stub: types.ModuleType | None = None


def _build_nvrx_inprocess_stub() -> types.ModuleType:
    """A ``nvidia_resiliency_ext.inprocess`` holding only ``CallWrapper``.

    Only the submodule is registered: the parent package stays absent, so
    ``import nvidia_resiliency_ext``, ``import nvidia_resiliency_ext.inprocess``
    (which binds the parent) and every other ``nvidia_resiliency_ext.*`` import
    still raise ``ModuleNotFoundError`` exactly as without this patch.
    """
    import importlib.machinery

    module = types.ModuleType(_NVRX_INPROCESS, _NVRX_MISSING)
    module.__spec__ = importlib.machinery.ModuleSpec(_NVRX_INPROCESS, None)

    class CallWrapper:
        """Annotation placeholder; only nvidia-resiliency-ext's Wrapper builds one."""

    CallWrapper.__module__ = _NVRX_INPROCESS

    def __getattr__(name: str):
        # AttributeError (not ImportError) keeps hasattr()/import machinery probes
        # such as __path__ working; the message names the missing package.
        raise AttributeError(
            f"module {_NVRX_INPROCESS!r} has no attribute {name!r}: {_NVRX_MISSING}"
        )

    module.CallWrapper = CallWrapper
    module.__getattr__ = __getattr__
    return module


def _install_nvrx_inprocess_stub() -> bool:
    """Before pretrain.py executes, provide CallWrapper when nvrx is absent."""
    global _installed_stub
    import importlib.util

    if _NVRX_INPROCESS in sys.modules:
        return False  # a real install or someone else's module owns the name
    try:
        if importlib.util.find_spec(_NVRX) is not None:
            return False  # installed (possibly broken): let its real import run
    except ValueError:
        return False  # sys.modules entry without a spec: not ours to replace
    stub = _build_nvrx_inprocess_stub()
    sys.modules[_NVRX_INPROCESS] = stub
    _installed_stub = stub
    return True


def _remove_nvrx_inprocess_stub() -> None:
    global _installed_stub
    stub, _installed_stub = _installed_stub, None
    if stub is not None and sys.modules.get(_NVRX_INPROCESS) is stub:
        del sys.modules[_NVRX_INPROCESS]


def wrap_pytorch_profiler_converter(original):
    """Also map the plugin's ``record_shapes`` to the field the profiler reads (497a4ff6).

    The nemo-run PyTorch profiler plugin emits ``profiling.record_shapes``, but
    Bridge builds ``torch.profiler.profile`` from
    ``profiling.pytorch_profiler_collect_shapes``, so the plugin option had no
    effect. Append the matching override unless the converter already sets it.
    """

    @functools.wraps(original)
    def converter(args):
        overrides = original(args)
        key = "profiling.pytorch_profiler_collect_shapes="
        if not any(str(o).startswith(key) for o in overrides):
            overrides = list(overrides) + [f"{key}{str(args.record_shapes).lower()}"]
        return overrides

    return converter


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

#: run_plugins converter wrapper is a pure passthrough and its target is
#: source-stable across Megatron-Bridge 0.4.2-0.7.1; <0.8 is a conservative
#: re-check bound (no 0.8 tag exists upstream at audit time).
_BRIDGE_STABLE_GATES = ("megatron-bridge >=0.4.2,<0.8",)
_PLUGINS = "megatron.bridge.recipes.run_plugins"


def _profiler_converter(current):
    return wrap_pytorch_profiler_converter(current)


PATCHES = (
    AttrPatch(
        id="megatron.bridge.run-plugins.profiler.collect-shapes",
        target=f"{_PLUGINS}:_default_pytorch_profiler_converter",
        replace=_profiler_converter,
        version_gates=_BRIDGE_STABLE_GATES,
        rationale=(
            "The nemo-run PyTorch profiler plugin emits profiling.record_shapes, but "
            "Bridge builds torch.profiler.profile from "
            "profiling.pytorch_profiler_collect_shapes, so record_shapes=True never "
            "recorded shapes (497a4ff6)."
        ),
        strategy=(
            "Wrapper: append profiling.pytorch_profiler_collect_shapes with the same "
            "value unless the converter already emits it; custom converters are not "
            "touched."
        ),
        upstream=(
            "Megatron-Bridge 0.4.2/0.6.2 recipes/run_plugins.py:_default_pytorch_profiler_converter; "
            "training/profiling.py"
        ),
        remove_when="Remove when upstream maps record_shapes to the profiler field.",
    ),
    HookPatch(
        id="megatron.bridge.pretrain.nvrx-callwrapper-placeholder",
        trigger="megatron.bridge.training.pretrain",
        run=_install_nvrx_inprocess_stub,
        undo=_remove_nvrx_inprocess_stub,
        # v0.2.0 first imports CallWrapper at module top level of
        # training/pretrain.py; through v0.6.2 it is used only as the
        # annotation of pretrain's inprocess_call_wrapper parameter, and
        # training/inprocess_restart.py (the real nvrx user) is imported
        # lazily only when inprocess_restart.enabled. v0.7.0 adds an
        # unconditional nvrx import in the async-checkpoint teardown of
        # pretrain.py, so this placeholder no longer suffices there; ``<0.7``
        # also excludes 0.7.0 pre-releases (PEP 440).
        version_gates=("megatron-bridge >=0.2.0,<0.7",),
        rationale=(
            "Bridge's training entry imports nvidia_resiliency_ext.inprocess.CallWrapper "
            "at module level only for a type annotation, so pretrain/finetune/distill "
            "cannot be imported without nvidia-resiliency-ext, which is not part of the "
            "MUSA stack (its builds need glibc 2.39)."
        ),
        strategy=(
            "Only when nvidia_resiliency_ext is not importable, register a "
            "nvidia_resiliency_ext.inprocess module holding a CallWrapper placeholder "
            "before pretrain.py executes. The parent package stays absent, so every "
            "other nvrx import (inprocess_restart, async checkpointing, fault "
            "tolerance, straggler) still raises ModuleNotFoundError; reading any other "
            "attribute of the placeholder module raises naming the missing package."
        ),
        upstream=(
            "Megatron-Bridge v0.2.0-v0.6.2 src/megatron/bridge/training/pretrain.py "
            "(top-level CallWrapper import, lazy inprocess_restart import)"
        ),
        remove_when=(
            "Remove when Bridge guards the CallWrapper import, or when "
            "nvidia-resiliency-ext is installable on the MUSA image."
        ),
    ),
)
