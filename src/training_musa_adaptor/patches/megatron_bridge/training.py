"""Megatron-Bridge training-side fixes carried from the MUSA 0.4.1 line."""

from __future__ import annotations

import functools
import sys
import types

from ..._engine import AttrPatch, HookPatch
from ...backends import musa_available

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


def _validate_musa_deepep(original):
    import inspect

    if tuple(inspect.signature(original).parameters) != ("model_config",):
        return None

    @functools.wraps(original)
    def validate_flex_dispatcher_backend(model_config):
        if (
            model_config.moe_token_dispatcher_type != "flex"
            or model_config.moe_flex_dispatcher_backend != "deepep"
            or not musa_available()
        ):
            return original(model_config)

        import torch

        properties = torch.cuda.get_device_properties(0)
        if properties.major in (8, 9) or properties.name.startswith(
            ("NVIDIA B200", "NVIDIA B300")
        ):
            return None
        if properties.name == "MTT S5000":
            try:
                from deep_ep import Buffer
            except ModuleNotFoundError as exc:
                if exc.name != "deep_ep":
                    raise
                Buffer = None
            if callable(getattr(Buffer, "dispatch_ace", None)) and callable(
                getattr(Buffer, "combine_ace", None)
            ):
                return None
        # The source-pinned DeepEP branch uses precisely this rejection. Retain its
        # migration guidance and the single hardware query, including for other GPUs.
        raise ValueError(
            "DeepEP is supported for Ampere, Hopper, and Blackwell (B200/B300) GPUs. "
            f"Current GPU: {properties.name}."
            " Choose a supported flex backend, or explicitly set "
            "moe_token_dispatcher_type='alltoall' and moe_flex_dispatcher_backend=None. "
            "The requested backend will not be changed automatically."
        )

    return validate_flex_dispatcher_backend


PATCHES += (
    AttrPatch(
        id="megatron.bridge.training.flex-dispatcher.musa-deepep",
        target="megatron.bridge.training.flex_dispatcher_backend:validate_flex_dispatcher_backend",
        replace=_validate_musa_deepep,
        rebind_prefixes=("megatron.bridge",),
        version_gates=("megatron-bridge >=0.7,<0.8", "deep-ep >=1.1,<2.0"),
        rationale="Bridge rejects the supported S5000 DeepEP Buffer because its device generation list covers NVIDIA GPUs.",
        strategy="Query the device once for flex/deepep, preserving the release GPU allowlist and rejection. Also admit an S5000 with the vendor DeepEP v1 Buffer. Delegate other dispatcher configurations to the release validator.",
        upstream="Megatron-Bridge 0.7.1 training/flex_dispatcher_backend.py:validate_flex_dispatcher_backend",
        remove_when="Bridge accepts the native MUSA MoE communication backend and an EP training step passes with the patch disabled.",
    ),
)


def _shared_expert_mccl_broadcast(original):
    if "_process_group_size" not in getattr(original, "__globals__", {}):
        return None
    import torch

    @functools.wraps(original)
    def broadcast(weights, ep_group):
        dist = torch.distributed
        if (
            ep_group is None
            or type(weights) not in (list, tuple)
            or not weights
            or not dist.is_available()
            or not dist.is_initialized()
            or not isinstance(ep_group, dist.ProcessGroup)
            or not any(
                weight.device.type == "cpu" and not weight.is_cuda for weight in weights
            )
            or original.__globals__["_process_group_size"](ep_group) <= 1
            or dist.get_backend(ep_group) != "mccl"
        ):
            return original(weights, ep_group)
        with torch.no_grad():
            for weight in weights:
                if weight.device.type == "cpu" and not weight.is_cuda:
                    staged = weight.to(
                        torch.device("musa", torch.musa.current_device())
                    )
                    original([staged], ep_group)
                    weight.copy_(staged)
                else:
                    original([weight], ep_group)

    return broadcast


PATCHES += (
    AttrPatch(
        id="megatron.bridge.peft.mccl-cpu-broadcast",
        target="megatron.bridge.peft.utils:_broadcast_shared_expert_weights",
        replace=_shared_expert_mccl_broadcast,
        # Audited on torch_musa 2.13.0.post1+ea6d1ac (Bridge 0.7 + torch_musa 2.13 stack):
        # Bridge 0.7.1 still only stages CPU weights for backend == "nccl".
        version_gates=("megatron-bridge >=0.7,<0.8", "torch_musa >=2.13,<2.14"),
        rationale="Bridge stages shared expert LoRA parameters initialized on CPU only for NCCL. MCCL also requires device tensors.",
        strategy="Delegate custom groups and device-resident requests before backend lookup. Stage each native CPU weight on the current MUSA device, broadcast on its real EP group through the original Bridge helper, then copy back into the same CPU storage. Preserve parameter order, group source rank and backend errors.",
        upstream="Megatron-Bridge 0.7.1 peft/utils.py _broadcast_shared_expert_weights.",
        remove_when="The unmodified Bridge native two-rank shared expert LoRA suite synchronizes CPU-initialized weights on MCCL.",
    ),
)
