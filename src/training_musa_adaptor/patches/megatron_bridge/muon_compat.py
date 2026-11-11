"""Import and dataclass compatibility for the supplied Bridge patch series."""

from __future__ import annotations

import dataclasses
import typing

from ..._engine import AttrPatch, HookPatch
from ..._engine.compat import source_digest_matches
from ...ops.bridge_optimizer import normalize_optimizer_config

_self_owned = None


def install_self():
    global _self_owned
    if hasattr(typing, "Self"):
        return False
    from typing_extensions import Self

    typing.Self = Self
    _self_owned = Self
    return True


def remove_self():
    global _self_owned
    if _self_owned is not None and getattr(typing, "Self", None) is _self_owned:
        del typing.Self
    _self_owned = None


def optimizer_config(current):
    if not source_digest_matches(current, OPTIMIZER_CONFIG_SHA, CONFIG_ID):
        return None

    @dataclasses.dataclass
    class OptimizerConfig(current):
        use_layer_wise_param_layout: bool = False
        muon_split_mla: bool = False
        muon_split_glu: bool = False

        def finalize(self) -> None:
            normalize_optimizer_config(self)
            super().finalize()

    OptimizerConfig.__module__ = current.__module__
    OptimizerConfig.__qualname__ = current.__qualname__
    return OptimizerConfig


def container_optimizer_annotation(current):
    from megatron.bridge.training.config import OptimizerConfig

    return {**current, "optimizer": OptimizerConfig}


def container_optimizer_field(current):
    import copy

    from megatron.bridge.training.config import OptimizerConfig

    fields = dict(current)
    fields["optimizer"] = copy.copy(fields["optimizer"])
    fields["optimizer"].type = OptimizerConfig
    return fields


def model_kwargs(current):
    if not source_digest_matches(
        current,
        "2e8382e4e681721010e733b4575bf2a32986b04b0cfe9234a04d0cb7887a8b38",
        "megatron.bridge.muon.model-kwargs",
    ):
        return None

    class GetModelKwargs(current, total=False):  # type: ignore[call-arg]
        use_layer_wise_distributed_optimizer: bool
        use_layer_wise_param_layout: bool

    GetModelKwargs.__module__ = current.__module__
    GetModelKwargs.__qualname__ = current.__qualname__
    return GetModelKwargs


CONFIG_ID = "megatron.bridge.muon.optimizer-config"
OPTIMIZER_CONFIG_SHA = (
    "8b4f4c9201b8fe4efe9816a536a9cc72ddd85b9bae953e28dd6d4f1cb70edd70"
)
PATCHES = (
    HookPatch(
        id="megatron.bridge.python310.typing-self",
        trigger="megatron.bridge",
        run=install_self,
        undo=remove_self,
        version_gates=("megatron-bridge >=0.6.2,<0.6.3",),
        rationale="The model and hybrid providers import typing.Self, absent on Python 3.10.",
        strategy="Before Bridge executes, provide typing_extensions.Self only if absent; ownership-checked undo.",
        upstream="Bridge v0.6.2 models/model_provider.py and models/hybrid/hybrid_provider.py; patch 0001",
        remove_when="Remove when Bridge uses typing_extensions or requires Python >=3.11.",
    ),
    AttrPatch(
        id=CONFIG_ID,
        target="megatron.bridge.training.config:OptimizerConfig",
        replace=optimizer_config,
        version_gates=("megatron-bridge >=0.6.2,<0.6.3",),
        rationale="Expose layout and fused-split fields to dataclass/YAML configuration and normalize before Core finalization.",
        strategy="Source-checked dataclass subclass preserving inherited fields and deferred post-init.",
        upstream="Bridge c0e164ed2 -> e89277e13 training/config.py:OptimizerConfig",
        remove_when="Remove when upstream provides the layer-wise and fused-split configuration.",
    ),
    AttrPatch(
        id="megatron.bridge.muon.container-optimizer-annotation",
        target="megatron.bridge.training.config:ConfigContainer.__annotations__",
        replace=container_optimizer_annotation,
        requires=(CONFIG_ID,),
        version_gates=("megatron-bridge >=0.6.2,<0.6.3",),
        rationale="ConfigContainer evaluated its optimizer type before the runtime class replacement.",
        strategy="Copy the annotation mapping and point optimizer at the extended dataclass.",
        upstream="Bridge v0.6.2 training/config.py:ConfigContainer.optimizer",
        remove_when="Remove together with optimizer-config.",
    ),
    AttrPatch(
        id="megatron.bridge.muon.container-optimizer-field",
        target="megatron.bridge.training.config:ConfigContainer.__dataclass_fields__",
        replace=container_optimizer_field,
        requires=(CONFIG_ID,),
        version_gates=("megatron-bridge >=0.6.2,<0.6.3",),
        rationale="Dataclass-driven YAML construction must see the added optimizer options.",
        strategy="Copy the field mapping and optimizer Field; preserve the original for undo.",
        upstream="Bridge v0.6.2 training/config.py:ConfigContainer.optimizer",
        remove_when="Remove together with optimizer-config.",
    ),
    AttrPatch(
        id="megatron.bridge.muon.model-kwargs",
        target="megatron.bridge.models.model_provider:GetModelKwargs",
        replace=model_kwargs,
        version_gates=("megatron-bridge >=0.6.2,<0.6.3",),
        rationale="Expose both new optional layer-wise model-building keyword arguments.",
        strategy="Source-checked TypedDict subclass preserving the existing keys.",
        upstream="Bridge c0e164ed2 -> e89277e13 models/model_provider.py:GetModelKwargs",
        remove_when="Remove when upstream exposes the layer-wise model kwargs.",
    ),
)
