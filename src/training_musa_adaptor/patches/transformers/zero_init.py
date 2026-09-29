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
            p
            for p in module.parameters(recurse=False)
            if hasattr(p, "ds_id")
            and getattr(p, "_ds_z3_gathered_param_context_depth", 0) == 0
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
        strategy="Gather direct ZeRO parameters for every visited module on every rank, excluding parameters already owned by an outer GatheredParameters context, execute the captured HF initializer, then broadcast rank-zero modifications and repartition through DeepSpeed. Preserve initialization flags, shared parameters, non-ZeRO behavior and original exceptions.",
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


def replace_nested_zero_config(original: Any) -> Any:
    import inspect
    import sys

    import torch

    if getattr(original, "_tma_nested_zero_config", False):
        return None
    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return None
    namespace = inspect.unwrap(original).__globals__

    @functools.wraps(original)
    def from_config(cls, config, **kwargs):
        partition = sys.modules.get("deepspeed.runtime.zero.partition_parameters")
        context = getattr(partition, "top_level_context", None)
        local_device = getattr(context, "local_device", None)
        if (
            getattr(partition, "zero_init_context", 0) > 0
            and getattr(local_device, "type", None) == "musa"
            and not namespace["_is_ds_init_called"]
            and not namespace.get("_is_quantized", False)
            and namespace["is_deepspeed_zero3_enabled"]()
        ):
            # Reuse the real outer partitioner instead of creating another
            # DeepSpeedConfig from HF's stage-only detection configuration.
            # The upstream context resets to False, so enter only from False.
            with namespace["set_zero3_state"]():
                return original(cls, config, **kwargs)
        return original(cls, config, **kwargs)

    from_config.__dict__["_tma_nested_zero_config"] = True
    return from_config


_nested_owned: tuple[Any, Any, Any] | None = None


def install_nested_before_partitioner() -> bool:
    import sys

    global _nested_owned
    module = sys.modules.get("transformers.modeling_utils")
    if module is None or getattr(
        getattr(module, "__spec__", None), "_initializing", False
    ):
        return False
    owner = getattr(module, "PreTrainedModel", None)
    if owner is None or _nested_owned is not None:
        return False
    original = vars(owner).get("_from_config")
    if not isinstance(original, classmethod):
        return False
    replacement = replace_nested_zero_config(original.__func__)
    if replacement is None:
        return False
    descriptor: Any = classmethod(replacement)
    owner._from_config = descriptor
    _nested_owned = owner, original, descriptor
    return True


def undo_nested_before_partitioner() -> None:
    global _nested_owned
    if _nested_owned is not None:
        owner, original, replacement = _nested_owned
        if vars(owner).get("_from_config") is replacement:
            owner._from_config = original
        _nested_owned = None


def replace_child_initializer(original: Any) -> Any:
    import inspect

    import torch

    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return None
    namespace = inspect.unwrap(original).__globals__
    funnel_type = namespace.get("FunnelEmbeddings")
    t5_types = tuple(
        namespace[name]
        for name in ("T5GemmaLMHead", "T5GemmaClassificationHead")
        if name in namespace
    )

    @functools.wraps(original)
    def initialize(self, module, *args, **kwargs):
        parameters = []
        if funnel_type is not None and isinstance(module, funnel_type):
            parameters = [module.word_embeddings.weight]
        elif t5_types and isinstance(module, t5_types):
            parameters = [module.out_proj.weight, module.out_proj.bias]
        partitioned = [
            p
            for p in parameters
            if p is not None and hasattr(p, "ds_id") and p.device.type == "musa"
        ]
        if not partitioned:
            return original(self, module, *args, **kwargs)
        import deepspeed

        # All participating ranks gather the same structurally selected child
        # parameters, regardless of local shard size or initialized flags.
        with deepspeed.zero.GatheredParameters(partitioned, modifier_rank=0):
            return original(self, module, *args, **kwargs)

    return initialize


_ZERO_GATES = ("transformers ==5.16.1", "deepspeed ==0.19.7", "torch_musa ==2.7.1")

PATCHES += (
    AttrPatch(
        id="transformers.zero3.from-config.reuse-outer-init",
        target="transformers.modeling_utils:PreTrainedModel._from_config",
        replace=replace_nested_zero_config,
        version_gates=_ZERO_GATES,
        rationale="HF's private initialization flag does not recognize an outer user DeepSpeed zero.Init, so nested AutoModel construction validates an unnecessary stage-only training config.",
        strategy="For an active MUSA outer partitioner, enter HF's existing zero3 guard only from False and delegate the classmethod. Preserve config contents, quantization, exception cleanup, subclass binding and genuine training batch validation.",
        upstream="HF _from_config/set_zero3_state/AutoModel caller identical v5.15.1-v5.17.0; DS zero_init_context and top_level_context audited 0.19.0/0.19.6/0.19.7; deployment pins tested vendor stack in model-zero source audit.",
        remove_when="Remove when nested model construction reuses external zero.Init without synthesizing batch parameters; verify exception restoration, two ranks and original nested resize nodes without this patch.",
    ),
    HookPatch(
        id="transformers.zero3.from-config.partitioner-boundary",
        trigger="deepspeed.runtime.zero.partition_parameters",
        run=install_nested_before_partitioner,
        undo=undo_nested_before_partitioner,
        version_gates=_ZERO_GATES,
        rationale="Framework-first imports can miss modeling_utils attribute installation before a nested AutoModel is constructed inside DeepSpeed zero.Init.",
        strategy="At partitioner pre-exec inspect only an already completed HF module, install the independently owned classmethod guard once, and restore only its owned descriptor. Do not import or scan frameworks.",
        upstream="Same observed modeling_utils import boundary as the existing initializer hook; classmethod/DS counter sources audited in the model-zero report.",
        remove_when="Remove when the regular from-config patch reaches all supported import orders before partitioning; verify framework-first activation and third-party descriptor ownership.",
    ),
) + tuple(
    AttrPatch(
        id=f"transformers.{model}.zero3.initialize-child-parameters",
        target=f"transformers.models.{model}.modeling_{model}:{owner}._init_weights",
        replace=replace_child_initializer,
        version_gates=_ZERO_GATES,
        rationale="The parent initializer reads and writes a specific child weight after ZeRO partitions it; gathering only the parent's direct parameters leaves an empty child shape.",
        strategy="Gather only Funnel's embedding weight or T5Gemma's out_proj weight/bias on every rank, delegate the entire original initializer, then broadcast rank zero and repartition. Do not recursively gather a model or skip local empty shards.",
        upstream=f"{owner}._init_weights and HF initialization traversal unchanged v5.15.1-v5.17.0; DS GatheredParameters audited 0.19.0/0.19.6/0.19.7, device gate pins integration under test.",
        remove_when="Remove when parent initialization can inspect the full child parameters natively; verify padding rows, head scaling, tied/untied weights, two ranks and training/checkpoint restoration.",
    )
    for model, owner in (
        ("funnel", "FunnelPreTrainedModel"),
        ("t5gemma", "T5GemmaPreTrainedModel"),
    )
)


def replace_siglip_initializer(original: Any) -> Any:
    import inspect

    import torch

    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return None
    namespace = inspect.unwrap(original).__globals__
    classes = tuple(
        namespace[name]
        for name in (
            "SiglipAttention",
            "SiglipMLP",
            "SiglipMultiheadAttentionPoolingHead",
        )
        if name in namespace
    )

    @functools.wraps(original)
    def initialize(self, module, *args, **kwargs):
        if classes and isinstance(module, classes):
            params = [
                p
                for p in module.parameters(recurse=True)
                if hasattr(p, "ds_id")
                and getattr(p, "_ds_z3_gathered_param_context_depth", 0) == 0
            ]
            if params:
                import deepspeed

                with deepspeed.zero.GatheredParameters(params, modifier_rank=0):
                    return original(self, module, *args, **kwargs)
        return original(self, module, *args, **kwargs)

    return initialize


PATCHES += (
    AttrPatch(
        id="transformers.siglip.zero3.initialize-child-parameters",
        target="transformers.models.siglip.modeling_siglip:SiglipPreTrainedModel._init_weights",
        replace=replace_siglip_initializer,
        version_gates=_ZERO_GATES,
        rationale="Siglip attention/MLP initializers access parameters nested under child Linear modules, while the generic HF boundary only gathers direct module parameters.",
        strategy="Gather only nested parameters of the audited Siglip attention/MLP/pooling classes when they are not already owned by an outer GatheredParameters context; delegate the original initializer and restore rank-zero values.",
        upstream="SiglipPreTrainedModel._init_weights and Cohere2Vision Siglip caller audited v5.15.1-v5.17.0; DeepSpeed overlap depth and gather protocol pinned to 0.19.7.",
        remove_when="Remove when nested Siglip initialization computes fan-in/fan-out on partitioned weights natively; verify Cohere2Vision original ZeRO resize/init nodes and non-ZeRO CPU behavior.",
    ),
)
