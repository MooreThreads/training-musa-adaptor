"""Gather ZeRO parameters at the HF module-initialization boundary.

Every rank enters the same context and executes upstream initialization; rank
zero is the authoritative modifier whose parameters are broadcast on exit.
Do not condition this protocol on local numel/status or skip empty shards.
"""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch, HookPatch

# HF targets/callers match v5.16.1; public Torch operations and unchanged
# DeepSpeed partitioner re-audited on the 2.9.0.post1 image. <2.9.1 remains
# a conservative review boundary; see IMAGE_VERSION_GATE_AUDIT_2026-10-19.md.


def _needs_recursive_zero_gather(self: Any, module: Any) -> bool:
    """Identify parametrized Conv1d modules whose originals are nested."""

    model_module = getattr(type(self), "__module__", "")
    if model_module not in {
        "transformers.models.sew.modeling_sew",
        "transformers.models.sew_d.modeling_sew_d",
        "transformers.models.hubert.modeling_hubert",
    }:
        return False
    import torch

    return (
        isinstance(module, torch.nn.Conv1d) and hasattr(module, "parametrizations")
    ) or (
        getattr(type(module), "__name__", "")
        in {"SEWPositionalConvEmbedding", "SEWDPositionalConvEmbedding"}
        and hasattr(module, "conv")
    )


def replace_initialize_weights(original: Any) -> Any:
    import torch

    if getattr(original, "_tma_zero_initializer", False):
        return None
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        return None

    @functools.wraps(original)
    def initialize(self, module, is_custom_code=False):
        parameters = (
            module.parameters(recurse=True)
            if _needs_recursive_zero_gather(self, module)
            else module.parameters(recurse=False)
        )
        partitioned = [
            p
            for p in parameters
            if hasattr(p, "ds_id")
            and getattr(p, "_ds_z3_gathered_param_context_depth", 0) == 0
        ]
        if not partitioned:
            return original(self, module, is_custom_code=is_custom_code)
        import deepspeed

        with deepspeed.zero.GatheredParameters(partitioned, modifier_rank=0):
            return original(self, module, is_custom_code=is_custom_code)

    initialize.__dict__["_tma_zero_initializer"] = True
    return initialize


PATCHES: tuple[AttrPatch | HookPatch, ...] = (
    AttrPatch(
        id="transformers.zero3.initialize.gather-parameters",
        target="transformers.modeling_utils:PreTrainedModel._initialize_weights",
        replace=replace_initialize_weights,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "deepspeed >=0.19.3,<0.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="HF initializes embedding padding rows after ZeRO has partitioned their storage, indexing a zero-length local weight instead of the full parameter.",
        strategy="Gather direct ZeRO parameters for every visited module on every rank, using recursive parameters only for the audited parametrized SEW/SEW-D/HuBERT Conv1d modules whose originals are nested, excluding parameters already owned by an outer GatheredParameters context; audited model-owned initializer wrappers filter their nested GatheredParameters call to parameters not already gathered, then execute the captured HF initializer and broadcast rank-zero modifications through DeepSpeed. Preserve initialization flags, shared parameters, non-ZeRO behavior and original exceptions.",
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
            "transformers >=5.16.1,<5.20",
            "deepspeed >=0.19.3,<0.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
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


def _non_overlapping_gather_factory(original: Any) -> Any:
    """Filter only parameters already owned by the current outer gather."""

    from contextlib import nullcontext

    def gather(params, modifier_rank=None, fwd_module=None, enabled=True):
        is_sequence = isinstance(params, (list, tuple))
        values = list(params) if is_sequence else [params]
        active = [
            parameter
            for parameter in values
            if getattr(parameter, "_ds_z3_gathered_param_context_depth", 0) == 0
        ]
        if not active:
            return nullcontext()
        selected = active if is_sequence else active[0]
        return original(
            selected,
            modifier_rank=modifier_rank,
            fwd_module=fwd_module,
            enabled=enabled,
        )

    return gather


def replace_model_owned_initializer(original: Any) -> Any:
    """Allow audited HF nested gathers to coexist with the generic boundary."""

    import torch

    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return None
    if getattr(original, "_tma_non_overlapping_zero_initializer", False):
        return None

    @functools.wraps(original)
    def initialize(self, module):
        import deepspeed

        zero = deepspeed.zero
        gathered_parameters = zero.GatheredParameters
        filtered_gather = _non_overlapping_gather_factory(gathered_parameters)
        zero.GatheredParameters = filtered_gather
        try:
            return original(self, module)
        finally:
            # Preserve a third-party writer that replaced the binding while
            # this initializer was running.
            if zero.GatheredParameters is filtered_gather:
                zero.GatheredParameters = gathered_parameters

    initialize.__dict__["_tma_non_overlapping_zero_initializer"] = True
    return initialize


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
    def initialize(self, module):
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
            return original(self, module)
        import deepspeed

        # All participating ranks gather the same structurally selected child
        # parameters, regardless of local shard size or initialized flags.
        with deepspeed.zero.GatheredParameters(partitioned, modifier_rank=0):
            return original(self, module)

    return initialize


_ZERO_GATES = (
    "transformers >=5.16.1,<5.20",
    "deepspeed >=0.19.3,<0.20",
    "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
)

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


PATCHES += tuple(
    AttrPatch(
        id=f"transformers.{model}.zero3.initialize-nested-gather",
        target=f"transformers.models.{model}.modeling_{model}:{owner}._init_weights",
        replace=replace_model_owned_initializer,
        version_gates=_ZERO_GATES,
        rationale="The audited HF initializer first calls the base initializer on a ZeRO-partitioned parameter and then opens its own GatheredParameters context; the generic boundary must provide the full parameter while the nested context must not gather it again.",
        strategy="During only this model initializer call, make DeepSpeed's nested GatheredParameters select parameters whose context depth is zero and return an empty context when the outer boundary owns all of them; restore the original binding on normal and exceptional exits.",
        upstream=f"{owner}._init_weights and DeepSpeed GatheredParameters overlap protocol audited at Transformers v5.16.1/DeepSpeed 0.19.7.",
        remove_when="Remove when the upstream model initializer handles partitioned Conv1d/positional parameters without a nested gather; verify initialization, resize, forward and checkpoint on two ranks.",
    )
    for model, owner in (
        ("sew", "SEWPreTrainedModel"),
        ("sew_d", "SEWDPreTrainedModel"),
        ("hubert", "HubertPreTrainedModel"),
        ("patchtst", "PatchTSTPreTrainedModel"),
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
    def initialize(self, module):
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
                    return original(self, module)
        return original(self, module)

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


def replace_frozen_batch_norm_conversion(original: Any) -> Any:
    """Read full BN affine parameters while the original converter copies them."""
    import torch

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        return None

    @functools.wraps(original)
    def convert(model):
        # The upstream function handles direct children and recurses through its
        # module global. Each recursive invocation therefore gathers its own BN
        # children, never the entire backbone or unrelated convolution weights.
        parameters = list(
            {
                id(p): p
                for child in model.children()
                if isinstance(child, torch.nn.BatchNorm2d)
                for p in (child.weight, child.bias)
                if hasattr(p, "ds_id")
                and getattr(p, "_ds_z3_gathered_param_context_depth", 0) == 0
            }.values()
        )
        if not parameters:
            return original(model)
        import deepspeed

        # Read-only: the original replaces BN modules but does not modify their
        # affine Parameters. Every rank must copy the same gathered values.
        with deepspeed.zero.GatheredParameters(parameters, modifier_rank=None):
            return original(model)

    return convert


PATCHES += tuple(
    AttrPatch(
        id=f"transformers.{model.replace('_', '-')}.zero3.frozen-batch-norm",
        target=f"transformers.models.{model}.modeling_{model}:replace_batch_norm",
        replace=replace_frozen_batch_norm_conversion,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "deepspeed >=0.19.3,<0.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="Detection backbones freeze BatchNorm inside their constructors after ZeRO has partitioned its affine parameters. The converter copies empty local shards into full-size buffers before the normal HF initializer boundary.",
        strategy="Gather only direct BatchNorm2d children's ZeRO affine parameters on every rank, excluding parameters already owned by an outer gather, then execute the original recursive conversion under a read-only context. Preserve buffer values, original replacement traversal, non-ZeRO behavior, exceptions and repartitioning; never gather the whole backbone.",
        upstream="The four detector replace_batch_norm helpers and ConvEncoder callers were audited across HF5.15.1/5.16.0/5.16.1/5.17.0; helpers unchanged. DeepSpeed read-only GatheredParameters and overlap-depth ownership are pinned to 0.19.7.",
        remove_when="Remove when upstream converts ZeRO BatchNorm with full affine values; verify original resize nodes, non-ZeRO parity, outer gather ownership and two-rank buffer/forward equality without this patch.",
    )
    for model in ("d_fine", "deformable_detr", "pp_doclayout_v3", "rt_detr")
)


def replace_detector_child_initializer(original: Any) -> Any:
    """Gather the explicitly read/written children in audited detector initializers."""
    import inspect

    import torch

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        return None
    namespace = inspect.unwrap(original).__globals__

    def is_kind(module, *names):
        return any(
            isinstance(module, namespace[name]) for name in names if name in namespace
        )

    @functools.wraps(original)
    def initialize(self, module):
        leaves = []
        direct = []
        if is_kind(
            module,
            "DFineMultiscaleDeformableAttention",
            "DeformableDetrMultiscaleDeformableAttention",
            "PPDocLayoutV3MultiscaleDeformableAttention",
            "RTDetrMultiscaleDeformableAttention",
            "RTDetrV2MultiscaleDeformableAttention",
        ):
            leaves.extend([module.sampling_offsets, module.attention_weights])
            if not is_kind(module, "DFineMultiscaleDeformableAttention"):
                leaves.extend([module.value_proj, module.output_proj])
        if is_kind(module, "DeformableDetrLearnedPositionEmbedding"):
            leaves.extend([module.row_embeddings, module.column_embeddings])
        if is_kind(
            module, "DFineModel", "RTDetrModel", "RTDetrV2Model", "PPDocLayoutV3Model"
        ):
            leaves.append(module.enc_score_head)
            if is_kind(module, "PPDocLayoutV3Model"):
                leaves.append(module.decoder.class_embed)
        if is_kind(
            module,
            "DFineForObjectDetection",
            "DFineDecoder",
            "RTDetrForObjectDetection",
            "RTDetrV2ForObjectDetection",
        ):
            owner = (
                module.model.decoder
                if is_kind(
                    module, "RTDetrForObjectDetection", "RTDetrV2ForObjectDetection"
                )
                else module
            )
            if owner.class_embed is not None:
                leaves.extend(owner.class_embed)
            if owner.bbox_embed is not None:
                leaves.extend(layer.layers[-1] for layer in owner.bbox_embed)
            for name in ("reg_scale", "up"):
                if hasattr(module, name):
                    direct.append(getattr(module, name))
        if is_kind(module, "DFineGate"):
            leaves.append(module.gate)
        if is_kind(module, "DFineLQE"):
            leaves.append(module.reg_conf.layers[-1])
        if "DeformableDetrPreTrainedModel" in namespace:
            if hasattr(module, "reference_points") and not self.config.two_stage:
                leaves.append(module.reference_points)
            if hasattr(module, "level_embed"):
                direct.append(module.level_embed)
        if any(
            name in namespace
            for name in (
                "DFinePreTrainedModel",
                "RTDetrPreTrainedModel",
                "RTDetrV2PreTrainedModel",
            )
        ):
            if hasattr(module, "weight_embedding") and self.config.learn_initial_query:
                leaves.append(module.weight_embedding)
            if (
                hasattr(module, "denoising_class_embed")
                and self.config.num_denoising > 0
            ):
                leaves.append(module.denoising_class_embed)
        direct.extend(
            getattr(leaf, name, None) for leaf in leaves for name in ("weight", "bias")
        )
        parameters = list(
            {
                id(p): p
                for p in direct
                if hasattr(p, "ds_id")
                and getattr(p, "_ds_z3_gathered_param_context_depth", 0) == 0
            }.values()
        )
        if not parameters:
            return original(self, module)
        import deepspeed

        with deepspeed.zero.GatheredParameters(parameters, modifier_rank=0):
            return original(self, module)

    return initialize


PATCHES += tuple(
    AttrPatch(
        id=f"transformers.{model.replace('_', '-')}.zero3.initialize-detector-children",
        target=f"transformers.models.{model}.modeling_{model}:{owner}._init_weights",
        replace=replace_detector_child_initializer,
        version_gates=_ZERO_GATES,
        rationale="Detector parent initializers copy sampling grids and initialize selected child projection/head parameters after ZeRO partitions those children. The generic direct-parameter boundary cannot expose these child shapes.",
        strategy="Select only the leaf modules and direct parameters explicitly used by each audited special initializer branch, deduplicate and exclude outer-owned gathers, then delegate the complete original initializer and broadcast rank-zero modifications. Preserve initialization guards and RNG; never recursively gather a backbone or replace initialization formulas.",
        upstream="The four detector _init_weights implementations are source-identical across HF5.15.1/5.16.0/5.16.1/5.17.0; DeepSpeed gather ownership is pinned to 0.19.7. See the frozen BatchNorm and detector initialization audit.",
        remove_when="Remove when upstream initializes partitioned detector children with correct full shapes; verify grid values, special head initialization, two-rank consistency, outer gather ownership and original ZeRO nodes without this patch.",
    )
    for model, owner in (
        ("d_fine", "DFinePreTrainedModel"),
        ("deformable_detr", "DeformableDetrPreTrainedModel"),
        ("pp_doclayout_v3", "PPDocLayoutV3PreTrainedModel"),
        ("rt_detr", "RTDetrPreTrainedModel"),
    )
)


def replace_blt_child_initializer(original: Any) -> Any:
    """Expose BLT projection shapes only at the parent initializer boundary."""
    import inspect

    import torch

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        return None
    namespace = inspect.unwrap(original).__globals__
    attention_types = tuple(
        namespace[name] for name in ("BltSelfAttention", "BltCrossAttention")
    )
    mlp_type = namespace["BltMLP"]

    @functools.wraps(original)
    def initialize(self, module):
        name = type(module).__name__
        leaves = []
        if isinstance(module, attention_types) or name in (
            "MllamaTextSelfAttention",
            "MllamaTextCrossAttention",
        ):
            leaves = [
                getattr(module, key, None) for key in ("q_proj", "k_proj", "v_proj")
            ]
            leaves.append(getattr(module, "o_proj", getattr(module, "dense", None)))
        elif isinstance(module, mlp_type) or name == "MllamaTextMLP":
            leaves = [
                getattr(module, "gate_proj", getattr(module, "fc1", None)),
                getattr(module, "up_proj", None),
                getattr(module, "down_proj", getattr(module, "fc2", None)),
            ]
        parameters = list(
            {
                id(p): p
                for leaf in leaves
                for p in (getattr(leaf, "weight", None), getattr(leaf, "bias", None))
                if hasattr(p, "ds_id")
                and getattr(p, "_ds_z3_gathered_param_context_depth", 0) == 0
            }.values()
        )
        if not parameters:
            return original(self, module)
        import deepspeed

        with deepspeed.zero.GatheredParameters(parameters, modifier_rank=0):
            return original(self, module)

    return initialize


PATCHES += (
    AttrPatch(
        id="transformers.blt.zero3.initialize-child-projections",
        target="transformers.models.blt.modeling_blt:BltPreTrainedModel._init_weights",
        replace=replace_blt_child_initializer,
        version_gates=_ZERO_GATES,
        rationale="BLT's parent MLP initializer reads down_proj.weight.shape[1] and initializes child projections after ZeRO has partitioned them. Direct-parameter initialization leaves these weights empty and raises IndexError.",
        strategy="Gather only the attention/MLP projection weight and bias objects referenced by the original BLT branches, including its existing Mllama-name compatibility branches, excluding outer-owned parameters. Delegate original initialization and RNG, then broadcast rank zero and repartition; normal Linear/Embedding and non-ZeRO paths remain original.",
        upstream="BltPreTrainedModel._init_weights and BLT attention/MLP classes audited HF5.15.1/5.16.0/5.16.1/5.17.0: initializer unchanged; 5.16 added CrossAttention to no-split metadata. Runtime pins HF5.16.1/DS0.19.7/MUSA2.7.1.",
        remove_when="Remove when native BLT ZeRO initialization can access full child projection shapes; verify both original resize nodes, truncated-normal values, RNG, outer gather ownership and two-rank consistency without this patch.",
    ),
)


PATCHES += tuple(
    AttrPatch(
        id=f"transformers.{model.replace('_', '-')}.zero3.frozen-batch-norm",
        target=f"transformers.models.{model}.modeling_{model}:replace_batch_norm",
        replace=replace_frozen_batch_norm_conversion,
        version_gates=_ZERO_GATES,
        rationale="The DETR backbone freezes BatchNorm after ZeRO partitions its affine parameters; copying empty local shards into full frozen buffers fails before parent initialization.",
        strategy="Reuse the audited read-only gather boundary for direct BatchNorm child weight/bias, excluding outer-owned parameters, then run the complete original conversion. Preserve buffers, traversal, other modules, exceptions and repartitioning without gathering a whole backbone.",
        upstream="DETR, ConditionalDETR and DAB-DETR replace_batch_norm and parent initializers audited unchanged in HF5.15.1/5.16.0/5.16.1/5.17.0; runtime pins HF5.16.1/DS0.19.7/MUSA2.7.1.",
        remove_when="Remove when the original detector ZeRO nodes and two-rank frozen-BN buffer/forward tests pass without the boundary, including outer gather ownership.",
    )
    for model in ("detr", "conditional_detr", "dab_detr")
)


PATCHES += (
    AttrPatch(
        id="transformers.table-transformer.zero3.frozen-batch-norm",
        target="transformers.models.table_transformer.modeling_table_transformer:replace_batch_norm",
        replace=replace_frozen_batch_norm_conversion,
        version_gates=_ZERO_GATES,
        rationale="TableTransformer freezes BatchNorm after ZeRO partitions its affine parameters, copying empty local shards into full buffers.",
        strategy="Reuse the read-only direct-BN weight/bias gather, excluding outer-owned parameters, then execute the original recursive conversion. Preserve running buffers, original traversal, non-ZeRO paths and exception cleanup; never gather the entire backbone.",
        upstream="TableTransformer converter, ConvEncoder caller, parent initializer and learned-position class audited unchanged in HF5.15.1/5.16.0/5.16.1/5.17.0; runtime pins HF5.16.1/DS0.19.7/MUSA2.7.1.",
        remove_when="Remove when native TableTransformer ZeRO construction copies full BN values correctly; verify original resize and two-rank buffer/forward/ownership checks without the patch.",
    ),
)


PATCHES += (
    AttrPatch(
        id="transformers.rt-detr-v2.zero3.frozen-batch-norm",
        target="transformers.models.rt_detr_v2.modeling_rt_detr_v2:replace_batch_norm",
        replace=replace_frozen_batch_norm_conversion,
        version_gates=_ZERO_GATES,
        rationale="RTDetrV2 freezes BatchNorm after ZeRO partitions affine parameters, so copying local empty shards into full buffers fails.",
        strategy="Reuse the read-only direct-BN affine gather and original recursive converter, preserving buffers, outer ownership, non-ZeRO behavior and cleanup without gathering the whole backbone.",
        upstream="RTDetrV2 converter, ConvEncoder, parent initializer and affected constructors audited across HF5.15.1/5.16.0/5.16.1/5.17.0; runtime pins HF5.16.1/DS0.19.7/MUSA2.7.1.",
        remove_when="Remove when native RTDetrV2 ZeRO conversion copies correct full BN values; verify original node and two-rank values/forward/ownership without this patch.",
    ),
    AttrPatch(
        id="transformers.rt-detr-v2.zero3.initialize-detector-children",
        target="transformers.models.rt_detr_v2.modeling_rt_detr_v2:RTDetrV2PreTrainedModel._init_weights",
        replace=replace_detector_child_initializer,
        version_gates=_ZERO_GATES,
        rationale="RTDetrV2's parent initializer reads/writes partitioned sampling, projection, classification and query child parameters beyond the generic direct-parameter boundary.",
        strategy="Reuse the audited finite detector leaf selection with explicit V2 classes, keeping its n_points_scale buffer reset inside the untouched original initializer. Preserve deduplication, outer ownership, original formulas/RNG and rank-zero broadcasts; no recursive model gather.",
        upstream="RTDetrV2 initializer and mixer/model/detection constructors audited unchanged across HF5.15.1/5.16.0/5.16.1/5.17.0; V2 adds an n_points_scale buffer reset compared with RTDetr.",
        remove_when="Remove when native RTDetrV2 ZeRO initializes full child parameters and point-scale buffers; verify original node, grid/head values, RNG and two-rank outer ownership without the patch.",
    ),
)
