"""Expose bounded child parameters to shape-dependent parent initializers."""

from __future__ import annotations

import functools
import inspect
from typing import Any

from ..._engine import AttrPatch

# HF targets/callers match v5.16.1; public Torch operations and unchanged
# DeepSpeed partitioner re-audited on the 2.9.0.post1 image. <2.9.1 remains
# a conservative review boundary; see IMAGE_VERSION_GATE_AUDIT_2026-10-19.md.


def replace_shape_child_initializer(original: Any) -> Any:
    import torch

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        return None
    namespace = inspect.unwrap(original).__globals__

    def is_kind(module, name):
        cls = namespace.get(name)
        return cls is not None and isinstance(module, cls)

    @functools.wraps(original)
    def initialize(self, module):
        parameters = []
        if is_kind(module, "T5Gemma2ClassificationHead"):
            parameters = [module.out_proj.weight, module.out_proj.bias]
        elif is_kind(module, "WhisperEncoder"):
            parameters = [module.embed_positions.weight]
        elif is_kind(module, "Siglip2VisionEmbeddings"):
            parameters = [module.position_embedding.weight]
        elif is_kind(module, "Siglip2Attention"):
            parameters = [
                getattr(getattr(module, projection), field)
                for projection in ("q_proj", "k_proj", "v_proj", "out_proj")
                for field in ("weight", "bias")
            ]
        elif is_kind(module, "Siglip2MLP"):
            parameters = [
                module.fc1.weight,
                module.fc1.bias,
                module.fc2.weight,
                module.fc2.bias,
            ]
        elif is_kind(module, "Siglip2MultiheadAttentionPoolingHead"):
            parameters = [
                module.probe,
                module.attention.in_proj_weight,
                module.attention.in_proj_bias,
            ]
        elif is_kind(module, "Siglip2ForImageClassification"):
            parameters = [module.classifier.weight]
        partitioned = list(
            {
                id(p): p
                for p in parameters
                if hasattr(p, "ds_id")
                and getattr(p, "_ds_z3_gathered_param_context_depth", 0) == 0
            }.values()
        )
        if not partitioned:
            return original(self, module)
        import deepspeed

        # Every rank executes the original formula. Rank zero owns writes on
        # exit; an existing outer gather keeps ownership of its parameters.
        with deepspeed.zero.GatheredParameters(partitioned, modifier_rank=0):
            return original(self, module)

    return initialize


PATCHES = tuple(
    AttrPatch(
        id=f"transformers.{model}.zero3.initialize-shape-children",
        target=f"transformers.models.{model}.modeling_{model}:{owner}._init_weights",
        replace=replace_shape_child_initializer,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "deepspeed >=0.19.3,<0.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="Parent initializers access full child shapes or apply fan-in initialization after ZeRO partitions the child parameters, beyond the generic direct-parameter gather boundary.",
        strategy="Select only the explicit child weights/biases and pooling probe used by the audited original type branches, deduplicate and exclude outer-owned parameters, then delegate the entire initializer inside a rank-zero modifier gather. Preserve original formulas, initialization guards, RNG and non-ZeRO behavior; no recursive model gather or config-derived fake shapes.",
        upstream="T5Gemma2, Whisper and Siglip2 _init_weights are source-identical in HF5.15.1/5.16.0/5.16.1/5.17.0. Gate pins device-tested HF5.16.1/DeepSpeed0.19.7/MUSA2.7.1 and the established gather-ownership contract.",
        remove_when="Remove when upstream can initialize partitioned classification/position/vision children with correct full shapes; verify original resize nodes, original value/RNG parity, outer ownership and two-rank repartitioning without the patch.",
    )
    for model, owner in (
        ("t5gemma2", "T5Gemma2PreTrainedModel"),
        ("whisper", "WhisperPreTrainedModel"),
        ("siglip2", "Siglip2PreTrainedModel"),
    )
)


def replace_audio_initializer(original: Any) -> Any:
    """Gather weight-norm originals before a Conv1d weight property is evaluated."""
    import torch

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        return None
    namespace = inspect.unwrap(original).__globals__
    prefixes = ("UniSpeechSat", "Wav2Vec2", "Wav2Vec2Conformer", "UniSpeech", "WavLM")

    def is_kind(module, suffix, allowed=prefixes):
        return any(
            isinstance(module, namespace[prefix + suffix])
            for prefix in allowed
            if prefix + suffix in namespace
        )

    def conv_parameters(conv):
        weight_parameters = getattr(
            getattr(conv, "parametrizations", None), "weight", None
        )
        if weight_parameters is not None:
            # Do not read conv.weight: its weight_norm evaluation needs the
            # original Parameters to be gathered first.
            return [conv.bias, *weight_parameters.parameters()]
        return list(conv.parameters(recurse=False))

    @functools.wraps(original)
    def initialize(self, module):
        parameters = []
        if isinstance(module, torch.nn.Conv1d) and hasattr(module, "parametrizations"):
            parameters = conv_parameters(module)
        elif is_kind(module, "PositionalConvEmbedding"):
            parameters = conv_parameters(module.conv)
        elif is_kind(module, "FeatureProjection"):
            parameters = [module.projection.weight, module.projection.bias]
        elif is_kind(module, "GumbelVectorQuantizer"):
            parameters = [
                module.weight_proj.weight,
                module.weight_proj.bias,
                module.codevectors,
            ]
        elif is_kind(module, "ForPreTraining", ("Wav2Vec2", "Wav2Vec2Conformer")):
            parameters = [
                module.project_hid.weight,
                module.project_hid.bias,
                module.project_q.weight,
                module.project_q.bias,
            ]
        partitioned = list(
            {
                id(p): p
                for p in parameters
                if hasattr(p, "ds_id")
                and getattr(p, "_ds_z3_gathered_param_context_depth", 0) == 0
            }.values()
        )
        if not partitioned:
            return original(self, module)
        import deepspeed

        with deepspeed.zero.GatheredParameters(partitioned, modifier_rank=0):
            return original(self, module)

    return initialize


PATCHES += tuple(
    AttrPatch(
        id=f"transformers.{model.replace('_', '-')}.zero3.initialize-audio-children",
        target=f"transformers.models.{model}.modeling_{model}:{owner}._init_weights",
        replace=replace_audio_initializer,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "deepspeed >=0.19.3,<0.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="Audio weight_norm computes Conv1d.weight from nested originals after ZeRO partitions them, before the generic base initializer can use the property. Parent projection/quantizer/pretraining initializers also read child parameters outside the direct-parameter boundary.",
        strategy="Gather only the current Conv1d weight parametrization originals and bias, or the finite child parameters explicitly touched by an audited audio initializer branch. Never evaluate the computed weight before gathering. Deduplicate and preserve outer ownership, original initialization formulas and RNG, then broadcast rank zero and repartition.",
        upstream="The three audio _init_weights implementations and positional-convolution/feature-projection/quantizer/pretraining constructors were audited unchanged in HF5.15.1/5.16.0/5.16.1/5.17.0. Runtime pins the tested HF5.16.1/DS0.19.7/MUSA2.7.1 stack.",
        remove_when="Remove when native audio ZeRO initialization handles parametrization originals and child heads with full shapes; verify original resize nodes, effective weights, gradients, RNG, outer gather ownership and two-rank consistency without the patch.",
    )
    for model, owner in (
        ("unispeech_sat", "UniSpeechSatPreTrainedModel"),
        ("wav2vec2", "Wav2Vec2PreTrainedModel"),
        ("wav2vec2_conformer", "Wav2Vec2ConformerPreTrainedModel"),
    )
)


def replace_mamba_state_initializer(original: Any) -> Any:
    """This method also runs before out_proj exists during mixer construction."""
    import torch

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        return None

    @functools.wraps(original)
    def initialize(self):
        parameters = [self.A_log, self.D, self.dt_proj.weight, self.dt_proj.bias]
        partitioned = list(
            {
                id(p): p
                for p in parameters
                if hasattr(p, "ds_id")
                and getattr(p, "_ds_z3_gathered_param_context_depth", 0) == 0
            }.values()
        )
        if not partitioned:
            return original(self)
        import deepspeed

        with deepspeed.zero.GatheredParameters(partitioned, modifier_rank=0):
            return original(self)

    return initialize


def replace_mamba_parent_initializer(original: Any) -> Any:
    import torch

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        return None
    namespace = inspect.unwrap(original).__globals__
    mixer_type = namespace.get("FalconMambaMixer", namespace.get("MambaMixer"))
    if mixer_type is None:
        return None

    @functools.wraps(original)
    def initialize(self, module):
        if not isinstance(module, mixer_type):
            return original(self, module)
        parameters = [module.conv1d.weight, module.conv1d.bias, module.out_proj.weight]
        partitioned = list(
            {
                id(p): p
                for p in parameters
                if hasattr(p, "ds_id")
                and getattr(p, "_ds_z3_gathered_param_context_depth", 0) == 0
            }.values()
        )
        if not partitioned:
            return original(self, module)
        import deepspeed

        with deepspeed.zero.GatheredParameters(partitioned, modifier_rank=0):
            return original(self, module)

    return initialize


PATCHES += (
    AttrPatch(
        id="transformers.mamba.zero3.initialize-state-parameters",
        target="transformers.models.mamba.modeling_mamba:MambaMixer.init_mamba_weights",
        replace=replace_mamba_state_initializer,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "deepspeed >=0.19.3,<0.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="Mamba's time-step projection is already partitioned when the mixer initializes its state parameters, both from its constructor and from the parent HF initializer.",
        strategy="Gather only A_log, D and dt_proj weight/bias that carry ds_id and are not outer-owned, then delegate the original S4D/time-step initialization and broadcast rank zero. Preserve parameter identity, metadata, initialization guards and RNG; do not access out_proj, which is not yet constructed on the direct constructor path.",
        upstream="MambaMixer.__init__/init_mamba_weights, MambaBlock.__init__ and MambaPreTrainedModel._init_weights audited unchanged across HF5.15.1/5.16.0/5.16.1/5.17.0; DS ownership pinned to0.19.7.",
        remove_when="Remove when native Mamba ZeRO construction and state initialization handle partitioned dt projections; verify time-step bounds, A_log/D values, parameter flags, RNG and both original resize nodes without the patch.",
    ),
    AttrPatch(
        id="transformers.mamba.zero3.initialize-parent-projections",
        target="transformers.models.mamba.modeling_mamba:MambaPreTrainedModel._init_weights",
        replace=replace_mamba_parent_initializer,
        requires=("transformers.mamba.zero3.initialize-state-parameters",),
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "deepspeed >=0.19.3,<0.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="After state initialization, the Mamba parent initializes its convolution and output projection and applies optional residual rescaling; those child weights are also partitioned.",
        strategy="Gather only conv1d weight/bias and out_proj weight, preserving outer ownership and delegating the complete original initializer. Require the separate state-method patch for its nested call; keep original RNG and residual-rescaling order and avoid gathering in_proj/x_proj or changing optimizer metadata.",
        upstream="Same four-version Mamba initializer source audit as the state-method patch; the two targets share one upstream module and the dependency is explicit.",
        remove_when="Remove when upstream initializes and rescales partitioned Mamba child projections correctly; verify both rescale settings, two-rank parameter/RNG parity and original tied/untied resize nodes without the patch.",
    ),
)


def replace_omdet_initializer(original: Any) -> Any:
    import torch

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        return None
    namespace = inspect.unwrap(original).__globals__
    encoder_type = namespace["OmDetTurboEncoderLayer"]
    decoder_type = namespace["OmDetTurboDecoder"]

    @functools.wraps(original)
    def initialize(self, module):
        parameters = []
        if isinstance(module, encoder_type):
            parameters = [
                module.fc1.weight,
                module.fc1.bias,
                module.fc2.weight,
                module.fc2.bias,
            ]
        elif isinstance(module, decoder_type):
            leaves = [
                module.encoder_bbox_head.layers[-1],
                module.encoder_vision_features[0],
            ]
            leaves.extend(mlp.layers[-1] for mlp in module.decoder_bbox_head)
            parameters = [
                getattr(leaf, field, None)
                for leaf in leaves
                for field in ("weight", "bias")
            ]
            if module.learn_initial_query:
                parameters.append(module.tgt_embed.weight)
            parameters.extend(
                [
                    module.query_position_head.layers[0].weight,
                    module.query_position_head.layers[1].weight,
                ]
            )
            parameters.extend(
                layer[0].weight for layer in module.channel_projection_layers
            )
        partitioned = list(
            {
                id(p): p
                for p in parameters
                if hasattr(p, "ds_id")
                and getattr(p, "_ds_z3_gathered_param_context_depth", 0) == 0
            }.values()
        )
        if not partitioned:
            return original(self, module)
        import deepspeed

        with deepspeed.zero.GatheredParameters(partitioned, modifier_rank=0):
            return original(self, module)

    return initialize


PATCHES += (
    AttrPatch(
        id="transformers.omdet-turbo.zero3.initialize-child-parameters",
        target="transformers.models.omdet_turbo.modeling_omdet_turbo:OmDetTurboPreTrainedModel._init_weights",
        replace=replace_omdet_initializer,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "deepspeed >=0.19.3,<0.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="OmDetTurbo reads child Linear output dimensions to choose uniform bounds after ZeRO partitions their weights, raising division by zero; decoder special initialization also writes selected child projections.",
        strategy="Gather only encoder fc1/fc2 and the exact decoder bbox/output/query/channel projection parameters touched by the original branches. Deduplicate and preserve outer ownership, then delegate the original initializer including its uniform-then-Xavier order and broadcast rank zero. Do not gather a whole detector or replace shape-dependent formulas.",
        upstream="OmDetTurboPreTrainedModel._init_weights audited source-identical in HF5.15.1/5.16.0/5.16.1/5.17.0; gate pins the tested HF5.16.1/DS0.19.7/MUSA2.7.1 ownership contract.",
        remove_when="Remove when native OmDetTurbo ZeRO initialization reads full child shapes and preserves decoder initialization values; verify original resize, original RNG/value parity and two-rank ownership without the patch.",
    ),
)


def replace_grounding_initializer(original: Any) -> Any:
    import torch

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        return None
    namespace = inspect.unwrap(original).__globals__
    prefix = (
        "MMGroundingDino"
        if "MMGroundingDinoPreTrainedModel" in namespace
        else "GroundingDino"
    )

    def is_kind(module, suffix):
        cls = namespace.get(prefix + suffix)
        return cls is not None and isinstance(module, cls)

    @functools.wraps(original)
    def initialize(self, module):
        parameters = []
        leaves = []
        if is_kind(module, "LearnedPositionEmbedding"):
            parameters = [module.row_embeddings.weight, module.column_embeddings.weight]
        elif is_kind(module, "MultiscaleDeformableAttention"):
            leaves = [
                module.sampling_offsets,
                module.attention_weights,
                module.value_proj,
                module.output_proj,
            ]
        elif is_kind(module, "BiMultiHeadAttention"):
            leaves = [
                getattr(module, name)
                for name in (
                    "vision_proj",
                    "text_proj",
                    "values_vision_proj",
                    "values_text_proj",
                    "out_vision_proj",
                    "out_text_proj",
                )
            ]
        elif is_kind(module, "FusionLayer"):
            parameters = [module.vision_param, module.text_param]
        elif is_kind(module, "MLPPredictionHead"):
            leaves = [module.layers[-1]]
        if hasattr(module, "reference_points") and not self.config.two_stage:
            leaves.append(module.reference_points)
        if hasattr(module, "level_embed"):
            parameters.append(module.level_embed)
        if prefix == "MMGroundingDino" and is_kind(module, "ContrastiveEmbedding"):
            parameters.append(module.bias)
        parameters.extend(
            getattr(leaf, field, None)
            for leaf in leaves
            for field in ("weight", "bias")
        )
        partitioned = list(
            {
                id(p): p
                for p in parameters
                if hasattr(p, "ds_id")
                and getattr(p, "_ds_z3_gathered_param_context_depth", 0) == 0
            }.values()
        )
        if not partitioned:
            return original(self, module)
        import deepspeed

        with deepspeed.zero.GatheredParameters(partitioned, modifier_rank=0):
            return original(self, module)

    return initialize


PATCHES += tuple(
    AttrPatch(
        id=f"transformers.{model.replace('_', '-')}.zero3.initialize-child-parameters",
        target=f"transformers.models.{model}.modeling_{model}:{owner}._init_weights",
        replace=replace_grounding_initializer,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "deepspeed >=0.19.3,<0.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="Grounding detector parent initializers apply fan-in/grid/head initialization to child projections after ZeRO partitions them, outside the generic direct-parameter boundary.",
        strategy="Gather only the exact position/attention/fusion/prediction/reference parameters touched by each original type branch, with the MM-only contrastive bias kept distinct. Deduplicate and preserve outer ownership; delegate all original formulas, flags and RNG, broadcast rank zero and repartition without recursively gathering a detector.",
        upstream="GroundingDino and MMGroundingDino _init_weights audited unchanged in HF5.15.1/5.16.0/5.16.1/5.17.0; runtime pins tested HF5.16.1/DS0.19.7/MUSA2.7.1.",
        remove_when="Remove when upstream initializes partitioned grounding children with full shapes; verify original ZeRO nodes, grid/head values, original RNG parity and two-rank ownership without the patch.",
    )
    for model, owner in (
        ("grounding_dino", "GroundingDinoPreTrainedModel"),
        ("mm_grounding_dino", "MMGroundingDinoPreTrainedModel"),
    )
)


def _maskformer_initializer(original: Any, *, detr: bool) -> Any:
    import torch

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        return None
    namespace = inspect.unwrap(original).__globals__

    def is_kind(module, name):
        cls = namespace.get(name)
        return cls is not None and isinstance(module, cls)

    @functools.wraps(original)
    def initialize(self, module):
        parameters = []
        leaves: list[Any] = []
        if detr:
            if is_kind(module, "MaskFormerDetrMaskHeadSmallConv"):
                leaves = [
                    child
                    for child in module.modules()
                    if isinstance(child, torch.nn.Conv2d)
                ]
            elif is_kind(module, "MaskFormerDetrMHAttentionMap"):
                leaves = [module.k_proj, module.q_proj]
            elif is_kind(module, "MaskFormerDetrLearnedPositionEmbedding"):
                parameters = [
                    module.row_embeddings.weight,
                    module.column_embeddings.weight,
                ]
        else:
            if is_kind(module, "MaskFormerTransformerModule"):
                if module.input_projection is not None:
                    leaves = [module.input_projection]
            elif is_kind(module, "MaskFormerFPNModel"):
                parameters = [module.stem.get_submodule("0").weight]
            elif is_kind(module, "MaskFormerFPNLayer"):
                parameters = [module.proj[0].weight]
            elif is_kind(module, "MaskFormerFPNConvLayer"):
                parameters = [module.get_submodule("0").weight]
            elif is_kind(module, "MaskformerMLPPredictionHead"):
                leaves = [
                    child
                    for child in module.modules()
                    if isinstance(child, torch.nn.Linear)
                ]
        parameters.extend(
            getattr(leaf, field, None)
            for leaf in leaves
            for field in ("weight", "bias")
        )
        partitioned = list(
            {
                id(p): p
                for p in parameters
                if hasattr(p, "ds_id")
                and getattr(p, "_ds_z3_gathered_param_context_depth", 0) == 0
            }.values()
        )
        if not partitioned:
            return original(self, module)
        import deepspeed

        with deepspeed.zero.GatheredParameters(partitioned, modifier_rank=0):
            return original(self, module)

    return initialize


def replace_maskformer_detr_initializer(original: Any) -> Any:
    return _maskformer_initializer(original, detr=True)


def replace_maskformer_initializer(original: Any) -> Any:
    return _maskformer_initializer(original, detr=False)


PATCHES += tuple(
    AttrPatch(
        id=f"transformers.maskformer.zero3.{variant}-children",
        target=f"transformers.models.maskformer.modeling_maskformer:{owner}._init_weights",
        replace=factory,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "deepspeed >=0.19.3,<0.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="MaskFormer's two parent initializer classes access partitioned child Conv/Linear/Embedding weights when applying special head and FPN initialization, beyond the direct-parameter gather boundary.",
        strategy="Keep the DETR and main-model branches separate; gather only the exact leaves visited by the original typed head/FPN/MLP branches, deduplicate and exclude outer ownership, then delegate the original formula/RNG and broadcast rank zero. Preserve input_projection=None, direct BatchNorm handling and loss-buffer initialization; no recursive whole-model gather.",
        upstream="Both MaskFormer parent _init_weights implementations audited unchanged across HF5.15.1/5.16.0/5.16.1/5.17.0; runtime pins HF5.16.1/DS0.19.7/MUSA2.7.1 ownership contract.",
        remove_when="Remove when upstream initializes partitioned MaskFormer child heads/FPN correctly; verify the original ZeRO node, both parent branches, original parameter/RNG parity and two-rank ownership without the patch.",
    )
    for variant, owner, factory in (
        (
            "initialize-detr",
            "MaskFormerDetrPreTrainedModel",
            replace_maskformer_detr_initializer,
        ),
        (
            "initialize-main",
            "MaskFormerPreTrainedModel",
            replace_maskformer_initializer,
        ),
    )
)


def replace_detr_family_initializer(original: Any) -> Any:
    import torch

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        return None
    namespace = inspect.unwrap(original).__globals__
    prefix = next(
        p
        for p in ("ConditionalDetr", "DabDetr", "Detr")
        if p + "PreTrainedModel" in namespace
    )

    def is_kind(module, suffix):
        cls = namespace.get(prefix + suffix)
        return cls is not None and isinstance(module, cls)

    @functools.wraps(original)
    def initialize(self, module):
        parameters = []
        leaves: list[Any] = []
        if prefix == "DabDetr":
            if is_kind(module, "MHAttentionMap"):
                leaves = [module.k_linear, module.q_linear]
            if is_kind(module, "ForObjectDetection"):
                leaves.append(module.bbox_predictor.layers[-1])
                parameters.append(module.class_embed.bias)
            elif isinstance(module, torch.nn.PReLU):
                parameters.append(module.weight)
        elif is_kind(module, "MaskHeadSmallConv"):
            leaves = [
                child
                for child in module.modules()
                if isinstance(child, torch.nn.Conv2d)
            ]
        elif is_kind(module, "MHAttentionMap"):
            leaves = [module.k_proj, module.q_proj]
        elif is_kind(module, "LearnedPositionEmbedding"):
            parameters = [module.row_embeddings.weight, module.column_embeddings.weight]
        parameters.extend(
            getattr(leaf, field, None)
            for leaf in leaves
            for field in ("weight", "bias")
        )
        partitioned = list(
            {
                id(p): p
                for p in parameters
                if hasattr(p, "ds_id")
                and getattr(p, "_ds_z3_gathered_param_context_depth", 0) == 0
            }.values()
        )
        if not partitioned:
            return original(self, module)
        import deepspeed

        with deepspeed.zero.GatheredParameters(partitioned, modifier_rank=0):
            return original(self, module)

    return initialize


PATCHES += tuple(
    AttrPatch(
        id=f"transformers.{model.replace('_', '-')}.zero3.initialize-child-parameters",
        target=f"transformers.models.{model}.modeling_{model}:{owner}._init_weights",
        replace=replace_detr_family_initializer,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "deepspeed >=0.19.3,<0.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="DETR-family parent initializers access nested mask/attention/position/head weights after ZeRO partitions them, beyond the generic direct-parameter gather boundary.",
        strategy="Select only original typed branches; keep DAB's q_linear/k_linear, bbox-final/class-bias and PReLU rules distinct from DETR/ConditionalDETR. Deduplicate and exclude outer-owned parameters, delegate original formulas/RNG, broadcast rank zero and repartition. Do not gather an entire detector.",
        upstream="All three parent initializers audited source-identical across HF5.15.1/5.16.0/5.16.1/5.17.0; runtime pins the tested HF5.16.1/DS0.19.7/MUSA2.7.1 stack.",
        remove_when="Remove when native DETR-family ZeRO construction and special initialization handle full child shapes; verify original nodes, numerical/RNG parity and two-rank outer ownership without the patch.",
    )
    for model, owner in (
        ("detr", "DetrPreTrainedModel"),
        ("conditional_detr", "ConditionalDetrPreTrainedModel"),
        ("dab_detr", "DabDetrPreTrainedModel"),
    )
)


def replace_chinese_clip_initializer(original: Any) -> Any:
    import torch

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        return None
    namespace = inspect.unwrap(original).__globals__

    def is_kind(module, name):
        cls = namespace.get(name)
        return cls is not None and isinstance(module, cls)

    @functools.wraps(original)
    def initialize(self, module):
        parameters = []
        if is_kind(module, "ChineseCLIPVisionEmbeddings"):
            parameters = [
                module.class_embedding,
                module.patch_embedding.weight,
                module.position_embedding.weight,
            ]
        elif is_kind(module, "ChineseCLIPTextEmbeddings"):
            parameters = [
                module.word_embeddings.weight,
                module.position_embeddings.weight,
                module.token_type_embeddings.weight,
            ]
        elif is_kind(module, "ChineseCLIPVisionAttention"):
            parameters = [
                getattr(module, name).weight
                for name in ("q_proj", "k_proj", "v_proj", "out_proj")
            ]
        elif is_kind(module, "ChineseCLIPVisionMLP"):
            parameters = [module.fc1.weight, module.fc2.weight]
        elif is_kind(module, "ChineseCLIPModel"):
            parameters = [
                module.text_projection.weight,
                module.visual_projection.weight,
            ]
        partitioned = list(
            {
                id(p): p
                for p in parameters
                if hasattr(p, "ds_id")
                and getattr(p, "_ds_z3_gathered_param_context_depth", 0) == 0
            }.values()
        )
        if not partitioned:
            return original(self, module)
        import deepspeed

        with deepspeed.zero.GatheredParameters(partitioned, modifier_rank=0):
            return original(self, module)

    return initialize


PATCHES += (
    AttrPatch(
        id="transformers.chinese-clip.zero3.initialize-child-parameters",
        target="transformers.models.chinese_clip.modeling_chinese_clip:ChineseCLIPPreTrainedModel._init_weights",
        replace=replace_chinese_clip_initializer,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "deepspeed >=0.19.3,<0.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="ChineseCLIP's parent text initializer indexes the padding row of an already-partitioned child embedding; its vision and projection branches also write child weights outside the direct-parameter boundary.",
        strategy="Gather only the exact embedding/vision-attention/MLP/top-level projection weights read or written by the original type branches, including the vision class embedding but excluding untouched biases and norms. Deduplicate, preserve outer ownership, delegate original padding/buffer/formula/RNG behavior, broadcast rank zero and repartition.",
        upstream="ChineseCLIP parent initialization and five affected constructors audited across HF5.15.1/5.16.0/5.16.1/5.17.0; runtime pins the tested HF5.16.1/DS0.19.7/MUSA2.7.1 stack.",
        remove_when="Remove when native ChineseCLIP ZeRO initialization retains full child shapes and correct padding rows; verify both original nodes, numerical/buffer/RNG parity and two-rank outer ownership without the patch.",
    ),
)


PATCHES += tuple(
    AttrPatch(
        id=f"transformers.{model}.zero3.initialize-audio-children",
        target=f"transformers.models.{model}.modeling_{model}:{owner}._init_weights",
        replace=replace_audio_initializer,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "deepspeed >=0.19.3,<0.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="The audio Conv1d weight_norm property evaluates partitioned original0/original1 before parent initialization; its projection and quantizer branches also access child parameters outside the generic direct-parameter boundary.",
        strategy="Reuse the bounded audio gather for the current weight parametrization/bias and exact positional-conv, feature-projection and quantizer branches. Preserve outer ownership, original formulas, buffers and RNG; do not add Wav2Vec2-only pretraining branches or recursively gather an encoder.",
        upstream="UniSpeech and WavLM parent initializers and positional-conv/projection/quantizer constructors audited unchanged across HF5.15.1/5.16.0/5.16.1/5.17.0. Their initializers have no extra internal gather; constructors retain their original weight_norm gather.",
        remove_when="Remove when native UniSpeech/WavLM ZeRO initialization handles full parametrization originals and child weights; verify original nodes, effective weights/gradients, RNG and two-rank ownership without the patch.",
    )
    for model, owner in (
        ("unispeech", "UniSpeechPreTrainedModel"),
        ("wavlm", "WavLMPreTrainedModel"),
    )
)


PATCHES += (
    AttrPatch(
        id="transformers.falcon-mamba.zero3.initialize-state-parameters",
        target="transformers.models.falcon_mamba.modeling_falcon_mamba:FalconMambaMixer.init_falcon_mamba_weights",
        replace=replace_mamba_state_initializer,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "deepspeed >=0.19.3,<0.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="FalconMamba initializes its partitioned dt projection from a parent mixer, so copying inverse-softplus values to the empty local bias fails. Its extra weightless-RMSNorm weights are buffers, not additional ZeRO parameters.",
        strategy="Reuse the bounded A_log/D/dt projection gather and delegate FalconMamba's own state method, including its three norm-buffer resets. Preserve outer ownership, original formulas/RNG/flags and the block's deferred-initialization constructor contract; do not substitute the plain Mamba method.",
        upstream="FalconMamba mixer/block construction, state method, parent initializer and weightless norm audited unchanged across HF5.15.1/5.16.0/5.16.1/5.17.0; runtime pins HF5.16.1/DS0.19.7/MUSA2.7.1.",
        remove_when="Remove when native FalconMamba ZeRO model construction initializes full state projections; verify original resize nodes, norm buffers, time-step bounds, RNG and two-rank ownership without the patch.",
    ),
    AttrPatch(
        id="transformers.falcon-mamba.zero3.initialize-parent-projections",
        target="transformers.models.falcon_mamba.modeling_falcon_mamba:FalconMambaPreTrainedModel._init_weights",
        replace=replace_mamba_parent_initializer,
        requires=("transformers.falcon-mamba.zero3.initialize-state-parameters",),
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "deepspeed >=0.19.3,<0.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="FalconMamba's parent also initializes partitioned convolution/output child weights and optionally rescales the output projection after its state method.",
        strategy="Gather only convolution weight/bias and output weight, preserve outer ownership and run the original FalconMamba parent with its required state companion. Keep residual-rescaling order and RNG; do not gather unrelated projections or norm buffers.",
        upstream="Same four-version FalconMamba source audit as its state companion. Both targets are in one upstream module and their dependency is explicit.",
        remove_when="Remove when native FalconMamba initializes and rescales partitioned children correctly; verify both rescale settings, norm-buffer preservation and two-rank original value/RNG parity without the patch.",
    ),
)


def replace_table_position_initializer(original: Any) -> Any:
    import torch

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        return None
    position_type = inspect.unwrap(original).__globals__[
        "TableTransformerLearnedPositionEmbedding"
    ]

    @functools.wraps(original)
    def initialize(self, module):
        if not isinstance(module, position_type):
            return original(self, module)
        parameters = [module.row_embeddings.weight, module.column_embeddings.weight]
        partitioned = list(
            {
                id(p): p
                for p in parameters
                if hasattr(p, "ds_id")
                and getattr(p, "_ds_z3_gathered_param_context_depth", 0) == 0
            }.values()
        )
        if not partitioned:
            return original(self, module)
        import deepspeed

        with deepspeed.zero.GatheredParameters(partitioned, modifier_rank=0):
            return original(self, module)

    return initialize


PATCHES += (
    AttrPatch(
        id="transformers.table-transformer.zero3.initialize-position-children",
        target="transformers.models.table_transformer.modeling_table_transformer:TableTransformerPreTrainedModel._init_weights",
        replace=replace_table_position_initializer,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "deepspeed >=0.19.3,<0.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="TableTransformer's optional learned-position parent writes partitioned child embedding weights; empty writes can silently miss the intended uniform initialization.",
        strategy="Gather only row/column embedding weights of the audited learned-position type, deduplicate and preserve outer ownership, then delegate original formulas/flags/RNG and broadcast rank zero. Keep the default sinusoidal path and all other modules unchanged.",
        upstream="TableTransformer parent initializer and learned-position class audited unchanged across HF5.15.1/5.16.0/5.16.1/5.17.0; runtime pins HF5.16.1/DS0.19.7/MUSA2.7.1.",
        remove_when="Remove when native TableTransformer ZeRO learned positions match the original full-parameter uniform initialization; verify two-rank values/RNG, outer ownership and both positional modes without the patch.",
    ),
)


def replace_lwdetr_initializer(original: Any) -> Any:
    import torch

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        return None
    attention_type = inspect.unwrap(original).__globals__[
        "LwDetrMultiscaleDeformableAttention"
    ]

    @functools.wraps(original)
    def initialize(self, module):
        parameters = []
        if isinstance(module, attention_type):
            parameters = [
                getattr(getattr(module, name), field)
                for name in (
                    "sampling_offsets",
                    "attention_weights",
                    "value_proj",
                    "output_proj",
                )
                for field in ("weight", "bias")
            ]
        if hasattr(module, "level_embed"):
            parameters.append(module.level_embed)
        if getattr(module, "refpoint_embed", None) is not None:
            parameters.append(module.refpoint_embed.weight)
        if getattr(module, "class_embed", None) is not None:
            parameters.append(module.class_embed.bias)
        if getattr(module, "bbox_embed", None) is not None:
            parameters.extend(
                [module.bbox_embed.layers[-1].weight, module.bbox_embed.layers[-1].bias]
            )
        partitioned = list(
            {
                id(p): p
                for p in parameters
                if hasattr(p, "ds_id")
                and getattr(p, "_ds_z3_gathered_param_context_depth", 0) == 0
            }.values()
        )
        if not partitioned:
            return original(self, module)
        import deepspeed

        with deepspeed.zero.GatheredParameters(partitioned, modifier_rank=0):
            return original(self, module)

    return initialize


PATCHES += (
    AttrPatch(
        id="transformers.lw-detr.zero3.initialize-child-parameters",
        target="transformers.models.lw_detr.modeling_lw_detr:LwDetrPreTrainedModel._init_weights",
        replace=replace_lwdetr_initializer,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "deepspeed >=0.19.3,<0.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="LwDetr parent initialization copies a sampling grid into partitioned child bias and also writes optional reference/class/bbox children beyond the generic direct-parameter boundary.",
        strategy="Gather only the exact deformable-attention projections and optional level/reference/class-bias/bbox-final parameters used by the original branches. Deduplicate and preserve outer ownership, then delegate original formulas/flags/RNG and broadcast rank zero. Keep the separate ViT initializer unchanged and never gather a whole detector.",
        upstream="LwDetr parent initializer, deformable-attention and model/detection constructors audited across HF5.15.1/5.16.0/5.16.1/5.17.0; runtime pins HF5.16.1/DS0.19.7/MUSA2.7.1.",
        remove_when="Remove when native LwDetr initializes partitioned children correctly; verify original node, grids/head constants, original RNG parity and two-rank ownership without the patch.",
    ),
)


def replace_mask2former_initializer(original: Any) -> Any:
    import torch

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        return None
    namespace = inspect.unwrap(original).__globals__

    def is_kind(module, suffix):
        return isinstance(module, namespace["Mask2Former" + suffix])

    @functools.wraps(original)
    def initialize(self, module):
        parameters = []
        leaves = []
        if is_kind(module, "TransformerModule"):
            if module.input_projections is not None:
                leaves = [
                    p
                    for p in module.input_projections
                    if not isinstance(p, torch.nn.Sequential)
                ]
        elif is_kind(module, "PixelDecoderEncoderMultiscaleDeformableAttention"):
            leaves = [
                module.sampling_offsets,
                module.attention_weights,
                module.value_proj,
                module.output_proj,
            ]
        elif is_kind(module, "MaskedAttentionDecoderLayer"):
            # Rank is a logical property: local ZeRO shards have shape [0].
            parameters = [
                p
                for p in module.parameters()
                if len(getattr(p, "ds_shape", p.shape)) > 1
            ]
            parameters.append(module.cross_attn.in_proj_bias)
        elif is_kind(module, "PixelDecoder"):
            parameters = [module.level_embed]
        if hasattr(module, "reference_points"):
            leaves.append(module.reference_points)
        parameters.extend(
            getattr(leaf, field, None)
            for leaf in leaves
            for field in ("weight", "bias")
        )
        partitioned = list(
            {
                id(p): p
                for p in parameters
                if hasattr(p, "ds_id")
                and getattr(p, "_ds_z3_gathered_param_context_depth", 0) == 0
            }.values()
        )
        if not partitioned:
            return original(self, module)
        import deepspeed

        with deepspeed.zero.GatheredParameters(partitioned, modifier_rank=0):
            return original(self, module)

    return initialize


PATCHES += (
    AttrPatch(
        id="transformers.mask2former.zero3.initialize-child-parameters",
        target="transformers.models.mask2former.modeling_mask2former:Mask2FormerPreTrainedModel._init_weights",
        replace=replace_mask2former_initializer,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "deepspeed >=0.19.3,<0.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="Mask2Former parent initialization copies a grid into empty child bias and checks local parameter rank before decoder-layer Xavier initialization, silently skipping partitioned matrix weights.",
        strategy="Gather exact original projection/grid/reference leaves, pixel level embedding, and logical rank>1 parameters only within the audited decoder layer plus its cross-attention bias. Use ds_shape solely to select the same logical-rank set; delegate original formulas/flags/RNG and preserve outer ownership, Sequential exclusions, BatchNorm and loss buffers.",
        upstream="Mask2Former parent and affected constructors audited unchanged across HF5.15.1/5.16.0/5.16.1/5.17.0; runtime pins HF5.16.1/DS0.19.7/MUSA2.7.1.",
        remove_when="Remove when native Mask2Former initializes partitioned grids and decoder matrices correctly; verify original node, all branch values/RNG, logical-rank selection and two-rank ownership without the patch.",
    ),
)


def replace_oneformer_initializer(original: Any) -> Any:
    import torch

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        return None
    namespace = inspect.unwrap(original).__globals__

    def is_kind(module, *suffixes):
        return any(
            isinstance(module, namespace["OneFormer" + suffix]) for suffix in suffixes
        )

    @functools.wraps(original)
    def initialize(self, module):
        parameters = []
        leaves = []
        if is_kind(module, "TransformerModule"):
            if module.input_projections is not None:
                leaves = [
                    p
                    for p in module.input_projections
                    if not isinstance(p, torch.nn.Sequential)
                ]
        elif is_kind(module, "TransformerDecoder"):
            leaves = [module.query_input_projection]
        elif is_kind(module, "PixelDecoderEncoderMultiscaleDeformableAttention"):
            leaves = [
                module.sampling_offsets,
                module.attention_weights,
                module.value_proj,
                module.output_proj,
            ]
        elif is_kind(module, "PixelDecoder"):
            parameters = [module.level_embed]
        elif is_kind(
            module, "TransformerDecoderLayer", "TransformerDecoderQueryTransformer"
        ):
            parameters = [
                p
                for p in module.parameters()
                if len(getattr(p, "ds_shape", p.shape)) > 1
            ]
        elif is_kind(module, "TextTransformer"):
            parameters = [
                p
                for layer in module.layers
                for p in (
                    layer.self_attn.in_proj_weight,
                    layer.self_attn.out_proj.weight,
                    layer.mlp.fc1.weight,
                    layer.mlp.fc2.weight,
                )
            ]
        elif is_kind(module, "TextEncoder"):
            parameters = [module.token_embedding.weight, module.positional_embedding]
        # This is a second independent branch chain upstream.
        if hasattr(module, "reference_points"):
            leaves.append(module.reference_points)
        elif is_kind(module, "MLPPredictionHead"):
            leaves.extend(
                child
                for child in module.modules()
                if isinstance(child, torch.nn.Linear)
            )
        if isinstance(module, torch.nn.MultiheadAttention):
            # The base initializer invokes _reset_parameters before the model
            # branch; copied query layers may expose partitioned MHA originals.
            parameters.extend(p for p in module.parameters(recurse=False))
            parameters.append(module.out_proj.bias)
        parameters.extend(
            getattr(leaf, field, None)
            for leaf in leaves
            for field in ("weight", "bias")
        )
        partitioned = list(
            {
                id(p): p
                for p in parameters
                if hasattr(p, "ds_id")
                and getattr(p, "_ds_z3_gathered_param_context_depth", 0) == 0
            }.values()
        )
        if not partitioned:
            return original(self, module)
        import deepspeed

        with deepspeed.zero.GatheredParameters(partitioned, modifier_rank=0):
            return original(self, module)

    return initialize


PATCHES += (
    AttrPatch(
        id="transformers.oneformer.zero3.initialize-child-parameters",
        target="transformers.models.oneformer.modeling_oneformer:OneFormerPreTrainedModel._init_weights",
        replace=replace_oneformer_initializer,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "deepspeed >=0.19.3,<0.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="OneFormer parents copy sampling grids into partitioned child bias and initialize text/query/projection children; local rank tests also silently skip partitioned decoder matrices.",
        strategy="Gather exact original typed leaves and logical-rank>1 parameters only within audited decoder/query modules, preserving both upstream branch chains, Sequential exclusions and text weight-only selection. Deduplicate and exclude outer ownership, delegate original formulas/buffers/flags/RNG, broadcast rank zero and repartition; direct BN/MHA/loss behavior stays original.",
        upstream="OneFormer initializer and nine affected constructors audited across HF5.15.1/5.16.0/5.16.1/5.17.0; runtime pins HF5.16.1/DS0.19.7/MUSA2.7.1.",
        remove_when="Remove when native OneFormer ZeRO initializes full child and logical decoder matrices; verify original node, every typed branch, original value/RNG parity and two-rank ownership without the patch.",
    ),
)


def replace_oneformer_clones(original: Any) -> Any:
    import torch

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        return None
    query_type = original.__globals__[
        "OneFormerTransformerDecoderQueryTransformerDecoderLayer"
    ]

    @functools.wraps(original)
    def clones(module, N):
        parameters = list(module.parameters())
        if (
            not isinstance(module, query_type)
            or not parameters
            or not all(hasattr(p, "ds_id") for p in parameters)
        ):
            return original(module, N)
        import deepspeed

        pending = [
            p
            for p in parameters
            if getattr(p, "_ds_z3_gathered_param_context_depth", 0) == 0
        ]
        # Clone only full data; Parameter.__deepcopy__ intentionally drops ZeRO
        # metadata. Repartition each new Parameter using the original owner.
        with deepspeed.zero.GatheredParameters(pending, modifier_rank=None):
            result = original(module, N)
        parameters[0].convert_to_zero_parameters(list(result.parameters()))
        return result

    return clones


PATCHES += (
    AttrPatch(
        id="transformers.oneformer.zero3.clone-query-parameters",
        target="transformers.models.oneformer.modeling_oneformer:_get_clones",
        replace=replace_oneformer_clones,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "deepspeed >=0.19.3,<0.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="OneFormer deep-copies an already-partitioned query decoder layer. Parameter deepcopy copies the empty local tensor and drops ds_id/ds_shape, so later gathers cannot recover either weights or logical dimensions.",
        strategy="For the exact audited query-layer family with all ZeRO parameters, gather only that source layer read-only, call the original cloning helper, then convert the fresh cloned Parameters through the source parameter's bound DeepSpeed partitioner. Preserve clone independence, original containers, outer ownership, dtype and partition group/offload configuration; never clone an empty shard as a complete weight.",
        upstream="OneFormer _get_clones and query-decoder constructor audited HF5.15.1-5.17.0; DeepSpeed bound convert_to_zero_parameters/_convert_to_zero_parameters/_zero_init_param audited from hash-pinned0.19.0/0.19.6/0.19.7 source distributions.",
        remove_when="Remove when upstream cloning under zero.Init preserves full data and creates independent valid ZeRO Parameters; verify multi-layer clone identities, values, partition metadata, two-rank initialization and original node without the patch.",
    ),
)
