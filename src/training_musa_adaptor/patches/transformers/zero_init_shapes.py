"""Expose bounded child parameters to shape-dependent parent initializers."""

from __future__ import annotations

import functools
import inspect
from typing import Any

from ..._engine import AttrPatch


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
            "transformers ==5.16.1",
            "deepspeed ==0.19.7",
            "torch_musa ==2.7.1",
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
    prefixes = ("UniSpeechSat", "Wav2Vec2", "Wav2Vec2Conformer")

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
            "transformers ==5.16.1",
            "deepspeed ==0.19.7",
            "torch_musa ==2.7.1",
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
    mixer_type = inspect.unwrap(original).__globals__["MambaMixer"]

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
            "transformers ==5.16.1",
            "deepspeed ==0.19.7",
            "torch_musa ==2.7.1",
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
            "transformers ==5.16.1",
            "deepspeed ==0.19.7",
            "torch_musa ==2.7.1",
        ),
        rationale="After state initialization, the Mamba parent initializes its convolution and output projection and applies optional residual rescaling; those child weights are also partitioned.",
        strategy="Gather only conv1d weight/bias and out_proj weight, preserving outer ownership and delegating the complete original initializer. Require the separate state-method patch for its nested call; keep original RNG and residual-rescaling order and avoid gathering in_proj/x_proj or changing optimizer metadata.",
        upstream="Same four-version Mamba initializer source audit as the state-method patch; the two targets share one upstream module and the dependency is explicit.",
        remove_when="Remove when upstream initializes and rescales partitioned Mamba child projections correctly; verify both rescale settings, two-rank parameter/RNG parity and original tied/untied resize nodes without the patch.",
    ),
)
