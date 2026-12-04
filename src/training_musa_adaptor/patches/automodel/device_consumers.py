"""Normalize accelerator devices at AutoModel's two infrastructure boundaries.

The clean upstream callers pass CUDA device objects or integer device indices.
torchada supplies CUDA API compatibility; these two narrow wrappers remove the
integer/default-backend ambiguity before the unchanged infrastructure executes.
No AutoModel class, model construction body, or global torch binding is copied.
"""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch
from ...backends import automodel_support as _support

_CONSUMERS = (
    "nemo_automodel._transformers.auto_model",
    "nemo_automodel.recipes.llm.train_ft",
)


def native_device(value: Any, torch: Any) -> Any:
    """Map explicit CUDA/index requests; preserve CPU, meta and unspecified devices."""
    if _support.musa_module(torch) is None:
        return value
    if type(value) is int:
        return torch.device("musa", value)
    if getattr(value, "type", None) == "cuda":
        index = value.index
        return torch.device(
            "musa", torch.musa.current_device() if index is None else index
        )
    return value


INSTANTIATE_TARGET = (
    "nemo_automodel._transformers.infrastructure:instantiate_infrastructure"
)


def replace_instantiate(original: Any) -> Any:
    if not _support.require_target(original, INSTANTIATE_TARGET):
        return None
    torch = original.__globals__["torch"]
    if _support.musa_module(torch) is None:
        return None

    @functools.wraps(original)
    def instantiate_infrastructure(
        *,
        distributed_config=None,
        pipeline_config=None,
        qat_config=None,
        moe_parallel_config=None,
        activation_checkpointing=None,
        device=None,
        mesh=None,
    ):
        return original(
            distributed_config=distributed_config,
            pipeline_config=pipeline_config,
            qat_config=qat_config,
            moe_parallel_config=moe_parallel_config,
            activation_checkpointing=activation_checkpointing,
            device=native_device(device, torch),
            mesh=mesh,
        )

    return instantiate_infrastructure


APPLY_TARGET = "nemo_automodel._transformers.infrastructure:apply_model_infrastructure"


def replace_apply(original: Any) -> Any:
    if not _support.require_target(original, APPLY_TARGET):
        return None
    torch = original.__globals__["torch"]
    if _support.musa_module(torch) is None:
        return None

    @functools.wraps(original)
    def apply_model_infrastructure(
        model,
        *,
        is_meta_device,
        device,
        model_wrapper=None,
        mesh=None,
        peft_config=None,
        quantization_config=None,
        fp8_config=None,
        qat_quantizer=None,
        loss_fn=None,
        autopipeline=None,
        parallelize_fn=None,
        compile_config=None,
        load_base_model=False,
        cache_dir=None,
        pretrained_model_name_or_path="",
        weights_already_loaded=False,
        inject_te_attention: bool = False,
        load_metadata_with_gloo: bool = False,
        **_kwargs,
    ):
        return original(
            model,
            is_meta_device=is_meta_device,
            device=native_device(device, torch),
            model_wrapper=model_wrapper,
            mesh=mesh,
            peft_config=peft_config,
            quantization_config=quantization_config,
            fp8_config=fp8_config,
            qat_quantizer=qat_quantizer,
            loss_fn=loss_fn,
            autopipeline=autopipeline,
            parallelize_fn=parallelize_fn,
            compile_config=compile_config,
            load_base_model=load_base_model,
            cache_dir=cache_dir,
            pretrained_model_name_or_path=pretrained_model_name_or_path,
            weights_already_loaded=weights_already_loaded,
            inject_te_attention=inject_te_attention,
            load_metadata_with_gloo=load_metadata_with_gloo,
            **_kwargs,
        )

    return apply_model_infrastructure


PATCHES = (
    AttrPatch(
        id="automodel.model.instantiate-device",
        target=INSTANTIATE_TARGET,
        replace=replace_instantiate,
        rebind_prefixes=_CONSUMERS,
        version_gates=_support.VERSION_GATES,
        rationale="Native AutoModel callers construct CUDA/index device requests on the pinned MUSA build.",
        strategy="Normalize explicit CUDA or integer devices to MUSA before the unchanged infrastructure call; preserve CPU/meta/None and its full signature.",
        upstream="NeMo 8f2b3517 infrastructure.py and from_pretrained/from_config/train_ft.build_model consumers",
        remove_when="Upstream infrastructure natively normalizes MUSA devices and the clean-checkout model construction/recovery contract passes without this wrapper.",
    ),
    AttrPatch(
        id="automodel.model.apply-device",
        target=APPLY_TARGET,
        replace=replace_apply,
        rebind_prefixes=_CONSUMERS,
        version_gates=_support.VERSION_GATES,
        rationale="Integer device indices otherwise select the default accelerator during model loading and sharding.",
        strategy="Keep the real upstream body, all arguments, exceptions and return values; normalize only its explicit accelerator device argument.",
        upstream="NeMo 8f2b3517 infrastructure.py and AutoModel/train_ft infrastructure consumers",
        remove_when="The clean upstream recipe accepts the real MUSA device throughout construction and has independently passed recovery without this wrapper.",
    ),
)
