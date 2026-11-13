# Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Reviewed function ports from Bridge e89277e13; see docs/BRIDGE_MUON.md."""

from __future__ import annotations

from contextlib import contextmanager

from ..._engine import AttrPatch
from ...backends.bridge import replacement


def setup_optimizer(
    optimizer_config,
    scheduler_config,
    model,
    use_gloo_process_groups=False,
    pg_collection=None,
    optimizer_config_override_provider=None,
):
    """Set up the optimizer and scheduler.

    Args:
        optimizer_config: Configuration for the optimizer
        scheduler_config: Configuration for the scheduler
        model: The model to optimize
        use_gloo_process_groups: Whether to use Gloo process groups
        pg_collection: Optional process group collection for distributed training

    Returns:
        tuple containing the optimizer and scheduler
    """
    from megatron.bridge.training.optim import (
        G_LOGGER,
        OptimizerConfigOverrideProvider,
        OptimizerConfigOverrideProviderContext,
        _get_scheduler,
        get_megatron_optimizer,
        get_model_config,
        get_mup_config_overrides,
    )

    from ...ops.bridge_optimizer import normalize_optimizer_config

    if not hasattr(optimizer_config, "provide"):
        normalize_optimizer_config(optimizer_config)
    if optimizer_config_override_provider is None:
        optimizer_config_override_provider = OptimizerConfigOverrideProvider()
    config_overrides = optimizer_config_override_provider.build_config_overrides(
        OptimizerConfigOverrideProviderContext(
            scheduler_config, optimizer_config, model
        )
    )
    model_chunks = model if isinstance(model, list) else [model]
    model_config = get_model_config(model_chunks[0])
    if getattr(model_config, "use_mup", False):
        mup_overrides = get_mup_config_overrides(
            config=optimizer_config,
            mup_width_mult=model_config.mup_width_mult,
            optimizer_type=optimizer_config.optimizer,
        )
        if mup_overrides:
            config_overrides = {**(config_overrides or {}), **mup_overrides}
            G_LOGGER.info(
                f"μP enabled (width_mult={model_config.mup_width_mult:.4g}): applied {len(mup_overrides)} optimizer param-group override(s)."
            )
    if hasattr(optimizer_config, "provide"):
        optimizer = optimizer_config.provide(
            model_chunks=model,
            config_overrides=config_overrides,
            use_gloo_process_groups=use_gloo_process_groups,
            pg_collection=pg_collection,
        )
    else:
        optimizer = get_megatron_optimizer(
            config=optimizer_config,
            model_chunks=model,
            config_overrides=config_overrides,
            use_gloo_process_groups=use_gloo_process_groups,
            pg_collection=pg_collection,
        )
    scheduler = _get_scheduler(optimizer_config, scheduler_config, optimizer)
    return (optimizer, scheduler)


def _optimizer_state_is_fp32_adam(state_dict):
    """Return whether a state dict contains only FP32 Adam moment tensors.

    Transformer Engine keeps a per-parameter ``step`` counter next to the two
    moments. It is allowed but not required here because Megatron-Core may move
    the step to a shared entry before the optimizer sees the state dict.
    """
    from megatron.bridge.training.optim import Mapping, torch

    states = state_dict.get("state")
    if not isinstance(states, Mapping) or not states:
        return False
    required_state_names = {"exp_avg", "exp_avg_sq"}
    allowed_state_names = required_state_names | {"step"}
    for state in states.values():
        if not isinstance(state, Mapping):
            return False
        if not required_state_names.issubset(state) or not set(state).issubset(
            allowed_state_names
        ):
            return False
        if any(
            not isinstance(value, torch.Tensor) or value.dtype != torch.float32
            for (name, value) in state.items()
            if name in required_state_names
        ):
            return False
    return True


def _iter_mixed_precision_fused_adam_wrappers(optimizer):
    """Yield ``(wrapper, inner_optimizer)`` pairs that may wrap TE FusedAdam.

    Covers both Megatron-Core's ordinary distributed optimizer and its mixed
    precision wrapper (used for bf16/fp16 training, including the layer-wise
    optimizer), walking nested chained-optimizer trees.
    """
    children = getattr(optimizer, "chained_optimizers", None)
    if children:
        for child in children:
            yield from _iter_mixed_precision_fused_adam_wrappers(child)
        return
    if getattr(optimizer, "is_stub_optimizer", False):
        return
    if not (
        hasattr(optimizer, "shard_fp32_from_float16_groups")
        or hasattr(optimizer, "fp32_from_float16_groups")
    ):
        return
    inner = getattr(optimizer, "optimizer", None)
    if inner is not None:
        yield (optimizer, inner)


@contextmanager
def memory_efficient_fp32_optimizer_state_loading(optimizer):
    """Avoid redundant TE FusedAdam state copies during checkpoint loading.

    Megatron-Core's distributed optimizer creates FP32 Adam moment tensors as
    its loading scaffold. Transformer Engine's loader replaces those tensors
    with another FP32 copy even though no conversion is needed. This context
    temporarily uses PyTorch's base loader only for compatible standard
    distributed FusedAdam instances, allowing them to adopt the scaffold
    tensors directly.

    Args:
        optimizer: Optimizer participating in checkpoint loading.

    Yields:
        Number of compatible FusedAdam instances using the base loader.
    """
    from megatron.bridge.training.optim import (
        G_LOGGER,
        Callable,
        Mapping,
        MethodType,
        _get_te_fused_adam_class,
        _optimizer_state_is_fp32_adam,
        torch,
    )

    if optimizer is None:
        yield 0
        return
    fused_adam_class = _get_te_fused_adam_class()
    if fused_adam_class is None:
        yield 0
        return
    missing_method = object()
    patched: list[tuple[torch.optim.Optimizer, object]] = []
    try:
        for wrapper, inner in _iter_mixed_precision_fused_adam_wrappers(optimizer):
            if getattr(wrapper, "is_stub_optimizer", False):
                continue
            if getattr(
                getattr(wrapper, "ddp_config", None), "use_megatron_fsdp", False
            ):
                continue
            config = getattr(wrapper, "config", None)
            if getattr(config, "use_precision_aware_optimizer", False):
                continue
            if getattr(config, "optimizer_cpu_offload", False):
                continue
            if not isinstance(inner, fused_adam_class):
                continue
            if getattr(inner, "store_param_remainders", False):
                continue
            state_dtype_map = getattr(inner, "name_to_dtype_map", None)
            if isinstance(state_dtype_map, Mapping) and any(
                state_dtype_map.get(name) is not torch.float32
                for name in ("exp_avg", "exp_avg_sq")
            ):
                continue
            params = [
                param
                for group in getattr(inner, "param_groups", ())
                for param in group["params"]
            ]
            if not params or any(param.dtype != torch.float32 for param in params):
                continue
            original_load_state_dict: Callable[[dict[str, object]], None] = (
                inner.load_state_dict
            )

            def _load_state_dict_without_fp32_reallocation(
                fused_adam: torch.optim.Optimizer,
                state_dict: dict[str, object],
                *,
                _fallback: Callable[
                    [dict[str, object]], None
                ] = original_load_state_dict,
            ) -> None:
                if not _optimizer_state_is_fp32_adam(state_dict):
                    _fallback(state_dict)
                    return
                torch.optim.Optimizer.load_state_dict(fused_adam, state_dict)

            previous_instance_method = inner.__dict__.get(
                "load_state_dict", missing_method
            )
            inner.load_state_dict = MethodType(
                _load_state_dict_without_fp32_reallocation, inner
            )
            patched.append((inner, previous_instance_method))
        if patched:
            G_LOGGER.info(
                "Enabled memory-efficient FP32 checkpoint-state loading for %d Transformer Engine FusedAdam optimizer(s).",
                len(patched),
            )
        yield len(patched)
    finally:
        for inner, previous_instance_method in patched:
            if previous_instance_method is missing_method:
                delattr(inner, "load_state_dict")
            else:
                inner.load_state_dict = previous_instance_method
        if patched:
            torch.cuda.empty_cache()


PATCHES = (
    AttrPatch(
        id="megatron.bridge.muon.optim.setup-optimizer",
        target="megatron.bridge.training.optim:setup_optimizer",
        replace=replacement(
            setup_optimizer,
            "4e5e4226b06f583a73e0e817bd935b94d891c3660cf43941584ef14d46c39f88",
            "megatron.bridge.muon.optim.setup-optimizer",
        ),
        version_gates=("megatron-bridge >=0.6.2,<0.6.3",),
        rationale="Use the unified emerging optimizer factory and cover mixed-precision FP32 Adam state loading.",
        strategy="Replace only the reviewed function; resolve upstream dependencies at call time. Reject source drift.",
        upstream="NVIDIA-NeMo/Megatron-Bridge c0e164ed2 -> e89277e13; docs/BRIDGE_MUON.md",
        remove_when="Remove when upstream implements the supplied patch behavior.",
    ),
    AttrPatch(
        id="megatron.bridge.muon.optim.optimizer-state-is-fp32-adam",
        target="megatron.bridge.training.optim:_optimizer_state_is_fp32_adam",
        replace=replacement(
            _optimizer_state_is_fp32_adam,
            "58448cf8b58ff2ea4747a5688a0c8ad5233ec25a5093e668bca87b06c329f620",
            "megatron.bridge.muon.optim.optimizer-state-is-fp32-adam",
        ),
        version_gates=("megatron-bridge >=0.6.2,<0.6.3",),
        rationale="Use the unified emerging optimizer factory and cover mixed-precision FP32 Adam state loading.",
        strategy="Replace only the reviewed function; resolve upstream dependencies at call time. Reject source drift.",
        upstream="NVIDIA-NeMo/Megatron-Bridge c0e164ed2 -> e89277e13; docs/BRIDGE_MUON.md",
        remove_when="Remove when upstream implements the supplied patch behavior.",
    ),
    AttrPatch(
        id="megatron.bridge.muon.optim.memory-efficient-fp32-optimizer-state-loading",
        target="megatron.bridge.training.optim:memory_efficient_fp32_optimizer_state_loading",
        requires=("megatron.bridge.muon.optim.optimizer-state-is-fp32-adam",),
        replace=replacement(
            memory_efficient_fp32_optimizer_state_loading,
            "2b3edea509d906288a42e9f30cd747cbbebc9bb15cce22c514374d8d53d81de6",
            "megatron.bridge.muon.optim.memory-efficient-fp32-optimizer-state-loading",
        ),
        version_gates=("megatron-bridge >=0.6.2,<0.6.3",),
        rationale="Use the unified emerging optimizer factory and cover mixed-precision FP32 Adam state loading.",
        strategy="Replace only the reviewed function; resolve upstream dependencies at call time. Reject source drift.",
        upstream="NVIDIA-NeMo/Megatron-Bridge c0e164ed2 -> e89277e13; docs/BRIDGE_MUON.md",
        remove_when="Remove when upstream implements the supplied patch behavior.",
    ),
)
