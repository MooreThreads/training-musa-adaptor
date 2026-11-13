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

from ..._engine import AttrPatch
from ...backends.bridge import replacement


def ModelProviderMixin_provide_distributed_model(
    self,
    ddp_config=None,
    model_type=None,
    overlap_param_gather_with_optimizer_step=False,
    fp16=None,
    bf16=None,
    use_megatron_fsdp=False,
    use_torch_fsdp2=False,
    wrap_with_ddp=True,
    data_parallel_random_init=False,
    use_cpu_initialization=False,
    init_model_with_meta_device=None,
    pre_wrap_hook=None,
    post_wrap_hook=None,
    mixed_precision_wrapper=None,
    pg_collection=None,
    *,
    use_layer_wise_distributed_optimizer=False,
    use_layer_wise_param_layout=False,
):
    """Instantiate and wrap the model for distributed training.

    This method retrieves the model from `provide` and sets up the distributed
    environment, including data-parallel and model-parallel configurations.
    It's the primary entry point for creating a model that's ready for use
    in the Megatron ecosystem.

    Args:
        ddp_config: Configuration for distributed data parallel.
        model_type: Type of model (encoder, decoder, or both).
        overlap_param_gather_with_optimizer_step: Whether to overlap param gathering.
        fp16: Override FP16 setting.
        bf16: Override BF16 setting.
        use_megatron_fsdp: Use Megatron's Fully Sharded Data Parallel
        use_torch_fsdp2: Use PyTorch FSDP2 instead of custom DDP.
        wrap_with_ddp: Whether to wrap model with DDP.
        data_parallel_random_init: Initialize parameters randomly across data parallel ranks.
        use_cpu_initialization: Initialize model on CPU.
        init_model_with_meta_device: Initialize model on meta device.
        pre_wrap_hook: A single callable or list of callables to modify the model before it's wrapped.
            If provided, this will override all hooks registered via `register_pre_wrap_hook`.
            If a list is provided, hooks will be executed in order.
        post_wrap_hook: A single callable to modify the model after it's wrapped. If provided,
            this will override all hooks registered via `register_post_wrap_hook`.
        mixed_precision_wrapper: A module wrapper (e.g., `Float16Module`) applied when fp16/bf16
            is enabled. If None, no mixed precision wrapper is applied.
        pg_collection: Optional pre-initialized ProcessGroupCollection. If provided, skips
            model parallel initialization and uses the provided collection directly.
            This is used when `use_decentralized_pg=True` in the distributed config.

    Returns:
        A list containing the wrapped model instance.
    """
    from megatron.bridge.models.model_provider import (
        MegatronModule,
        ProcessGroupCollection,
        get_local_rank_preinit,
        get_model,
        os,
        parallel_state,
        torch,
        warnings,
    )

    warnings.warn(
        "ModelProviderMixin-based model configuration is deprecated. Migrate to ModelConfig + ModelBuilder.",
        DeprecationWarning,
        stacklevel=2,
    )
    if wrap_with_ddp and (not ddp_config):
        raise ValueError("ddp_config is required when wrap_with_ddp is True")
    if not torch.distributed.is_initialized():
        os.environ["RANK"] = os.environ.get("RANK", "0")
        os.environ["WORLD_SIZE"] = os.environ.get("WORLD_SIZE", "1")
        os.environ["MASTER_ADDR"] = os.environ.get("MASTER_ADDR", "localhost")
        os.environ["MASTER_PORT"] = os.environ.get("MASTER_PORT", "12355")
        torch.cuda.set_device(get_local_rank_preinit())
        torch.distributed.init_process_group("nccl")
    if pg_collection is None:
        if not parallel_state.is_initialized():
            print("Model parallel not initialized, initializing...")
            self.initialize_model_parallel(seed=0)
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    self._pg_collection = pg_collection
    if isinstance(pre_wrap_hook, list):

        def composed_pre_wrap_hook(model: list[MegatronModule]) -> list[MegatronModule]:
            for hook in pre_wrap_hook:
                model = hook(model)
            return model

        final_pre_wrap_hook = composed_pre_wrap_hook
    else:
        final_pre_wrap_hook = pre_wrap_hook or self.pre_wrap_hook
    final_post_wrap_hook = post_wrap_hook or self.post_wrap_hook
    model = get_model(
        self,
        ddp_config=ddp_config,
        model_type=model_type,
        overlap_param_gather_with_optimizer_step=overlap_param_gather_with_optimizer_step,
        fp16=fp16,
        bf16=bf16,
        use_megatron_fsdp=use_megatron_fsdp,
        use_torch_fsdp2=use_torch_fsdp2,
        wrap_with_ddp=wrap_with_ddp,
        data_parallel_random_init=data_parallel_random_init,
        use_cpu_initialization=use_cpu_initialization,
        init_model_with_meta_device=init_model_with_meta_device,
        pre_wrap_hook=final_pre_wrap_hook,
        mixed_precision_wrapper=mixed_precision_wrapper,
        pg_collection=pg_collection,
        use_layer_wise_distributed_optimizer=use_layer_wise_distributed_optimizer,
        use_layer_wise_param_layout=use_layer_wise_param_layout,
    )
    if final_post_wrap_hook:
        _model = final_post_wrap_hook(model)
        if _model is not None:
            model = _model
    return model


def get_model(
    model_provider,
    ddp_config,
    model_type=None,
    overlap_param_gather_with_optimizer_step=False,
    fp16=None,
    bf16=None,
    use_megatron_fsdp=False,
    use_torch_fsdp2=False,
    wrap_with_ddp=True,
    data_parallel_random_init=False,
    use_cpu_initialization=False,
    init_model_with_meta_device=None,
    pre_wrap_hook=None,
    mixed_precision_wrapper=None,
    *,
    pg_collection,
    use_layer_wise_distributed_optimizer=False,
    use_layer_wise_param_layout=False,
):
    """Create and configure a model for distributed training.

    This function handles the complete model creation pipeline including:
    - Model instantiation with proper pipeline parallel configuration
    - GPU memory allocation
    - Mixed precision (FP16/BF16) wrapping
    - Float8 tensor correction
    - Distributed Data Parallel (DDP) wrapping

    Args:
        model_provider: ModelProviderMixin instance that creates the model.
            Uses the provide() method with optional pre_process(bool), post_process(bool),
            vp_stage(int) arguments for pipeline parallelism
        ddp_config: Configuration for distributed data parallel training
        model_type: Type of model (encoder, decoder)
        overlap_param_gather_with_optimizer_step: Whether to overlap parameter
            gathering with optimizer step for performance optimization
        fp16: Enable FP16 mixed precision training. If None, uses model config
        bf16: Enable BF16 mixed precision training. If None, uses model config
        use_megatron_fsdp: Use Megatron's Fully Sharded Data Parallel
        use_torch_fsdp2: Use PyTorch's Fully Sharded Data Parallel v2
        wrap_with_ddp: Whether to wrap the model with DDP
        data_parallel_random_init: Whether to use random initialization for
            data parallel ranks (vs broadcasting from rank 0)
        use_cpu_initialization: Whether to initialize model on CPU to save GPU memory
        init_model_with_meta_device: Whether to initialize the model on the meta device
        pre_wrap_hook: A callable or list of callables that takes a list of `MegatronModule`
            and returns a modified list, or `None` to clear the hook. If a list is provided,
            hooks will be executed in order.
        mixed_precision_wrapper: Wrapper class/function applied when fp16/bf16 is enabled. Defaults
            to Megatron-Core's `Float16Module`. If None, the wrapper is not applied.
        use_layer_wise_distributed_optimizer: Build DDP layouts for layer-wise optimizer state.
        use_layer_wise_param_layout: Use shard-aligned DDP buffers for LayerWise optimizers.
            False retains compact DDP buffers and variable-size parameter synchronization.

    Returns:
        list[MegatronModule]: List of model modules. Contains multiple modules
            when using virtual pipeline parallelism, otherwise a single module
    """
    import dataclasses

    from megatron.bridge.models.model_provider import (
        _apply_mixed_precision_wrapper,
        _create_model,
        _print_num_params,
        correct_amax_history_if_needed,
        get_model_config,
        tensor_parallel,
        torch,
    )

    if fp16 is True and bf16 is True:
        raise ValueError("Only one of fp16 and bf16 can be enabled.")
    if fp16 is not None:
        model_provider.fp16 = fp16
    if bf16 is not None:
        model_provider.bf16 = bf16
    if fp16 is True and bf16 is None:
        model_provider.bf16 = False
    elif bf16 is True and fp16 is None:
        model_provider.fp16 = False
    if fp16 is not None or bf16 is not None:
        if model_provider.fp16:
            selected_dtype = torch.float16
        elif model_provider.bf16:
            selected_dtype = torch.bfloat16
        else:
            selected_dtype = torch.float32
        for field_name in ("params_dtype", "pipeline_dtype", "autocast_dtype"):
            if hasattr(model_provider, field_name):
                setattr(model_provider, field_name, selected_dtype)
    model_provider.use_cpu_initialization = (
        use_cpu_initialization if use_cpu_initialization else False
    )
    if init_model_with_meta_device:
        model_provider.init_model_with_meta_device = True
        with torch.device("meta"):
            model = _create_model(
                model_provider, model_type, pg_collection=pg_collection
            )
    else:
        model = _create_model(model_provider, model_type, pg_collection=pg_collection)
    if pre_wrap_hook:
        if isinstance(pre_wrap_hook, list):
            for hook in pre_wrap_hook:
                if not callable(hook):
                    raise RuntimeError(
                        "All elements in pre_wrap_hook list must be callable"
                    )
                _model = hook(model)
                if _model is not None:
                    model = _model
        else:
            if not callable(pre_wrap_hook):
                raise RuntimeError(
                    "pre_wrap_hook must be a callable or a list of callables"
                )
            _model = pre_wrap_hook(model)
            if _model is not None:
                model = _model
    for model_module in model:
        for param in model_module.parameters():
            tensor_parallel.set_defaults_if_not_set_tensor_model_parallel_attributes(
                param
            )
    _print_num_params(model, pg_collection=pg_collection)
    model_config = get_model_config(model[0])
    if (
        not use_torch_fsdp2
        and (not model_config.use_cpu_initialization)
        and (not model_config.init_model_with_meta_device)
    ):
        for model_module in model:
            model_module.cuda(torch.cuda.current_device())
    if (model_config.fp16 or model_config.bf16) and mixed_precision_wrapper is not None:
        model = _apply_mixed_precision_wrapper(
            model, model_config, mixed_precision_wrapper
        )
    if correct_amax_history_if_needed is not None:
        correct_amax_history_if_needed(model)
    if wrap_with_ddp:
        effective_ddp_config = ddp_config
        if (
            use_layer_wise_distributed_optimizer
            and (not use_megatron_fsdp)
            and (not use_torch_fsdp2)
        ):
            effective_ddp_config = dataclasses.replace(
                ddp_config, use_distributed_optimizer=use_layer_wise_param_layout
            )
        model = _ddp_wrap_with_layer_wise(
            model,
            data_parallel_random_init,
            effective_ddp_config,
            overlap_param_gather_with_optimizer_step,
            use_megatron_fsdp=use_megatron_fsdp,
            use_torch_fsdp2=use_torch_fsdp2,
            pg_collection=pg_collection,
            use_layer_wise_distributed_optimizer=use_layer_wise_distributed_optimizer,
            use_layer_wise_param_layout=use_layer_wise_param_layout,
        )
    return model


def _ddp_wrap_supports_layer_wise():
    """Return whether the installed Megatron-Core ``_ddp_wrap`` takes layer-wise flags.

    Upstream added ``use_layer_wise_distributed_optimizer`` /
    ``use_layer_wise_param_layout`` to the ModelBuilder DDP path in
    Megatron-LM #6286. Older Megatron-LM checkouts (including the MUSA fork
    pinned here) still call ``DistributedOptimizer.compute_full_param_layout``
    unconditionally, so Bridge has to emulate the shard-aligned layout itself.
    """
    import inspect

    from megatron.bridge.models.model_provider import _ddp_wrap

    try:
        return (
            "use_layer_wise_distributed_optimizer"
            in inspect.signature(_ddp_wrap).parameters
        )
    except (TypeError, ValueError):
        return False


def _ddp_wrap_with_layer_wise(
    model,
    data_parallel_random_init,
    ddp_config,
    overlap_param_gather_with_optimizer_step,
    *,
    use_megatron_fsdp,
    use_torch_fsdp2,
    pg_collection,
    use_layer_wise_distributed_optimizer,
    use_layer_wise_param_layout,
):
    """Wrap model chunks with DDP, enabling the LayerWise shard-aligned layout.

    Newer Megatron-Core forwards the layer-wise flags natively. For older
    checkouts the same effect is emulated by tagging parameters for buffer
    routing and temporarily computing the DDP layout with
    ``LayerWiseDistributedOptimizer.compute_full_param_layout``.
    """
    from megatron.bridge.models.model_provider import _ddp_wrap

    if _ddp_wrap_supports_layer_wise():
        return _ddp_wrap(
            model,
            data_parallel_random_init,
            ddp_config,
            overlap_param_gather_with_optimizer_step,
            use_megatron_fsdp=use_megatron_fsdp,
            use_torch_fsdp2=use_torch_fsdp2,
            pg_collection=pg_collection,
            use_layer_wise_distributed_optimizer=use_layer_wise_distributed_optimizer,
            use_layer_wise_param_layout=use_layer_wise_param_layout,
        )
    shard_aligned = (
        use_layer_wise_distributed_optimizer
        and use_layer_wise_param_layout
        and (not use_megatron_fsdp)
        and (not use_torch_fsdp2)
        and ddp_config.use_distributed_optimizer
    )
    if not shard_aligned:
        return _ddp_wrap(
            model,
            data_parallel_random_init,
            ddp_config,
            overlap_param_gather_with_optimizer_step,
            use_megatron_fsdp=use_megatron_fsdp,
            use_torch_fsdp2=use_torch_fsdp2,
            pg_collection=pg_collection,
        )
    import inspect

    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
    from megatron.core.optimizer.layer_wise_optimizer import (
        LayerWiseDistributedOptimizer,
        tag_params_for_buffer_routing,
    )

    tag_params_for_buffer_routing(model)
    original_compute_layout = inspect.getattr_static(
        DistributedOptimizer, "compute_full_param_layout"
    )
    DistributedOptimizer.compute_full_param_layout = staticmethod(
        LayerWiseDistributedOptimizer.compute_full_param_layout
    )
    try:
        return _ddp_wrap(
            model,
            data_parallel_random_init,
            ddp_config,
            overlap_param_gather_with_optimizer_step,
            use_megatron_fsdp=use_megatron_fsdp,
            use_torch_fsdp2=use_torch_fsdp2,
            pg_collection=pg_collection,
        )
    finally:
        DistributedOptimizer.compute_full_param_layout = original_compute_layout


PATCHES = (
    AttrPatch(
        id="megatron.bridge.muon.model_provider.model-provider.provide-distributed-model",
        target="megatron.bridge.models.model_provider:ModelProviderMixin.provide_distributed_model",
        requires=("megatron.bridge.muon.model_provider.get-model",),
        replace=replacement(
            ModelProviderMixin_provide_distributed_model,
            "8d19c3b9f6aca8d636382274e64a038c12eb3a10588b5dedf16c145969ac5485",
            "megatron.bridge.muon.model_provider.model-provider.provide-distributed-model",
        ),
        version_gates=("megatron-bridge >=0.6.2,<0.6.3",),
        rationale="Propagate layer-wise flags through model construction and select compact or shard-aligned DDP buffers.",
        strategy="Replace only the reviewed function; resolve upstream dependencies at call time. Reject source drift.",
        upstream="NVIDIA-NeMo/Megatron-Bridge c0e164ed2 -> e89277e13; docs/BRIDGE_MUON.md",
        remove_when="Remove when upstream implements the supplied patch behavior.",
    ),
    AttrPatch(
        id="megatron.bridge.muon.model_provider.get-model",
        target="megatron.bridge.models.model_provider:get_model",
        replace=replacement(
            get_model,
            "c462082c88cc4d165ee123580ebca387897795012ad207194e6bfd8d6aadf1c1",
            "megatron.bridge.muon.model_provider.get-model",
        ),
        version_gates=("megatron-bridge >=0.6.2,<0.6.3",),
        rationale="Propagate layer-wise flags through model construction and select compact or shard-aligned DDP buffers.",
        strategy="Replace only the reviewed function; resolve upstream dependencies at call time. Reject source drift.",
        upstream="NVIDIA-NeMo/Megatron-Bridge c0e164ed2 -> e89277e13; docs/BRIDGE_MUON.md",
        remove_when="Remove when upstream implements the supplied patch behavior.",
    ),
)
