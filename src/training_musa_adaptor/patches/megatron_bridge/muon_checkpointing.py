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


def save_checkpoint(
    state,
    model,
    optimizer,
    opt_param_scheduler,
    num_floating_point_operations_so_far,
    checkpointing_context=None,
    pipeline_rank=None,
    tensor_rank=None,
    non_persistent_ckpt=False,
    train_data_iterator=None,
    preprocess_common_state_dict_fn=None,
    prebuilt_state_dict=None,
    pg_collection=None,
    callback_manager=None,
    module_name=None,
):
    """Save a model checkpoint.

    Handles saving the model state, optimizer state, scheduler state, RNG state,
    and other metadata based on the configuration and checkpoint type (global or local).
    Supports synchronous and asynchronous saving.

    Args:
        state: The GlobalState object.
        model: The model module(s) to save.
        optimizer: The optimizer instance.
        opt_param_scheduler: The optimizer parameter scheduler instance.
        num_floating_point_operations_so_far: Total FLOPs computed so far.
        checkpointing_context: Dictionary to store context across saves (e.g., strategies).
        pipeline_rank: Pipeline parallel rank (defaults to current rank).
        tensor_rank: Tensor parallel rank (defaults to current rank).
        non_persistent_ckpt: If True, saves as a non-persistent checkpoint.
        train_data_iterator: The training data iterator (for saving state if supported).
        preprocess_common_state_dict_fn: Optional function to preprocess the common state dict
                                         before consistency checks in distributed checkpointing.
        prebuilt_state_dict: Optional pre-built state dict. When provided, skips state dict
                            generation and uses this directly. Used for low-memory save mode
                            where factories are expanded and model deleted before save.
        pg_collection: Optional ProcessGroupCollection. When provided, uses this instead of
                      extracting from model. Required when model is empty (e.g., low-memory save).
        module_name: Optional MegatronMIMO module name for per-module RNG state namespacing.
                    When set, RNG ShardedObject keys are namespaced to avoid collisions
                    across modules with identical (pp_rank, tp_rank) coordinates.
    """
    from megatron.bridge.training.checkpointing import (
        _NON_PERSISTENT_CKPT_SUBDIR,
        DATALOADER_STATE_SUBDIR,
        HAVE_NVRX,
        TRACKER_PREFIX,
        CallbackContext,
        CheckpointType,
        FullyParallelSaveStrategyWrapper,
        LayerWiseDistributedOptimizer,
        MultiStorageClientFeature,
        TorchDistSaveShardedStrategy,
        _build_sharded_state_dict_metadata,
        _clean_metadata_for_serialization,
        _get_model_glu_interleave_sizes,
        _hf_weights_dir,
        _process_state_dict_for_model_glu_interleaving,
        _save_hf_weights,
        append_to_progress_log,
        apply_peft_adapter_filter_to_state_dict,
        cleanup_old_non_persistent_checkpoint,
        comet_utils,
        dist_checkpointing,
        ensure_directory_exists,
        fault_tolerance,
        generate_state_dict,
        get_checkpoint_name,
        get_checkpoint_run_config_filename,
        get_checkpoint_tracker_filename,
        get_checkpoint_train_state_filename,
        get_pg_collection,
        get_rank_safe,
        get_rerun_state_machine,
        get_rng_state,
        get_save_and_finalize_callbacks,
        is_empty_async_queue,
        is_last_rank,
        logger,
        maybe_save_dataloader_state,
        mlflow_utils,
        os,
        preprocess_fsdp_dtensor_state_dict,
        print_rank_0,
        save_fsdp_dtensor_checkpoint,
        save_modelopt_state,
        save_sharded_modelopt_state,
        save_tokenizer_assets,
        schedule_async_save,
        should_fire,
        shutil,
        time,
        torch,
        unwrap_model,
        wandb_utils,
    )

    train_state = state.train_state
    start_ckpt = time()
    cfg = state.cfg
    ckpt_cfg = cfg.checkpoint
    if ckpt_cfg.async_save and (not is_empty_async_queue(state)):
        print_rank_0(
            "WARNING: Starting a checkpoint save before previous has finished. Consider increasing the checkpoint interval."
        )
    fault_tolerance.on_checkpointing_start(state)
    model = unwrap_model(model)
    save_dir = ckpt_cfg.save
    is_global_non_persistent_ckpt = (
        non_persistent_ckpt and ckpt_cfg.non_persistent_ckpt_type == "global"
    )
    checkpoint_step = train_state.step
    global_non_persistent_keep_count = 0
    if is_global_non_persistent_ckpt:
        global_non_persistent_keep_count = (
            2 if ckpt_cfg.most_recent_k < 0 else max(1, ckpt_cfg.most_recent_k)
        )
    if non_persistent_ckpt and ckpt_cfg.non_persistent_ckpt_type == "local":
        ckpt_type = CheckpointType.LOCAL
        save_dir = checkpointing_context["local_checkpoint_manager"].local_ckpt_dir
    elif is_global_non_persistent_ckpt:
        ckpt_type = CheckpointType.GLOBAL
        save_dir = (
            ckpt_cfg.non_persistent_global_ckpt_dir
            if ckpt_cfg.non_persistent_global_ckpt_dir
            else os.path.join(save_dir, _NON_PERSISTENT_CKPT_SUBDIR)
        )
    elif non_persistent_ckpt:
        raise ValueError(
            f"Invalid non_persistent_ckpt_type: {ckpt_cfg.non_persistent_ckpt_type}. Must be 'local' or 'global'."
        )
    else:
        ckpt_type = CheckpointType.GLOBAL
    ckpt_format = (
        ckpt_cfg.ckpt_format if ckpt_type == CheckpointType.GLOBAL else "torch"
    )
    print_rank_0(
        f"saving checkpoint at iteration {train_state.step:7d} to {save_dir} in {ckpt_format} format"
    )
    if pg_collection is None:
        pg_collection = get_pg_collection(model)
    rng_state = get_rng_state(
        data_parallel_random_init=cfg.rng.data_parallel_random_init,
        ckpt_format=ckpt_cfg.ckpt_format,
        pg_collection=pg_collection,
        module_name=module_name,
    )
    rerun_state_machine = get_rerun_state_machine()
    rerun_state = rerun_state_machine.state_dict(
        data_iterator=train_data_iterator, ckpt_format=ckpt_cfg.ckpt_format
    )
    checkpoint_name = get_checkpoint_name(save_dir, train_state.step, release=False)
    dataloader_save_path = getattr(cfg.dataset, "dataloader_save", None)
    if (
        dataloader_save_path is None
        and ckpt_cfg.save
        and hasattr(getattr(train_data_iterator, "iterable", None), "save_state")
    ):
        dataloader_save_path = os.path.join(ckpt_cfg.save, DATALOADER_STATE_SUBDIR)
    maybe_save_dataloader_state(
        model,
        train_data_iterator,
        train_state.step,
        dataloader_save_path,
        pg_collection=pg_collection,
    )
    if isinstance(optimizer, LayerWiseDistributedOptimizer) and ckpt_format == "torch":
        dp_rank = pg_collection.dp.rank()
        optim_checkpoint_name = os.path.join(
            save_dir, f"layer_wise_optimizer_{dp_rank}.pt"
        )
        ensure_directory_exists(optim_checkpoint_name)
        if not optimizer.is_stub_optimizer:
            optimizer.save_state_dict_to_file(optim_checkpoint_name)
    async_save_request = None
    if ckpt_cfg.async_save:
        if ckpt_type == CheckpointType.GLOBAL and ckpt_cfg.ckpt_format not in [
            "torch_dist",
            "fsdp_dtensor",
        ]:
            raise NotImplementedError(
                f"Async checkpoint save not implemented for {ckpt_cfg.ckpt_format} distributed checkpoint format"
            )
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    use_distributed_optimizer = _uses_distributed_optimizer(cfg.optimizer, optimizer)
    sharded_sd_metadata = _build_sharded_state_dict_metadata(
        use_distributed_optimizer, ckpt_cfg
    )
    sharded_sd_metadata["dp_cp_group"] = pg_collection.dp_cp
    if use_distributed_optimizer:
        print_rank_0(
            f"Storing distributed optimizer sharded state of type {sharded_sd_metadata['distrib_optim_sharding_type']}"
        )
    if prebuilt_state_dict is not None:
        state_dict = prebuilt_state_dict
        print_rank_0("Using pre-built state dict (low-memory save mode)")
    else:
        state_dict = generate_state_dict(
            ckpt_cfg,
            model,
            optimizer,
            opt_param_scheduler,
            rng_state,
            iteration=train_state.step,
            optim_sd_kwargs=dict(metadata=sharded_sd_metadata),
            model_sd_kwargs=dict(metadata=sharded_sd_metadata),
            rerun_state=rerun_state,
            pg_collection=pg_collection,
        )
    routed_interleave_size, shared_interleave_size = _get_model_glu_interleave_sizes(
        model, cfg
    )
    if routed_interleave_size is not None:
        print_rank_0(
            f"[GLU Interleaving] De-interleaving routed/dense GLU weights on save: model has interleaved weights (size={routed_interleave_size}), converting to contiguous format for checkpoint"
        )
    if shared_interleave_size is not None:
        print_rank_0(
            f"[GLU Interleaving] De-interleaving shared expert GLU weights on save: model has interleaved weights (size={shared_interleave_size}), converting to contiguous format for checkpoint"
        )
    if routed_interleave_size is not None or shared_interleave_size is not None:
        use_megatron_fsdp = cfg.ddp is not None and cfg.ddp.use_megatron_fsdp
        model_keys = (
            ["model"]
            if "model" in state_dict
            else sorted(
                key
                for key in state_dict
                if key.startswith("model") and key.removeprefix("model").isdigit()
            )
        )
        for model_key in model_keys:
            state_dict[model_key] = _process_state_dict_for_model_glu_interleaving(
                state_dict[model_key],
                routed_interleave_size,
                shared_interleave_size,
                interleave=False,
                use_megatron_fsdp=use_megatron_fsdp,
            )
    if cfg.peft is not None:
        state_dict = apply_peft_adapter_filter_to_state_dict(state_dict, cfg.peft)
    is_hf_save = (
        ckpt_type == CheckpointType.GLOBAL
        and ckpt_cfg.also_save_hf_checkpoint
        and bool(model)
    )
    pending_hf_save_dir = _hf_weights_dir(checkpoint_name) if is_hf_save else None
    dist_save_target = checkpoint_name
    if ckpt_type == CheckpointType.GLOBAL:
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            ensure_directory_exists(checkpoint_name, check_parent=False)
        if ckpt_cfg.ckpt_format == "fsdp_dtensor":
            if not model:
                raise ValueError(
                    "FSDP DTensor format requires a model, but model list is empty. This can happen with low_memory_save=True. Use ckpt_format='torch_dist' instead."
                )
            if ckpt_cfg.async_save and HAVE_NVRX:
                # These names do not exist when Bridge's optional NVRX import fails.
                from megatron.bridge.training.checkpointing import (
                    FileSystemWriterAsync,
                    save_state_dict_async_plan,
                )

                state_dict = preprocess_fsdp_dtensor_state_dict(
                    cfg, state_dict, model[0]
                )
                planner = torch.distributed.checkpoint.DefaultSavePlanner()
                coordinator_rank = 0
                fs_storage_writer = FileSystemWriterAsync(
                    checkpoint_name,
                    thread_count=ckpt_cfg.dist_ckpt_workers,
                    use_msc=MultiStorageClientFeature.is_enabled(),
                )
                save_state_dict_ret = save_state_dict_async_plan(
                    state_dict,
                    fs_storage_writer,
                    None,
                    coordinator_rank,
                    planner=planner,
                    enable_cache=ckpt_cfg.ckpt_assume_constant_structure,
                )
                async_save_request = get_save_and_finalize_callbacks(
                    fs_storage_writer, save_state_dict_ret
                )
            else:
                save_fsdp_dtensor_checkpoint(
                    checkpoint_name, state_dict, cfg=cfg, model=model[0], barrier=False
                )
        else:
            if (
                checkpointing_context is not None
                and "save_strategy" in checkpointing_context
            ):
                save_strategy = checkpointing_context["save_strategy"]
                validate_sharding_integrity = (
                    not ckpt_cfg.ckpt_assume_constant_structure
                )
            else:
                validate_sharding_integrity = True
                if ckpt_cfg.ckpt_format == "torch_dist":
                    save_strategy = TorchDistSaveShardedStrategy(
                        "torch_dist", 1, thread_count=ckpt_cfg.storage_writers_per_rank
                    )
                else:
                    save_strategy = TorchDistSaveShardedStrategy()
                if (
                    ckpt_cfg.ckpt_assume_constant_structure
                    and ckpt_cfg.ckpt_format == "torch_dist"
                ):
                    save_strategy.use_cached_ckpt_structure = (
                        ckpt_cfg.ckpt_assume_constant_structure
                    )
                    if (
                        checkpointing_context is not None
                        and "load_strategy" in checkpointing_context
                    ):
                        cached_global_metadata = getattr(
                            checkpointing_context["load_strategy"],
                            "cached_global_metadata",
                            None,
                        )
                        if cached_global_metadata is not None:
                            logger.debug(
                                "Plugging in the read metadata from the load strategy..."
                            )
                            save_strategy.cached_global_metadata = (
                                cached_global_metadata
                            )
                        else:
                            logger.debug(
                                "Failed to plug in the read metadata from the load strategy..."
                            )
                if ckpt_cfg.fully_parallel_save:
                    save_strategy = FullyParallelSaveStrategyWrapper(
                        save_strategy,
                        pg_collection.dp_cp,
                        ckpt_cfg.ckpt_assume_constant_structure,
                    )
            is_megatron_mimo = len(model) == 1 and hasattr(model[0], "mimo_config")
            if (
                is_megatron_mimo
                and ckpt_cfg.ckpt_format == "torch_dist"
                and (not ckpt_cfg.fully_parallel_save)
            ):
                validate_sharding_integrity = False
            if checkpointing_context is not None:
                checkpointing_context["save_strategy"] = save_strategy
            end_ckpt = time()
            logger.debug(
                f"rank: {rank}, takes {end_ckpt - start_ckpt} to prepare state dict for ckpt "
            )
            async_save_request = dist_checkpointing.save(
                state_dict,
                dist_save_target,
                save_strategy,
                async_sharded_save=ckpt_cfg.async_save,
                async_strategy=ckpt_cfg.async_strategy,
                validate_access_integrity=validate_sharding_integrity,
                preprocess_common_before_consistancy_check=preprocess_common_state_dict_fn,
                content_metadata=_clean_metadata_for_serialization(sharded_sd_metadata),
            )
            if model:
                if not (cfg.dist and cfg.dist.use_decentralized_pg):
                    save_sharded_modelopt_state(
                        model, checkpoint_name, (ckpt_cfg.ckpt_format, 1)
                    )
            if pending_hf_save_dir is not None and (not ckpt_cfg.async_save):
                _save_hf_weights(state, model, pending_hf_save_dir)
                pending_hf_save_dir = None
    else:
        if ckpt_type == CheckpointType.LOCAL:
            print_rank_0(
                "WARNING: Local checkpointing does not support nvidia_modelopt."
            )
        elif model:
            save_modelopt_state(model, state_dict)
        if ckpt_type == CheckpointType.LOCAL:
            try:
                from megatron.core.dist_checkpointing.tensor_aware_state_dict import (
                    MCoreTensorAwareStateDict,
                )
            except ModuleNotFoundError as exc:
                raise RuntimeError(
                    "The 'nvidia_resiliency_ext' module is required for local checkpointing but was not found. Please ensure it is installed."
                ) from exc
            state_dict["train_state_metadata"] = train_state.state_dict()
            algo = ckpt_cfg.non_persistent_local_ckpt_algo
            cached_metadata = None
            if (
                ckpt_cfg.ckpt_assume_constant_structure
                and "local_checkpoint_cache" in checkpointing_context
            ):
                cached_metadata = checkpointing_context["local_checkpoint_cache"]
            (
                state_dict_for_save,
                cacheable_metadata,
            ) = MCoreTensorAwareStateDict.from_state_dict(
                state_dict,
                algo=algo,
                cached_metadata=cached_metadata,
                parallelization_group=pg_collection.dp_cp,
            )
            async_save_request = checkpointing_context["local_checkpoint_manager"].save(
                state_dict_for_save,
                train_state.step,
                is_async=bool(ckpt_cfg.async_save),
            )
            checkpointing_context["local_checkpoint_cache"] = cacheable_metadata
    start_misc = time()
    if ckpt_type != CheckpointType.LOCAL:
        if not ckpt_cfg.async_save:
            assert async_save_request is None
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
    if get_rank_safe() == 0:
        train_state_local_filename = get_checkpoint_train_state_filename(
            checkpoint_name
        )
        train_state_global_filename = get_checkpoint_train_state_filename(
            save_dir, prefix=TRACKER_PREFIX
        )
        config_filename = get_checkpoint_run_config_filename(checkpoint_name)
        tracker_filename = get_checkpoint_tracker_filename(save_dir)
        step = train_state.step
        if ckpt_type == CheckpointType.LOCAL:

            def train_state_finalize_fn():
                print_rank_0(
                    f"  successfully saved local checkpoint from iteration {step:7d}"
                )
                if cfg.logger.log_progress and ckpt_cfg.async_save:
                    append_to_progress_log(
                        ckpt_cfg.save,
                        f"Saved async local checkpoint\tIteration: {step}",
                        barrier=False,
                    )

        else:
            train_state_dict = train_state.state_dict()

            def train_state_finalize_fn() -> None:
                train_state_dict["floating_point_operations_so_far"] = torch.tensor(
                    num_floating_point_operations_so_far, dtype=torch.float32
                )
                if MultiStorageClientFeature.is_enabled():
                    msc = MultiStorageClientFeature.import_package()
                    msc.torch.save(train_state_dict, train_state_local_filename)
                    msc.torch.save(train_state_dict, train_state_global_filename)
                    with msc.open(tracker_filename, "w") as f:
                        f.write(str(step))
                else:
                    torch.save(train_state_dict, train_state_local_filename)
                    shutil.copy(train_state_local_filename, train_state_global_filename)
                    with open(tracker_filename, "w") as f:
                        f.write(str(step))
                cfg.to_yaml(config_filename)
                if ckpt_cfg.save_tokenizer_assets:
                    tokenizer_instance = (
                        getattr(cfg.dataset, "tokenizer", None) if cfg.dataset else None
                    )
                    if tokenizer_instance is not None:
                        save_tokenizer_assets(
                            tokenizer_instance, cfg.tokenizer, checkpoint_name
                        )
                tp_rank = (
                    tensor_rank if tensor_rank is not None else pg_collection.tp.rank()
                ) + 1
                tp_world_size = pg_collection.tp.size()
                pp_rank = (
                    pipeline_rank
                    if pipeline_rank is not None
                    else pg_collection.pp.rank()
                ) + 1
                pp_world_size = pg_collection.pp.size()
                print_rank_0(
                    f"  successfully saved checkpoint from iteration {train_state_dict['step'].item():7d} to {ckpt_cfg.save} [ t {tp_rank}/{tp_world_size}, p {pp_rank}/{pp_world_size} ]"
                )
                if cfg.logger.log_progress and ckpt_cfg.async_save:
                    append_to_progress_log(
                        ckpt_cfg.save,
                        f"Saved async checkpoint\tIteration: {train_state_dict['step'].item()}",
                        barrier=False,
                    )

        if ckpt_cfg.async_save:
            assert async_save_request is not None
            async_save_request.add_finalize_fn(train_state_finalize_fn)
        else:
            train_state_finalize_fn()

    def _post_save_global_barrier() -> None:
        if torch.distributed.is_initialized():
            torch.distributed.barrier()

    if ckpt_cfg.async_save:
        assert async_save_request is not None
        async_save_request.add_finalize_fn(_post_save_global_barrier)
    else:
        _post_save_global_barrier()
    if ckpt_type != CheckpointType.LOCAL and (
        not torch.distributed.is_initialized() or is_last_rank()
    ):

        def wandb_finalize_fn() -> None:
            wandb_utils.on_save_checkpoint_success(
                checkpoint_name,
                save_dir,
                train_state.step,
                wandb_writer=state.wandb_logger,
            )

        def mlflow_finalize_fn() -> None:
            if not state.cfg.logger.mlflow_log_artifacts:
                return
            mlflow_utils.on_save_checkpoint_success(
                checkpoint_name,
                save_dir,
                train_state.step,
                mlflow_logger=state.mlflow_logger,
            )

        def comet_finalize_fn() -> None:
            comet_utils.on_save_checkpoint_success(
                checkpoint_name,
                save_dir,
                train_state.step,
                comet_logger=state.comet_logger,
            )

        if ckpt_cfg.async_save:
            assert async_save_request is not None
            async_save_request.add_finalize_fn(wandb_finalize_fn)
            async_save_request.add_finalize_fn(mlflow_finalize_fn)
            async_save_request.add_finalize_fn(comet_finalize_fn)
        else:
            wandb_finalize_fn()
            mlflow_finalize_fn()
            comet_finalize_fn()
    if should_fire(callback_manager, "on_checkpoint_save"):

        def fire_callback():
            callback_manager.fire(
                "on_checkpoint_save",
                CallbackContext(
                    state=state,
                    model=model,
                    user_state=callback_manager.user_state,
                    optimizer=optimizer,
                ),
            )

        if ckpt_cfg.async_save:
            assert async_save_request is not None
            async_save_request.add_finalize_fn(fire_callback)
        else:
            fire_callback()
    if ckpt_cfg.async_save and is_global_non_persistent_ckpt:

        def cleanup_old_non_persistent_checkpoints_finalize_fn() -> None:
            cleanup_old_non_persistent_checkpoint(
                save_dir,
                leave_ckpt_num=global_non_persistent_keep_count,
                do_async=True,
                max_iteration=checkpoint_step,
            )

        assert async_save_request is not None
        async_save_request.add_finalize_fn(
            cleanup_old_non_persistent_checkpoints_finalize_fn
        )
    if (
        ckpt_cfg.async_save
        and ckpt_cfg.most_recent_k > -1
        and (ckpt_type != CheckpointType.LOCAL)
        and (not is_global_non_persistent_ckpt)
    ):

        def cleanup_old_checkpoints_finalize_fn() -> None:
            cleanup_old_non_persistent_checkpoint(
                save_dir,
                leave_ckpt_num=ckpt_cfg.most_recent_k,
                do_async=ckpt_cfg.async_save,
            )

        assert async_save_request is not None
        async_save_request.add_finalize_fn(cleanup_old_checkpoints_finalize_fn)
    if ckpt_cfg.async_save:
        schedule_async_save(state, async_save_request)
        print_rank_0(
            f"  scheduled an async checkpoint save at iteration {train_state.step:7d} to {save_dir}"
        )
        if pending_hf_save_dir is not None:
            _save_hf_weights(state, model, pending_hf_save_dir)
    end_misc = time()
    logger.debug(f"rank: {rank}, takes {end_misc - start_misc} to finalize ckpt save ")
    fault_tolerance.on_checkpointing_end(
        global_state=state, is_async_finalization=False
    )
    if not ckpt_cfg.async_save and is_global_non_persistent_ckpt:
        cleanup_old_non_persistent_checkpoint(
            save_dir,
            leave_ckpt_num=global_non_persistent_keep_count,
            do_async=False,
            max_iteration=checkpoint_step,
        )
    if (
        not ckpt_cfg.async_save
        and ckpt_cfg.most_recent_k > -1
        and (ckpt_type != CheckpointType.LOCAL)
        and (not is_global_non_persistent_ckpt)
    ):
        cleanup_old_non_persistent_checkpoint(
            save_dir, leave_ckpt_num=ckpt_cfg.most_recent_k, do_async=False
        )
    if torch.distributed.is_initialized():
        torch.distributed.barrier()


def _load_checkpoint_from_path(
    load_dir,
    state,
    model,
    optimizer,
    opt_param_scheduler,
    strict=True,
    checkpointing_context=None,
    skip_load_to_model_and_opt=False,
    ignore_ckpt_step=False,
    pg_collection=None,
    module_name=None,
):
    """Load a checkpoint from a given path.

    Args:
        load_dir: The directory containing the checkpoint.
        state: The GlobalState object.
        model: The model module(s) to load state into.
        optimizer: The optimizer instance to load state into.
        opt_param_scheduler: The scheduler instance to load state into.
        strict: Whether to enforce strict loading (see torch.nn.Module.load_state_dict).
        checkpointing_context: Dictionary to store context across loads (e.g., strategies).
        skip_load_to_model_and_opt: If True, only loads metadata (iteration, rng) but
                                      skips loading state into model and optimizer modules.
        ignore_ckpt_step: If True, ignores the ckpt_step config and loads latest checkpoint.
                          Used when loading pretrained checkpoints in PEFT scenarios.
        pg_collection: Optional ProcessGroupCollection. When provided, uses this instead of
                      extracting from model via get_pg_collection(). Required for MegatronMIMO where
                      model-level PG extraction may not reflect rank-local topology.

    Returns:
        A tuple containing:
        - iteration: The training iteration number.
        - num_floating_point_operations_so_far: The total FLOPs computed so far.
    """
    from megatron.bridge.training.checkpointing import (
        TRACKER_PREFIX,
        CheckpointType,
        DistributedOptimizer,
        LayerWiseDistributedOptimizer,
        TrainState,
        _build_sharded_state_dict_metadata,
        _extract_megatron_lm_args_from_state_dict,
        _get_filesystem_reader,
        _get_model_glu_interleave_sizes,
        _get_train_state_from_state_dict,
        _load_base_checkpoint,
        _load_hf_pretrained_checkpoint,
        _load_model_state_dict,
        _process_state_dict_for_model_glu_interleaving,
        apply_peft_adapter_filter_to_state_dict,
        comet_utils,
        contextlib,
        dist_checkpointing,
        fault_tolerance,
        file_exists,
        generate_state_dict,
        get_checkpoint_name,
        get_checkpoint_run_config_filename,
        get_checkpoint_tracker_filename,
        get_checkpoint_train_state_filename,
        get_checkpoint_version,
        get_pg_collection,
        get_rerun_state_machine,
        get_rng_state,
        is_checkpoint_iteration_directory,
        is_hf_checkpoint_dir,
        is_last_rank,
        mlflow_utils,
        np,
        os,
        print_rank_0,
        random,
        read_metadata,
        read_run_config,
        read_train_state,
        set_checkpoint_version,
        sys,
        tensor_parallel,
        torch,
        unwrap_model,
        update_num_microbatches,
        wandb_utils,
    )

    cfg = state.cfg
    model = unwrap_model(model)
    pg_collection = pg_collection or get_pg_collection(model)
    ckpt_format = cfg.checkpoint.ckpt_format
    use_distributed_optimizer = _uses_distributed_optimizer(cfg.optimizer, optimizer)
    if is_hf_checkpoint_dir(load_dir):
        if load_dir == cfg.checkpoint.load:
            raise ValueError(
                "checkpoint.load does not support HuggingFace-format directories. Use checkpoint.load with a native Megatron checkpoint for resume training, or use checkpoint.pretrained_checkpoint for full-model HuggingFace initialization."
            )
        print_rank_0(f" loading HuggingFace-format checkpoint from {load_dir}")
        return _load_hf_pretrained_checkpoint(
            load_dir,
            state,
            model,
            optimizer,
            skip_load_to_model_and_opt=skip_load_to_model_and_opt,
        )
    if ckpt_format == "torch_dist":
        state_dict, checkpoint_name, release, ckpt_type = _load_base_checkpoint(
            load_dir,
            cfg.checkpoint,
            rank0=True,
            checkpointing_context=checkpointing_context,
            ignore_ckpt_step=ignore_ckpt_step,
            cfg=cfg,
            is_megatron_mimo=False,
            pg_collection=pg_collection,
        )
    load_kwargs = {}
    ignore_rng_state = False
    ignore_rerun_state = True
    run_config = None
    if ckpt_format == "torch_dist":
        if state_dict is None:
            return (0, 0)
        if ckpt_type == CheckpointType.LOCAL:
            run_config = {
                "model": {
                    "tensor_model_parallel_size": cfg.model.tensor_model_parallel_size,
                    "pipeline_model_parallel_size": cfg.model.pipeline_model_parallel_size,
                    "encoder_tensor_model_parallel_size": getattr(
                        cfg.model, "encoder_tensor_model_parallel_size", 0
                    ),
                    "encoder_pipeline_model_parallel_size": getattr(
                        cfg.model, "encoder_pipeline_model_parallel_size", 0
                    ),
                },
                "checkpoint": {
                    "save_optim": cfg.checkpoint.save_optim,
                    "save_rng": cfg.checkpoint.save_rng,
                    "fully_parallel_save": cfg.checkpoint.fully_parallel_save,
                },
            }
        else:
            run_config_filename = get_checkpoint_run_config_filename(checkpoint_name)
            if file_exists(run_config_filename):
                run_config = read_run_config(run_config_filename)
            else:
                print_rank_0(
                    "run_config.yaml not found, extracting config from legacy Megatron-LM checkpoint"
                )
                run_config = _extract_megatron_lm_args_from_state_dict(state_dict)
        _is_megatron_mimo = "megatron_mimo_parallelism_config" in run_config.get(
            "model", {}
        ) or hasattr(cfg.model, "megatron_mimo_parallelism_config")
        if _is_megatron_mimo:
            tp_pp_match = True
            mismatch_msg = ""
        else:
            ckpt_tp_pp = (
                run_config["model"]["tensor_model_parallel_size"],
                run_config["model"]["pipeline_model_parallel_size"],
            )
            run_tp_pp = (
                cfg.model.tensor_model_parallel_size,
                cfg.model.pipeline_model_parallel_size,
            )
            tp_pp_match = ckpt_tp_pp == run_tp_pp
            mismatch_msg = f"(TP, PP) mismatch after resume ({run_tp_pp} vs {ckpt_tp_pp} from checkpoint)"
        if (
            tp_pp_match
            and (not release)
            and (not cfg.checkpoint.finetune)
            and cfg.checkpoint.load_rng
            and run_config["checkpoint"]["save_rng"]
        ):
            gen_sd_rng_state = get_rng_state(
                cfg.rng.data_parallel_random_init,
                ckpt_format,
                pg_collection=pg_collection,
                module_name=module_name,
            )
        else:
            ignore_rng_state = True
            gen_sd_rng_state = None
            if not tp_pp_match:
                print_rank_0(f"{mismatch_msg}: RNG state will be ignored")
        if ckpt_type == CheckpointType.LOCAL:
            sharded_sd_metadata = _build_sharded_state_dict_metadata(
                use_distributed_optimizer, cfg.checkpoint
            )
        else:
            sharded_sd_metadata = dist_checkpointing.load_content_metadata(
                preloaded_state_dict=state_dict
            )
        print_rank_0(
            f"sharded_state_dict metadata loaded from the checkpoint: {sharded_sd_metadata}"
        )
        if (
            not release
            and (not cfg.checkpoint.finetune)
            and cfg.checkpoint.load_optim
            and run_config["checkpoint"]["save_optim"]
        ):
            gen_sd_optim = optimizer
            gen_sd_opt_param_scheduler = opt_param_scheduler
            if use_distributed_optimizer:
                if sharded_sd_metadata is None:
                    sharded_sd_metadata = {
                        "distrib_optim_sharding_type": (
                            "fully_sharded_model_space"
                            if not cfg.optimizer.use_distributed_optimizer
                            or run_config["checkpoint"]["fully_parallel_save"]
                            else "dp_zero_gather_scatter"
                        )
                    }
                sharding_type = sharded_sd_metadata.get(
                    "distrib_optim_sharding_type", "fully_sharded_model_space"
                )
                has_tensor_sharded_state = (
                    cfg.optimizer.use_distributed_optimizer
                    or _has_distributed_optimizer(optimizer)
                    or _has_distributed_optimizer_state(state_dict.get("optimizer", {}))
                    or run_config.get("optimizer", {}).get(
                        "use_distributed_optimizer", False
                    )
                )
                if (
                    not tp_pp_match
                    and has_tensor_sharded_state
                    and (
                        sharding_type
                        not in DistributedOptimizer.checkpoint_fully_reshardable_formats
                    )
                ):
                    raise RuntimeError(
                        f"{mismatch_msg}: not supported for DistributedOptimizer with sharding type {sharding_type}. Please use `checkpoint_config.fully_parallel_save=True` for checkpoint saving."
                    )
        else:
            gen_sd_optim = None
            gen_sd_opt_param_scheduler = None
        if (
            tp_pp_match
            and (not release)
            and (not cfg.checkpoint.finetune)
            and ("rerun_state_machine" in state_dict)
        ):
            rerun_state_machine = get_rerun_state_machine()
            gen_sd_rerun_state = rerun_state_machine.state_dict(
                data_iterator=None, ckpt_format=ckpt_format, force=True
            )
            ignore_rerun_state = False
        else:
            gen_sd_rerun_state = None
            if not tp_pp_match:
                print_rank_0(f"{mismatch_msg}: Rerun state will be ignored")
        if sharded_sd_metadata is None:
            sharded_sd_metadata = {}
        sharded_sd_metadata["dp_cp_group"] = pg_collection.dp_cp
        optim_sd_kwargs = dict(metadata=sharded_sd_metadata, is_loading=True)
        model_sd_kwargs = dict(metadata=sharded_sd_metadata)
        with contextlib.ExitStack() as stack:
            if cfg.checkpoint.finetune and hasattr(model[0], "hide_loss_modules"):
                for m in model:
                    stack.enter_context(m.hide_loss_modules())
            load_kwargs["sharded_state_dict"] = generate_state_dict(
                cfg.checkpoint,
                model,
                gen_sd_optim,
                gen_sd_opt_param_scheduler,
                gen_sd_rng_state,
                optim_sd_kwargs=optim_sd_kwargs,
                model_sd_kwargs=model_sd_kwargs,
                rerun_state=gen_sd_rerun_state,
                pg_collection=pg_collection,
            )
    elif ckpt_format == "fsdp_dtensor":
        if is_checkpoint_iteration_directory(load_dir):
            checkpoint_name = load_dir
        else:
            tracker_filename = get_checkpoint_train_state_filename(
                load_dir, prefix=TRACKER_PREFIX
            )
            if file_exists(tracker_filename):
                train_state = read_train_state(tracker_filename)
                iteration = train_state.step
                release = False
            else:
                legacy_tracker_filename = get_checkpoint_tracker_filename(load_dir)
                if file_exists(legacy_tracker_filename):
                    iteration, release = read_metadata(legacy_tracker_filename)
                else:
                    print_rank_0(f"WARNING: could not find metadata file in {load_dir}")
                    return (0, 0)
            checkpoint_name = get_checkpoint_name(load_dir, iteration, release)
        tp_pp_match = True
        run_config_filename = get_checkpoint_run_config_filename(checkpoint_name)
        if file_exists(run_config_filename):
            run_config = read_run_config(run_config_filename)
            ckpt_tp_pp = (
                run_config["model"]["tensor_model_parallel_size"],
                run_config["model"]["pipeline_model_parallel_size"],
            )
            run_tp_pp = (
                cfg.model.tensor_model_parallel_size,
                cfg.model.pipeline_model_parallel_size,
            )
            tp_pp_match = ckpt_tp_pp == run_tp_pp
        reader = _get_filesystem_reader(checkpoint_name)
        try:
            state_dict_metadata = reader.read_metadata().state_dict_metadata
        except FileNotFoundError:
            state_dict_metadata = {}
        gen_sd_rerun_state = {}
        gen_sd_opt_param_scheduler = None
        gen_sd_rng_state = None
        gen_sd_optim = None
        if not cfg.checkpoint.finetune:
            if "rerun_state_machine" in state_dict_metadata:
                gen_sd_rerun_state = get_rerun_state_machine().state_dict(
                    data_iterator=None, ckpt_format=ckpt_format, force=True
                )
            if cfg.checkpoint.load_rng and tp_pp_match:
                gen_sd_rng_state = get_rng_state(
                    cfg.rng.data_parallel_random_init,
                    ckpt_format,
                    pg_collection=pg_collection,
                )
            elif cfg.checkpoint.load_rng:
                ignore_rng_state = True
                print_rank_0(
                    f"(TP, PP) mismatch after resume ({run_tp_pp} vs {ckpt_tp_pp} from checkpoint): RNG state will be ignored"
                )
            if cfg.checkpoint.load_optim:
                gen_sd_optim = optimizer
                gen_sd_opt_param_scheduler = opt_param_scheduler
        optim_sd_kwargs = dict(
            metadata=_build_sharded_state_dict_metadata(
                use_distributed_optimizer, cfg.checkpoint
            ),
            is_loading=True,
        )
        state_dict = generate_state_dict(
            cfg.checkpoint,
            model=model,
            optimizer=gen_sd_optim,
            opt_param_scheduler=gen_sd_opt_param_scheduler,
            rng_state=gen_sd_rng_state,
            optim_sd_kwargs=optim_sd_kwargs,
            rerun_state=gen_sd_rerun_state,
            iteration=1,
            pg_collection=pg_collection,
        )
        state_dict["_model"] = model
        load_kwargs["sharded_state_dict"] = state_dict
    else:
        raise NotImplementedError(
            f"Checkpoint format '{ckpt_format}' is not supported. Supported formats are: 'torch_dist', 'fsdp_dtensor'"
        )
    is_peft_resume = (
        cfg.peft is not None
        and cfg.checkpoint.load is not None
        and (load_dir == cfg.checkpoint.load)
        and (load_dir != cfg.checkpoint.pretrained_checkpoint)
        and (not cfg.checkpoint.finetune)
    )
    if is_peft_resume and "sharded_state_dict" in load_kwargs:
        load_kwargs["sharded_state_dict"] = apply_peft_adapter_filter_to_state_dict(
            load_kwargs["sharded_state_dict"], cfg.peft
        )
    state_dict, checkpoint_name, release, ckpt_type = _load_base_checkpoint(
        load_dir,
        cfg.checkpoint,
        rank0=False,
        checkpointing_context=checkpointing_context,
        ignore_ckpt_step=ignore_ckpt_step,
        cfg=cfg,
        is_megatron_mimo=_is_megatron_mimo if ckpt_format == "torch_dist" else False,
        pg_collection=pg_collection,
        **load_kwargs,
    )
    if state_dict is None:
        return (0, 0)
    set_checkpoint_version(state_dict.get("checkpoint_version", 0))
    if not cfg.checkpoint.finetune:
        if ckpt_type == CheckpointType.LOCAL:
            if "train_state_metadata" in state_dict:
                print_rank_0(
                    "Restoring TrainState from local checkpoint (train_state_metadata)"
                )
                state.train_state = TrainState()
                state.train_state.load_state_dict(state_dict["train_state_metadata"])
            else:
                print_rank_0(
                    "WARNING: train_state_metadata not found in local checkpoint, counters reset"
                )
                state.train_state = TrainState(step=state_dict.get("iteration", 0))
        else:
            train_state_filename = get_checkpoint_train_state_filename(checkpoint_name)
            if file_exists(train_state_filename):
                state.train_state = read_train_state(train_state_filename)
            else:
                print_rank_0(
                    f"{train_state_filename} not found, creating TrainState from checkpoint state dict"
                )
                state.train_state = _get_train_state_from_state_dict(state_dict)
    if cfg.checkpoint.finetune or release:
        state.train_state.step = 0
    if ckpt_type == CheckpointType.LOCAL and (
        not isinstance(checkpoint_name, (str, bytes, os.PathLike))
    ):
        checkpoint_name = str(checkpoint_name)
    if not cfg.checkpoint.finetune:
        update_num_microbatches(
            consumed_samples=state.train_state.consumed_train_samples, verbose=True
        )
    if not skip_load_to_model_and_opt:
        (
            routed_interleave_size,
            shared_interleave_size,
        ) = _get_model_glu_interleave_sizes(model, cfg)
        if routed_interleave_size is not None:
            print_rank_0(
                f"[GLU Interleaving] Interleaving routed/dense GLU weights on load: model expects interleaving (size={routed_interleave_size}), converting checkpoint from contiguous to interleaved format"
            )
        if shared_interleave_size is not None:
            print_rank_0(
                f"[GLU Interleaving] Interleaving shared expert GLU weights on load: model expects interleaving (size={shared_interleave_size}), converting checkpoint from contiguous to interleaved format"
            )
        if routed_interleave_size is not None or shared_interleave_size is not None:
            if len(model) == 1:
                state_dict["model"] = _process_state_dict_for_model_glu_interleaving(
                    state_dict["model"],
                    routed_interleave_size,
                    shared_interleave_size,
                    use_megatron_fsdp=cfg.ddp.use_megatron_fsdp,
                )
            else:
                for i in range(len(model)):
                    model_key = f"model{i}"
                    if model_key in state_dict:
                        state_dict[model_key] = (
                            _process_state_dict_for_model_glu_interleaving(
                                state_dict[model_key],
                                routed_interleave_size,
                                shared_interleave_size,
                                use_megatron_fsdp=cfg.ddp.use_megatron_fsdp,
                            )
                        )
        load_strict = strict
        is_peft_resume = (
            cfg.peft is not None
            and cfg.checkpoint.load is not None
            and (load_dir == cfg.checkpoint.load)
            and (load_dir != cfg.checkpoint.pretrained_checkpoint)
            and (not cfg.checkpoint.finetune)
        )
        load_strict = False if is_peft_resume else strict
        if len(model) == 1:
            _load_model_state_dict(model[0], state_dict["model"], load_strict)
        else:
            for i in range(len(model)):
                model_key = f"model{i}"
                if model_key not in state_dict:
                    continue
                _load_model_state_dict(model[i], state_dict[model_key], load_strict)
    checkpoint_version = get_checkpoint_version()
    print_rank_0(f" checkpoint version {checkpoint_version}")
    if not release and (not cfg.checkpoint.finetune) and cfg.checkpoint.load_optim:
        try:
            if (
                not skip_load_to_model_and_opt
                and optimizer is not None
                and (not getattr(optimizer, "is_stub_optimizer", False))
            ):
                if (
                    isinstance(optimizer, LayerWiseDistributedOptimizer)
                    and ckpt_type == CheckpointType.LOCAL
                ):
                    dp_rank = pg_collection.dp.rank()
                    local_ckpt_dir = checkpointing_context[
                        "local_checkpoint_manager"
                    ].local_ckpt_dir
                    optim_ckpt_path = os.path.join(
                        local_ckpt_dir, f"layer_wise_optimizer_{dp_rank}.pt"
                    )
                    optimizer.load_state_dict_from_file(optim_ckpt_path)
                else:
                    with torch.no_grad():
                        optimizer.load_state_dict(state_dict["optimizer"])
            if opt_param_scheduler is not None:
                if "lr_scheduler" in state_dict:
                    opt_param_scheduler.load_state_dict(state_dict["lr_scheduler"])
                else:
                    opt_param_scheduler.load_state_dict(
                        state_dict["opt_param_scheduler"]
                    )
        except KeyError as e:
            print_rank_0(
                f"Unable to load optimizer from checkpoint {checkpoint_name}. Specify load_optim=False or finetune=True to prevent attempting to load the optimizer state."
            )
            raise e
    elif (
        (cfg.model.fp16 or cfg.model.bf16)
        and optimizer is not None
        and (not cfg.ddp.use_megatron_fsdp)
    ):
        if cfg.checkpoint.load_main_params_from_ckpt:
            optimizer.reload_model_params(state_dict=state_dict)
        else:
            optimizer.reload_model_params()
    if not ignore_rerun_state:
        try:
            if "rerun_state_machine" in state_dict:
                get_rerun_state_machine().load_state_dict(
                    state_dict["rerun_state_machine"]
                )
        except Exception as e:
            print_rank_0(
                f"Unable to restore RerunMachine from checkpoint: {e}. Skipping."
            )
            sys.exit()
    if (
        not release
        and (not cfg.checkpoint.finetune)
        and cfg.checkpoint.load_rng
        and (not ignore_rng_state)
    ):
        try:
            cuda_rng_tracker = tensor_parallel.get_cuda_rng_tracker()
            graph_safe_rng = tensor_parallel.is_graph_safe_cuda_rng_tracker(
                cuda_rng_tracker
            )
            if "rng_state" in state_dict:
                if ckpt_format == "fsdp_dtensor":
                    tp_rank = pg_collection.tp.rank()
                    pp_rank = pg_collection.pp.rank()
                    key = f"({pp_rank}, {tp_rank})"
                    if key in state_dict["rng_state"]:
                        rng_state_list = state_dict["rng_state"][key]
                    else:
                        print_rank_0(
                            "WARNING: RNG state not found for current TP/PP rank"
                        )
                        rng_state_list = next(iter(state_dict["rng_state"].values()))
                    rng_state = (
                        rng_state_list[pg_collection.dp.rank()]
                        if cfg.rng.data_parallel_random_init
                        else rng_state_list[0]
                    )
                else:
                    rng_state = (
                        state_dict["rng_state"][pg_collection.dp.rank()]
                        if cfg.rng.data_parallel_random_init
                        else state_dict["rng_state"][0]
                    )
                random.setstate(rng_state["random_rng_state"])
                np.random.set_state(rng_state["np_rng_state"])
                torch.set_rng_state(rng_state["torch_rng_state"])
                torch.cuda.set_rng_state(rng_state["cuda_rng_state"])
                if not rng_state["rng_tracker_states"]:
                    raise KeyError
                rng_tracker_states = {
                    k: tensor_parallel.convert_cuda_rng_state(
                        v, to_graphable=graph_safe_rng
                    )
                    for (k, v) in rng_state["rng_tracker_states"].items()
                }
                cuda_rng_tracker.set_states(rng_tracker_states)
            else:
                random.setstate(state_dict["random_rng_state"])
                np.random.set_state(state_dict["np_rng_state"])
                torch.set_rng_state(state_dict["torch_rng_state"])
                torch.cuda.set_rng_state(state_dict["cuda_rng_state"])
                if not state_dict["rng_tracker_states"]:
                    raise KeyError
                rng_tracker_states = {
                    k: tensor_parallel.convert_cuda_rng_state(
                        v, to_graphable=graph_safe_rng
                    )
                    for (k, v) in state_dict["rng_tracker_states"].items()
                }
                cuda_rng_tracker.set_states(rng_tracker_states)
        except KeyError:
            print_rank_0(
                f"Unable to load rng state from checkpoint {checkpoint_name}. Specify load_rng=False or finetune=True to prevent attempting to load the rng state."
            )
            sys.exit()
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    print_rank_0(
        f"  successfully loaded checkpoint from {load_dir} [ t {pg_collection.tp.rank()}/{pg_collection.tp.size()}, p {pg_collection.pp.rank()}/{pg_collection.pp.size()} ] at iteration {state.train_state.step}"
    )
    if not torch.distributed.is_initialized() or is_last_rank():
        wandb_utils.on_load_checkpoint_success(
            checkpoint_name, load_dir, state.wandb_logger
        )
        mlflow_utils.on_load_checkpoint_success(
            checkpoint_name, load_dir, state.mlflow_logger
        )
        comet_utils.on_load_checkpoint_success(
            checkpoint_name, load_dir, state.comet_logger
        )
    torch.cuda.empty_cache()
    if state.train_state.step > 0:
        is_local_chkpt = ckpt_type == CheckpointType.LOCAL
        fault_tolerance.on_checkpoint_loaded(
            is_local_chkpt=is_local_chkpt, global_state=state
        )
    return (state.train_state.step, state.train_state.floating_point_operations_so_far)


def _has_distributed_optimizer(optimizer):
    """Find tensor-sharded DistributedOptimizer leaves inside optimizer wrappers."""
    from megatron.bridge.training.checkpointing import (
        DistributedOptimizer,
        MegatronOptimizer,
    )

    if isinstance(optimizer, DistributedOptimizer):
        return True
    if not isinstance(optimizer, MegatronOptimizer):
        return False
    return any(
        _has_distributed_optimizer(child)
        for child in getattr(optimizer, "chained_optimizers", ())
    )


def _uses_distributed_optimizer(config, optimizer):
    """Combine declared LayerWise mode with the constructed optimizer tree."""
    from ...ops.bridge_optimizer import uses_distributed_optimizer

    return uses_distributed_optimizer(config) or _has_distributed_optimizer(optimizer)


def _has_distributed_optimizer_state(state):
    """Detect saved tensor-sharded state, including nested optimizer chains."""
    if isinstance(state, dict):
        return "param_state_sharding_type" in state or any(
            _has_distributed_optimizer_state(value) for value in state.values()
        )
    if isinstance(state, (list, tuple)):
        return any(_has_distributed_optimizer_state(value) for value in state)
    return False


PATCHES = (
    AttrPatch(
        id="megatron.bridge.muon.checkpointing.save-checkpoint",
        target="megatron.bridge.training.checkpointing:save_checkpoint",
        replace=replacement(
            save_checkpoint,
            "901f55a32884c5e7c941894339d023721a27afed85cecae9b8b688a8f032f489",
            "megatron.bridge.muon.checkpointing.save-checkpoint",
        ),
        version_gates=("megatron-bridge >=0.6.2,<0.6.3",),
        rationale="Recognize layer-wise and mixed optimizer trees when saving metadata and restoring sharded state.",
        strategy="Replace only the reviewed function; resolve upstream dependencies at call time. Reject source drift.",
        upstream="NVIDIA-NeMo/Megatron-Bridge c0e164ed2 -> e89277e13; docs/BRIDGE_MUON.md",
        remove_when="Remove when upstream implements the supplied patch behavior.",
    ),
    AttrPatch(
        id="megatron.bridge.muon.checkpointing.load-checkpoint-from-path",
        target="megatron.bridge.training.checkpointing:_load_checkpoint_from_path",
        replace=replacement(
            _load_checkpoint_from_path,
            "6ea5d3ebb6b4de0109e409ac15bff11bcad4641243b1c2e41452908989e4f8ca",
            "megatron.bridge.muon.checkpointing.load-checkpoint-from-path",
        ),
        version_gates=("megatron-bridge >=0.6.2,<0.6.3",),
        rationale="Recognize layer-wise and mixed optimizer trees when saving metadata and restoring sharded state.",
        strategy="Replace only the reviewed function; resolve upstream dependencies at call time. Reject source drift.",
        upstream="NVIDIA-NeMo/Megatron-Bridge c0e164ed2 -> e89277e13; docs/BRIDGE_MUON.md",
        remove_when="Remove when upstream implements the supplied patch behavior.",
    ),
)
