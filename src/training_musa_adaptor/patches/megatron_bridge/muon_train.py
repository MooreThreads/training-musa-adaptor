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


def train(
    forward_step_func,
    model,
    optimizer,
    scheduler,
    train_data_iterator,
    valid_data_iterator,
    global_state,
    checkpoint_manager,
    pg_collection,
    process_non_loss_data_func=None,
    non_loss_data_func=None,
    callback_manager=None,
):
    """Main training loop.

    Handles the overall training process, including the iteration loop,
    calling train_step, evaluation, checkpointing, logging, and exit conditions.

    Args:
        forward_step_func: Callable that executes a single forward step.
        model: list of model chunks (potentially wrapped in DDP).
        optimizer: The optimizer instance.
        scheduler: The learning rate scheduler instance.
        train_data_iterator: Iterator for the training dataset.
        valid_data_iterator: Iterator for the validation dataset.
        global_state: The GlobalState object holding various training states.
        checkpoint_manager: The checkpoint manager for save/load operations.
        process_non_loss_data_func: Optional function to process non-loss data during evaluation.
        non_loss_data_func: Optional function to compute non-loss data during evaluation.
        callback_manager: Optional CallbackManager for custom callback execution.

    Warnings:
        This is an experimental API and is subject to change in backwards
        incompatible ways without notice.
    """
    from megatron.bridge.training.train import (
        HAS_OPTIMIZER_CUDA_GRAPH,
        HAS_PAGED_STASHING,
        Any,
        CallbackContext,
        ConfigContainer,
        FullCudaGraphWrapper,
        P2PCommunicator,
        TECudaGraphHelper,
        VisionTECudaGraphHelper,
        _delete_cuda_graphs,
        _maybe_register_fsdp_buffers,
        _should_skip_and_handle_iteration,
        calc_params_l2_norm,
        check_param_hashes_across_dp_replicas,
        checkpoint_and_decide_exit,
        deque,
        disable_forward_pre_hook,
        enable_forward_pre_hook,
        evaluate_and_print_results,
        fault_tolerance,
        flop_utils,
        forward_backward_pipelining_without_interleaving,
        gc,
        get_attr_wrapped_model,
        get_current_global_batch_size,
        get_current_running_global_batch_size,
        get_forward_backward_func,
        get_model_config,
        get_num_microbatches,
        get_rerun_state_machine,
        get_vision_cuda_graph_seq_length,
        handle_profiling_step,
        handle_profiling_stop,
        initialize_pytorch_profiler,
        inspect,
        is_full_iteration_cuda_graph,
        maybe_check_weight_hash_across_dp_replicas,
        maybe_report_stragglers,
        maybe_run_manual_gc,
        maybe_synchronize_training_step,
        prepare_forward_step_func,
        print_rank_0,
        safe_shutdown_nvrx_straggler_manager,
        save_checkpoint_and_time,
        should_disable_forward_pre_hook,
        should_fire,
        should_profile_rank,
        sys,
        tensor_inspect_end_if_enabled,
        tensor_inspect_step_if_enabled,
        time,
        timedelta,
        torch,
        train_step,
        training_log,
        update_num_microbatches,
        update_pg_timeout,
    )

    from ...ops.bridge_optimizer import uses_distributed_optimizer

    config: ConfigContainer = global_state.cfg
    model_config = get_model_config(model[0])
    train_config = config.train
    val_config = config.validation
    timers = global_state.timers
    straggler_timer = global_state.straggler_timer
    energy_monitor = global_state.energy_monitor
    wrapped_forward_step_func = prepare_forward_step_func(
        forward_step_func, global_state
    )
    for model_module in model:
        model_module.train()
    total_loss_dict = {}
    rerun_state_machine = get_rerun_state_machine()
    if rerun_state_machine.current_iteration != global_state.train_state.step:
        print_rank_0(
            f"Setting rerun_state_machine.current_iteration to {global_state.train_state.step}..."
        )
        rerun_state_machine.current_iteration = global_state.train_state.step
    num_floating_point_operations_so_far = (
        global_state.train_state.floating_point_operations_so_far
    )
    num_floating_point_operations_since_last_log_event = 0.0
    if energy_monitor is not None:
        energy_monitor.setup()
        energy_monitor.resume()
    timers("interval-time", log_level=0).start(barrier=True)
    report_memory_flag = True
    pre_hook_enabled = False
    should_exit = False
    exit_code = 0
    if train_config.manual_gc:
        assert (
            train_config.manual_gc_interval >= 0
        ), "Manual garbage collection interval should be larger than or equal to 0"
        gc.disable()
        gc.collect()
    if config.straggler and config.straggler.log_straggler:
        world = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()
        mmcnt = config.straggler.straggler_minmax_count
        straggler_timer.configure(
            world,
            rank,
            mmcnt=mmcnt,
            enabled=not config.straggler.disable_straggler_on_startup,
            port=config.straggler.straggler_ctrlr_port,
        )
    nvrx_straggler_manager = global_state.nvrx_straggler_manager
    wrapped_train_step = train_step
    if nvrx_straggler_manager is not None:
        try:
            nvrx_straggler_manager.initialize()
            wrapped_train_step = nvrx_straggler_manager.wrap_train_step_function(
                train_step
            )
        except Exception as e:
            print_rank_0(f"Failed to initialize NVRx straggler detection: {e}")
            global_state._nvrx_straggler_manager = None
    num_microbatches = get_num_microbatches()
    prof = None
    nsys_nvtx_context = None
    prof_config = config.profiling
    if prof_config and should_profile_rank(prof_config, torch.distributed.get_rank()):
        if prof_config.use_pytorch_profiler:
            prof = initialize_pytorch_profiler(
                prof_config, config.logger.tensorboard_dir
            )
            prof.start()
    should_toggle_forward_pre_hook = should_disable_forward_pre_hook(
        config.ddp.use_megatron_fsdp,
        uses_distributed_optimizer(config.optimizer),
        config.ddp.overlap_param_gather,
    )
    if train_config.check_weight_hash_across_dp_replicas_interval is not None:
        assert check_param_hashes_across_dp_replicas(
            model, cross_check=True
        ), "Parameter hashes not matching across DP replicas"
        torch.distributed.barrier()
        print_rank_0(
            f">>> Weight hashes match after {global_state.train_state.step} iterations..."
        )
    cuda_graph_helper = None
    if model_config.cuda_graph_impl == "transformer_engine":
        _te_cg_kwargs: dict[str, Any] = dict(
            model=model,
            config=model_config,
            seq_length=config.model.seq_length,
            micro_batch_size=config.train.micro_batch_size,
            optimizers=[optimizer],
        )
        if "pg_collection" in inspect.signature(TECudaGraphHelper.__init__).parameters:
            _te_cg_kwargs["pg_collection"] = pg_collection
        cuda_graph_helper = TECudaGraphHelper(**_te_cg_kwargs)
    vision_cuda_graph_helper = None
    vision_config = getattr(config.model, "vision_cuda_graph_impl", None)
    if vision_config == "transformer_engine":
        for model_chunk in model:
            unwrapped = get_attr_wrapped_model(
                model_chunk, "vision_model", allow_none=True, return_model_obj=True
            )
            if (
                unwrapped is not None
                and hasattr(unwrapped, "vision_model")
                and (unwrapped.vision_model is not None)
            ):
                vision_model_config = unwrapped.vision_model.config
                if vision_model_config.cuda_graph_impl == "transformer_engine":
                    vision_seq_length = get_vision_cuda_graph_seq_length(
                        vision_model_config
                    )
                    _vision_cg_kwargs: dict[str, Any] = dict(
                        model=model,
                        vision_config=vision_model_config,
                        vision_seq_length=vision_seq_length,
                        micro_batch_size=config.train.micro_batch_size,
                        num_microbatches=get_num_microbatches(),
                    )
                    if (
                        "pg_collection"
                        in inspect.signature(
                            VisionTECudaGraphHelper.__init__
                        ).parameters
                    ):
                        _vision_cg_kwargs["pg_collection"] = pg_collection
                    vision_cuda_graph_helper = VisionTECudaGraphHelper(
                        **_vision_cg_kwargs
                    )
                    print_rank_0(
                        f"Vision encoder CUDA graph enabled with seq_length={vision_seq_length}"
                    )
                break
    history_wct = None
    if config.logger.log_throughput_to_tensorboard:
        history_wct = deque(maxlen=config.logger.throughput_window_size + 1)
    forward_backward_func = get_forward_backward_func(
        pp_size=pg_collection.pp.size(),
        vp_size=config.model.virtual_pipeline_model_parallel_size,
    )
    if is_full_iteration_cuda_graph(config.model):
        forward_backward_func = FullCudaGraphWrapper(
            forward_backward_func,
            cuda_graph_warmup_steps=config.model.cuda_graph_warmup_steps,
            use_single_mempool=config.model.cuda_graph_use_single_mempool,
        )
    if config.optimizer.optimizer_cuda_graph and HAS_OPTIMIZER_CUDA_GRAPH:
        from megatron.bridge.training.train import OptimizerCudaGraphWrapper

        optimizer.step = OptimizerCudaGraphWrapper(
            optimizer.step,
            cuda_graph_warmup_steps=config.model.cuda_graph_warmup_steps,
            use_single_mempool=config.model.cuda_graph_use_single_mempool,
        )
    if HAS_PAGED_STASHING and config.model.moe_expert_rank_capacity_factor is not None:
        from megatron.bridge.training.train import PagedStashRunner

        copy_main_params = (
            config.optimizer.reuse_grad_buf_for_mxfp8_param_ag
            and config.ddp.overlap_param_gather
        )
        forward_backward_func = PagedStashRunner(
            model_config, copy_main_params, model, optimizer, forward_backward_func
        )
    start_iteration = global_state.train_state.step
    print_rank_0(f"Starting training loop at iteration {start_iteration}")
    p2p_communicator = P2PCommunicator(pp_group=pg_collection.pp, config=model_config)
    dp_size = pg_collection.dp.size()
    global_state._flops_at_last_log = (
        global_state.train_state.floating_point_operations_so_far
    )
    if (
        hasattr(config.model, "dist_train")
        and getattr(config.model.dist_train, "use_dist_train", False) is True
    ):
        forward_backward_func = forward_backward_pipelining_without_interleaving
        p2p_communicator = config.model._p2p_communicator
    if should_fire(callback_manager, "on_train_start"):
        callback_manager.fire(
            "on_train_start",
            CallbackContext(
                state=global_state,
                model=model,
                user_state=callback_manager.user_state,
                optimizer=optimizer,
                scheduler=scheduler,
            ),
        )
    if should_toggle_forward_pre_hook:
        param_sync_func = model_config.param_sync_func
        is_mxfp8_resume = start_iteration > 0 and str(
            model_config.fp8_recipe
        ).lower().endswith("mxfp8")
        if not is_mxfp8_resume:
            disable_forward_pre_hook(model, param_sync=False)
            model_config.param_sync_func = None
            pre_hook_enabled = False
        else:
            pre_hook_enabled = True
    while global_state.train_state.step < train_config.train_iters:
        nvtx_ctx = handle_profiling_step(
            prof_config,
            global_state.train_state.step,
            torch.distributed.get_rank(),
            prof,
        )
        if nvtx_ctx is not None:
            nsys_nvtx_context = nvtx_ctx
        fault_tolerance.on_checkpointing_start(global_state)
        checkpoint_manager.finalize_async_saves(state=global_state, blocking=False)
        fault_tolerance.on_checkpointing_end(
            global_state=global_state, is_async_finalization=True
        )
        if global_state.train_state.step == start_iteration + 1:
            distributed_timeout_seconds_after_init = (
                global_state.cfg.dist.distributed_timeout_seconds_after_init
            )
            if distributed_timeout_seconds_after_init is not None:
                update_pg_timeout(
                    timedelta(seconds=distributed_timeout_seconds_after_init)
                )
        update_num_microbatches(
            global_state.train_state.consumed_train_samples,
            consistency_check=False,
            verbose=True,
        )
        if (
            get_num_microbatches() != num_microbatches
            and global_state.train_state.step != 0
        ):
            assert (
                get_num_microbatches() > num_microbatches
            ), f"Number of microbatches should be increasing due to batch size rampup; instead going from {num_microbatches} to {get_num_microbatches()}"
            if config.checkpoint.save is not None:
                save_checkpoint_and_time(
                    global_state,
                    model,
                    optimizer,
                    scheduler,
                    num_floating_point_operations_so_far,
                    checkpoint_manager,
                    non_persistent_ckpt=False,
                    train_data_iterator=train_data_iterator,
                    callback_manager=callback_manager,
                )
        num_microbatches = get_num_microbatches()
        update_num_microbatches(
            global_state.train_state.consumed_train_samples,
            consistency_check=True,
            verbose=True,
        )
        if _should_skip_and_handle_iteration(
            global_state, train_data_iterator, pg_collection
        ):
            continue
        if (
            model_config.cuda_graph_impl == "transformer_engine"
            and cuda_graph_helper is not None
            and (not cuda_graph_helper.graphs_created())
            and (
                global_state.train_state.step - start_iteration
                == model_config.cuda_graph_warmup_steps
            )
        ):
            if (
                model_config.cuda_graph_warmup_steps > 0
                and should_toggle_forward_pre_hook
            ):
                disable_forward_pre_hook(model, param_sync=False)
            cuda_graph_helper.create_cudagraphs()
            if (
                model_config.cuda_graph_warmup_steps > 0
                and should_toggle_forward_pre_hook
            ):
                enable_forward_pre_hook(model)
                cuda_graph_helper.cuda_graph_set_manual_hooks()
        if (
            vision_cuda_graph_helper is not None
            and (not vision_cuda_graph_helper.graphs_created())
            and (
                global_state.train_state.step - start_iteration
                == model_config.cuda_graph_warmup_steps
            )
        ):
            vision_cuda_graph_helper.create_cudagraphs()
            vision_cuda_graph_helper.cuda_graph_set_manual_hooks()
        fault_tolerance.on_training_step_start(global_state)
        if should_fire(callback_manager, "on_train_step_start"):
            callback_manager.fire(
                "on_train_step_start",
                CallbackContext(
                    state=global_state,
                    model=model,
                    user_state=callback_manager.user_state,
                    optimizer=optimizer,
                    scheduler=scheduler,
                ),
            )
        global_state._flops_seqlen_sum = 0
        global_state._flops_seqlen_sq_sum = 0
        global_state._flops_vision_patches = 0
        global_state._flops_cross_seqlen_sum = 0
        global_state._flops_cross_seqlen_product_sum = 0
        global_state._flops_requires_global_reduce = False
        (
            loss_dict,
            skipped_iter,
            should_checkpoint,
            should_exit,
            exit_code,
            grad_norm,
            num_zeros_in_grad,
            log_max_attention_logit,
        ) = wrapped_train_step(
            wrapped_forward_step_func,
            train_data_iterator,
            model,
            optimizer,
            scheduler,
            global_state,
            pg_collection,
            forward_backward_func,
            p2p_communicator,
        )
        fault_tolerance.on_training_step_end(global_state)
        if should_fire(callback_manager, "on_train_step_end"):
            callback_manager.fire(
                "on_train_step_end",
                CallbackContext(
                    state=global_state,
                    model=model,
                    user_state=callback_manager.user_state,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    loss_dict=loss_dict,
                    grad_norm=grad_norm,
                    skipped_iter=bool(skipped_iter),
                ),
            )
        tensor_inspect_step_if_enabled(config.tensor_inspect)
        if config.logger.log_throughput_to_tensorboard:
            history_wct.append(time.time() - global_state.start_time)
        if should_checkpoint:
            save_checkpoint_and_time(
                global_state,
                model,
                optimizer,
                scheduler,
                num_floating_point_operations_so_far,
                checkpoint_manager,
                train_data_iterator=train_data_iterator,
                non_persistent_ckpt=False,
                callback_manager=callback_manager,
            )
        if should_exit:
            break
        if global_state.train_state.step == start_iteration:
            if skipped_iter:
                start_iteration = global_state.train_state.step + 1
            elif should_toggle_forward_pre_hook and (not pre_hook_enabled):
                enable_forward_pre_hook(model)
                model_config.param_sync_func = param_sync_func
                pre_hook_enabled = True
                if (
                    model_config.cuda_graph_impl == "transformer_engine"
                    and model_config.cuda_graph_warmup_steps == 0
                ):
                    assert (
                        cuda_graph_helper.graphs_created()
                    ), "CUDA Graphs should have been created."
                    cuda_graph_helper.cuda_graph_set_manual_hooks()
                if (
                    vision_cuda_graph_helper is not None
                    and model_config.cuda_graph_warmup_steps == 0
                    and vision_cuda_graph_helper.graphs_created()
                ):
                    vision_cuda_graph_helper.cuda_graph_set_manual_hooks()
        global_state.train_state.step += 1
        if (
            global_state.train_state.step == start_iteration + 1
            and config.ddp.use_megatron_fsdp
        ):
            _maybe_register_fsdp_buffers(config, model)
        batch_size = dp_size * train_config.micro_batch_size * get_num_microbatches()
        global_state.train_state.consumed_train_samples += batch_size
        num_skipped_samples_in_batch = (
            get_current_global_batch_size() - get_current_running_global_batch_size()
        )
        if train_config.decrease_batch_size_if_needed:
            assert num_skipped_samples_in_batch >= 0
        else:
            assert num_skipped_samples_in_batch == 0
        global_state.train_state.skipped_train_samples += num_skipped_samples_in_batch
        (
            seqlen_sum,
            seqlen_squared_sum,
            num_vision_patches,
            cross_seqlen_sum,
            cross_seqlen_product_sum,
        ) = flop_utils.resolve_global_flops_runtime_stats(
            global_state,
            data_parallel_size=dp_size,
            vp_size=config.model.virtual_pipeline_model_parallel_size,
            dp_group=pg_collection.dp,
            include_cross_attention_stats=hasattr(
                config.model, "_get_num_floating_point_operations_with_runtime_stats"
            ),
        )
        num_floating_point_operations_in_batch = (
            flop_utils.num_floating_point_operations(
                config,
                batch_size=batch_size,
                seqlen_sum=seqlen_sum,
                seqlen_squared_sum=seqlen_squared_sum,
                num_vision_patches=num_vision_patches,
                cross_seqlen_sum=cross_seqlen_sum,
                cross_seqlen_product_sum=cross_seqlen_product_sum,
            )
        )
        global_state.train_state.floating_point_operations_so_far += (
            num_floating_point_operations_in_batch
        )
        num_floating_point_operations_so_far = (
            global_state.train_state.floating_point_operations_so_far
        )
        num_floating_point_operations_since_last_log_event += (
            num_floating_point_operations_in_batch
        )
        if not config.logger.skip_train_metrics_log:
            if hasattr(optimizer, "is_stub_optimizer") and (
                not optimizer.is_stub_optimizer
            ):
                loss_scale = optimizer.get_loss_scale().item()
            else:
                loss_scale = 1.0
            params_norm = None
            if config.logger.log_params_norm:
                params_norm = calc_params_l2_norm(
                    model, model_config, use_megatron_fsdp=config.dist.use_megatron_fsdp
                )
            learning_rate = None
            decoupled_learning_rate = None
            for param_group in optimizer.param_groups:
                if len(param_group) == 0:
                    continue
                if param_group["is_decoupled_lr"]:
                    decoupled_learning_rate = param_group["lr"]
                else:
                    learning_rate = param_group["lr"]
            report_memory_flag = training_log(
                loss_dict,
                total_loss_dict,
                learning_rate,
                decoupled_learning_rate,
                loss_scale,
                report_memory_flag,
                skipped_iter,
                grad_norm,
                params_norm,
                num_zeros_in_grad,
                config,
                global_state,
                history_wct,
                model,
                pg_collection=pg_collection,
                log_max_attention_logit=log_max_attention_logit,
                loaded_iteration=start_iteration,
                seq_length=None,
            )
        if (
            global_state.train_state.do_valid
            and val_config.eval_interval
            and (
                val_config.start_eval_at_iter is None
                or global_state.train_state.step >= val_config.start_eval_at_iter
            )
            and (global_state.train_state.step % val_config.eval_interval == 0)
        ):
            if energy_monitor is not None:
                energy_monitor.pause()
            timers("interval-time").stop()
            if should_toggle_forward_pre_hook:
                disable_forward_pre_hook(model, optimizer=optimizer)
                pre_hook_enabled = False
            if train_config.manual_gc and train_config.manual_gc_eval:
                gc.collect()
            prefix = f"iteration {global_state.train_state.step}"
            timers("eval-time", log_level=0).start(barrier=True)
            evaluate_and_print_results(
                global_state,
                prefix,
                forward_step_func,
                valid_data_iterator,
                model,
                model_config,
                verbose=False,
                write_to_tensorboard=True,
                process_non_loss_data_func=process_non_loss_data_func,
                non_loss_data_func=non_loss_data_func,
                callback_manager=callback_manager,
            )
            timers("eval-time").stop()
            if train_config.manual_gc and train_config.manual_gc_eval:
                gc.collect(generation=0)
            if should_toggle_forward_pre_hook:
                enable_forward_pre_hook(model)
                pre_hook_enabled = True
            timers("interval-time", log_level=0).start(barrier=True)
            if energy_monitor is not None:
                energy_monitor.resume()
        maybe_synchronize_training_step(
            config.train.train_sync_interval, global_state.train_state.step
        )
        num_floating_point_operations_since_last_log_event = maybe_report_stragglers(
            config.logger.log_interval,
            bool(getattr(config.straggler, "log_straggler", False)),
            straggler_timer,
            global_state.train_state.step,
            num_floating_point_operations_since_last_log_event,
        )
        maybe_check_weight_hash_across_dp_replicas(
            model,
            optimizer,
            config.train.check_weight_hash_across_dp_replicas_interval,
            global_state.train_state.step,
            should_toggle_forward_pre_hook,
        )
        handle_profiling_stop(
            config.profiling,
            global_state.train_state.step,
            torch.distributed.get_rank(),
            prof,
            nsys_nvtx_context,
        )
        maybe_run_manual_gc(
            config.train.manual_gc,
            config.train.manual_gc_interval,
            global_state.train_state.step,
        )
        should_exit = checkpoint_and_decide_exit(
            global_state,
            model,
            optimizer,
            scheduler,
            num_floating_point_operations_so_far,
            checkpoint_manager,
            train_data_iterator,
            pg_collection=pg_collection,
            callback_manager=callback_manager,
        )
        if should_exit:
            break
    if not should_exit:
        ckpt_config = config.checkpoint
        if (
            ckpt_config.save
            and global_state.train_state.step != 0
            and (ckpt_config.save_interval != 0)
            and (
                ckpt_config.save_interval is None
                or global_state.train_state.step % ckpt_config.save_interval != 0
            )
        ):
            save_checkpoint_and_time(
                global_state,
                model,
                optimizer,
                scheduler,
                num_floating_point_operations_so_far,
                checkpoint_manager,
                train_data_iterator=train_data_iterator,
                callback_manager=callback_manager,
            )
    _delete_cuda_graphs(cuda_graph_helper)
    writer = global_state.tensorboard_logger
    if writer:
        writer.flush()
    if pre_hook_enabled:
        disable_forward_pre_hook(model, optimizer=optimizer)
    fault_tolerance.on_checkpointing_start(global_state)
    checkpoint_manager.finalize_async_saves(
        state=global_state, blocking=True, terminate=True
    )
    fault_tolerance.on_checkpointing_end(
        global_state=global_state, is_async_finalization=True
    )
    safe_shutdown_nvrx_straggler_manager(global_state.nvrx_straggler_manager)
    if energy_monitor is not None:
        energy_monitor.lap()
        total_energy = energy_monitor.get_total()
        print_rank_0(f"Total training energy (GPU): {total_energy / 1000000.0} MJ")
        energy_monitor.shutdown()
    if should_exit:
        tensor_inspect_end_if_enabled(config.tensor_inspect)
        checkpoint_manager.finalize_async_saves(
            state=global_state, blocking=True, terminate=True
        )
        wandb_writer = global_state.wandb_logger
        if wandb_writer:
            wandb_writer.finish()
        if global_state._comet_logger:
            global_state._comet_logger.end()
        fault_tolerance.shutdown(global_state)
        sys.exit(exit_code)
    tensor_inspect_end_if_enabled(config.tensor_inspect)
    if should_fire(callback_manager, "on_train_end"):
        callback_manager.fire(
            "on_train_end",
            CallbackContext(
                state=global_state,
                model=model,
                user_state=callback_manager.user_state,
                optimizer=optimizer,
                scheduler=scheduler,
            ),
        )


def force_param_sync(model, optimizer=None):
    """Force parameter synchronization for all model chunks.

    Args:
        model: Model chunks implementing start_param_sync, directly or through a wrapper.
        optimizer: Optional optimizer used to stage params before forced sync.
    """
    if optimizer is not None:
        optimizer.prepare_model_params_for_param_sync()
    for model_chunk in model:
        model_chunk.start_param_sync(force_sync=True)


def save_checkpoint_and_time(
    state,
    model,
    optimizer,
    opt_param_scheduler,
    num_floating_point_operations_so_far,
    checkpoint_manager,
    non_persistent_ckpt=False,
    train_data_iterator=None,
    pg_collection=None,
    callback_manager=None,
    module_name=None,
):
    """Saves a checkpoint and logs the timing.

    Wraps the checkpoint manager's save method with timers and forces parameter
    synchronization when using distributed optimizer with overlapped parameter
    gather to ensure checkpoint correctness.

    Args:
        state: The global state object.
        model: list of model chunks (MegatronModule instances).
        optimizer: The optimizer instance.
        opt_param_scheduler: The optimizer parameter scheduler instance.
        num_floating_point_operations_so_far: Cumulative Model TFLOPs up to this point.
        checkpoint_manager: The checkpoint manager for save operations.
        non_persistent_ckpt: Flag indicating if this is a non-persistent
                             (local) checkpoint. Defaults to False.
        train_data_iterator: Optional training data iterator to save its state.
        pg_collection: Optional process group collection for MegatronMIMO topologies.
                       When None, save_checkpoint falls back to model-attached PGs.
    """
    from megatron.bridge.training.train import (
        CheckpointSaveContext,
        compute_throughputs_and_append_to_progress_log,
        force_param_sync,
        gc,
        should_disable_forward_pre_hook,
        torch,
    )

    from ...ops.bridge_optimizer import uses_distributed_optimizer

    timers = state.timers
    energy_monitor = state.energy_monitor
    timers("interval-time").stop()
    if energy_monitor is not None:
        energy_monitor.pause()
    timer_key = (
        "save-checkpoint-non-persistent" if non_persistent_ckpt else "save-checkpoint"
    )
    timers(timer_key, log_level=0).start(barrier=True)
    should_force_param_sync = should_disable_forward_pre_hook(
        state.cfg.ddp.use_megatron_fsdp,
        uses_distributed_optimizer(state.cfg.optimizer),
        state.cfg.ddp.overlap_param_gather,
    )
    if should_force_param_sync:
        force_param_sync(model, optimizer=optimizer)
    for model_chunk in model:
        if hasattr(model_chunk, "free_overlap_buffers"):
            model_chunk.free_overlap_buffers()
    torch.cuda.empty_cache()
    checkpoint_manager.save(
        CheckpointSaveContext(
            state=state,
            model=model,
            optimizer=optimizer,
            opt_param_scheduler=opt_param_scheduler,
            num_floating_point_operations_so_far=int(
                num_floating_point_operations_so_far
            ),
            train_data_iterator=train_data_iterator,
            non_persistent_ckpt=non_persistent_ckpt,
            pg_collection=pg_collection,
            module_name=module_name,
        ),
        callback_manager,
    )
    if getattr(state.cfg.model, "fp8", None) is not None:
        gc.collect()
    timers(timer_key).stop(barrier=True)
    timers.log([timer_key])
    if state.cfg.logger.log_progress and (not non_persistent_ckpt):
        compute_throughputs_and_append_to_progress_log(
            state, num_floating_point_operations_so_far
        )
    if energy_monitor is not None:
        energy_monitor.resume()
    timers("interval-time", log_level=0).start(barrier=True)


PATCHES = (
    AttrPatch(
        id="megatron.bridge.muon.train.train",
        target="megatron.bridge.training.train:train",
        requires=("megatron.bridge.muon.train.force-param-sync",),
        replace=replacement(
            train,
            "37b6c5332e948122304772229e262c445e4d8a3dfa811e4f4ce4ad6625d297d6",
            "megatron.bridge.muon.train.train",
        ),
        version_gates=("megatron-bridge >=0.6.2,<0.6.3",),
        rationale="Include layer-wise optimizers in forward-hook control and allow wrapped model parameter synchronization.",
        strategy="Replace only the reviewed function; resolve upstream dependencies at call time. Reject source drift.",
        upstream="NVIDIA-NeMo/Megatron-Bridge c0e164ed2 -> e89277e13; docs/BRIDGE_MUON.md",
        remove_when="Remove when upstream implements the supplied patch behavior.",
    ),
    AttrPatch(
        id="megatron.bridge.muon.train.force-param-sync",
        target="megatron.bridge.training.train:force_param_sync",
        replace=replacement(
            force_param_sync,
            "d77d49f93863ad6c94dd04bf778e4b538cc73d589725120fc97fd66a803922e5",
            "megatron.bridge.muon.train.force-param-sync",
        ),
        version_gates=("megatron-bridge >=0.6.2,<0.6.3",),
        rationale="Include layer-wise optimizers in forward-hook control and allow wrapped model parameter synchronization.",
        strategy="Replace only the reviewed function; resolve upstream dependencies at call time. Reject source drift.",
        upstream="NVIDIA-NeMo/Megatron-Bridge c0e164ed2 -> e89277e13; docs/BRIDGE_MUON.md",
        remove_when="Remove when upstream implements the supplied patch behavior.",
    ),
    AttrPatch(
        id="megatron.bridge.muon.train.save-checkpoint-and-time",
        target="megatron.bridge.training.train:save_checkpoint_and_time",
        requires=("megatron.bridge.muon.train.force-param-sync",),
        replace=replacement(
            save_checkpoint_and_time,
            "6a211f305b8102eb89a9f9542ef84caae7ddf33daef0aa10d03e66d28c14d7ec",
            "megatron.bridge.muon.train.save-checkpoint-and-time",
        ),
        version_gates=("megatron-bridge >=0.6.2,<0.6.3",),
        rationale="Include layer-wise optimizers in forward-hook control and allow wrapped model parameter synchronization.",
        strategy="Replace only the reviewed function; resolve upstream dependencies at call time. Reject source drift.",
        upstream="NVIDIA-NeMo/Megatron-Bridge c0e164ed2 -> e89277e13; docs/BRIDGE_MUON.md",
        remove_when="Remove when upstream implements the supplied patch behavior.",
    ),
)
