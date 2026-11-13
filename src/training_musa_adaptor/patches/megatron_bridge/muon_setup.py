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

import logging
from collections.abc import Iterable
from typing import Any

from ..._engine import AttrPatch
from ...backends.bridge import replacement

logger = logging.getLogger(__name__)


def setup(
    state,
    train_valid_test_datasets_provider,
    get_embedding_ranks=None,
    get_position_embedding_ranks=None,
    restart_store=None,
    callback_manager=None,
):
    """Initialize the training/evaluation environment using an existing GlobalState.

    Performs all runtime setup using the provided `state` and its attached config (`state.cfg`).
    This includes:
      - enabling Megatron-Core experimental features
      - initializing async checkpoint workers (if enabled)
      - logging setup
      - torch.distributed and model-parallel initialization (via initialize_megatron)
      - tokenizer/model/optimizer/scheduler construction
      - optional checkpoint load
      - dataloader setup

    Args:
        state: The GlobalState instance to populate and use throughout setup.
        train_valid_test_datasets_provider: Callable returning the train/valid/test datasets or iterators.
        get_embedding_ranks: Optional function to determine embedding layer ranks for model-parallel init.
        get_position_embedding_ranks: Optional function to determine positional embedding ranks.
        restart_store: Optional torch.distributed Store used when in-process restart is enabled.
        callback_manager: Optional CallbackManager whose on_data_init_start hook is fired
            after the model/optimizer/checkpoint are ready but before any dataset files are
            opened. Use this for JIT warmup with mock data and MLPerf init_stop/run_start
            logging to ensure no real dataset I/O occurs before run_start is recorded.

    Returns:
        SetupOutput containing the populated state, model, optimizer, scheduler, dataloaders, and ckpt context.
    """
    from megatron.bridge.training.setup import (
        CallbackContext,
        CheckpointLoadContext,
        GPTModelConfig,
        HybridModelConfig,
        SetupOutput,
        _bind_dataset_provider_context,
        _build_distributed_model,
        _create_peft_pre_wrap_hook,
        _has_global_non_persistent_checkpoint,
        _register_pre_wrap_hook,
        _resolve_embedding_ranks_fn,
        _should_load_checkpoint,
        _update_model_config_funcs,
        _validate_and_set_vocab_size,
        append_to_progress_log,
        barrier_and_log,
        build_tokenizer,
        build_train_valid_test_datasets_for_num_epochs,
        checkpoint_exists,
        create_checkpoint_manager,
        disable_jit_fuser,
        fault_tolerance,
        finalize_tensor_inspect_post_model_initialization,
        initialize_megatron,
        initialize_tensor_inspect_pre_model_initialization,
        is_hf_checkpoint_dir,
        maybe_load_dataloader_state,
        maybe_log_and_save_config,
        memory_efficient_fp32_optimizer_state_loading,
        print_rank_0,
        set_experimental_flag,
        set_jit_fusion_options,
        setup_data_iterators,
        setup_logging,
        setup_optimizer,
        should_fire,
        start_memory_history_recording,
        sync_hybrid_device_optimizer_fp32_master_copies,
        time,
        torch,
    )

    cfg = state.cfg
    maybe_log_and_save_config(cfg)
    set_experimental_flag(cfg.dist.enable_megatron_core_experimental)
    if cfg.dist.disable_jit_fuser:
        print_rank_0("Disabling JIT fuser.")
        disable_jit_fuser()
    state.initialize_async_checkpoint_worker()
    setup_logging(
        logging_level=cfg.logger.logging_level,
        filter_warning=cfg.logger.filter_warnings,
        modules_to_filter=cfg.logger.modules_to_filter,
        set_level_for_all_loggers=cfg.logger.set_level_for_all_loggers,
    )
    get_embedding_ranks = _resolve_embedding_ranks_fn(cfg.model, get_embedding_ranks)
    pg_collection = initialize_megatron(
        cfg=cfg,
        get_embedding_ranks=get_embedding_ranks,
        get_position_embedding_ranks=get_position_embedding_ranks,
        restart_store=restart_store,
    )
    if cfg.model.fine_grained_activation_offloading:
        from megatron.core.pipeline_parallel.utils import (
            set_ideal_affinity_for_current_gpu,
        )

        set_ideal_affinity_for_current_gpu()
    timers = state.timers
    if cfg.logger.log_progress:
        append_to_progress_log(cfg.checkpoint.save, "Starting job")
    if cfg.ft and cfg.ft.enable_ft_package:
        fault_tolerance.setup(cfg, state)
        fault_tolerance.maybe_setup_simulated_fault(cfg.ft)
    set_jit_fusion_options(cfg.model, cfg.train.micro_batch_size)
    start_time_tensor = torch.tensor(
        [state.start_time], dtype=torch.double, device="cuda"
    )
    torch.distributed.all_reduce(start_time_tensor, op=torch.distributed.ReduceOp.MIN)
    state.start_time = start_time_tensor.item()
    print_rank_0(
        f"time to initialize megatron (seconds): {time.time() - state.start_time:.3f}"
    )
    barrier_and_log("after megatron is initialized")
    checkpoint_manager = create_checkpoint_manager(cfg.checkpoint)
    timers("tokenizer-setup", log_level=0).start(barrier=True)
    tokenizer = build_tokenizer(cfg.tokenizer)
    cfg.model.vocab_size, cfg.model.should_pad_vocab = _validate_and_set_vocab_size(
        model_vocab_size=cfg.model.vocab_size,
        tokenizer_vocab_size=tokenizer.vocab_size,
        use_tokenizer_vocab_size=getattr(
            cfg.tokenizer, "use_tokenizer_vocab_size", False
        ),
    )
    if hasattr(cfg.dataset, "tokenizer"):
        cfg.dataset.tokenizer = tokenizer
    if (
        hasattr(cfg.dataset, "token_dtype_code")
        and cfg.dataset.token_dtype_code is None
    ):
        vocab_size = getattr(tokenizer, "vocab_size", None)
        if vocab_size is not None:
            import numpy

            cfg.dataset.token_dtype_code = (
                4 if vocab_size > numpy.iinfo(numpy.uint16).max + 1 else 8
            )
    if cfg.train.num_epochs is not None:
        if should_fire(callback_manager, "on_data_init_start"):
            raise ValueError(
                "num_epochs is not supported with on_data_init_start callbacks"
            )
        epoch_datasets_provider = _bind_dataset_provider_context(
            train_valid_test_datasets_provider,
            tokenizer=tokenizer,
            pg_collection=pg_collection,
        )
        datasets = build_train_valid_test_datasets_for_num_epochs(
            cfg, epoch_datasets_provider
        )

        def cached_datasets_provider(_train_val_test_num_samples, _dataset_config):
            """Return datasets built before optimizer and scheduler initialization."""
            return datasets

        train_valid_test_datasets_provider = cached_datasets_provider
    timers("tokenizer-setup").stop()
    barrier_and_log("after tokenizer is built")
    initialize_tensor_inspect_pre_model_initialization(cfg.tensor_inspect)
    timers("model-and-optimizer-setup", log_level=0).start(barrier=True)
    if cfg.peft is not None:
        peft_hook = _create_peft_pre_wrap_hook(cfg, state)
        _register_pre_wrap_hook(cfg.model, peft_hook)
        print_rank_0("Registered PEFT pre-wrap hook")
    if getattr(cfg.model, "restore_modelopt_state", False):
        from megatron.bridge.training.post_training.checkpointing import (
            load_modelopt_state,
        )

        def modelopt_pre_wrap_hook(model):
            from megatron.bridge.training.post_training.checkpointing import (
                has_modelopt_state,
            )

            has_resume_checkpoint = cfg.checkpoint.load is not None and (
                checkpoint_exists(cfg.checkpoint.load)
                or is_hf_checkpoint_dir(cfg.checkpoint.load)
                or _has_global_non_persistent_checkpoint(
                    cfg.checkpoint.load, cfg.checkpoint
                )
            )
            if has_resume_checkpoint:
                checkpoint_path = cfg.checkpoint.load
                ckpt_step = cfg.checkpoint.ckpt_step
            elif cfg.checkpoint.pretrained_checkpoint:
                checkpoint_path = cfg.checkpoint.pretrained_checkpoint
                ckpt_step = None
            else:
                raise RuntimeError(
                    "No checkpoint source is available for ModelOpt state restoration"
                )
            if not has_modelopt_state(checkpoint_path, ckpt_step=ckpt_step):
                raise RuntimeError(
                    f"No modelopt_state found in selected checkpoint={checkpoint_path}"
                )
            load_modelopt_state(model, checkpoint_path, ckpt_step=ckpt_step)
            return model

        _register_pre_wrap_hook(cfg.model, modelopt_pre_wrap_hook)
    start_memory_history_recording(cfg.profiling)
    model = _build_distributed_model(cfg, pg_collection)
    cfg.model.timers = timers
    cfg.optimizer.timers = timers
    optimizer, scheduler = setup_optimizer(
        optimizer_config=cfg.optimizer,
        scheduler_config=cfg.scheduler,
        model=model,
        use_gloo_process_groups=cfg.dist.use_gloo_process_groups,
        pg_collection=pg_collection if cfg.dist.use_decentralized_pg else None,
        optimizer_config_override_provider=cfg.optimizer_config_override_provider,
    )
    tag_muon_fused_params(model, cfg.optimizer)
    timers("model-and-optimizer-setup").stop()
    barrier_and_log("after model, optimizer, and learning rate scheduler are built")
    should_load_checkpoint = _should_load_checkpoint(cfg, checkpoint_manager)
    if cfg.peft is not None:
        if should_load_checkpoint:
            cfg.checkpoint.finetune = False
    if should_load_checkpoint:
        timers("load-checkpoint", log_level=0).start(barrier=True)
        checkpoint_optimizer = (
            optimizer
            if cfg.checkpoint.load_optim and (not cfg.checkpoint.finetune)
            else None
        )
        with memory_efficient_fp32_optimizer_state_loading(checkpoint_optimizer):
            checkpoint_manager.load(
                CheckpointLoadContext(
                    state=state,
                    model=model,
                    optimizer=optimizer,
                    opt_param_scheduler=scheduler,
                    skip_load_to_model_and_opt=cfg.dist.use_torch_fsdp2,
                )
            )
        sync_hybrid_device_optimizer_fp32_master_copies(optimizer)
        timers("load-checkpoint").stop(barrier=True)
        timers.log(["load-checkpoint"])
    finalize_tensor_inspect_post_model_initialization(
        cfg.tensor_inspect,
        model,
        state.tensorboard_logger,
        state.wandb_logger,
        comet_logger=state.comet_logger,
        current_training_step=state.train_state.step,
    )
    _update_model_config_funcs(
        model,
        (
            cfg.model.transformer
            if isinstance(cfg.model, (GPTModelConfig, HybridModelConfig))
            else cfg.model
        ),
        cfg.ddp,
        optimizer,
        align_grad_reduce=cfg.dist.align_grad_reduce,
        pg_collection=pg_collection,
    )
    if should_fire(callback_manager, "on_data_init_start"):
        context = CallbackContext(
            state=state,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            user_state=callback_manager.user_state,
        )
        callback_manager.fire("on_data_init_start", context)
    timers("train/valid/test-data-iterators-setup", log_level=0).start(barrier=True)
    train_valid_test_datasets_provider = _bind_dataset_provider_context(
        train_valid_test_datasets_provider,
        tokenizer=tokenizer,
        pg_collection=pg_collection,
    )
    (
        train_data_iterator,
        valid_data_iterator,
        test_data_iterator,
    ) = setup_data_iterators(
        cfg=cfg,
        train_state=state.train_state,
        model_length=len(model),
        train_valid_test_datasets_provider=train_valid_test_datasets_provider,
        dp_group=pg_collection.dp,
        eval_dp_group=state._eval_pgs.dp if state._eval_pgs is not None else None,
    )
    timers("train/valid/test-data-iterators-setup").stop()
    barrier_and_log("after dataloaders are built")
    if state.train_state.step > 0:
        dataloader_load_path = getattr(cfg.dataset, "dataloader_load", None)
        if dataloader_load_path is None:
            ckpt_ctx = getattr(checkpoint_manager, "checkpointing_context", {})
            dataloader_load_path = ckpt_ctx.get("dataloader_state_dir")
        maybe_load_dataloader_state(
            train_data_iterator,
            state.train_state.step,
            dataloader_load_path,
            pg_collection=pg_collection,
        )
    print_rank_0("done with setup ...")
    timers.log(
        ["model-and-optimizer-setup", "train/valid/test-data-iterators-setup"],
        barrier=True,
    )
    return SetupOutput(
        state,
        model,
        optimizer,
        scheduler,
        train_data_iterator,
        valid_data_iterator,
        test_data_iterator,
        checkpoint_manager,
        pg_collection,
    )


def _build_distributed_model(cfg, pg_collection):
    """Build distributed model from either ModelConfig or ModelProviderMixin."""
    from megatron.bridge.training.setup import ModelConfig, inspect

    from ...ops.bridge_optimizer import uses_layer_wise_optimizer

    model_config = cfg.model
    use_layer_wise = uses_layer_wise_optimizer(cfg.optimizer)
    use_layer_wise_layout = getattr(cfg.optimizer, "use_layer_wise_param_layout", False)
    if isinstance(model_config, ModelConfig):
        builder_cls = model_config.get_builder_cls()
        builder = builder_cls(model_config)
        builder_kwargs = dict(
            pg_collection=pg_collection,
            ddp_config=cfg.ddp,
            overlap_param_gather_with_optimizer_step=cfg.optimizer.overlap_param_gather_with_optimizer_step,
            use_megatron_fsdp=cfg.dist.use_megatron_fsdp,
            use_torch_fsdp2=cfg.dist.use_torch_fsdp2,
            data_parallel_random_init=cfg.rng.data_parallel_random_init,
        )
        if (
            "use_layer_wise_distributed_optimizer"
            in inspect.signature(builder.build_distributed_models).parameters
        ):
            builder_kwargs.update(
                use_layer_wise_distributed_optimizer=use_layer_wise,
                use_layer_wise_param_layout=use_layer_wise_layout,
            )
        return builder.build_distributed_models(**builder_kwargs)
    else:
        return model_config.provide_distributed_model(
            ddp_config=cfg.ddp,
            use_megatron_fsdp=cfg.dist.use_megatron_fsdp,
            use_torch_fsdp2=cfg.dist.use_torch_fsdp2,
            overlap_param_gather_with_optimizer_step=cfg.optimizer.overlap_param_gather_with_optimizer_step,
            use_layer_wise_distributed_optimizer=use_layer_wise,
            use_layer_wise_param_layout=use_layer_wise_layout,
            data_parallel_random_init=cfg.rng.data_parallel_random_init,
            pg_collection=pg_collection,
        )


def _is_linear_fc1_weight(name: str) -> bool:
    """Match fused fc1 leaves: ``weight`` or grouped ``weight0``..``weightN``."""
    if "linear_fc1" not in name:
        return False
    leaf = name.rsplit(".", 1)[-1]
    if leaf == "weight":
        return True
    return leaf.startswith("weight") and leaf[6:].isdigit()


def _tp_or_gtp_active(model_config: Any) -> bool:
    """Whether dim-0 of a fused weight is sharded, which breaks shape inference."""
    tp = int(getattr(model_config, "tensor_model_parallel_size", 1) or 1)
    gtp = int(getattr(model_config, "tensor_parallel_num_weight_shards", 1) or 1)
    return tp > 1 or gtp > 1


def _tag_param(param: Any, split_shapes: list[int]) -> bool:
    """Tag a parameter and, when present, its bf16 -> fp32 optimizer master copy."""
    tagged = False
    for target in (param, getattr(param, "main_param", None)):
        if target is None:
            continue
        target.is_qkv = True
        target.qkv_split_shapes = split_shapes
        tagged = True
    return tagged


def tag_muon_fused_params(
    model_chunks: Iterable[Any] | None, optimizer_config: Any
) -> int:
    """Tag fused MLA / SwiGLU parameters for Muon Newton-Schulz splitting.

    Call this after the optimizer is constructed: bf16 model parameters get an
    fp32 ``main_param`` master copy (``Float16OptimizerWithFloat16Params``), and
    both objects are tagged so Muon sees the split regardless of which one ends
    up in its param groups. Muon evaluates ``is_qkv`` at step time, so tagging
    after construction is safe.

    Args:
        model_chunks: Model chunks, optionally wrapped by DDP / Float16Module.
        optimizer_config: Optimizer config carrying ``muon_split_mla`` and
            ``muon_split_glu``.

    Returns:
        Number of tagged parameters (``main_param`` copies not counted).
    """
    from megatron.bridge.utils.common_utils import print_rank_0
    from megatron.core.utils import get_model_config

    if model_chunks is None:
        return 0
    if not (
        getattr(optimizer_config, "muon_split_mla", False)
        or getattr(optimizer_config, "muon_split_glu", False)
    ):
        return 0

    split_mla = bool(getattr(optimizer_config, "muon_split_mla", False))
    split_glu = bool(getattr(optimizer_config, "muon_split_glu", False))
    tagged: list[str] = []

    for model_chunk in model_chunks:
        model_config = get_model_config(model_chunk)
        if _tp_or_gtp_active(model_config):
            logger.warning(
                "muon_split_mla/muon_split_glu skipped: TP or GTP > 1 is not supported by this tagging."
            )
            return 0

        num_heads = int(getattr(model_config, "num_attention_heads", 0) or 0)
        qk_head_dim = int(getattr(model_config, "qk_head_dim", 0) or 0)
        rope_head_dim = int(getattr(model_config, "qk_pos_emb_head_dim", 0) or 0)
        v_head_dim = int(getattr(model_config, "v_head_dim", 0) or 0)
        dense_ffn = int(getattr(model_config, "ffn_hidden_size", 0) or 0)
        moe_ffn = int(getattr(model_config, "moe_ffn_hidden_size", 0) or dense_ffn)
        shared_ffn = int(
            getattr(model_config, "moe_shared_expert_intermediate_size", 0) or 0
        )
        gated_linear_unit = bool(getattr(model_config, "gated_linear_unit", False))

        # MLA up weights are packed per head, not [all_qk; all_rope].
        q_up_shapes = (
            [qk_head_dim, rope_head_dim]
            if num_heads and qk_head_dim and rope_head_dim
            else None
        )
        kv_up_shapes = (
            [qk_head_dim, v_head_dim]
            if num_heads and qk_head_dim and v_head_dim
            else None
        )

        for name, param in model_chunk.named_parameters():
            if not param.requires_grad or param.dim() != 2:
                continue
            rows = int(param.shape[0])

            if (
                split_mla
                and q_up_shapes is not None
                and "linear_q_up_proj" in name
                and name.endswith("weight")
            ):
                if rows == num_heads * sum(q_up_shapes):
                    _tag_param(param, q_up_shapes)
                    tagged.append(
                        f"{name}{tuple(param.shape)}->{q_up_shapes}x{num_heads}"
                    )
                continue
            if (
                split_mla
                and kv_up_shapes is not None
                and "linear_kv_up_proj" in name
                and name.endswith("weight")
            ):
                if rows == num_heads * sum(kv_up_shapes):
                    _tag_param(param, kv_up_shapes)
                    tagged.append(
                        f"{name}{tuple(param.shape)}->{kv_up_shapes}x{num_heads}"
                    )
                continue

            if split_glu and gated_linear_unit and _is_linear_fc1_weight(name):
                # Grouped GEMM stores routed experts as weight0..N; shared expert is 2D.
                if "shared_experts" in name:
                    half = shared_ffn or moe_ffn
                elif "experts" in name:
                    half = moe_ffn
                else:
                    half = dense_ffn
                if half > 0 and rows == 2 * half:
                    _tag_param(param, [half, half])
                    tagged.append(f"{name}{tuple(param.shape)}->{[half, half]}")

    if tagged:
        print_rank_0(
            f"Muon fused-split tagged {len(tagged)} params, e.g. {', '.join(tagged[:8])}"
        )
        logger.info("Muon fused-split tagged %d params", len(tagged))

    return len(tagged)


PATCHES = (
    AttrPatch(
        id="megatron.bridge.muon.setup.setup",
        target="megatron.bridge.training.setup:setup",
        requires=("megatron.bridge.muon.setup.build-distributed-model",),
        replace=replacement(
            setup,
            "d9b8ed31f44fff5027ba0f2bcc035d60725c1413afb4158422cda86e1469e2d8",
            "megatron.bridge.muon.setup.setup",
        ),
        version_gates=("megatron-bridge >=0.6.2,<0.6.3",),
        rationale="Pass layer-wise model flags and tag fused weights after FP32 optimizer master parameters exist.",
        strategy="Replace only the reviewed function; resolve upstream dependencies at call time. Reject source drift.",
        upstream="NVIDIA-NeMo/Megatron-Bridge c0e164ed2 -> e89277e13; docs/BRIDGE_MUON.md",
        remove_when="Remove when upstream implements the supplied patch behavior.",
    ),
    AttrPatch(
        id="megatron.bridge.muon.setup.build-distributed-model",
        target="megatron.bridge.training.setup:_build_distributed_model",
        replace=replacement(
            _build_distributed_model,
            "222fbeb9c054ad1b8363e79e25d7079ac0b162e954e5b0494f70d54d1f9220fd",
            "megatron.bridge.muon.setup.build-distributed-model",
        ),
        version_gates=("megatron-bridge >=0.6.2,<0.6.3",),
        rationale="Pass layer-wise model flags and tag fused weights after FP32 optimizer master parameters exist.",
        strategy="Replace only the reviewed function; resolve upstream dependencies at call time. Reject source drift.",
        upstream="NVIDIA-NeMo/Megatron-Bridge c0e164ed2 -> e89277e13; docs/BRIDGE_MUON.md",
        remove_when="Remove when upstream implements the supplied patch behavior.",
    ),
)
