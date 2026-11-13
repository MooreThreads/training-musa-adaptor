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


def CheckpointConfig_finalize(self):
    """Post-initialization checks for checkpoint config."""
    if self.pretrained_checkpoint is not None:
        from megatron.bridge.training.utils.checkpoint_utils import file_exists

        assert file_exists(
            self.pretrained_checkpoint
        ), f"Pretrained checkpoint {self.pretrained_checkpoint} does not exist"
    if self.load_main_params_from_ckpt:
        assert (
            not self.load_optim
        ), "load_main_params_from_ckpt must be used with load_optim=False"
    if self.async_save:
        assert (
            self.save is not None
        ), "async_save is enabled, but save is not set. Set save to a valid path."
        assert (
            self.use_persistent_ckpt_worker
        ), "async_save requires use_persistent_ckpt_worker=True."
    if self.also_save_hf_checkpoint:
        if self.ckpt_format == "fsdp_dtensor":
            raise ValueError(
                "also_save_hf_checkpoint=True is not supported together with ckpt_format='fsdp_dtensor'. Use ckpt_format='torch_dist' when exporting additional HF weights during training."
            )
        if self.non_persistent_ckpt_type == "local":
            raise ValueError(
                "also_save_hf_checkpoint=True is not compatible with local non-persistent checkpoints. Use non_persistent_ckpt_type='global' or disable non-persistent saving."
            )
    if self.ckpt_step is not None:
        if self.load is None:
            raise ValueError(
                f"ckpt_step={self.ckpt_step} specified but checkpoint.load is None. Please set checkpoint.load to the base checkpoint directory."
            )


def ConfigContainer_validate(self):
    """Performs validation checks on the combined configuration.

    Calculates dependent values like data_parallel_size and scheduler steps.
    Ensures compatibility between different configuration settings.
    """
    from megatron.bridge.training.config import (
        DirectHFSFTDatasetConfig,
        EnergonDatasetConfig,
        GPTDatasetConfig,
        GPTModelConfig,
        GPTSFTDatasetConfig,
        HybridModelConfig,
        MockVLMSFTDatasetConfig,
        ValidationConfig,
        _enable_safe_hybridep_dispatch,
        _validate_and_sync_distributed_optimizer_settings,
        _validate_fine_grained_activation_offloading,
        _validate_mixed_precision_consistency,
        cuda_graph_module_names,
        fields,
        get_world_size_safe,
        is_full_iteration_cuda_graph,
        math,
        validate_cuda_graph_configuration,
        validate_flex_dispatcher_backend,
        warnings,
    )

    from ...ops.bridge_optimizer import uses_distributed_optimizer

    if self.train.num_epochs is not None and (
        not isinstance(self.dataset, GPTSFTDatasetConfig)
    ):
        raise ValueError(
            "num_epochs is only supported for finite GPTSFTDatasetConfig datasets because other dataset providers may build a requested number of samples instead of exposing their true dataset size."
        )
    if self.train.num_epochs is not None and self.dataset.dataloader_type != "batch":
        raise ValueError(
            'num_epochs is currently supported only with dataloader_type="batch"'
        )
    enable_in_batch_packing = getattr(self.dataset, "enable_in_batch_packing", False)
    enable_offline_packing = getattr(self.dataset, "enable_offline_packing", False)
    offline_packing_specs = getattr(self.dataset, "offline_packing_specs", None)
    uses_thd = enable_offline_packing or enable_in_batch_packing
    if enable_offline_packing and enable_in_batch_packing:
        raise ValueError(
            "enable_offline_packing and enable_in_batch_packing are mutually exclusive."
        )
    if enable_offline_packing and offline_packing_specs is None:
        raise ValueError(
            "offline_packing_specs must be set when enable_offline_packing=True."
        )
    if offline_packing_specs is not None and (not enable_offline_packing):
        raise ValueError(
            "enable_offline_packing must be True when offline_packing_specs is set."
        )
    if offline_packing_specs is not None:
        pad_cu_seqlens = offline_packing_specs.pad_cu_seqlens
        dataset_kwargs = getattr(self.dataset, "dataset_kwargs", None) or {}
        pad_to_max_length = (
            getattr(self.dataset, "pad_to_max_length", False) is True
            or dataset_kwargs.get("pad_to_max_length", False) is True
        )
        if pad_cu_seqlens and (not pad_to_max_length):
            raise ValueError(
                "offline_packing_specs.pad_cu_seqlens=True requires dataset pad_to_max_length=True."
            )
        cuda_graph_impl = getattr(self.model, "cuda_graph_impl", "none")
        cuda_graph_modules = cuda_graph_module_names(self.model)
        is_full_iteration_graph = is_full_iteration_cuda_graph(self.model)
        uses_training_cuda_graphs = (
            is_full_iteration_graph or cuda_graph_impl == "transformer_engine"
        )
        if uses_training_cuda_graphs and (not pad_to_max_length):
            raise ValueError(
                "Offline packing with CUDA graphs requires dataset pad_to_max_length=True."
            )
        captures_packed_attention = is_full_iteration_graph or (
            cuda_graph_impl == "transformer_engine"
            and (not cuda_graph_modules or "attn" in cuda_graph_modules)
        )
        if captures_packed_attention and (not pad_cu_seqlens):
            raise ValueError(
                "Packed attention CUDA graphs require offline_packing_specs.pad_cu_seqlens=True. Enable it for full-iteration, whole-layer, or attention-scoped capture."
            )
    if isinstance(
        self.dataset,
        (DirectHFSFTDatasetConfig, EnergonDatasetConfig, MockVLMSFTDatasetConfig),
    ):
        self.dataset.validate()
    if (
        isinstance(self.dataset, EnergonDatasetConfig)
        and self.dataset.micro_batch_size != self.train.micro_batch_size
    ):
        raise ValueError(
            f"EnergonDatasetConfig.micro_batch_size must match train.micro_batch_size ({self.dataset.micro_batch_size} != {self.train.micro_batch_size})."
        )
    if hasattr(self.dataset, "pad_to_max_length"):
        requires_fixed_seq_len = (
            getattr(self.model, "pipeline_model_parallel_size", 1) > 1
            or getattr(self.model, "expert_model_parallel_size", 1) > 1
        )
        self.dataset.pad_to_max_length = (
            self.dataset.pad_to_max_length or requires_fixed_seq_len
        )
    cp_size = getattr(self.model, "context_parallel_size", 1)
    eval_cp_size = self.dist.eval_context_parallel_size
    cp_sizes = {cp_size, eval_cp_size} if eval_cp_size is not None else {cp_size}
    tp_size = getattr(self.model, "tensor_model_parallel_size", 1)
    has_sp = getattr(self.model, "sequence_parallel", False)
    cp_multiples = [2 * size if size > 1 else 1 for size in cp_sizes]
    sp_multiples = [
        size * tp_size if has_sp and tp_size > 1 else 1 for size in cp_sizes
    ]
    collate_padding_multiple = math.lcm(*cp_multiples, *sp_multiples)
    if (
        isinstance(
            self.dataset,
            (DirectHFSFTDatasetConfig, EnergonDatasetConfig, MockVLMSFTDatasetConfig),
        )
        and self.dataset.seq_length % collate_padding_multiple != 0
    ):
        raise ValueError(
            f"{type(self.dataset).__name__}.seq_length must be divisible by the CP/SP collate padding multiple ({collate_padding_multiple})."
        )
    transformer_config = getattr(self.model, "transformer", self.model)
    if enable_in_batch_packing:
        transformer_config._enable_in_batch_packing = True
        if hasattr(self.dataset, "in_batch_packing_pad_to_multiple_of"):
            self.dataset.in_batch_packing_pad_to_multiple_of = collate_padding_multiple
    elif isinstance(
        self.dataset,
        (DirectHFSFTDatasetConfig, EnergonDatasetConfig, MockVLMSFTDatasetConfig),
    ):
        self.dataset.pad_to_multiple_of = math.lcm(
            self.dataset.pad_to_multiple_of, collate_padding_multiple
        )
    _enable_safe_hybridep_dispatch(transformer_config, uses_thd=uses_thd)
    if hasattr(self.dataset, "finalize"):
        self.dataset.finalize()
    if hasattr(self.ddp, "finalize"):
        self.ddp.finalize()
    if hasattr(self.optimizer, "finalize"):
        self.optimizer.finalize()
    validate_cuda_graph_configuration(self.model)
    if hasattr(self.model, "finalize"):
        self.model.finalize()
    self.logger.finalize()
    self.train.finalize()
    self.scheduler.finalize()
    self.checkpoint.finalize()
    if self.profiling is not None:
        self.profiling.finalize()
    if self.nvrx_straggler is not None:
        self.nvrx_straggler.finalize()
    if self.tensor_inspect is not None:
        self.tensor_inspect.finalize()
    if self.rng.te_rng_tracker or self.model.use_te_rng_tracker:
        self.model.use_te_rng_tracker = self.rng.te_rng_tracker = True
    for f in fields(self):
        sub_cfg = getattr(self, f.name)
        if hasattr(sub_cfg, "__post_init__") and (not hasattr(sub_cfg, "finalize")):
            sub_cfg.__post_init__()
    if not hasattr(self, "data_parallel_size") or self.data_parallel_size is None:
        world_size = get_world_size_safe()
        self.data_parallel_size = self.get_data_parallel_size(world_size)
        if self.comm_overlap is not None:
            self.comm_overlap.data_parallel_size = self.data_parallel_size
    if self.validation.eval_global_batch_size is None:
        assert (
            self.train.global_batch_size is not None
        ), "train.global_batch_size must be set when eval_global_batch_size is not explicitly configured"
        self.validation.eval_global_batch_size = self.train.global_batch_size
    if self.validation.eval_micro_batch_size is None:
        assert (
            self.train.micro_batch_size is not None
        ), "train.micro_batch_size must be set when eval_micro_batch_size is not explicitly configured"
        self.validation.eval_micro_batch_size = self.train.micro_batch_size
    if (
        isinstance(self.dataset, EnergonDatasetConfig)
        and self.dataset.do_validation
        and (self.dataset.micro_batch_size != self.validation.eval_micro_batch_size)
    ):
        raise ValueError(
            f"EnergonDatasetConfig.micro_batch_size must match validation.eval_micro_batch_size ({self.dataset.micro_batch_size} != {self.validation.eval_micro_batch_size})."
        )
    eval_data_parallel_size = self.data_parallel_size
    if self.dist.eval_context_parallel_size is not None:
        model_cfg = self.model
        eval_world_size = get_world_size_safe()
        if (
            hasattr(model_cfg, "dist_train")
            and getattr(model_cfg.dist_train, "use_dist_train", False) is True
        ):
            eval_world_size = model_cfg.dist_train.language_world_size
        eval_model_parallel_size = (
            model_cfg.tensor_model_parallel_size
            * model_cfg.pipeline_model_parallel_size
            * self.dist.eval_context_parallel_size
        )
        assert (
            eval_world_size % eval_model_parallel_size == 0
        ), f"world size ({eval_world_size}) is not divisible by eval model parallel size ({eval_model_parallel_size})"
        eval_data_parallel_size = eval_world_size // eval_model_parallel_size
    eval_dp_product = self.validation.eval_micro_batch_size * eval_data_parallel_size
    assert (
        self.validation.eval_global_batch_size % eval_dp_product == 0
    ), f"eval_global_batch_size ({self.validation.eval_global_batch_size}) must be divisible by eval_micro_batch_size * eval_data_parallel_size ({self.validation.eval_micro_batch_size} * {eval_data_parallel_size} = {eval_dp_product})"
    if self.dist.use_megatron_fsdp and self.dist.use_torch_fsdp2:
        raise ValueError(
            "use_megatron_fsdp and use_torch_fsdp2 are mutually exclusive."
        )
    if self.dist.use_megatron_fsdp or self.ddp.use_megatron_fsdp:
        self._validate_and_apply_megatron_fsdp_configs()
    is_fsdp = self.dist.use_megatron_fsdp or self.ddp.use_megatron_fsdp
    if (
        not is_fsdp
        and self.mixed_precision is not None
        and self.mixed_precision.fp8_param_gather
        and (self.mixed_precision.fp8_recipe == "mxfp8")
    ):
        assert (
            self.mixed_precision.reuse_grad_buf_for_mxfp8_param_ag
        ), "When fp8_param_gather=True and fp8_recipe='mxfp8', reuse_grad_buf_for_mxfp8_param_ag must be set to True"
    self._validate_and_apply_deterministic_mode()
    _validate_and_sync_distributed_optimizer_settings(self)
    if self.optimizer.optimizer not in ("adam", "sgd") and (
        self.dist.use_megatron_fsdp
        or self.ddp.use_megatron_fsdp
        or self.dist.use_torch_fsdp2
    ):
        raise ValueError(
            "Emerging optimizers such as Muon do not support Megatron-FSDP or Torch-FSDP2."
        )
    _validate_mixed_precision_consistency(self)
    _validate_fine_grained_activation_offloading(self)
    if is_full_iteration_cuda_graph(self.model):
        assert (
            not self.rerun_state_machine.check_for_nan_in_loss
        ), "check_for_nan_in_loss must be disabled when using full_iteration CUDA graph. Set rerun_state_machine.check_for_nan_in_loss=False."
    validate_cuda_graph_configuration(self.model)
    if getattr(self.model, "restore_modelopt_state", False):
        assert (
            not self.model.gradient_accumulation_fusion
        ), "Gradient accumulation fusion is not supported with ModelOpt/Quantized models. Please set model.gradient_accumulation_fusion=False"
        from megatron.bridge.training.post_training.checkpointing import (
            _validate_modelopt_checkpointing,
        )

        _validate_modelopt_checkpointing(self.checkpoint.non_persistent_ckpt_type)
    self._validate_hf_checkpoint_export_source()
    if self.checkpoint.save is not None or self.checkpoint.load is not None:
        if self.checkpoint.ckpt_format == "fsdp_dtensor":
            assert self.ddp.use_megatron_fsdp and (
                not self.dist.use_torch_fsdp2
            ), "fsdp_dtensor checkpoint format only supports Megatron FSDP"
    if self.checkpoint.async_save:
        assert self.checkpoint.ckpt_format in [
            "torch_dist",
            "fsdp_dtensor",
        ], "async_save is only supported with ckpt_format='torch_dist','fsdp_dtensor'"
    if self.tensor_inspect is not None and self.tensor_inspect.enabled:
        if self.tensor_inspect.log_dir is None:
            self.tensor_inspect.log_dir = self.checkpoint.save or "."
        if (
            self.tensor_inspect.init_training_step == 0
            and self.checkpoint.ckpt_step is not None
        ):
            self.tensor_inspect.init_training_step = int(self.checkpoint.ckpt_step)
    self.model.use_cpu_initialization = (
        self.model.use_cpu_initialization or self.dist.lazy_mpu_init
    )
    if self.dist.use_decentralized_pg:
        assert (
            not self.dist.use_gloo_process_groups
        ), "Gloo process groups are not supported when use_decentralized_pg=True. Decentralized process groups only support NCCL backend."
    if not self.dist.use_gloo_process_groups:
        if uses_distributed_optimizer(self.optimizer):
            assert self.checkpoint.ckpt_format in [
                "torch_dist",
                "fsdp_dtensor",
            ], "Legacy checkpointing requires ckpt_format='torch_dist' or 'fsdp_dtensor'"
    if self.checkpoint.dist_ckpt_optim_fully_reshardable:
        assert (
            not self.checkpoint.distrib_optim_fully_reshardable_mem_efficient
            or self.dist.use_gloo_process_groups
        ), "distrib_optim_fully_reshardable_mem_efficient requires dist.use_gloo_process_groups=True"
    self._validate_training_scheduler_compatibility()
    if self.train.train_iters is not None:
        self._calculate_scheduler_steps()
    if self.model.context_parallel_size > 1:
        assert (
            self.model.seq_length % (self.model.context_parallel_size * 2) == 0
        ), "Sequence length must be divisible by 2 * context parallel size if context parallel is used."
        if isinstance(
            self.dataset,
            (
                GPTSFTDatasetConfig,
                DirectHFSFTDatasetConfig,
                EnergonDatasetConfig,
                MockVLMSFTDatasetConfig,
            ),
        ):
            assert (
                self.model.calculate_per_token_loss
            ), "When finetuning with CP>1, calculate_per_token_loss must be True"
            assert (
                not self.ddp.average_in_collective
            ), "When finetuning with CP>1, average_in_collective must be False"
    self._validate_cp_comm_type()
    if enable_offline_packing:
        assert offline_packing_specs is not None
        if offline_packing_specs.packed_sequence_size <= 0:
            raise ValueError(
                "offline_packing_specs.packed_sequence_size must be greater than 0."
            )
        packed_sequence_size = offline_packing_specs.packed_sequence_size
        if self.train.micro_batch_size > 1:
            raise ValueError(
                f"Micro batch size should be 1 when training with packed sequence, but your micro batch size is {self.train.micro_batch_size}. \nThe following config is equivalent to your current setting for a packed dataset. Please update your config to the following: \nSet micro batch size to 1 (currently {self.train.micro_batch_size})\nSet global batch size to {self.train.global_batch_size // self.train.micro_batch_size} (currently {self.train.global_batch_size}) \nSet packed sequence length to {packed_sequence_size * self.train.micro_batch_size} (currently {packed_sequence_size}) \nFor details please visit https://docs.nvidia.com/nemo-framework/user-guide/latest/sft_peft/packed_sequence.html"
            )
    if enable_in_batch_packing and self.train.micro_batch_size == 1:
        raise ValueError(
            "micro_batch_size should be greater than 1 when using enable_in_batch_packing=True. In-batch packing concatenates multiple sequences within a microbatch, so at least 2 sequences are required per micro-batch."
        )
    if self.peft is not None:
        assert (
            self.checkpoint.pretrained_checkpoint is not None
        ), "PEFT requires a pretrained checkpoint path"
    if self.dataset is not None:
        if isinstance(
            self.dataset,
            (
                GPTDatasetConfig,
                GPTSFTDatasetConfig,
                DirectHFSFTDatasetConfig,
                EnergonDatasetConfig,
                MockVLMSFTDatasetConfig,
            ),
        ):
            data_seq_length = self.dataset.seq_length
            assert (
                self.model.seq_length == data_seq_length
            ), f"Please ensure sequence length configuration in model config and dataset config match.\nSequence length in model config: {self.model.seq_length}, Sequence length in dataset config: {data_seq_length}"
    if isinstance(self.model, (GPTModelConfig, HybridModelConfig)):
        validate_flex_dispatcher_backend(self.model.transformer)
    else:
        validate_flex_dispatcher_backend(self.model)
    for f in fields(ValidationConfig):
        train_val = getattr(self.train, f.name, None)
        if train_val is not None:
            warnings.warn(
                f"TrainingConfig.{f.name} is deprecated and will be removed in a future release. Use ValidationConfig.{f.name} instead.",
                stacklevel=2,
            )
            setattr(self.validation, f.name, train_val)


def _validate_and_sync_distributed_optimizer_settings(config):
    """Validate and synchronize distributed optimizer settings between DDP and optimizer configs.

    This function ensures that distributed optimizer settings are consistent across
    DDP and optimizer configurations. Emerging optimizers use layer-wise
    distribution; Adam and SGD use the ordinary distributed optimizer.

    Args:
        config: The configuration container to validate and potentially modify.
    """
    from megatron.bridge.training.config import warn_rank_0

    from ...ops.bridge_optimizer import (
        normalize_optimizer_config,
        uses_layer_wise_optimizer,
    )

    ddp_setting = config.ddp.use_distributed_optimizer
    optimizer_setting = config.optimizer.use_distributed_optimizer
    normalize_optimizer_config(
        config.optimizer, ddp_use_distributed_optimizer=ddp_setting
    )
    if uses_layer_wise_optimizer(config.optimizer):
        if config.ddp.num_distributed_optimizer_instances != 1:
            raise ValueError(
                "Layer-wise optimizers require num_distributed_optimizer_instances=1."
            )
        config.ddp.use_distributed_optimizer = False
    elif ddp_setting or optimizer_setting:
        if ddp_setting != optimizer_setting:
            warn_rank_0(
                f"Distributed optimizer settings were not in sync: ddp.use_distributed_optimizer={ddp_setting}, optimizer.use_distributed_optimizer={optimizer_setting}. Automatically enabling distributed optimizer for both settings."
            )
        config.ddp.use_distributed_optimizer = True
        config.optimizer.use_distributed_optimizer = True
    ddp_overlap = config.ddp.overlap_param_gather
    optimizer_overlap = config.optimizer.overlap_param_gather
    if ddp_overlap or optimizer_overlap:
        if ddp_overlap != optimizer_overlap:
            warn_rank_0(
                f"overlap_param_gather settings were not in sync: ddp.overlap_param_gather={ddp_overlap}, optimizer.overlap_param_gather={optimizer_overlap}. Automatically enabling overlap_param_gather for both settings."
            )
        config.ddp.overlap_param_gather = True
        config.optimizer.overlap_param_gather = True


PATCHES = (
    AttrPatch(
        id="megatron.bridge.muon.config.checkpoint-config.finalize",
        target="megatron.bridge.training.config:CheckpointConfig.finalize",
        replace=replacement(
            CheckpointConfig_finalize,
            "db774074d9916beedefa633b50f58ab98df92be82f1f594ebe812f50737fcdea",
            "megatron.bridge.muon.config.checkpoint-config.finalize",
        ),
        version_gates=("megatron-bridge >=0.6.2,<0.6.3",),
        rationale="Move reshard validation to the container and synchronize ordinary versus layer-wise optimizer settings.",
        strategy="Replace only the reviewed function; resolve upstream dependencies at call time. Reject source drift.",
        upstream="NVIDIA-NeMo/Megatron-Bridge c0e164ed2 -> e89277e13; docs/BRIDGE_MUON.md",
        remove_when="Remove when upstream implements the supplied patch behavior.",
    ),
    AttrPatch(
        id="megatron.bridge.muon.config.container.validate",
        target="megatron.bridge.training.config:ConfigContainer.validate",
        requires=(
            "megatron.bridge.muon.optimizer-config",
            "megatron.bridge.muon.config.checkpoint-config.finalize",
            "megatron.bridge.muon.config.validate-and-sync-distributed-optimizer-settings",
        ),
        replace=replacement(
            ConfigContainer_validate,
            "1249717fce2b6daef1ae4be10cc2d361f1631d521bea5a686e4fb5949b36d05d",
            "megatron.bridge.muon.config.container.validate",
        ),
        version_gates=("megatron-bridge >=0.6.2,<0.6.3",),
        rationale="Move reshard validation to the container and synchronize ordinary versus layer-wise optimizer settings.",
        strategy="Replace only the reviewed function; resolve upstream dependencies at call time. Reject source drift.",
        upstream="NVIDIA-NeMo/Megatron-Bridge c0e164ed2 -> e89277e13; docs/BRIDGE_MUON.md",
        remove_when="Remove when upstream implements the supplied patch behavior.",
    ),
    AttrPatch(
        id="megatron.bridge.muon.config.validate-and-sync-distributed-optimizer-settings",
        target="megatron.bridge.training.config:_validate_and_sync_distributed_optimizer_settings",
        replace=replacement(
            _validate_and_sync_distributed_optimizer_settings,
            "14ba7de243c280150f45882fa68ad7ae810130b28d8ba0d73f4ed1f4aa4277a2",
            "megatron.bridge.muon.config.validate-and-sync-distributed-optimizer-settings",
        ),
        version_gates=("megatron-bridge >=0.6.2,<0.6.3",),
        rationale="Move reshard validation to the container and synchronize ordinary versus layer-wise optimizer settings.",
        strategy="Replace only the reviewed function; resolve upstream dependencies at call time. Reject source drift.",
        upstream="NVIDIA-NeMo/Megatron-Bridge c0e164ed2 -> e89277e13; docs/BRIDGE_MUON.md",
        remove_when="Remove when upstream implements the supplied patch behavior.",
    ),
)
