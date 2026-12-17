#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Qwen3.5-VL MegatronMIMO runner on direct Hugging Face VLM SFT data.

This is the MegatronMIMO counterpart to the standard Qwen3.5-VL SFT recipe.
It runs on the same HF CORD-v2-style VLM SFT data, but routes the
batch through the MegatronMIMO heterogeneous-parallelism training path:
language and image encoder modules run on disjoint rank groups, each with its
own TP/PP/DP configuration.

Conversation examples are built with the standard HF VLM provider, then the
resulting Qwen batch is adapted into the MIMO forward shape:

  - language inputs: ``input_ids``, MRoPE ``position_ids``, labels, loss mask, and (when packing
    or with a reorder language cost term) the tokenizer's ``attention_mask``
  - image inputs: ``modality_inputs["images"]["qwen_visual"]``

Example 2-GPU smoke:

  FLASHINFER_DISABLE_VERSION_CHECK=1 CUDA_VISIBLE_DEVICES=0,1 \\
  uv run python -m torch.distributed.run --standalone --nproc_per_node=2 \\
    examples/multi_modal_hetero/qwen35/finetune_qwen35_vl.py \\
      --hf-model Qwen/Qwen3.5-0.8B \\
      --component language=tp=1,dp=1,rank_offset=0 \\
      --component images=tp=1,dp=1,rank_offset=1 \\
      --train-iters 2
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import functools
import logging
import math
import os
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from training_musa_adaptor.integrations import multi_modal_hetero as _mmh

_mmh.enable()
import torch.distributed as dist
from megatron.bridge import AutoBridge
from megatron.bridge.data.base import DatasetBuildContext
from megatron.bridge.data.builders import (
    ChatSFTPreprocessingConfig,
    DirectHFSFTDatasetBuilder,
    DirectHFSFTDatasetConfig,
    HFDatasetSourceConfig,
)
from megatron.bridge.data.conversation_processing import (
    assistant_mask_boundary_config_from_markers,
    build_assistant_loss_mask,
    chat_template_kwargs_from_example,
)
from megatron.bridge.data.datasets.utils import IGNORE_INDEX
from megatron.bridge.data.megatron_mimo.canonical_sampler import (
    build_canonical_mimo_data_loader,
    canonical_grid_size,
)
from megatron.bridge.data.megatron_mimo.dp_utils import (
    _find_rank_module,
    get_megatron_mimo_sampling_info,
)
from megatron.bridge.data.samplers import build_pretraining_data_loader
from megatron.bridge.data.sources.hf import hf_dataset_supports_split
from megatron.bridge.data.token_utils import extract_skipped_token_ids
from megatron.bridge.models.megatron_mimo.megatron_mimo_config import (
    MegatronMIMOParallelismConfig,
    ModuleParallelismConfig,
)
from megatron.bridge.models.megatron_mimo.megatron_mimo_provider import (
    MegatronMIMOProvider,
)
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.rope import get_rope_index
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils import (
    expand_thw,
    reorganize_inputs,
)
from megatron.bridge.recipes.utils.optimizer_utils import (
    distributed_fused_adam_with_cosine_annealing,
)
from megatron.bridge.training.checkpointing import load_checkpoint
from megatron.bridge.training.config import (
    CheckpointConfig,
    ConfigContainer,
    LoggerConfig,
    OptimizerConfig,
    ProfilingConfig,
    TrainingConfig,
)
from megatron.bridge.training.megatron_mimo_parallel_utils import get_active_module_pg
from megatron.bridge.training.megatron_mimo_step import (
    forward_step as megatron_mimo_forward_step,
)
from megatron.bridge.training.pretrain_megatron_mimo import pretrain_megatron_mimo
from megatron.bridge.training.state import GlobalState, TrainState
from megatron.bridge.training.tokenizers.config import TokenizerConfig
from megatron.bridge.training.utils.visual_inputs import GenericVisualInputs
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.models.mimo.config.role import MIMO_LANGUAGE_MODULE_KEY
from transformers import AutoConfig

from training_musa_adaptor.integrations.multi_modal_hetero._mimo_ops import (
    is_colocated_config,
)
from training_musa_adaptor.integrations.multi_modal_hetero.dp_helpers import (
    ENCODER_FULL_GRID_KEY,
    ENCODER_PRESLICED_KEY,
    IMAGES_PER_SAMPLE_KEY,
    encoder_image_range,
)

G_COMPONENT_KEY_TO_FIELD = {
    "tp": "tensor_model_parallel_size",
    "pp": "pipeline_model_parallel_size",
    "dp": "data_parallel_size",
    "cp": "context_parallel_size",
    "ep": "expert_model_parallel_size",
    "etp": "expert_tensor_parallel_size",
    "rank_offset": "rank_offset",
}
G_DEFAULT_COMPONENTS = [
    "language=tp=1,dp=1,rank_offset=0",
    "images=tp=1,dp=1,rank_offset=1",
]
G_EXAMPLE_ROOT = "/workspace/qwen35_vl_mimo"

G_RANK_LOG_FILE = None


@dataclass(frozen=True)
class Qwen35MIMOHFSpec:
    """Qwen3.5-VL constants needed by the HF-data MIMO adapter."""

    image_token_id: int = 248056
    video_token_id: int = 248057
    vision_start_token_id: int = 248053
    vision_end_token_id: int = 248054
    pad_token_id: int = 0
    spatial_merge_size: int = 2
    image_modality_name: str = "images"
    image_encoder_key: str = "qwen_visual"

    @property
    def square_merge_size(self) -> int:
        return self.spatial_merge_size**2


@dataclass(frozen=True)
class MIMOBatchSpec:
    """Rank-local batch fields required by the active MIMO module/stage."""

    input_ids: bool = True
    position_ids: bool = True
    labels: bool = True
    loss_mask: bool = True
    modality_inputs: bool = True
    attention_mask: bool = False

    def describe(self) -> str:
        enabled = [
            name
            for name, value in (
                ("input_ids", self.input_ids),
                ("position_ids", self.position_ids),
                ("labels", self.labels),
                ("loss_mask", self.loss_mask),
                ("modality_inputs", self.modality_inputs),
                ("attention_mask", self.attention_mask),
            )
            if value
        ]
        return ",".join(enabled) if enabled else "none"


def _log(message: str) -> None:
    """Write a rank-prefixed message to stdout and the per-rank log file."""
    rank = dist.get_rank() if dist.is_initialized() else "?"
    line = f"[Rank {rank}] {message}\n"
    if G_RANK_LOG_FILE is not None:
        G_RANK_LOG_FILE.write(line)
        G_RANK_LOG_FILE.flush()
    print(line, end="", flush=True)


def _get_int_attr(config: object | None, name: str, default: int) -> int:
    if config is None:
        return default
    value = getattr(config, name, default)
    return default if value is None else int(value)


def _build_hf_spec(
    hf_config: object, *, pad_token_id: int | None = None
) -> Qwen35MIMOHFSpec:
    text_config = getattr(hf_config, "text_config", hf_config)
    vision_config = getattr(hf_config, "vision_config", None)
    if pad_token_id is None:
        pad_token_id = _get_int_attr(text_config, "pad_token_id", 0)
    return Qwen35MIMOHFSpec(
        image_token_id=_get_int_attr(hf_config, "image_token_id", 248056),
        video_token_id=_get_int_attr(hf_config, "video_token_id", 248057),
        vision_start_token_id=_get_int_attr(hf_config, "vision_start_token_id", 248053),
        vision_end_token_id=_get_int_attr(hf_config, "vision_end_token_id", 248054),
        pad_token_id=pad_token_id,
        spatial_merge_size=_get_int_attr(vision_config, "spatial_merge_size", 2),
    )


def _tokenizer_pad_token_id(args: argparse.Namespace) -> int | None:
    """Pad id of the tokenizer that actually pads the batches (pad falls back to eos,
    mirroring ``normalize_direct_hf_sft_processor``)."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.processor_path or args.hf_model, trust_remote_code=args.trust_remote_code
    )
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    return (
        pad_token_id
        if pad_token_id is not None
        else getattr(tokenizer, "eos_token_id", None)
    )


def _parse_component_spec(raw: str) -> tuple[str, ModuleParallelismConfig]:
    if "=" not in raw:
        raise ValueError(
            f"Invalid --component {raw!r}; expected name=tp=N[,pp=N,dp=N,cp=N,ep=N,etp=N,rank_offset=N]"
        )

    name, _, payload = raw.partition("=")
    parsed: dict[str, int] = {}
    for item in payload.split(","):
        key, _, raw_value = item.partition("=")
        if key not in G_COMPONENT_KEY_TO_FIELD or not raw_value:
            raise ValueError(f"Invalid component field {item!r} in {raw!r}")
        parsed[G_COMPONENT_KEY_TO_FIELD[key]] = int(raw_value)

    return name, ModuleParallelismConfig(**parsed)


def _parse_profile_ranks(raw: str) -> list[int]:
    value = raw.strip().lower()
    if value in ("", "all"):
        return []
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def _build_parallelism_config(
    component_specs: list[str], world_size: int
) -> MegatronMIMOParallelismConfig:
    module_parallelisms: dict[str, ModuleParallelismConfig] = {}
    for raw in component_specs:
        name, parallelism = _parse_component_spec(raw)
        if name in module_parallelisms:
            raise ValueError(f"Duplicate --component for {name!r}")
        if parallelism.data_parallel_size is None:
            raise ValueError(f"Component {name!r} must set dp explicitly in {raw!r}.")
        module_parallelisms[name] = parallelism

    if MIMO_LANGUAGE_MODULE_KEY not in module_parallelisms:
        raise ValueError(f"Component layout must include {MIMO_LANGUAGE_MODULE_KEY!r}.")

    used_ranks = max(
        p.rank_offset + p.total_ranks for p in module_parallelisms.values()
    )
    if used_ranks != world_size:
        raise ValueError(
            f"Component layout uses {used_ranks} ranks, but torch world_size is {world_size}. "
            "Set --component rank_offset/dp/tp/pp to cover every rank exactly once."
        )

    return MegatronMIMOParallelismConfig(module_parallelisms=module_parallelisms)


def _rank_grid_and_module(grids: dict[str, Any]) -> tuple[Any | None, str | None]:
    if not dist.is_initialized():
        return None, None
    for module_name, grid in grids.items():
        if grid.is_current_rank_in_grid():
            return grid, module_name
    return None, None


def _grid_dim_size(grid: Any, dim_name: str, default: int = 1) -> int:
    dim_names = getattr(grid, "dim_names", ())
    if dim_name not in dim_names:
        return default
    return int(grid.shape[dim_names.index(dim_name)])


def _grid_dim_rank(grid: Any, dim_name: str, default: int = 0) -> int:
    dim_names = getattr(grid, "dim_names", ())
    if dim_name not in dim_names:
        return default
    return int(grid.get_pg([dim_name]).rank())


def _batch_spec_for_rank(cfg: Any) -> MIMOBatchSpec:
    grids = getattr(cfg.model, "_grids", None)
    if not grids:
        return MIMOBatchSpec()

    grid_list = list(grids.values())
    if len(grid_list) > 1 and all(
        g.rank_offset == grid_list[0].rank_offset and g.size == grid_list[0].size
        for g in grid_list[1:]
    ):
        # Colocated: every rank runs the encoders and the language model, so it
        # needs the union of both batch specs. Encoders are single-stage and run
        # on every rank; language fields follow the language PP stage.
        language_grid = grids[MIMO_LANGUAGE_MODULE_KEY]
        pp_rank = _grid_dim_rank(language_grid, "pp", 0)
        pp_size = _grid_dim_size(language_grid, "pp", 1)
        return MIMOBatchSpec(
            input_ids=True,
            position_ids=True,
            labels=pp_rank == pp_size - 1,
            loss_mask=pp_rank == pp_size - 1,
            modality_inputs=True,
        )

    grid, module_name = _rank_grid_and_module(grids)
    if grid is None or module_name is None:
        return MIMOBatchSpec(
            input_ids=False,
            position_ids=False,
            labels=False,
            loss_mask=False,
            modality_inputs=False,
        )

    pp_rank = _grid_dim_rank(grid, "pp", 0)
    pp_size = _grid_dim_size(grid, "pp", 1)
    is_first_pp = pp_rank == 0
    is_last_pp = pp_rank == pp_size - 1

    dataset_cfg = getattr(cfg, "dataset", None)
    packing_active = bool(getattr(dataset_cfg, "enable_in_batch_packing", False))
    reorder_active = bool(
        getattr(dataset_cfg, "megatron_mimo_scalable_dp", False)
        and getattr(dataset_cfg, "megatron_mimo_intra_microbatch_reorder", False)
    )
    language_cost_active = reorder_active and (
        getattr(dataset_cfg, "megatron_mimo_reorder_language_cost_weight", 0.0) > 0
    )

    if module_name == MIMO_LANGUAGE_MODULE_KEY:
        return MIMOBatchSpec(
            input_ids=is_first_pp or reorder_active,
            # Qwen3.5-VL mRoPE needs position_ids on every language PP stage.
            position_ids=True,
            labels=is_last_pp,
            loss_mask=is_last_pp,
            modality_inputs=False,
            # Packing length source; the packer nulls it again before the model.
            attention_mask=packing_active or language_cost_active,
        )

    return MIMOBatchSpec(
        # Encoder first stages need input_ids to attach per-sample split metadata.
        input_ids=is_first_pp or reorder_active,
        position_ids=False,
        labels=False,
        loss_mask=False,
        modality_inputs=is_first_pp,
        attention_mask=language_cost_active,
    )


def _project_adapted_batch(
    adapted: dict[str, Any],
    batch_spec: MIMOBatchSpec,
) -> dict[str, Any]:
    if not batch_spec.input_ids:
        adapted["input_ids"] = None
    if not batch_spec.position_ids:
        adapted["position_ids"] = None
    if not batch_spec.labels:
        adapted["labels"] = None
    if not batch_spec.loss_mask:
        adapted["loss_mask"] = None
    if not batch_spec.modality_inputs:
        adapted["modality_inputs"] = None
    if not batch_spec.attention_mask:
        adapted["attention_mask"] = None
    return adapted


def _validate_mimo_batch_sizes(
    parallelism_config: MegatronMIMOParallelismConfig,
    args: argparse.Namespace,
) -> list[str]:
    if args.micro_batch_size <= 0:
        raise ValueError(
            f"--micro-batch-size must be positive, got {args.micro_batch_size}."
        )
    if args.global_batch_size <= 0:
        raise ValueError(
            f"--global-batch-size must be positive, got {args.global_batch_size}."
        )
    if args.global_batch_size % args.micro_batch_size != 0:
        raise ValueError(
            f"--global-batch-size ({args.global_batch_size}) must be divisible by "
            f"--micro-batch-size ({args.micro_batch_size})."
        )

    if args.intra_microbatch_reorder and not args.pad_to_seq_length:
        raise ValueError(
            "--intra-microbatch-reorder requires --pad-to-seq-length true (exchanged samples must share one "
            "sequence length)."
        )
    if (
        args.intra_microbatch_reorder
        and not args.no_overlap_intra_microbatch_reorder
        and os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS") == "1"
    ):
        raise ValueError(
            "--intra-microbatch-reorder with overlap deadlocks under CUDA_DEVICE_MAX_CONNECTIONS=1 (single "
            "hardware queue serializes the prefetch all-to-all and the DDP all-reduce in rank-dependent "
            "order). Add --no-overlap-intra-microbatch-reorder or unset the variable."
        )

    summaries = []
    _lang_p = parallelism_config.module_parallelisms.get(MIMO_LANGUAGE_MODULE_KEY)
    language_dp = _lang_p.data_parallel_size if _lang_p is not None else None
    for name, parallelism in parallelism_config.module_parallelisms.items():
        dp = parallelism.data_parallel_size
        if dp is None:
            raise ValueError(f"Component {name!r} must set dp explicitly.")
        if (
            is_colocated_config(parallelism_config)
            and name != MIMO_LANGUAGE_MODULE_KEY
            and language_dp is not None
            and dp > language_dp
        ):
            # Colocated encoders wider than the language model split each language
            # replica's images, so only the language DP has to divide the batch.
            summaries.append(
                f"{name}: dp={dp}, splits each language replica's images {dp // language_dp}-way"
            )
            continue
        if args.micro_batch_size % dp != 0:
            raise ValueError(
                f"--micro-batch-size ({args.micro_batch_size}) must be divisible by component {name!r} dp ({dp})."
            )
        summaries.append(f"{name}: dp={dp}, local_mbs={args.micro_batch_size // dp}")
    return summaries


def _build_mimo_provider(
    hf_config: object,
    parallelism_config: MegatronMIMOParallelismConfig,
    args: argparse.Namespace,
) -> MegatronMIMOProvider:
    bridge = AutoBridge.from_hf_config(hf_config)
    standard_provider = bridge.to_megatron_provider(load_weights=False)
    standard_provider.seq_length = args.seq_length
    if hasattr(standard_provider, "language_max_sequence_length"):
        standard_provider.language_max_sequence_length = args.seq_length
    standard_provider.bf16 = not args.fp32
    standard_provider.fp16 = False
    if args.fp32:
        # AutoBridge takes params_dtype from the HF config (bf16); the language and
        # vision configs both build from it.
        standard_provider.params_dtype = torch.float32
    standard_provider.use_cpu_initialization = True
    if args.recompute_granularity != "none":
        # The vision TransformerConfig copies these when the modality spec is built, so
        # they must be set before MegatronMIMOProvider.from_standard_provider().
        standard_provider.recompute_granularity = args.recompute_granularity
        if args.recompute_granularity == "full":
            standard_provider.recompute_method = args.recompute_method
            standard_provider.recompute_num_layers = args.recompute_num_layers
    if hasattr(standard_provider, "mtp_num_layers"):
        standard_provider.mtp_num_layers = None
    if args.calculate_per_token_loss:
        # Language CP already implies per-token loss; this makes CP=1 runs optimize
        # the same objective (sum over tokens / global token count).
        standard_provider.calculate_per_token_loss = True
    for item in args.provider_override:
        # Same knob values as the plain-Bridge arm's recipe overrides (e.g. MoE fusions).
        key, _, raw = item.partition("=")
        if not hasattr(standard_provider, key):
            raise ValueError(f"--provider-override: provider has no attribute {key!r}")
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            value = raw
        if key == "attention_backend" and isinstance(value, str):
            from megatron.core.transformer.enums import AttnBackend

            value = AttnBackend[value]
        setattr(standard_provider, key, value)
    if hasattr(standard_provider, "_enable_in_batch_packing"):
        standard_provider._enable_in_batch_packing = False

    provider = MegatronMIMOProvider.from_standard_provider(
        standard_provider=standard_provider,
        megatron_mimo_parallelism_config=parallelism_config,
    )
    _override_vision_recompute(provider, args)
    provider.use_cpu_initialization = True
    provider.bf16 = not args.fp32
    provider.fp16 = False
    provider.offload_colocated_encoders = args.offload_colocated_encoders
    provider.freeze_language_model = args.freeze_llm
    provider.freeze_modality_encoders = {"images": args.freeze_vision}
    provider.freeze_modality_projections = {"images": args.freeze_projector}
    if not hasattr(provider, "num_moe_experts"):
        provider.num_moe_experts = None
    return provider


def _iter_vision_transformer_configs(spec):
    """Yield every vision TransformerConfig (the ones carrying ``deepstack_visual_indexes``) in a spec tree."""
    seen = set()

    def walk(obj):
        if id(obj) in seen:
            return
        seen.add(id(obj))
        if hasattr(obj, "deepstack_visual_indexes") and hasattr(
            obj, "recompute_granularity"
        ):
            yield obj
            return
        if isinstance(obj, dict):
            children = list(obj.values())
        elif isinstance(obj, (list, tuple)):
            children = list(obj)
        else:
            children = [getattr(obj, "params", None), getattr(obj, "submodules", None)]
        for child in children:
            if child is not None:
                yield from walk(child)

    yield from walk(spec)


def _override_vision_recompute(provider, args: argparse.Namespace) -> None:
    """Give the vision encoder its own recompute setting; by default it follows the language model."""
    configs = list(
        _iter_vision_transformer_configs(dict(provider.modality_submodules_spec or {}))
    )
    if args.vision_recompute_granularity != "same":
        for cfg in configs:
            cfg.recompute_granularity = (
                None
                if args.vision_recompute_granularity == "none"
                else args.vision_recompute_granularity
            )
            if args.vision_recompute_granularity == "full":
                cfg.recompute_method = args.recompute_method
                cfg.recompute_num_layers = (
                    args.vision_recompute_num_layers
                    if args.vision_recompute_num_layers is not None
                    else args.recompute_num_layers
                )
            else:
                cfg.recompute_method = None
                cfg.recompute_num_layers = None
    if int(os.environ.get("RANK", "0")) == 0:
        std = provider.standard_provider
        print(
            f"[recompute] language: granularity={getattr(std, 'recompute_granularity', None)} "
            f"method={getattr(std, 'recompute_method', None)} num_layers={getattr(std, 'recompute_num_layers', None)} | "
            f"vision ({len(configs)} config(s)): "
            + ", ".join(
                f"granularity={c.recompute_granularity} method={c.recompute_method} num_layers={c.recompute_num_layers}"
                for c in configs
            ),
            flush=True,
        )


def _build_dataset_source(args: argparse.Namespace) -> HFDatasetSourceConfig:
    if args.dataset_name is not None:
        if (
            args.dataset_path is not None
            or args.dataset_subset is not None
            or args.schema_adapter is not None
        ):
            raise ValueError(
                "--dataset-name owns its path, subset, and schema adapter; do not combine it with custom source flags."
            )
        return HFDatasetSourceConfig(dataset_name=args.dataset_name)
    return HFDatasetSourceConfig(
        path_or_dataset=args.dataset_path,
        subset=args.dataset_subset,
        schema_adapter=args.schema_adapter,
    )


def _build_dataset_config(args: argparse.Namespace) -> DirectHFSFTDatasetConfig:
    source = _build_dataset_source(args)
    auto_validation = source.dataset_name is not None and hf_dataset_supports_split(
        source, "validation"
    )
    do_validation = (
        auto_validation if args.do_validation is None else args.do_validation
    )
    dataset_config = DirectHFSFTDatasetConfig(
        seq_length=args.seq_length,
        preprocessing=ChatSFTPreprocessingConfig(),
        hf_processor_path=args.processor_path or args.hf_model,
        source=source,
        num_workers=args.num_workers,
        dataloader_type=args.dataloader_type,
        data_sharding=True,
        pin_memory=not getattr(args, "no_pin_memory", False),
        persistent_workers=args.num_workers > 0
        and not getattr(args, "no_persistent_workers", False),
        # MegatronMIMO packs in the step, after the module-DP slice (deferred packing).
        enable_in_batch_packing=args.pack_sequences_in_batch,
        defer_in_batch_packing_to_step=True,
        megatron_mimo_scalable_dp=args.scalable_dp,
        megatron_mimo_intra_microbatch_reorder=args.intra_microbatch_reorder,
        megatron_mimo_reorder_encoder_cost_weight=args.reorder_encoder_cost_weight,
        megatron_mimo_reorder_language_cost_weight=args.reorder_language_cost_weight,
        megatron_mimo_reorder_overlap=not args.no_overlap_intra_microbatch_reorder,
        megatron_mimo_reorder_window_size=args.reorder_window_size,
        do_validation=do_validation,
        do_test=False,
        trust_remote_code=args.trust_remote_code,
    )
    dataset_config.drop_last = True
    return dataset_config


def _pad_or_truncate_2d(
    tensor: torch.Tensor | None, target_len: int, pad_value: int | float
) -> torch.Tensor | None:
    if tensor is None:
        return None
    cur_len = tensor.size(1)
    if cur_len == target_len:
        return tensor.contiguous()
    if cur_len > target_len:
        return tensor[:, :target_len].contiguous()
    pad = torch.full(
        (tensor.size(0), target_len - cur_len),
        pad_value,
        dtype=tensor.dtype,
        device=tensor.device,
    )
    return torch.cat([tensor, pad], dim=1).contiguous()


def _validate_multimodal_truncation(
    input_ids: torch.Tensor, target_len: int, spec: Qwen35MIMOHFSpec
) -> None:
    if input_ids.size(1) <= target_len:
        return
    truncated_ids = input_ids[:, target_len:]
    truncates_visual_tokens = torch.any(
        (truncated_ids == spec.image_token_id) | (truncated_ids == spec.video_token_id)
    )
    if truncates_visual_tokens:
        raise ValueError(
            f"seq_length={target_len} truncates Qwen visual tokens from a batch of length {input_ids.size(1)}. "
            "Increase --seq-length or reduce the processor's visual resolution budget."
        )


def _normalized_visual_kwargs(batch: dict[str, Any]) -> dict[str, torch.Tensor]:
    visual_inputs = batch.get("visual_inputs")
    if visual_inputs is None:
        return {}
    return visual_inputs.normalized_for_model()


def _safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _iter_image_parts(example: dict[str, Any]) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    conversation = example.get("conversation", [])
    if not isinstance(conversation, list):
        return parts
    for turn in conversation:
        if not isinstance(turn, dict):
            continue
        content = turn.get("content", [])
        if isinstance(content, dict):
            content = [content]
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image":
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "video":
                raise NotImplementedError(
                    "Qwen metadata-only MIMO data mode does not support video samples yet."
                )
    return parts


def _image_size_from_part(part: dict[str, Any]) -> tuple[int, int]:
    image = part.get("image")
    size = getattr(image, "size", None)
    if isinstance(size, (tuple, list)) and len(size) >= 2:
        width = _safe_int(size[0])
        height = _safe_int(size[1])
        if width is not None and height is not None:
            return width, height

    if isinstance(image, str) and image.startswith("file://"):
        image = image[7:]
    if isinstance(image, str) and not image.startswith(
        ("http://", "https://", "data:image")
    ):
        from PIL import Image

        with Image.open(image) as opened:
            width, height = opened.size
        return int(width), int(height)

    raise ValueError(
        "Metadata-only Qwen collate needs PIL images or local image paths to infer image_grid_thw."
    )


def _qwen_vision_info_resized_hw(
    part: dict[str, Any], width: int, height: int
) -> tuple[int, int]:
    from qwen_vl_utils.vision_process import (
        IMAGE_MAX_TOKEN_NUM,
        IMAGE_MIN_TOKEN_NUM,
        SPATIAL_MERGE_SIZE,
        smart_resize,
    )

    # qwen_vl_utils.process_vision_info() calls fetch_image() before the HF
    # processor.  Match that size-only transform without materializing pixels.
    patch_factor = 14 * int(SPATIAL_MERGE_SIZE)
    if "resized_height" in part and "resized_width" in part:
        return smart_resize(
            int(part["resized_height"]), int(part["resized_width"]), factor=patch_factor
        )
    min_pixels = part.get("min_pixels", IMAGE_MIN_TOKEN_NUM * patch_factor**2)
    max_pixels = part.get("max_pixels", IMAGE_MAX_TOKEN_NUM * patch_factor**2)
    return smart_resize(
        height,
        width,
        factor=patch_factor,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )


def _qwen_image_grid_for_part(
    part: dict[str, Any],
    image_processor: Any,
    *,
    min_pixels: int,
    max_pixels: int,
) -> tuple[int, int, int]:
    from qwen_vl_utils.vision_process import smart_resize

    width, height = _image_size_from_part(part)
    height, width = _qwen_vision_info_resized_hw(part, width, height)
    patch_size = int(getattr(image_processor, "patch_size", 16))
    merge_size = int(getattr(image_processor, "merge_size", 2))
    resized_height, resized_width = smart_resize(
        height,
        width,
        factor=patch_size * merge_size,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    return 1, resized_height // patch_size, resized_width // patch_size


def _expand_qwen_image_placeholders(
    text: str,
    grids: list[tuple[int, int, int]],
    *,
    image_token: str,
    merge_size: int,
) -> str:
    merge_length = merge_size**2
    for grid in grids:
        if image_token not in text:
            raise ValueError(
                "Image grid metadata exists but the chat template has no image token placeholder."
            )
        num_image_tokens = math.prod(grid) // merge_length
        text = text.replace(image_token, "<|placeholder|>" * num_image_tokens, 1)
    return text.replace("<|placeholder|>", image_token)


def _build_qwen_metadata_batch(
    items: list[Any],
    *,
    processor: Any,
    spec: Qwen35MIMOHFSpec,
    min_pixels: int,
    max_pixels: int,
) -> tuple[dict[str, Any], torch.Tensor | None]:
    image_processor = getattr(processor, "image_processor", None)
    tokenizer = getattr(processor, "tokenizer", processor)
    if image_processor is None:
        raise ValueError(
            "Qwen metadata-only collate requires processor.image_processor."
        )

    image_token = getattr(processor, "image_token", "<|image_pad|>")
    merge_size = int(getattr(image_processor, "merge_size", spec.spatial_merge_size))
    texts: list[str] = []
    per_sample_grids: list[list[tuple[int, int, int]]] = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(
                "Qwen metadata-only collate expects dict conversation examples."
            )
        text = processor.apply_chat_template(
            item["conversation"],
            tokenize=False,
            **chat_template_kwargs_from_example(item),
        )
        grids = [
            _qwen_image_grid_for_part(
                part, image_processor, min_pixels=min_pixels, max_pixels=max_pixels
            )
            for part in _iter_image_parts(item)
        ]
        texts.append(
            _expand_qwen_image_placeholders(
                text, grids, image_token=image_token, merge_size=merge_size
            )
        )
        per_sample_grids.append(grids)

    tokenized = tokenizer(
        texts, padding=True, return_tensors="pt", return_token_type_ids=False
    )
    input_ids = tokenized["input_ids"].contiguous()
    attention_mask = tokenized.get("attention_mask")
    if isinstance(attention_mask, torch.Tensor):
        attention_mask = attention_mask.contiguous()

    skipped_tokens = extract_skipped_token_ids(processor)
    # Imported lazily so text-only ranks do not load the Qwen visual collator.
    from megatron.bridge.models.qwen_vl.data.collate_fn import (
        CHATML_ASSISTANT_END,
        CHATML_ASSISTANT_START,
    )

    boundary_config = assistant_mask_boundary_config_from_markers(
        processor,
        assistant_start=CHATML_ASSISTANT_START,
        assistant_end=CHATML_ASSISTANT_END,
    )
    loss_mask = torch.stack(
        [
            build_assistant_loss_mask(
                item,
                row_input_ids,
                processor,
                skipped_tokens,
                boundary_config=boundary_config,
                warn_on_all_masked=True,
            )
            for item, row_input_ids in zip(items, input_ids)
        ]
    ).to(dtype=torch.float32)
    labels = input_ids.clone()[:, 1:].contiguous()
    labels = torch.cat([labels, IGNORE_INDEX * torch.ones_like(labels[:, :1])], dim=1)
    if skipped_tokens.numel() > 0:
        labels = labels.masked_fill(
            torch.isin(labels, skipped_tokens.to(device=labels.device)), IGNORE_INDEX
        )
    loss_mask = torch.cat([loss_mask[:, 1:], torch.zeros_like(loss_mask[:, :1])], dim=1)
    labels = labels.masked_fill(loss_mask == 0, IGNORE_INDEX)

    flat_grids = [grid for grids in per_sample_grids for grid in grids]
    image_grid_thw = torch.tensor(flat_grids, dtype=torch.long) if flat_grids else None
    return (
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "loss_mask": loss_mask,
            "visual_inputs": GenericVisualInputs(image_grid_thw=image_grid_thw),
        },
        image_grid_thw,
    )


def _images_per_sample(
    input_ids: torch.Tensor, grid_thw: torch.Tensor, spec: Qwen35MIMOHFSpec
) -> torch.Tensor:
    """Number of ``grid_thw`` image rows in each sample, from its image-placeholder count."""
    tokens_per_image = (grid_thw.prod(dim=-1) // spec.square_merge_size).tolist()
    placeholder_counts = (input_ids == spec.image_token_id).sum(dim=1).tolist()
    counts: list[int] = []
    image_idx = 0
    for remaining in placeholder_counts:
        start = image_idx
        while remaining > 0 and image_idx < len(tokens_per_image):
            remaining -= tokens_per_image[image_idx]
            image_idx += 1
        if remaining != 0:
            raise ValueError(
                "Image placeholders do not line up with image_grid_thw rows."
            )
        counts.append(image_idx - start)
    if image_idx != len(tokens_per_image):
        raise ValueError(
            f"{len(tokens_per_image) - image_idx} image_grid_thw rows have no placeholders."
        )
    return torch.tensor(counts, dtype=torch.long)


def _adapt_qwen35_hf_batch(
    batch: dict[str, Any],
    spec: Qwen35MIMOHFSpec,
    *,
    seq_length: int,
    pad_to_seq_length: bool,
    batch_spec: MIMOBatchSpec | None = None,
    pad_to_multiple_of: int = 1,
) -> dict[str, Any]:
    batch_spec = batch_spec or MIMOBatchSpec()
    input_ids = (
        batch.get("tokens") if batch.get("tokens") is not None else batch["input_ids"]
    )
    labels = batch.get("labels")
    loss_mask = batch.get("loss_mask")
    attention_mask = batch.get("attention_mask")

    target_len = None
    if pad_to_seq_length:
        target_len = seq_length
    elif pad_to_multiple_of > 1:
        # Batch-local padding, rounded up so the sequence splits evenly for
        # context parallelism (2 * CP, times TP with sequence parallelism).
        target_len = min(
            -(-input_ids.size(1) // pad_to_multiple_of) * pad_to_multiple_of, seq_length
        )
    if target_len is not None:
        _validate_multimodal_truncation(input_ids, target_len, spec)
        input_ids = _pad_or_truncate_2d(input_ids, target_len, spec.pad_token_id)
        labels = _pad_or_truncate_2d(labels, target_len, -100)
        loss_mask = _pad_or_truncate_2d(loss_mask, target_len, 0)
        attention_mask = _pad_or_truncate_2d(attention_mask, target_len, 0)

    if attention_mask is None or attention_mask.dim() != 2:
        rope_attention_mask = (input_ids != spec.pad_token_id).long()
    else:
        rope_attention_mask = attention_mask.long()

    visual_kwargs = _normalized_visual_kwargs(batch)
    pixel_values = visual_kwargs.get("pixel_values")
    image_grid_thw = visual_kwargs.get("image_grid_thw")
    pixel_values_videos = visual_kwargs.get("pixel_values_videos")
    video_grid_thw = visual_kwargs.get("video_grid_thw")

    position_ids = None
    if batch_spec.position_ids:
        position_ids, _ = get_rope_index(
            spec.spatial_merge_size,
            spec.image_token_id,
            spec.video_token_id,
            spec.vision_start_token_id,
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=rope_attention_mask,
        )

    modality_inputs = None
    has_images = pixel_values is not None and image_grid_thw is not None
    has_videos = pixel_values_videos is not None and video_grid_thw is not None
    if batch_spec.modality_inputs and (has_images or has_videos):
        vision_data, vision_grid_thw, _ = reorganize_inputs(
            input_ids=input_ids,
            pixel_values=pixel_values if has_images else None,
            pixel_values_videos=pixel_values_videos if has_videos else None,
            image_grid_thw=image_grid_thw if has_images else None,
            video_grid_thw=video_grid_thw if has_videos else None,
            image_token_id=spec.image_token_id,
            video_token_id=spec.video_token_id,
            square_merge_size=spec.square_merge_size,
        )
        # The vision tower attends within each temporal slice (2 frames), and the
        # mRoPE above already gives each slice its own (1, h, w) block, so a video
        # is t independent (1, h, w) encoder items. Splitting it here lets encoder
        # DP balance videos slice by slice.
        vision_grid_thw = expand_thw(vision_grid_thw)

    # MIMO scatters encoder rows at one placeholder token per modality, and video
    # slices run through the image encoder. Once mRoPE and the image/video order
    # above are built from the original ids, video placeholders become image
    # placeholders; the word embeddings at those positions are replaced either way.
    input_ids = input_ids.masked_fill(
        input_ids == spec.video_token_id, spec.image_token_id
    )
    if batch_spec.modality_inputs and (has_images or has_videos):
        modality_inputs = {
            spec.image_modality_name: {
                spec.image_encoder_key: {
                    "hidden_states": vision_data,
                    "grid_thw": vision_grid_thw,
                    # Lets encoder DP slicing stay sample-aligned for multi-image samples.
                    IMAGES_PER_SAMPLE_KEY: _images_per_sample(
                        input_ids, vision_grid_thw, spec
                    ),
                }
            }
        }

    return _project_adapted_batch(
        {
            "input_ids": input_ids.contiguous(),
            "position_ids": None if position_ids is None else position_ids.contiguous(),
            "attention_mask": (
                None if attention_mask is None else attention_mask.contiguous()
            ),
            "labels": None if labels is None else labels.contiguous(),
            "loss_mask": None if loss_mask is None else loss_mask.contiguous(),
            "modality_inputs": modality_inputs,
        },
        batch_spec,
    )


def _summarize_batch(
    batch: dict[str, Any], adapted: dict[str, Any], spec: Qwen35MIMOHFSpec
) -> str:
    input_ids = adapted["input_ids"]
    image_token_counts = (input_ids == spec.image_token_id).sum(dim=1)
    image_text = int((image_token_counts > 0).sum().item())
    batch_size = int(input_ids.size(0))
    raw_images = 0
    image_grid_thw = _normalized_visual_kwargs(batch).get("image_grid_thw")
    if image_grid_thw is not None:
        raw_images = int(image_grid_thw.reshape(-1, 3).size(0))
    return (
        f"batch_size={batch_size}, image_text={image_text}, "
        f"llm_image_tokens={int(image_token_counts.sum().item())}, raw_images={raw_images}, "
        f"seq_len={input_ids.size(1)}"
    )


class _Qwen35HFMimoCollateAdapter:
    """Pickleable collate wrapper that runs the MIMO adapt step inside the dataloader workers.

    Runs after the standard HF VLM collate (which produces `input_ids`,
    `visual_inputs`, etc.) and before the batch crosses the worker→main IPC
    boundary. Moves `get_rope_index` and `reorganize_inputs` off the main
    process critical path; the main process now only receives MIMO-shaped
    batches and the `get_batch` host-to-device copy.
    """

    def __init__(
        self,
        base_collate: Callable[[list[Any]], dict[str, Any]],
        spec: Qwen35MIMOHFSpec,
        seq_length: int,
        pad_to_seq_length: bool,
        batch_spec: MIMOBatchSpec,
        pad_to_multiple_of: int = 1,
    ) -> None:
        self.pad_to_multiple_of = pad_to_multiple_of
        self.base_collate = base_collate
        self.spec = spec
        self.seq_length = seq_length
        self.pad_to_seq_length = pad_to_seq_length
        self.batch_spec = batch_spec

    def __call__(self, items: list[Any]) -> dict[str, Any]:
        batch = self.base_collate(items)
        return _adapt_qwen35_hf_batch(
            batch,
            self.spec,
            seq_length=self.seq_length,
            pad_to_seq_length=self.pad_to_seq_length,
            batch_spec=self.batch_spec,
            pad_to_multiple_of=self.pad_to_multiple_of,
        )


class _Qwen35HFMetadataMimoCollateAdapter:
    """Qwen metadata-only collate for MIMO ranks that do not need image tensors."""

    def __init__(
        self,
        processor: Any,
        spec: Qwen35MIMOHFSpec,
        seq_length: int,
        pad_to_seq_length: bool,
        batch_spec: MIMOBatchSpec,
        pad_to_multiple_of: int = 1,
        # Defaults resolve lazily from the model collator only on visual ranks.
        min_pixels: int | None = None,
        max_pixels: int | None = None,
    ) -> None:
        from megatron.bridge.models.qwen_vl.data.collate_fn import (
            QWEN_VL_MAX_PIXELS,
            QWEN_VL_MIN_PIXELS,
        )

        self.pad_to_multiple_of = pad_to_multiple_of
        self.processor = processor
        self.spec = spec
        self.seq_length = seq_length
        self.pad_to_seq_length = pad_to_seq_length
        self.batch_spec = batch_spec
        self.min_pixels = QWEN_VL_MIN_PIXELS if min_pixels is None else min_pixels
        self.max_pixels = QWEN_VL_MAX_PIXELS if max_pixels is None else max_pixels

    def __call__(self, items: list[Any]) -> dict[str, Any]:
        batch, _ = _build_qwen_metadata_batch(
            items,
            processor=self.processor,
            spec=self.spec,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )
        return _adapt_qwen35_hf_batch(
            batch,
            self.spec,
            seq_length=self.seq_length,
            pad_to_seq_length=self.pad_to_seq_length,
            batch_spec=self.batch_spec,
            pad_to_multiple_of=self.pad_to_multiple_of,
        )


def _items_support_lazy_video(items: list[Any]) -> bool:
    """Video-only items whose videos are frame lists with a fixed resize (the frame-sharded collate's input)."""
    seen_video = False
    for item in items:
        conversation = item.get("conversation") if isinstance(item, dict) else None
        if not isinstance(conversation, list):
            return False
        for turn in conversation:
            content = turn.get("content", []) if isinstance(turn, dict) else []
            for part in content if isinstance(content, list) else [content]:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "image":
                    return False
                if part.get("type") == "video":
                    if not isinstance(part.get("video"), (list, tuple)):
                        return False
                    if "resized_height" not in part or "resized_width" not in part:
                        return False
                    seen_video = True
    return seen_video


class _LazyVideoRecorder:
    """What the lazy pass of one collate call saw: video parts, processor kwargs, pixel-row layout."""

    def __init__(self) -> None:
        self.parts: list[tuple[dict[str, Any], int]] = (
            []
        )  # (video part, image_patch_size) in fetch order
        self.videos: list[dict[str, Any]] = (
            []
        )  # per processed video: grid, row_start, call
        self.calls: list[dict[str, Any]] = (
            []
        )  # preprocess(**kwargs) of each video-processor call
        self.next_row = 0


@contextlib.contextmanager
def _lazy_video_pass(video_processor: Any, recorder: _LazyVideoRecorder):
    """Run the HF collate without decoding videos.

    ``qwen_vl_utils.fetch_video`` returns a zero-stride frame tensor of the size it
    would have produced, and the video processor's ``_preprocess`` returns, instead
    of pixels, each pixel row's index in the batch (``[rows, 1]``) plus the exact
    ``video_grid_thw`` its own resize rule gives. Text expansion (timestamps,
    placeholder counts), mRoPE and ``reorganize_inputs`` then run unchanged, and
    the index rows tell which video frames each encoder item needs.
    """
    from qwen_vl_utils import vision_process

    resize_module = sys.modules[type(video_processor).__module__]
    real_fetch_video = vision_process.fetch_video
    real_preprocess = video_processor.preprocess
    real_fetch_images = video_processor.fetch_images

    def lazy_fetch_video(
        ele,
        image_patch_size=14,
        return_video_sample_fps=False,
        return_video_metadata=False,
    ):
        # Mirrors the frame-list branch of qwen_vl_utils.fetch_video: per-frame and
        # whole-video resizes both land on smart_resize(resized_hw, factor).
        factor = image_patch_size * vision_process.SPATIAL_MERGE_SIZE
        height, width = vision_process.smart_resize(
            ele["resized_height"], ele["resized_width"], factor=factor
        )
        nframes = vision_process.ceil_by_factor(
            len(ele["video"]), vision_process.FRAME_FACTOR
        )
        sample_fps = ele.get("sample_fps", 2.0)
        raw_fps = ele.get("raw_fps", sample_fps)
        video = torch.zeros((), dtype=torch.float32).expand(nframes, 3, height, width)
        metadata = dict(
            fps=raw_fps,
            frames_indices=list(range(nframes)),
            total_num_frames=(nframes / sample_fps) * raw_fps,
        )
        recorder.parts.append((ele, image_patch_size))
        out = (video, metadata) if return_video_metadata else video
        return (out, sample_fps) if return_video_sample_fps else out

    def lazy_fetch_images(image_url_or_urls):
        # HF's own media loading (apply_chat_template(tokenize=True) in the loss-mask
        # builder) only needs frame sizes here: read the header, not the pixels.
        if isinstance(image_url_or_urls, (list, tuple)):
            return [lazy_fetch_images(x) for x in image_url_or_urls]
        if isinstance(image_url_or_urls, str) and os.path.isfile(image_url_or_urls):
            from PIL import Image

            with Image.open(image_url_or_urls) as opened:
                width, height = opened.size
            return torch.zeros((), dtype=torch.uint8).expand(3, height, width)
        return real_fetch_images(image_url_or_urls)

    def recording_preprocess(videos, **kwargs):
        recorder.calls.append(dict(kwargs))
        return real_preprocess(videos, **kwargs)

    def lazy_preprocess(videos, **kwargs):
        from transformers.feature_extraction_utils import BatchFeature

        tps, patch, merge = (
            kwargs["temporal_patch_size"],
            kwargs["patch_size"],
            kwargs["merge_size"],
        )
        grids = []
        for video in videos:
            frames, _, height, width = video.shape
            if kwargs["do_resize"]:
                height, width = resize_module.smart_resize(
                    num_frames=frames,
                    height=height,
                    width=width,
                    temporal_factor=tps,
                    factor=patch * merge,
                    min_pixels=kwargs["size"].shortest_edge,
                    max_pixels=kwargs["size"].longest_edge,
                )
            grid = [-(-frames // tps), height // patch, width // patch]
            recorder.videos.append(
                dict(
                    grid=grid, row_start=recorder.next_row, call=len(recorder.calls) - 1
                )
            )
            recorder.next_row += math.prod(grid)
            grids.append(grid)
        first = (
            recorder.videos[len(recorder.videos) - len(grids)]["row_start"]
            if grids
            else recorder.next_row
        )
        rows = torch.arange(first, recorder.next_row, dtype=torch.float64).unsqueeze(1)
        return BatchFeature(
            data={
                "pixel_values_videos": rows,
                "video_grid_thw": torch.tensor(grids, dtype=torch.long),
            },
            tensor_type=kwargs.get("return_tensors"),
        )

    vision_process.fetch_video = lazy_fetch_video
    video_processor.preprocess = recording_preprocess
    video_processor._preprocess = lazy_preprocess
    video_processor.fetch_images = lazy_fetch_images
    try:
        yield
    finally:
        vision_process.fetch_video = real_fetch_video
        del video_processor.preprocess
        del video_processor._preprocess
        del video_processor.fetch_images


def _decode_video_rows(
    video_processor: Any, recorder: _LazyVideoRecorder, rows: torch.Tensor
) -> torch.Tensor:
    """Pixel rows ``rows`` (batch row indices from the lazy pass), decoding only the frames they use.

    A temporal patch's rows depend only on its own frames (every resize and the
    normalization act per frame), so each video's needed patches are produced from
    a sub-video of just those frames with the video's original processor kwargs.
    """
    from qwen_vl_utils import vision_process

    if len(recorder.parts) != len(recorder.videos):
        raise ValueError(
            f"Lazy video pass saw {len(recorder.parts)} videos but processed {len(recorder.videos)}."
        )
    starts = [video["row_start"] for video in recorder.videos]
    out: list[torch.Tensor] = []
    pos = 0
    rows_list = rows.tolist()
    while pos < len(rows_list):
        row = rows_list[pos]
        v = max(i for i, start in enumerate(starts) if start <= row)
        video = recorder.videos[v]
        grid_t, grid_h, grid_w = video["grid"]
        per_patch = grid_h * grid_w
        end_row = video["row_start"] + grid_t * per_patch
        stop = pos
        while stop < len(rows_list) and rows_list[stop] < end_row:
            stop += 1
        local = [r - video["row_start"] for r in rows_list[pos:stop]]
        first_patch, last_patch = local[0] // per_patch, local[-1] // per_patch
        expected = list(range(first_patch * per_patch, (last_patch + 1) * per_patch))
        if local != expected:
            raise ValueError(
                "Encoder rows do not cover whole temporal patches of one video in order."
            )
        part, image_patch_size = recorder.parts[v]
        kwargs = dict(recorder.calls[video["call"]])
        tps = kwargs.get("temporal_patch_size") or video_processor.temporal_patch_size
        frames = list(part["video"])
        sub_frames = [
            frames[min(f, len(frames) - 1)]
            for f in range(first_patch * tps, (last_patch + 1) * tps)
        ]
        sub_video, sub_metadata = vision_process.fetch_video(
            dict(part, video=sub_frames),
            image_patch_size=image_patch_size,
            return_video_metadata=True,
        )
        kwargs["video_metadata"] = [sub_metadata]
        result = video_processor.preprocess([sub_video], **kwargs)
        sub_grid = result["video_grid_thw"][0].tolist()
        if sub_grid != [last_patch - first_patch + 1, grid_h, grid_w]:
            # The resize budget counts frames; if a shorter clip resizes differently,
            # fall back to the whole video so the rows stay exact.
            full_video, full_metadata = vision_process.fetch_video(
                part, image_patch_size=image_patch_size, return_video_metadata=True
            )
            kwargs["video_metadata"] = [full_metadata]
            result = video_processor.preprocess([full_video], **kwargs)
            pixels = result["pixel_values_videos"][
                first_patch * per_patch : (last_patch + 1) * per_patch
            ]
        else:
            pixels = result["pixel_values_videos"]
        out.append(pixels)
        pos = stop
    return torch.cat(out, dim=0) if out else torch.empty(0)


class _Qwen35HFEncoderShardCollateAdapter(_Qwen35HFMimoCollateAdapter):
    """Colocated visual collate that decodes only this rank's encoder share of the video frames.

    Every data-loading rank gets the same global micro-batch (the MIMO sampler has
    DP size 1); the encoder later keeps only its contiguous ``[lo, hi)`` slice
    items. Decoding every video on every rank costs ``language DP`` times the
    plain-Bridge loader work and starves multi-node steps, so this collate builds
    the language fields for the whole micro-batch from metadata, derives
    ``[lo, hi)`` with the slicer's own rule, and decodes just those frames. The
    dict is marked pre-sliced; the forward-step slice re-checks the range.
    """

    def __init__(
        self,
        base_collate: Callable[[list[Any]], dict[str, Any]],
        processor: Any,
        spec: Qwen35MIMOHFSpec,
        seq_length: int,
        pad_to_seq_length: bool,
        batch_spec: MIMOBatchSpec,
        encoder_dp_rank: int,
        encoder_dp_size: int,
        language_dp_size: int,
        pad_to_multiple_of: int = 1,
    ) -> None:
        super().__init__(
            base_collate=base_collate,
            spec=spec,
            seq_length=seq_length,
            pad_to_seq_length=pad_to_seq_length,
            batch_spec=batch_spec,
            pad_to_multiple_of=pad_to_multiple_of,
        )
        self.processor = processor
        self.encoder_dp_rank = encoder_dp_rank
        self.encoder_dp_size = encoder_dp_size
        self.language_dp_size = language_dp_size

    def __call__(self, items: list[Any]) -> dict[str, Any]:
        if not _items_support_lazy_video(items):
            return super().__call__(items)
        video_processor = self.processor.video_processor
        recorder = _LazyVideoRecorder()
        with _lazy_video_pass(video_processor, recorder):
            batch = self.base_collate(items)
        adapted = _adapt_qwen35_hf_batch(
            batch,
            self.spec,
            seq_length=self.seq_length,
            pad_to_seq_length=self.pad_to_seq_length,
            batch_spec=self.batch_spec,
            pad_to_multiple_of=self.pad_to_multiple_of,
        )
        modality_inputs = adapted.get("modality_inputs")
        if not modality_inputs:
            return adapted
        encoder_inputs = modality_inputs[self.spec.image_modality_name][
            self.spec.image_encoder_key
        ]
        grid = encoder_inputs["grid_thw"]
        counts = encoder_inputs[IMAGES_PER_SAMPLE_KEY]
        lo, hi = encoder_image_range(
            grid,
            counts,
            self.encoder_dp_rank,
            self.encoder_dp_size,
            colocated_language_dp_size=self.language_dp_size,
        )
        offsets = [0] + grid.prod(dim=-1).cumsum(0).tolist()
        index_rows = encoder_inputs["hidden_states"][offsets[lo] : offsets[hi], 0]
        rows = index_rows.to(torch.long)
        if not torch.equal(rows.to(index_rows.dtype), index_rows):
            raise ValueError(
                "Lazy video row indices were not preserved exactly through the HF collate."
            )
        modality_inputs[self.spec.image_modality_name][self.spec.image_encoder_key] = {
            "hidden_states": _decode_video_rows(video_processor, recorder, rows),
            "grid_thw": grid[lo:hi].contiguous(),
            IMAGES_PER_SAMPLE_KEY: counts,
            ENCODER_PRESLICED_KEY: torch.tensor([lo, hi], dtype=torch.long),
            ENCODER_FULL_GRID_KEY: grid,
        }
        return adapted


def _summarize_adapted_batch(adapted: dict[str, Any], spec: Qwen35MIMOHFSpec) -> str:
    input_ids = adapted["input_ids"]
    image_text = 0
    llm_image_tokens = 0
    batch_size = 0
    seq_len = 0
    if input_ids is not None:
        image_token_counts = (input_ids == spec.image_token_id).sum(dim=1)
        image_text = int((image_token_counts > 0).sum().item())
        llm_image_tokens = int(image_token_counts.sum().item())
        batch_size = int(input_ids.size(0))
        seq_len = int(input_ids.size(1))
    modality_inputs = adapted.get("modality_inputs") or {}
    image_inputs = modality_inputs.get(spec.image_modality_name) or {}
    encoder_inputs = image_inputs.get(spec.image_encoder_key) or {}
    grid_thw = encoder_inputs.get("grid_thw")
    raw_images = 0 if grid_thw is None else int(grid_thw.reshape(-1, 3).size(0))
    return (
        f"batch_size={batch_size}, image_text={image_text}, "
        f"llm_image_tokens={llm_image_tokens}, raw_images={raw_images}, "
        f"seq_len={seq_len}"
    )


def _wrap_iter_logging(
    loader_iter: Iterator[dict[str, Any]],
    spec: Qwen35MIMOHFSpec,
) -> Iterator[dict[str, Any]]:
    for batch_idx, adapted in enumerate(loader_iter):
        _log(f"hf batch {batch_idx}: {_summarize_adapted_batch(adapted, spec)}")
        yield adapted


def _encoder_shard_layout(
    cfg: Any, spec: Qwen35MIMOHFSpec, args: argparse.Namespace
) -> tuple[int, int, int] | None:
    """(encoder DP rank, encoder DP size, language DP size) when this rank runs both modules (colocated)."""
    if args.no_encoder_sharded_collate:
        return None
    grids = cfg.model._grids
    encoder_grid = grids.get(spec.image_modality_name)
    language_grid = grids.get(MIMO_LANGUAGE_MODULE_KEY)
    if encoder_grid is None or language_grid is None:
        return None
    rank = dist.get_rank()
    for grid in (encoder_grid, language_grid):
        if not grid.rank_offset <= rank < grid.rank_offset + grid.size:
            return None
    encoder_dp = encoder_grid.get_pg(["dp"])
    return encoder_dp.rank(), encoder_dp.size(), language_grid.get_pg(["dp"]).size()


def _make_build_data_iterators(spec: Qwen35MIMOHFSpec, args: argparse.Namespace):
    def _build_data_iterators(cfg, _megatron_mimo_infra, *, train_state=None):
        if train_state is None:
            train_state = TrainState()

        if cfg.model._grids is None:
            raise ValueError(
                "MegatronMIMOProvider._grids is None. Model must be built before data iterators."
            )

        scalable_dp = bool(getattr(cfg.dataset, "megatron_mimo_scalable_dp", False))
        sampler_dp_rank, sampler_dp_size, needs_data = get_megatron_mimo_sampling_info(
            cfg.model.megatron_mimo_parallelism_config,
            cfg.model._grids,
            scalable_dp=scalable_dp,
        )
        if not needs_data:
            return None, None

        train_samples = max(cfg.train.train_iters * cfg.train.global_batch_size, 10)
        context = DatasetBuildContext(
            train_samples=train_samples,
            valid_samples=0,
            test_samples=0,
            tokenizer=None,
        )
        if not isinstance(cfg.dataset, DirectHFSFTDatasetConfig):
            raise TypeError(
                "MegatronMIMO Qwen3.5-VL requires DirectHFSFTDatasetConfig."
            )
        train_ds, _, _ = DirectHFSFTDatasetBuilder(cfg.dataset).build(context)
        if train_ds is None:
            raise ValueError("DirectHFSFTDatasetBuilder did not build a train dataset.")
        base_collate = getattr(train_ds, "collate_fn", None)
        if base_collate is None:
            raise ValueError("Direct HF SFT train dataset does not expose collate_fn.")
        batch_spec = _batch_spec_for_rank(cfg)
        use_metadata_collate = not batch_spec.modality_inputs
        _log(
            f"mimo_batch_spec spec={batch_spec.describe()} collate={'metadata' if use_metadata_collate else 'visual'}"
        )

        if use_metadata_collate:
            processor = getattr(train_ds, "_processor", None)
            if processor is None:
                raise ValueError(
                    "Metadata-only MIMO data mode requires the direct HF SFT processor."
                )
            collate_fn = _Qwen35HFMetadataMimoCollateAdapter(
                processor=processor,
                spec=spec,
                seq_length=args.seq_length,
                pad_to_seq_length=args.pad_to_seq_length,
                batch_spec=batch_spec,
                pad_to_multiple_of=args.pad_to_multiple_of,
            )
        elif (shard := _encoder_shard_layout(cfg, spec, args)) is not None:
            encoder_dp_rank, encoder_dp_size, language_dp_size = shard
            _log(
                f"encoder-sharded video collate: encoder DP {encoder_dp_rank}/{encoder_dp_size}, "
                f"language DP size {language_dp_size}"
            )
            collate_fn = _Qwen35HFEncoderShardCollateAdapter(
                base_collate=base_collate,
                processor=train_ds._processor,
                spec=spec,
                seq_length=args.seq_length,
                pad_to_seq_length=args.pad_to_seq_length,
                batch_spec=batch_spec,
                encoder_dp_rank=encoder_dp_rank,
                encoder_dp_size=encoder_dp_size,
                language_dp_size=language_dp_size,
                pad_to_multiple_of=args.pad_to_multiple_of,
            )
        else:
            # Wrap the dataset's collate so the MIMO adapt runs in worker processes
            # alongside the HF VLM processor work; the main process used to spend
            # ~1s/iter doing `get_rope_index` here via a generator that ran adapt
            # post-`next(...)`.
            collate_fn = _Qwen35HFMimoCollateAdapter(
                base_collate=base_collate,
                spec=spec,
                seq_length=args.seq_length,
                pad_to_seq_length=args.pad_to_seq_length,
                batch_spec=batch_spec,
                pad_to_multiple_of=args.pad_to_multiple_of,
            )

        if scalable_dp:
            # Shard reads on the canonical grid (LCM of the module DP sizes) so every
            # module materializes the same ordered global micro-batch under any sampler.
            module_dps = [
                p.data_parallel_size
                for p in cfg.model.megatron_mimo_parallelism_config.module_parallelisms.values()
            ]
            train_loader = build_canonical_mimo_data_loader(
                train_ds,
                consumed_samples=train_state.consumed_train_samples,
                dataloader_type=cfg.dataset.dataloader_type,
                micro_batch_size=cfg.train.micro_batch_size,
                module_dp_sizes=module_dps,
                dp_rank=sampler_dp_rank,
                dp_size=sampler_dp_size,
                data_sharding=cfg.dataset.data_sharding,
                drop_last=cfg.dataset.drop_last,
                num_workers=cfg.dataset.num_workers,
                pin_memory=cfg.dataset.pin_memory,
                collate_fn=collate_fn,
                persistent_workers=cfg.dataset.persistent_workers,
            )
        else:
            train_loader = build_pretraining_data_loader(
                dataset=train_ds,
                consumed_samples=train_state.consumed_train_samples,
                dataloader_type=cfg.dataset.dataloader_type,
                micro_batch_size=cfg.train.micro_batch_size,
                num_workers=cfg.dataset.num_workers,
                data_sharding=cfg.dataset.data_sharding,
                collate_fn=collate_fn,
                pin_memory=cfg.dataset.pin_memory,
                persistent_workers=cfg.dataset.persistent_workers,
                data_parallel_rank=sampler_dp_rank,
                data_parallel_size=sampler_dp_size,
                drop_last=cfg.dataset.drop_last,
            )

        # `pretrain_megatron_mimo` calls `next(data_iterator)` per microbatch, so
        # return an iterator (DataLoader is iterable but not itself an iterator).
        loader_iter: Iterator[dict[str, Any]] = iter(train_loader)

        # Gate on the canonical grid so every rank (dp=1 included) takes the same branch.
        reorder_on = (
            scalable_dp
            and bool(
                getattr(cfg.dataset, "megatron_mimo_intra_microbatch_reorder", False)
            )
            and canonical_grid_size(module_dps) > 1
        )
        if reorder_on:
            from megatron.bridge.data.megatron_mimo.reorder_buffer import (
                ReorderingBuffer,
                build_module_dp_process_groups,
                sample_cost,
            )

            for (
                _name,
                _par,
            ) in cfg.model.megatron_mimo_parallelism_config.module_parallelisms.items():
                if (
                    _name != MIMO_LANGUAGE_MODULE_KEY
                    and _par.pipeline_model_parallel_size > 1
                ):
                    raise NotImplementedError(
                        "MegatronMIMO intra-microbatch reorder does not support encoder pipeline parallelism "
                        f"(module {_name!r} has PP={_par.pipeline_model_parallel_size}): non-first encoder stages "
                        "skip data loading, so the collective process-group creation below would hang."
                    )
            balance_n_groups = canonical_grid_size(module_dps)
            _grid, _ = _find_rank_module(cfg.model._grids)
            dp_rank, dp_size, dp_group_gloo, dp_group_nccl = (
                build_module_dp_process_groups(
                    _grid.get_pg(["dp"]),
                    overlap=cfg.dataset.megatron_mimo_reorder_overlap,
                )
            )
            cost_of = functools.partial(
                sample_cost,
                encoder_cost_weight=cfg.dataset.megatron_mimo_reorder_encoder_cost_weight,
                language_cost_weight=cfg.dataset.megatron_mimo_reorder_language_cost_weight,
                image_token_id=spec.image_token_id,
                square_merge_size=spec.square_merge_size,
            )

            def image_count_of(b: dict[str, Any]) -> torch.Tensor:
                return (
                    (b["input_ids"] == spec.vision_start_token_id)
                    .sum(dim=1)
                    .to(torch.long)
                )

            loader_iter = ReorderingBuffer(
                loader_iter,
                dp_rank=dp_rank,
                dp_size=dp_size,
                n_groups=balance_n_groups,
                cost_of=cost_of,
                dp_group_gloo=dp_group_gloo,
                dp_group_nccl=dp_group_nccl,
                overlap=cfg.dataset.megatron_mimo_reorder_overlap,
                image_count_of=image_count_of,
                window_size=cfg.dataset.megatron_mimo_reorder_window_size,
            )
        if args.log_batches:
            loader_iter = _wrap_iter_logging(loader_iter, spec)
        return loader_iter, None

    return _build_data_iterators


def _build_checkpoint_config(args: argparse.Namespace) -> CheckpointConfig:
    checkpoint_cfg = CheckpointConfig()
    if args.load_checkpoint is not None and args.pretrained_checkpoint is not None:
        raise ValueError(
            "Use either --load-checkpoint for resume or --pretrained-checkpoint for model weights, not both."
        )
    checkpoint_cfg.save = args.checkpoint_dir
    if args.checkpoint_interval is not None:
        checkpoint_cfg.save_interval = args.checkpoint_interval
    if args.load_checkpoint is not None:
        checkpoint_cfg.load = args.load_checkpoint
    if args.pretrained_checkpoint is not None:
        # Converted MegatronMIMO checkpoints are saved from the unwrapped model.
        # The training path wraps submodules in DDP before its normal checkpoint
        # load, which changes expected keys to e.g. language_model.module.*.
        # Load converted weights with a pre-wrap hook instead.
        checkpoint_cfg.load_optim = False
        checkpoint_cfg.load_rng = False
    checkpoint_cfg.ckpt_format = "torch_dist"
    checkpoint_cfg.fully_parallel_save = True
    checkpoint_cfg.dist_ckpt_optim_fully_reshardable = True
    checkpoint_cfg.save_rng = False
    return checkpoint_cfg


def _register_converted_checkpoint_pre_wrap_hook(
    model_provider: MegatronMIMOProvider,
    checkpoint_path: str | None,
) -> None:
    if checkpoint_path is None:
        return

    def _load_converted_checkpoint(model_list):
        if len(model_list) != 1:
            raise ValueError(
                f"Expected a single MegatronMIMO model, got {len(model_list)} chunks."
            )

        infra = model_provider.build_infra()
        active_module_name, local_pg_collection = get_active_module_pg(infra)
        load_state = GlobalState()
        load_state.cfg = ConfigContainer(
            model=model_provider,
            train=None,
            optimizer=OptimizerConfig(use_distributed_optimizer=False),
            ddp=None,
            scheduler=None,
            dataset=None,
            logger=LoggerConfig(),
            tokenizer=None,
            checkpoint=CheckpointConfig(
                async_save=False,
                load=checkpoint_path,
                finetune=True,
                load_optim=False,
                load_rng=False,
                ckpt_format="torch_dist",
                fully_parallel_save=False,
            ),
            dist=None,
        )

        _log(
            "loading converted MegatronMIMO checkpoint before DDP wrap: "
            f"{checkpoint_path} (module={active_module_name})"
        )
        load_checkpoint(
            state=load_state,
            model=model_list,
            optimizer=None,
            opt_param_scheduler=None,
            pg_collection=local_pg_collection,
            module_name=active_module_name,
        )
        _log("converted MegatronMIMO checkpoint loaded before DDP wrap")
        return model_list

    model_provider.register_pre_wrap_hook(_load_converted_checkpoint)


def _build_config(
    *,
    model_provider: MegatronMIMOProvider,
    dataset_config: DirectHFSFTDatasetConfig,
    args: argparse.Namespace,
) -> ConfigContainer:
    optimizer_cfg, scheduler_cfg = distributed_fused_adam_with_cosine_annealing(
        lr_warmup_iters=args.lr_warmup_iters,
        lr_decay_iters=args.lr_decay_iters,
        max_lr=args.lr,
        min_lr=args.min_lr,
        weight_decay=args.weight_decay,
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        clip_grad=args.clip_grad,
        start_weight_decay=args.start_weight_decay,
        end_weight_decay=args.end_weight_decay,
    )
    optimizer_cfg.bf16 = not args.fp32
    optimizer_cfg.fp16 = False
    optimizer_cfg.use_precision_aware_optimizer = False
    optimizer_cfg.main_grads_dtype = torch.float32
    optimizer_cfg.main_params_dtype = torch.float32
    optimizer_cfg.exp_avg_dtype = torch.float32
    optimizer_cfg.exp_avg_sq_dtype = torch.float32
    if args.optimizer_cpu_offload:
        optimizer_cfg.optimizer_cpu_offload = True
        optimizer_cfg.optimizer_offload_fraction = args.optimizer_offload_fraction

    logger_cfg = LoggerConfig()
    logger_cfg.log_interval = args.log_interval
    logger_cfg.log_timers_to_tensorboard = True
    logger_cfg.tensorboard_dir = args.tensorboard_dir
    logger_cfg.wandb_project = args.wandb_project
    logger_cfg.wandb_exp_name = args.wandb_exp_name
    logger_cfg.wandb_entity = args.wandb_entity
    logger_cfg.wandb_save_dir = args.wandb_save_dir

    profiling_cfg = ProfilingConfig(
        use_nsys_profiler=args.profile == "nsys",
        use_pytorch_profiler=args.profile == "pytorch",
        profile_step_start=args.profile_step_start,
        profile_step_end=args.profile_step_end,
        profile_ranks=_parse_profile_ranks(args.profile_ranks),
        record_shapes=args.profile_record_shapes,
        pytorch_profiler_collect_shapes=args.profile_record_shapes,
        nvtx_ranges=args.profile_nvtx_ranges,
    )

    cfg = ConfigContainer(
        train=TrainingConfig(
            micro_batch_size=args.micro_batch_size,
            global_batch_size=args.global_batch_size,
            train_iters=args.train_iters,
            eval_interval=None,
            eval_iters=None,
            manual_gc=True,
            manual_gc_interval=100,
            manual_gc_eval=100,
        ),
        model=model_provider,
        optimizer=optimizer_cfg,
        scheduler=scheduler_cfg,
        dataset=dataset_config,
        logger=logger_cfg,
        tokenizer=TokenizerConfig(),
        checkpoint=_build_checkpoint_config(args),
        profiling=profiling_cfg,
        ddp=DistributedDataParallelConfig(
            check_for_nan_in_grad=True,
            grad_reduce_in_fp32=True,
            overlap_grad_reduce=args.overlap_grad_reduce,
            overlap_param_gather=args.overlap_param_gather,
            # Language CP switches the Qwen3.5 provider to per-token loss, which
            # Megatron's DDP cannot combine with averaging inside the collective.
            average_in_collective=(
                not args.calculate_per_token_loss
                and model_provider.megatron_mimo_parallelism_config.get_parallelism(
                    MIMO_LANGUAGE_MODULE_KEY
                ).context_parallel_size
                == 1
            ),
            data_parallel_sharding_strategy="optim_grads_params",
            use_distributed_optimizer=True,
        ),
    )
    cfg.data_parallel_size = 1
    cfg.rng.seed = args.seed
    cfg.mixed_precision = "bf16_mixed" if not args.fp32 else None
    return cfg


def _str2bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.lower()
    if lowered in ("yes", "true", "t", "1"):
        return True
    if lowered in ("no", "false", "f", "0"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got {value!r}")


def _default_model_tag(hf_model: str) -> str:
    return Path(hf_model.rstrip("/")).name


def _resolve_default_paths(args: argparse.Namespace) -> None:
    model_tag = _default_model_tag(args.hf_model)
    if args.dataset_name is None and args.dataset_path is None:
        if args.dataset_subset is not None or args.schema_adapter is not None:
            raise ValueError(
                "--dataset-subset and --schema-adapter require --dataset-path."
            )
        args.dataset_name = "cord_v2"
    if args.dataset_name is not None and args.dataset_path is not None:
        raise ValueError("Set either --dataset-name or --dataset-path, not both.")
    if (
        args.pretrained_checkpoint is None
        and args.load_checkpoint is None
        and not args.allow_random_init
    ):
        args.pretrained_checkpoint = str(
            Path(args.experiment_root) / "models" / "mimo" / f"{model_tag}-mimo"
        )
    if args.checkpoint_dir is None:
        dataset_tag = args.dataset_name or args.schema_adapter or "native"
        run_name = args.run_name or f"{model_tag}_{dataset_tag}_mimo_hf"
        args.checkpoint_dir = str(
            Path(args.experiment_root) / "results" / "mimo" / run_name
        )
    if args.log_dir is None:
        args.log_dir = str(Path(args.experiment_root) / "logs" / "mimo_hf")
    if args.tensorboard_dir is None:
        args.tensorboard_dir = str(Path(args.checkpoint_dir) / "tb_logs")
    if args.wandb_save_dir is None:
        args.wandb_save_dir = str(Path(args.checkpoint_dir) / "wandb")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MegatronMIMO Qwen3.5-VL direct Hugging Face SFT training"
    )
    parser.add_argument(
        "--hf-model",
        type=str,
        default="Qwen/Qwen3.5-0.8B",
        help="HF model id or local config path",
    )
    parser.add_argument(
        "--processor-path",
        type=str,
        default=None,
        help="HF processor path; defaults to --hf-model",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--component",
        action="append",
        default=None,
        help="Component layout: name=tp=N[,pp=N,cp=N,dp=N,rank_offset=N]",
    )
    parser.add_argument("--experiment-root", type=str, default=G_EXAMPLE_ROOT)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument(
        "--dataset-name",
        type=str,
        default=None,
        help="Built-in dataset preset. Defaults to cord_v2 when no custom path is set.",
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=None,
        help="Custom HF dataset path, mutually exclusive with --dataset-name.",
    )
    parser.add_argument("--dataset-subset", type=str, default=None)
    parser.add_argument(
        "--schema-adapter",
        type=str,
        default=None,
        help="Adapter for a custom non-native source.",
    )
    parser.add_argument(
        "--do-validation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable a derived validation split; presets auto-enable it only when supported.",
    )
    parser.add_argument("--seq-length", type=int, default=4096)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--global-batch-size", type=int, default=8)
    parser.add_argument("--train-iters", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--dataloader-type", choices=("single", "cyclic"), default="cyclic"
    )
    parser.add_argument(
        "--offload-colocated-encoders",
        action="store_true",
        help="Colocated with language PP > 1: keep encoder parameters on the host during the language pipeline.",
    )
    parser.add_argument(
        "--recompute-granularity",
        choices=("none", "selective", "full"),
        default="none",
        help="Activation recompute for the language model; the vision encoder follows unless --vision-recompute-granularity is set.",
    )
    parser.add_argument(
        "--recompute-method", choices=("uniform", "block"), default="uniform"
    )
    parser.add_argument("--recompute-num-layers", type=int, default=1)
    parser.add_argument(
        "--vision-recompute-granularity",
        choices=("same", "none", "selective", "full"),
        default="same",
        help="Vision-encoder recompute; 'same' follows the language model.",
    )
    parser.add_argument("--vision-recompute-num-layers", type=int, default=None)
    parser.add_argument(
        "--overlap-grad-reduce",
        action="store_true",
        help="Overlap gradient reduce with backward.",
    )
    parser.add_argument(
        "--overlap-param-gather",
        action="store_true",
        help="Overlap parameter gather with forward.",
    )
    parser.add_argument(
        "--optimizer-cpu-offload",
        action="store_true",
        help="Keep optimizer states and the update on the host.",
    )
    parser.add_argument("--optimizer-offload-fraction", type=float, default=1.0)
    parser.add_argument(
        "--no-pin-memory", action="store_true", help="Do not pin DataLoader batches."
    )
    parser.add_argument(
        "--no-encoder-sharded-collate",
        action="store_true",
        help="Decode every video of the global micro-batch on every colocated rank (the original data path).",
    )
    parser.add_argument(
        "--no-persistent-workers",
        action="store_true",
        help="Re-create DataLoader workers every epoch.",
    )
    parser.add_argument(
        "--dataloader-start-method",
        choices=("fork", "spawn", "forkserver"),
        default=None,
        help="Multiprocessing start method for DataLoader workers (default: the platform default).",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--fp32", action="store_true", help="Use fp32 instead of bf16")
    parser.add_argument(
        "--calculate-per-token-loss",
        action="store_true",
        help="Normalize the loss by the global token count (implied by language CP > 1).",
    )
    parser.add_argument("--freeze-vision", type=_str2bool, default=False)
    parser.add_argument("--freeze-llm", type=_str2bool, default=False)
    parser.add_argument("--freeze-projector", type=_str2bool, default=False)
    parser.add_argument("--lr", type=float, default=5.0e-6)
    parser.add_argument("--min-lr", type=float, default=5.0e-7)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.95)
    parser.add_argument("--clip-grad", type=float, default=1.0)
    parser.add_argument("--lr-warmup-iters", type=int, default=200)
    parser.add_argument("--lr-decay-iters", type=int, default=300000)
    parser.add_argument("--start-weight-decay", type=float, default=0.033)
    parser.add_argument("--end-weight-decay", type=float, default=0.033)
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument(
        "--log-throughput",
        action="store_true",
        help="Accepted for launcher compatibility; MIMO throughput logging is disabled until heterogeneous FLOPs accounting is wired.",
    )
    parser.add_argument(
        "--log-throughput-to-tensorboard",
        action="store_true",
        help="Accepted for launcher compatibility; MIMO throughput logging is disabled until heterogeneous FLOPs accounting is wired.",
    )
    parser.add_argument("--throughput-window-size", type=int, default=5)
    parser.add_argument("--log-dir", type=str, default=None)
    parser.add_argument("--tensorboard-dir", type=str, default=None)
    parser.add_argument("--wandb-project", type=str, default=None)
    parser.add_argument("--wandb-exp-name", type=str, default=None)
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--wandb-save-dir", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=None)
    parser.add_argument(
        "--load-checkpoint",
        type=str,
        default=None,
        help="Checkpoint directory for full resume",
    )
    parser.add_argument(
        "--pretrained-checkpoint",
        type=str,
        default=None,
        help="Existing MegatronMIMO checkpoint to load as model weights before training",
    )
    parser.add_argument(
        "--allow-random-init",
        action="store_true",
        help="Allow training without --pretrained-checkpoint or --load-checkpoint for performance-only smoke runs.",
    )
    parser.add_argument(
        "--pad-to-seq-length",
        type=_str2bool,
        default=True,
        help="Pad/truncate direct HF SFT batches to --seq-length before MIMO forward.",
    )
    parser.add_argument(
        "--pack-sequences-in-batch",
        type=_str2bool,
        default=False,
        help="Enable MegatronMIMO in-batch sequence packing: pack each language DP shard's real "
        "tokens into one [1, T] THD sequence so the language model skips padding compute "
        "(block-diagonal attention comes from cu_seqlens).",
    )
    parser.add_argument(
        "--scalable-dp",
        action="store_true",
        help="Scalable data parallelism: each rank reads only its disjoint 1/dp shard of the global "
        "micro-batch instead of every rank reading the full batch and slicing locally (IO scales with "
        "DP). Each rank processes its natural, unbalanced shard. Uses the same DP loss reduction as "
        "non-scalable runs.",
    )
    parser.add_argument(
        "--intra-microbatch-reorder",
        action="store_true",
        help="Intra-microbatch reordering (requires --scalable-dp): rebalance each micro-batch's per-sample "
        "vision load across the module DP group by a per-sample all-to-all so no rank is the straggler.",
    )
    parser.add_argument(
        "--reorder-encoder-cost-weight",
        type=float,
        default=1.0,
        help="Reorder cost weight per image patch.",
    )
    parser.add_argument(
        "--reorder-language-cost-weight",
        type=float,
        default=0.0,
        help="Reorder cost weight per real token (image tokens included); 0 = encoder-only.",
    )
    parser.add_argument(
        "--no-overlap-intra-microbatch-reorder",
        action="store_true",
        help="Run the reorder exchange synchronously instead of prefetching the next window on a side thread.",
    )
    parser.add_argument(
        "--reorder-window-size",
        type=int,
        default=1,
        help="Micro-batches exchanged together as one window.",
    )
    parser.add_argument(
        "--pad-to-multiple-of",
        type=int,
        default=1,
        help="Without --pad-to-seq-length, pad each batch to a multiple of this (e.g. 2 * language CP).",
    )
    parser.add_argument(
        "--provider-override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Set an attribute on the language model provider before the MIMO spec is built (repeatable).",
    )
    parser.add_argument(
        "--profile", choices=("none", "nsys", "pytorch"), default="none"
    )
    parser.add_argument("--profile-step-start", type=int, default=1)
    parser.add_argument("--profile-step-end", type=int, default=2)
    parser.add_argument(
        "--profile-ranks",
        type=str,
        default="0",
        help="Comma-separated global ranks to profile, or 'all' for every rank.",
    )
    parser.add_argument("--profile-record-shapes", action="store_true")
    parser.add_argument("--profile-nvtx-ranges", action="store_true")
    parser.add_argument(
        "--log-batches", action="store_true", help="Log per-batch image/token summary."
    )
    args = parser.parse_args()
    _resolve_default_paths(args)
    return args


def main() -> None:
    """Entry point for Qwen3.5-VL MegatronMIMO HF-data validation training."""
    global G_RANK_LOG_FILE

    args = _parse_args()
    if args.dataloader_start_method is not None:
        # DataLoader workers use the default multiprocessing context; spawn or
        # forkserver keep them from inheriting the trainer's address space.
        torch.multiprocessing.set_start_method(args.dataloader_start_method, force=True)
    components = args.component or G_DEFAULT_COMPONENTS
    if args.wandb_project is None:
        os.environ.setdefault("WANDB_MODE", "disabled")

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))

    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(args.tensorboard_dir).mkdir(parents=True, exist_ok=True)
    G_RANK_LOG_FILE = open(Path(args.log_dir) / f"rank_{rank}.log", "w")
    logging.basicConfig(
        level=logging.INFO,
        format=f"[Rank {rank}] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(Path(args.log_dir) / f"rank_{rank}_full.log", mode="w"),
            logging.StreamHandler(sys.stderr),
        ],
        force=True,
    )

    succeeded = False
    try:
        _log(f"distributed initialized (world_size={dist.get_world_size()})")
        _log(f"loading HF config from {args.hf_model}")
        hf_config = AutoConfig.from_pretrained(
            args.hf_model, trust_remote_code=args.trust_remote_code
        )
        # The tokenizer's pad id (not text_config's) pads the batches and fills the tail.
        hf_spec = _build_hf_spec(hf_config, pad_token_id=_tokenizer_pad_token_id(args))
        _log(
            f"qwen constants: image_token_id={hf_spec.image_token_id}, "
            f"vision_start_token_id={hf_spec.vision_start_token_id}, "
            f"spatial_merge_size={hf_spec.spatial_merge_size}"
        )

        parallelism_config = _build_parallelism_config(
            components, dist.get_world_size()
        )
        _log(f"component layout: {components}")
        for summary in _validate_mimo_batch_sizes(parallelism_config, args):
            _log(f"batch contract: global_mbs={args.micro_batch_size}, {summary}")

        _log("building Qwen3.5-VL MegatronMIMO provider")
        model_provider = _build_mimo_provider(hf_config, parallelism_config, args)
        _register_converted_checkpoint_pre_wrap_hook(
            model_provider, args.pretrained_checkpoint
        )

        if args.dataset_name is not None:
            _log(f"building direct HF SFT data: preset={args.dataset_name}")
        else:
            _log(
                f"building direct HF SFT data: source={args.dataset_path} adapter={args.schema_adapter}"
            )
        dataset_config = _build_dataset_config(args)

        _log(f"pretrained checkpoint: {args.pretrained_checkpoint}")
        _log(f"checkpoint dir: {args.checkpoint_dir}")
        _log("building training config")
        cfg = _build_config(
            model_provider=model_provider, dataset_config=dataset_config, args=args
        )

        _log("launching pretrain_megatron_mimo")
        pretrain_megatron_mimo(
            cfg=cfg,
            forward_step_func=megatron_mimo_forward_step,
            build_data_iterators_fn=_make_build_data_iterators(hf_spec, args),
        )
        _log("PASSED")
        succeeded = True
    finally:
        if succeeded:
            dist.destroy_process_group()
        if G_RANK_LOG_FILE is not None:
            G_RANK_LOG_FILE.close()
            G_RANK_LOG_FILE = None


if __name__ == "__main__":
    main()
