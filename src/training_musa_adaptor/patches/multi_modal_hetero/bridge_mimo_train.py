"""Zero-edit AttrPatches for Bridge v0.7.1 MIMO training, setup, step, and parallel utils.

Targets 4 existing Megatron-Bridge files:
  - megatron.bridge.training.megatron_mimo_parallel_utils
  - megatron.bridge.training.megatron_mimo_step
  - megatron.bridge.training.setup_megatron_mimo
  - megatron.bridge.training.train_megatron_mimo

All core scheduling/bubble/offload imports come exclusively from
``training_musa_adaptor.integrations.multi_modal_hetero.*``.
"""

from __future__ import annotations

import functools
import gc
import inspect
import logging
from collections.abc import Callable, Iterable, Iterator
from functools import partial
from typing import TYPE_CHECKING, Any

from ..._engine import AttrPatch
from ...integrations.multi_modal_hetero import (
    get_colocated_bubble_engine,
    set_colocated_bubble_engine,
)
from ...integrations.multi_modal_hetero._mimo_ops import (
    call_with_precomputed_embeddings,
    is_colocated_infra,
)
from ...integrations.multi_modal_hetero.dp_helpers import (
    slice_batch_for_megatron_mimo_impl,
)

if TYPE_CHECKING:
    import torch

__all__ = [
    "PATCHES",
    "is_colocated_infra",
    "set_colocated_bubble_engine",
    "get_colocated_bubble_engine",
    "prepare_colocated_microbatch",
    "colocated_language_forward_step",
]

logger = logging.getLogger(__name__)
_BRIDGE_GATE = ("megatron-bridge >=0.7,<0.8", "megatron-core >=0.20,<0.21")
_BRIDGE_REVIEWED = "v0.7.1 (e5e4889a28b9)"

# ── 1. megatron_mimo_parallel_utils ─────────────────────────────────────────


def _patch_get_active_module_pg(original):

    @functools.wraps(original)
    def get_active_module_pg(megatron_mimo_infra):
        from megatron.core.models.mimo.config.role import MIMO_LANGUAGE_MODULE_KEY

        active = [
            (name, pg)
            for name, pg in megatron_mimo_infra.pg_collections.items()
            if pg is not None
        ]
        if is_colocated_infra(megatron_mimo_infra):
            language_pg = megatron_mimo_infra.pg_collections.get(
                MIMO_LANGUAGE_MODULE_KEY
            )
            assert (
                language_pg is not None
            ), "Colocated MegatronMIMO requires the language module on every rank."
            return MIMO_LANGUAGE_MODULE_KEY, language_pg
        assert len(active) == 1, (
            f"Non-colocated MegatronMIMO requires exactly one active ProcessGroupCollection per rank, "
            f"got {len(active)}."
        )
        return active[0]

    return get_active_module_pg


# ── 2. megatron_mimo_step ───────────────────────────────────────────────────


class _PreEncodedMicrobatchIterator:
    """Single-item iterator wrapping a Phase-1 pre-encoded colocated microbatch."""

    __slots__ = ("_batch", "_done")

    def __init__(self, batch: dict) -> None:
        self._batch = batch
        self._done = False

    def __iter__(self) -> _PreEncodedMicrobatchIterator:
        return self

    def __next__(self) -> dict:
        if self._done:
            raise StopIteration
        self._done = True
        return self._batch


_COLOCATED_PASSTHROUGH_KEYS: set[str] = set()


def register_colocated_passthrough_keys(keys: Iterable[str]) -> None:
    """Register batch keys passed through untouched by ``_slice_batch_for_colocated``."""
    _COLOCATED_PASSTHROUGH_KEYS.update(keys)


def clear_colocated_passthrough_keys() -> None:
    """Clear registered passthrough keys."""
    _COLOCATED_PASSTHROUGH_KEYS.clear()


_TRAIN_OBSERVERS: list[Any] = []


def register_colocated_train_observer(observer: Any) -> None:
    """Register an optional lifecycle observer for colocated MIMO training."""
    if observer not in _TRAIN_OBSERVERS:
        _TRAIN_OBSERVERS.append(observer)


def clear_colocated_train_observers() -> None:
    """Clear all registered colocated MIMO training observers."""
    _TRAIN_OBSERVERS.clear()


def _slice_batch_for_colocated(megatron_mimo_model, data_batch: dict) -> dict:
    from megatron.core.models.mimo.config.role import MIMO_LANGUAGE_MODULE_KEY

    extras = (
        {k: data_batch[k] for k in _COLOCATED_PASSTHROUGH_KEYS if k in data_batch}
        if _COLOCATED_PASSTHROUGH_KEYS
        else None
    )
    if extras:
        data_batch = {k: v for k, v in data_batch.items() if k not in extras}

    grids = getattr(megatron_mimo_model.mimo_config, "module_to_grid_map", None)
    if (
        not grids
        or MIMO_LANGUAGE_MODULE_KEY not in grids
        or grids[MIMO_LANGUAGE_MODULE_KEY] is None
    ):
        return data_batch
    modality_inputs = data_batch.get("modality_inputs")
    language_fields = {k: v for k, v in data_batch.items() if k != "modality_inputs"}
    language_dp = grids[MIMO_LANGUAGE_MODULE_KEY].get_pg(["dp"])
    sliced = slice_batch_for_megatron_mimo_impl(
        language_fields, language_dp.rank(), language_dp.size()
    )
    if modality_inputs:
        sliced_inputs = {}
        for modality_name, inputs in modality_inputs.items():
            mod_grid = grids.get(modality_name)
            if mod_grid is None or inputs is None:
                sliced_inputs[modality_name] = inputs
                continue
            encoder_dp = mod_grid.get_pg(["dp"])
            sliced_inputs[modality_name] = slice_batch_for_megatron_mimo_impl(
                inputs,
                encoder_dp.rank(),
                encoder_dp.size(),
                colocated_language_dp_size=language_dp.size(),
            )
        sliced["modality_inputs"] = sliced_inputs
    else:
        sliced["modality_inputs"] = modality_inputs
    if extras:
        sliced.update(extras)
    return sliced


def prepare_colocated_microbatch(
    megatron_mimo_model, data_iterator: Iterable, *, scalable_dp: bool = False
) -> dict:
    from megatron.bridge.training import megatron_mimo_step as _step

    data_batch = _step.get_batch(data_iterator)
    if data_batch is None:
        raise RuntimeError(
            "get_batch returned None while filling the colocated encoder window."
        )
    if scalable_dp:
        return data_batch
    return _slice_batch_for_colocated(megatron_mimo_model, data_batch)


def colocated_language_forward_step(
    microbatch: dict,
    model,
    *,
    check_for_nan_in_loss: bool = True,
    check_for_spiky_loss: bool = False,
) -> tuple[torch.Tensor, partial | None]:
    import torch
    from megatron.bridge.training.megatron_mimo_parallel_utils import (
        unwrap_megatron_mimo_model,
    )
    from megatron.bridge.training.megatron_mimo_step import loss_func
    from megatron.core.models.mimo.config.role import MIMO_LANGUAGE_MODULE_KEY

    megatron_mimo_model = unwrap_megatron_mimo_model(model)
    output = call_with_precomputed_embeddings(
        model,
        microbatch.get("encoder_embeddings"),
        input_ids=microbatch.get("input_ids"),
        position_ids=microbatch.get("position_ids"),
        attention_mask=microbatch.get("attention_mask"),
        loss_mask=microbatch.get("loss_mask"),
        labels=microbatch.get("labels"),
        packing_kwargs=microbatch.get("packing_kwargs"),
    )
    loss_mask = microbatch.get("loss_mask")
    if isinstance(output, tuple):
        output_tensor, model_loss_mask = output
        if model_loss_mask is not None:
            loss_mask = model_loss_mask
    else:
        output_tensor = output
    if not megatron_mimo_model.role.is_last_stage(MIMO_LANGUAGE_MODULE_KEY):
        return output_tensor, None
    if loss_mask is None:
        loss_mask = torch.ones_like(output_tensor)
    return output_tensor, partial(
        loss_func,
        loss_mask,
        check_for_nan_in_loss=check_for_nan_in_loss,
        check_for_spiky_loss=check_for_spiky_loss,
    )


def _patch_mimo_forward_step(original):

    @functools.wraps(original)
    def forward_step(state, data_iterator: Iterable, model):
        import torch
        from megatron.bridge.training import megatron_mimo_step as _step
        from megatron.core.models.mimo.config.role import (
            MIMO_LANGUAGE_MODULE_KEY,
            ModuleLayout,
        )

        slice_batch_for_megatron_mimo = _step.slice_batch_for_megatron_mimo
        pack_language_shard = _step.pack_language_shard
        unwrap_megatron_mimo_model = _step.unwrap_megatron_mimo_model
        _get_module_dp_info = _step._get_module_dp_info
        get_batch = _step.get_batch
        loss_func = _step.loss_func
        resolve_step_packing = _step.resolve_step_packing

        if isinstance(data_iterator, _PreEncodedMicrobatchIterator):
            microbatch = next(data_iterator)
            rsm_cfg = getattr(getattr(state, "cfg", None), "rerun_state_machine", None)
            return colocated_language_forward_step(
                microbatch,
                model,
                check_for_nan_in_loss=bool(
                    getattr(rsm_cfg, "check_for_nan_in_loss", True)
                ),
                check_for_spiky_loss=bool(
                    getattr(rsm_cfg, "check_for_spiky_loss", False)
                ),
            )

        megatron_mimo_model = unwrap_megatron_mimo_model(model)
        needs_data = True
        is_language_first_stage = False
        is_language_last_stage = False
        if megatron_mimo_model.role is not None:
            if megatron_mimo_model.role.has_language_module:
                is_language_first_stage = megatron_mimo_model.role.is_first_stage(
                    MIMO_LANGUAGE_MODULE_KEY
                )
                is_language_last_stage = megatron_mimo_model.role.is_last_stage(
                    MIMO_LANGUAGE_MODULE_KEY
                )
                needs_data = True
            elif megatron_mimo_model.role.has_modality_modules:
                modality_modules = megatron_mimo_model.role.modality_module_names
                needs_data = any(
                    megatron_mimo_model.role.is_first_stage(mod_name)
                    for mod_name in modality_modules
                )

        pack_sequences_enabled = resolve_step_packing(state.cfg.dataset)
        scalable_dp = bool(
            getattr(state.cfg.dataset, "megatron_mimo_scalable_dp", False)
        )

        if needs_data:
            data_batch = get_batch(data_iterator)
            if data_batch is None:
                raise RuntimeError(
                    "get_batch returned None at a stage that requires data. "
                    "This indicates a data-loading or parallelism misconfiguration."
                )
            if (
                megatron_mimo_model.role is not None
                and megatron_mimo_model.role.has_language_module
                and not megatron_mimo_model.role.has_modality_modules
            ):
                data_batch["modality_inputs"] = None
            if (
                megatron_mimo_model.role is not None
                and megatron_mimo_model.role.mode == ModuleLayout.COLOCATED
            ):
                if not scalable_dp:
                    data_batch = _slice_batch_for_colocated(
                        megatron_mimo_model, data_batch
                    )
            else:
                dp_rank, dp_size = _get_module_dp_info(megatron_mimo_model)
                if not scalable_dp:
                    data_batch = slice_batch_for_megatron_mimo(
                        data_batch, dp_rank, dp_size
                    )
            pack_lengths = None
            if (
                megatron_mimo_model.role is not None
                and megatron_mimo_model.role.has_language_module
            ):
                if pack_sequences_enabled:
                    mask = data_batch.get("attention_mask")
                    if not isinstance(mask, torch.Tensor) or mask.dim() != 2:
                        raise ValueError(
                            "MegatronMIMO in-batch packing requires the batch to carry a [batch, seq] "
                            "attention_mask on every language stage"
                        )
                    ref = next(
                        (
                            t
                            for t in (
                                data_batch.get("input_ids"),
                                data_batch.get("labels"),
                                data_batch.get("loss_mask"),
                                data_batch.get("position_ids"),
                            )
                            if isinstance(t, torch.Tensor)
                        ),
                        None,
                    )
                    if ref is not None and mask.size(-1) != ref.size(-1):
                        raise ValueError(
                            f"attention_mask width ({mask.size(-1)}) does not match the batch width "
                            f"({ref.size(-1)}); lengths derived from it would corrupt the pack"
                        )
                    pack_lengths = mask.to(torch.bool).sum(dim=1).to(torch.long)
                if not is_language_first_stage:
                    data_batch["input_ids"] = None
                    data_batch["modality_inputs"] = None
                if not is_language_last_stage:
                    data_batch["labels"] = None
                    data_batch["loss_mask"] = None
            if (
                pack_sequences_enabled
                and megatron_mimo_model.role is not None
                and megatron_mimo_model.role.has_language_module
            ):
                data_batch, packing_kwargs = pack_language_shard(
                    data_batch, lengths=pack_lengths
                )
                if packing_kwargs is not None:
                    data_batch["packing_kwargs"] = packing_kwargs
            data_batch["attention_mask"] = None
        else:
            data_batch = {
                "input_ids": None,
                "position_ids": None,
                "attention_mask": None,
                "labels": None,
                "loss_mask": None,
                "modality_inputs": None,
            }

        loss_mask = data_batch.get("loss_mask")
        output = model(**data_batch)
        if isinstance(output, tuple):
            output_tensor, model_loss_mask = output
            if model_loss_mask is not None:
                loss_mask = model_loss_mask
        else:
            output_tensor = output

        if megatron_mimo_model.role is None:
            is_last_stage = True
        elif megatron_mimo_model.role.has_language_module:
            is_last_stage = is_language_last_stage
        else:
            is_last_stage = False

        if is_last_stage:
            if isinstance(output_tensor, dict):
                raise ValueError(
                    f"Last pipeline stage must return scalar loss tensor, got dict with keys: {output_tensor.keys()}. "
                    f"Ensure the LLM module's final stage produces a loss, not activations."
                )
            if loss_mask is not None:
                return output_tensor, partial(
                    loss_func,
                    loss_mask,
                    check_for_nan_in_loss=state.cfg.rerun_state_machine.check_for_nan_in_loss,
                    check_for_spiky_loss=state.cfg.rerun_state_machine.check_for_spiky_loss,
                )
            logger.warning("No loss_mask provided, using all-ones mask")
            default_mask = torch.ones_like(output_tensor)
            return output_tensor, partial(
                loss_func,
                default_mask,
                check_for_nan_in_loss=state.cfg.rerun_state_machine.check_for_nan_in_loss,
                check_for_spiky_loss=state.cfg.rerun_state_machine.check_for_spiky_loss,
            )

        return output_tensor, None

    return forward_step


# ── 3. setup_megatron_mimo ──────────────────────────────────────────────────


def _sync_colocated_dp_initial_params(model, megatron_mimo_infra) -> None:
    """Broadcast initial submodule weights across each module's own DP group.

    In colocated heterogeneous MIMO (e.g. language PP>1, vision PP=1/DP>1),
    each module owns an independent DP group. Synchronizing every submodule
    across its own DP group after DDP wrapping ensures bitwise identical
    starting parameters (both trainable DDP-buffered params and frozen params)
    across all DP replicas even under random initialization.
    """
    import torch
    import torch.distributed as dist
    from megatron.bridge.training.megatron_mimo_parallel_utils import (
        unwrap_megatron_mimo_model,
    )
    from megatron.core.models.mimo.config.role import MIMO_LANGUAGE_MODULE_KEY

    if not dist.is_initialized():
        return
    unwrapped = unwrap_megatron_mimo_model(model)
    pg_map = getattr(megatron_mimo_infra, "pg_collections", None) or {}
    submodules: list[tuple[str, Any]] = []
    if getattr(unwrapped, "language_model", None) is not None:
        submodules.append((MIMO_LANGUAGE_MODULE_KEY, unwrapped.language_model))
    for mod_name, submod in (
        getattr(unwrapped, "modality_submodules", None) or {}
    ).items():
        if submod is not None:
            submodules.append((mod_name, submod))

    for mod_name, submod in submodules:
        pg = pg_map.get(mod_name)
        dp_pg = getattr(pg, "dp", None) if pg is not None else None
        if dp_pg is None or dp_pg.size() <= 1:
            continue
        if hasattr(submod, "broadcast_params"):
            submod.broadcast_params()
        inner = getattr(submod, "module", submod)
        if not isinstance(inner, torch.nn.Module):
            continue
        src_rank = dist.get_global_rank(dp_pg, 0)
        with torch.no_grad():
            for param in inner.parameters():
                if not param.requires_grad or not hasattr(submod, "broadcast_params"):
                    dist.broadcast(param.data, src=src_rank, group=dp_pg)
            for buf in inner.buffers():
                if buf.is_floating_point() or buf.dtype in (
                    torch.int32,
                    torch.int64,
                    torch.bool,
                ):
                    dist.broadcast(buf.data, src=src_rank, group=dp_pg)


def _patch_setup_megatron_mimo(original):
    @functools.wraps(original)
    def setup_megatron_mimo(state, build_data_iterators_fn: Callable | None = None):
        import torch
        from megatron.bridge.models.megatron_mimo import (
            build_megatron_mimo_model as _default_build,
        )
        from megatron.bridge.training import setup_megatron_mimo as _sm
        from megatron.core import num_microbatches_calculator as nmc
        from megatron.core.models.mimo.config.role import MIMO_LANGUAGE_MODULE_KEY
        from megatron.core.models.mimo.optimizer import (
            get_mimo_optimizer as _default_get_opt,
        )
        from megatron.core.optimizer_param_scheduler import (
            OptimizerParamScheduler as _default_opt_sched,
        )

        from ...integrations.multi_modal_hetero._accel import (
            current_device as _current_device,
        )

        dist = _sm.dist
        build_megatron_mimo_model = getattr(
            _sm, "build_megatron_mimo_model", _default_build
        )
        build_pg_collection_for_schedule = _sm.build_pg_collection_for_schedule
        get_active_module_pg = _sm.get_active_module_pg
        get_module_to_grid_tuple = _sm.get_module_to_grid_tuple
        unwrap_megatron_mimo_model = _sm.unwrap_megatron_mimo_model
        get_mimo_optimizer = getattr(_sm, "get_mimo_optimizer", _default_get_opt)
        OptimizerParamScheduler = getattr(
            _sm, "OptimizerParamScheduler", _default_opt_sched
        )
        MultiModulePipelineCommunicator = _sm.MultiModulePipelineCommunicator
        get_model_config = _sm.get_model_config

        cfg = state.cfg
        global_state = state
        logger.info(f"Rank {dist.get_rank()}: Setting up MegatronMIMO training")

        if nmc._GLOBAL_NUM_MICROBATCHES_CALCULATOR is None:
            nmc.init_num_microbatches_calculator(
                dist.get_rank(),
                getattr(cfg.train, "rampup_batch_size", None),
                cfg.train.global_batch_size,
                cfg.train.micro_batch_size,
                cfg.data_parallel_size,
                getattr(cfg.train, "decrease_batch_size_if_needed", False),
            )

        megatron_mimo_provider = cfg.model
        model, megatron_mimo_infra = build_megatron_mimo_model(
            megatron_mimo_provider,
            ddp_config=cfg.ddp,
            fp16=getattr(cfg.model, "fp16", False),
            bf16=getattr(cfg.model, "bf16", True),
            seed=cfg.rng.seed,
        )

        logger.info(f"Rank {dist.get_rank()}: Creating multimodule communicator")
        model_config = get_model_config(model)
        if model_config.pipeline_dtype is None:
            if getattr(model_config, "bf16", False):
                model_config.pipeline_dtype = torch.bfloat16
            elif getattr(model_config, "fp16", False):
                model_config.pipeline_dtype = torch.float16
            else:
                model_config.pipeline_dtype = torch.float32

        if is_colocated_infra(megatron_mimo_infra):
            if not getattr(cfg.model, "data_parallel_random_init", False):
                _sync_colocated_dp_initial_params(model, megatron_mimo_infra)
            multimodule_communicator = None
            multimodule_pg_collection = megatron_mimo_infra.pg_collections[
                MIMO_LANGUAGE_MODULE_KEY
            ]
        else:
            multimodule_communicator = MultiModulePipelineCommunicator(
                megatron_mimo_infra.module_to_grid_map,
                megatron_mimo_infra.topology,
                model_config,
                dim_mapping={"s": 0, "b": 1, "h": 2},
                module_output_ndim=megatron_mimo_infra.module_output_ndim,
            )
            multimodule_pg_collection = build_pg_collection_for_schedule(
                megatron_mimo_infra
            )

        module_to_grid_tuple = get_module_to_grid_tuple(model, megatron_mimo_infra)
        unwrapped_model = unwrap_megatron_mimo_model(model)
        if megatron_mimo_infra.module_to_grid_map:
            assert unwrapped_model.mimo_config.module_to_grid_map is not None, (
                "MimoModelConfig.module_to_grid_map must be set at model construction time. "
                "Ensure MegatronMIMOProvider.provide() passes module_to_grid_map for MegatronMIMO parallelism."
            )

        logger.info(f"Rank {dist.get_rank()}: Creating MimoOptimizer")
        optimizer = get_mimo_optimizer(
            unwrapped_model, _sm._to_mcore_optimizer_config(cfg.optimizer)
        )

        cfg._calculate_scheduler_steps()
        schedulers: dict[str, Any] = {}
        for name, info in optimizer.module_infos.items():
            if info.is_active and info.optimizer is not None:
                schedulers[name] = OptimizerParamScheduler(
                    info.optimizer,
                    init_lr=cfg.scheduler.lr_warmup_init,
                    max_lr=cfg.optimizer.lr,
                    min_lr=cfg.optimizer.min_lr,
                    lr_warmup_steps=cfg.scheduler.lr_warmup_steps,
                    lr_decay_steps=cfg.scheduler.lr_decay_steps,
                    lr_decay_style=cfg.scheduler.lr_decay_style,
                    start_wd=cfg.scheduler.start_weight_decay,
                    end_wd=cfg.scheduler.end_weight_decay,
                    wd_incr_steps=cfg.scheduler.wd_incr_steps,
                    wd_incr_style=cfg.scheduler.weight_decay_incr_style,
                    use_checkpoint_opt_param_scheduler=cfg.scheduler.use_checkpoint_opt_param_scheduler,
                    override_opt_param_scheduler=cfg.scheduler.override_opt_param_scheduler,
                    wsd_decay_steps=cfg.scheduler.wsd_decay_steps,
                    lr_wsd_decay_style=cfg.scheduler.lr_wsd_decay_style,
                )
        logger.info(
            f"Rank {dist.get_rank()}: Auto-created schedulers for modules: {list(schedulers.keys())}"
        )

        _sm._update_megatron_mimo_model_config_funcs(
            model, optimizer, megatron_mimo_infra, module_to_grid_tuple
        )
        active_module_name, local_pg_collection = get_active_module_pg(
            megatron_mimo_infra
        )
        checkpoint_manager = _sm.create_checkpoint_manager(cfg.checkpoint)
        first_scheduler = next(iter(schedulers.values()), None) if schedulers else None

        has_persistent = cfg.checkpoint.load is not None and (
            _sm.checkpoint_exists(cfg.checkpoint.load)
            or _sm.is_hf_checkpoint_dir(cfg.checkpoint.load)
        )
        has_pretrained = cfg.checkpoint.pretrained_checkpoint is not None and (
            _sm.checkpoint_exists(cfg.checkpoint.pretrained_checkpoint)
            or _sm.is_hf_checkpoint_dir(cfg.checkpoint.pretrained_checkpoint)
        )
        wants_non_persistent = cfg.checkpoint.non_persistent_ckpt_type is not None
        should_load = has_persistent or has_pretrained or wants_non_persistent

        if should_load:
            timers = global_state.timers
            timers("load-checkpoint", log_level=0).start(barrier=True)
            checkpoint_manager.load(
                _sm.CheckpointLoadContext(
                    state=global_state,
                    model=[model],
                    optimizer=optimizer,
                    opt_param_scheduler=first_scheduler,
                    pg_collection=local_pg_collection,
                    module_name=active_module_name,
                )
            )
            timers("load-checkpoint").stop(barrier=True)
            timers.log(["load-checkpoint"])
            if first_scheduler is not None and len(schedulers) > 1:
                loaded_state = first_scheduler.state_dict()
                for sched in schedulers.values():
                    if sched is not first_scheduler:
                        sched.load_state_dict(loaded_state)

        global_state.initialize_async_checkpoint_worker()

        start_time_tensor = torch.tensor(
            [global_state.start_time], dtype=torch.double, device=_current_device()
        )
        dist.all_reduce(start_time_tensor, op=dist.ReduceOp.MIN)
        global_state.start_time = start_time_tensor.item()

        train_data_iterator = None
        valid_data_iterator = None
        if build_data_iterators_fn is not None:
            logger.info(f"Rank {dist.get_rank()}: Building data iterators")
            train_state = global_state.train_state
            is_resuming = train_state.step > 0
            if is_resuming:
                sig = inspect.signature(build_data_iterators_fn)
                accepts_train_state = "train_state" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                )
                if accepts_train_state:
                    train_data_iterator, valid_data_iterator = build_data_iterators_fn(
                        cfg, megatron_mimo_infra, train_state=train_state
                    )
                else:
                    raise RuntimeError(
                        "Resuming from checkpoint but build_data_iterators_fn does not accept "
                        "'train_state' argument."
                    )
            else:
                train_data_iterator, valid_data_iterator = build_data_iterators_fn(
                    cfg, megatron_mimo_infra
                )

        logger.info(f"Rank {dist.get_rank()}: MegatronMIMO setup complete")
        return _sm.MegatronMIMOSetupOutput(
            model=model,
            megatron_mimo_infra=megatron_mimo_infra,
            multimodule_pg_collection=multimodule_pg_collection,
            multimodule_communicator=multimodule_communicator,
            module_to_grid_tuple=module_to_grid_tuple,
            optimizer=optimizer,
            schedulers=schedulers,
            train_data_iterator=train_data_iterator,
            valid_data_iterator=valid_data_iterator,
            global_state=global_state,
            checkpoint_manager=checkpoint_manager,
            active_module_name=active_module_name,
            local_pg_collection=local_pg_collection,
        )

    return setup_megatron_mimo


# ── 4. train_megatron_mimo ──────────────────────────────────────────────────


def _colocated_three_phase(
    *,
    model,
    data_iterator: Iterator,
    num_microbatches: int,
    seq_length: int,
    micro_batch_size: int,
    forward_only: bool,
    language_pg,
    forward_step_func: Callable | None = None,
    offload_encoder: bool = False,
    bubble_engine: Any = None,
    scalable_dp: bool = False,
):
    from megatron.bridge.training.megatron_mimo_parallel_utils import (
        unwrap_megatron_mimo_model,
    )
    from megatron.core.models.mimo.config.role import MIMO_LANGUAGE_MODULE_KEY
    from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
    from megatron.core.utils import get_model_config

    from ...integrations.multi_modal_hetero.colocated_schedule import (
        colocated_forward_backward_with_pp,
    )

    megatron_mimo_model = unwrap_megatron_mimo_model(model)
    grid_map = (
        getattr(megatron_mimo_model.mimo_config, "module_to_grid_map", None) or {}
    )
    language_grid = grid_map.get(MIMO_LANGUAGE_MODULE_KEY)
    encoder_grid = next(
        (
            g
            for k, g in grid_map.items()
            if k != MIMO_LANGUAGE_MODULE_KEY and g is not None
        ),
        None,
    )

    def _sliced_microbatches():
        while True:
            yield prepare_colocated_microbatch(
                megatron_mimo_model, data_iterator, scalable_dp=scalable_dp
            )

    if forward_step_func is None:
        lm_forward_step: Callable = colocated_language_forward_step
    else:

        def _custom_lm_forward_step(microbatch: dict, m):
            return forward_step_func(_PreEncodedMicrobatchIterator(microbatch), m)

        lm_forward_step = _custom_lm_forward_step

    return colocated_forward_backward_with_pp(
        megatron_mimo_model,
        _sliced_microbatches(),
        num_microbatches,
        encoder_grid=encoder_grid,
        llm_grid=language_grid,
        forward_only=forward_only,
        inputs_pre_sliced=True,
        lm_forward_step=lm_forward_step,
        bubble_engine=bubble_engine,
        offload_encoder=offload_encoder,
        p2p_communicator=P2PCommunicator(
            pp_group=language_pg.pp, config=get_model_config(model)
        ),
        pg_collection=language_pg,
        seq_length=seq_length,
        micro_batch_size=micro_batch_size,
    )


def _forward_backward_megatron_mimo(
    *,
    forward_step_func: Callable,
    data_iterator: Iterator,
    model,
    num_microbatches: int,
    seq_length: int,
    micro_batch_size: int,
    forward_only: bool,
    multimodule_communicator,
    multimodule_pg_collection,
    offload_colocated_encoders: bool = False,
    bubble_engine: Any = None,
    scalable_dp: bool = False,
):
    from megatron.bridge.training import train_megatron_mimo as _tm
    from megatron.core.pipeline_parallel.schedules import forward_backward_no_pipelining
    from megatron.core.pipeline_parallel.schedules import (
        forward_backward_pipelining_without_interleaving as _default_fb_no_interleaving,
    )

    forward_backward_pipelining_without_interleaving = getattr(
        _tm,
        "forward_backward_pipelining_without_interleaving",
        _default_fb_no_interleaving,
    )

    if (
        multimodule_communicator is None
        and getattr(multimodule_pg_collection, "pp", None) is not None
    ):
        pg_collection = multimodule_pg_collection
        if pg_collection.pp.size() > 1:
            return _colocated_three_phase(
                model=model,
                data_iterator=data_iterator,
                num_microbatches=num_microbatches,
                seq_length=seq_length,
                micro_batch_size=micro_batch_size,
                forward_only=forward_only,
                language_pg=pg_collection,
                forward_step_func=forward_step_func,
                offload_encoder=offload_colocated_encoders,
                bubble_engine=bubble_engine,
                scalable_dp=scalable_dp,
            )
        return forward_backward_no_pipelining(
            forward_step_func=forward_step_func,
            data_iterator=data_iterator,
            model=[model],
            num_microbatches=num_microbatches,
            seq_length=seq_length,
            micro_batch_size=micro_batch_size,
            forward_only=forward_only,
            pg_collection=pg_collection,
        )
    return forward_backward_pipelining_without_interleaving(
        forward_step_func=forward_step_func,
        data_iterator=data_iterator,
        model=[model],
        num_microbatches=num_microbatches,
        seq_length=seq_length,
        micro_batch_size=micro_batch_size,
        forward_only=forward_only,
        p2p_communicator=multimodule_communicator,
        pg_collection=multimodule_pg_collection,
    )


def _patch_train_step_megatron_mimo(original):

    @functools.wraps(original)
    def train_step_megatron_mimo(
        forward_step_func: Callable,
        data_iterator: Iterator,
        model,
        optimizer,
        schedulers: dict,
        global_state,
        multimodule_communicator,
        multimodule_pg_collection,
        infra,
        module_to_grid_tuple: list,
        num_microbatches: int,
        seq_length: int,
        micro_batch_size: int,
    ):
        from megatron.bridge.training import train_megatron_mimo as _tm

        from ...integrations.multi_modal_hetero._accel import (
            current_device as _current_device,
        )

        torch = _tm.torch
        dist = _tm.dist
        unwrap_megatron_mimo_model = _tm.unwrap_megatron_mimo_model
        zero_grad_buffer_for_multimodule = _tm.zero_grad_buffer_for_multimodule
        from megatron.core.models.mimo.config.role import MIMO_LANGUAGE_MODULE_KEY

        active_observers = list(_TRAIN_OBSERVERS)
        for _obs in active_observers:
            _before = getattr(_obs, "on_before_train_step", None)
            if _before is not None:
                _before(optimizer, global_state)
        try:
            timers = global_state.timers
            zero_grad_buffer_for_multimodule(module_to_grid_tuple)

            timers("forward-backward", log_level=1).start(barrier=False)
            losses_reduced = _forward_backward_megatron_mimo(
                forward_step_func=forward_step_func,
                data_iterator=data_iterator,
                model=model,
                num_microbatches=num_microbatches,
                seq_length=seq_length,
                micro_batch_size=micro_batch_size,
                forward_only=False,
                multimodule_communicator=multimodule_communicator,
                multimodule_pg_collection=multimodule_pg_collection,
                offload_colocated_encoders=bool(
                    getattr(
                        getattr(global_state.cfg, "model", None),
                        "offload_colocated_encoders",
                        False,
                    )
                ),
                bubble_engine=(
                    getattr(
                        getattr(global_state.cfg, "model", None),
                        "colocated_bubble_engine",
                        None,
                    )
                    or get_colocated_bubble_engine()
                ),
                scalable_dp=bool(
                    getattr(
                        getattr(global_state.cfg, "dataset", None),
                        "megatron_mimo_scalable_dp",
                        False,
                    )
                ),
            )
            timers("forward-backward").stop()

            timers("optimizer", log_level=1).start(barrier=False)
            update_successful, grad_norm, num_zeros_in_grad = optimizer.step()
            timers("optimizer").stop()

            if update_successful:
                increment = (
                    num_microbatches
                    * micro_batch_size
                    * global_state.cfg.data_parallel_size
                )
                for scheduler in schedulers.values():
                    if scheduler is not None:
                        scheduler.step(increment=increment)
                skipped_iter = 0
            else:
                skipped_iter = 1

            loss_dict = {}
            zero_token_step = None
            if losses_reduced:
                is_last_stage = False
                megatron_mimo_model = unwrap_megatron_mimo_model(model)
                if megatron_mimo_model.role is None:
                    is_last_stage = True
                elif megatron_mimo_model.role.has_language_module:
                    is_last_stage = megatron_mimo_model.role.is_last_stage(
                        MIMO_LANGUAGE_MODULE_KEY
                    )

                if is_last_stage:
                    llm_pg = (
                        infra.pg_collections.get(MIMO_LANGUAGE_MODULE_KEY)
                        if infra.pg_collections
                        else None
                    )
                    for key in losses_reduced[0].keys():
                        val = [x[key].view(-1) for x in losses_reduced]
                        if val[0].numel() == 2:
                            val = torch.vstack(val).sum(dim=0)
                            if llm_pg is not None and llm_pg.dp_cp is not None:
                                dist.all_reduce(val, group=llm_pg.dp_cp)
                            is_empty = val[1] == 0
                            zero_token_step = (
                                is_empty
                                if zero_token_step is None
                                else zero_token_step | is_empty
                            )
                            loss_dict[key] = torch.where(
                                val[1] > 0, val[0] / val[1], torch.zeros_like(val[0])
                            )
                        elif val[0].numel() == 1:
                            loss_dict[key] = torch.cat(val).mean()
                        else:
                            raise ValueError(
                                f"Invalid value shape: {val[0].shape} for key {key}"
                            )

                    if zero_token_step is not None:
                        _tm.accumulate_zero_token_step(global_state, zero_token_step)

            dev = _current_device()
            last_rank = dist.get_world_size() - 1
            my_rank = dist.get_rank()
            has_loss = 1 if loss_dict else 0
            source_tensor = torch.tensor(
                [my_rank if has_loss else -1], dtype=torch.int32, device=dev
            )
            torch.distributed.all_reduce(
                source_tensor, op=torch.distributed.ReduceOp.MAX
            )
            source_rank = int(source_tensor.item())

            if source_rank >= 0 and source_rank != last_rank:
                if my_rank == source_rank:
                    cpu_loss_dict = {
                        k: v.detach().cpu() if isinstance(v, torch.Tensor) else v
                        for k, v in loss_dict.items()
                    }
                    cpu_zero_tok = (
                        zero_token_step.detach().cpu()
                        if isinstance(zero_token_step, torch.Tensor)
                        else zero_token_step
                    )
                    obj: list[Any] = [cpu_loss_dict, cpu_zero_tok]
                else:
                    obj = [None, None]
                torch.distributed.broadcast_object_list(obj, src=source_rank)
                if my_rank == last_rank:
                    received = obj[0] or {}
                    loss_dict = {
                        k: v.to(dev) if isinstance(v, torch.Tensor) else v
                        for k, v in received.items()
                    }
                    zero_tok: Any = obj[1]
                    if zero_tok is not None:
                        _tm.accumulate_zero_token_step(global_state, zero_tok.to(dev))

            return loss_dict, skipped_iter, grad_norm, num_zeros_in_grad
        finally:
            for _obs in reversed(active_observers):
                _after = getattr(_obs, "on_after_train_step", None)
                if _after is not None:
                    _after(optimizer, global_state)

    return train_step_megatron_mimo


def _evaluate_colocated_and_print_results(
    *,
    state,
    prefix: str,
    forward_step_func: Callable,
    data_iterator: Iterator,
    model,
    config,
    pg_collection,
    write_to_tensorboard: bool = True,
) -> dict[str, Any]:
    """Run forward-only validation for colocated MegatronMIMO topologies.

    In colocated mode, ``multimodule_communicator`` is ``None`` and
    ``pg_collection`` is the language module's ``ProcessGroupCollection``.
    Bridge's stock ``evaluate()`` treats that pair as a single-module model,
    reading ``cfg.model.seq_length`` (absent on ``MegatronMIMOProvider``) and
    picking a non-MIMO schedule. This helper runs the matching colocated
    forward-only schedule with ``cfg.dataset.seq_length``, aggregates losses
    on the terminal language PP stage, and restores train/rerun state.
    """
    import torch
    from megatron.bridge.training import eval as _eval_mod
    from megatron.bridge.training import train_megatron_mimo as _tm
    from megatron.core.rerun_state_machine import RerunMode

    timers = state.timers
    timers("evaluate", log_level=0).start(barrier=True)

    was_training = getattr(model, "training", True)
    if hasattr(model, "eval"):
        model.eval()

    rerun_state_machine = _eval_mod.get_rerun_state_machine()
    rerun_mode = rerun_state_machine.get_mode()
    rerun_state_machine.set_mode(RerunMode.DISABLED)

    val_cfg = config.validation
    eval_batch_size = val_cfg.eval_global_batch_size
    eval_micro_batch_size = val_cfg.eval_micro_batch_size
    eval_dp_size = max(1, int(getattr(config, "data_parallel_size", 1)))
    eval_num_microbatches = max(
        1, int(eval_batch_size) // (int(eval_micro_batch_size) * eval_dp_size)
    )
    eval_seq_length = config.dataset.seq_length
    eval_iters = int(val_cfg.eval_iters)
    scalable_dp = bool(
        getattr(getattr(config, "dataset", None), "megatron_mimo_scalable_dp", False)
    )
    offload_encoders = bool(
        getattr(getattr(config, "model", None), "offload_colocated_encoders", False)
    )
    wrapped_eval_step = _tm.prepare_forward_step_func(forward_step_func, state)

    total_loss_dict: dict[str, Any] = {}
    pp_group = getattr(pg_collection, "pp", None)
    is_last_stage = pp_group is None or (pp_group.rank() == pp_group.size() - 1)

    try:
        with torch.no_grad():
            for _ in range(eval_iters):
                loss_dicts = _forward_backward_megatron_mimo(
                    forward_step_func=wrapped_eval_step,
                    data_iterator=data_iterator,
                    model=model,
                    num_microbatches=eval_num_microbatches,
                    seq_length=eval_seq_length,
                    micro_batch_size=eval_micro_batch_size,
                    forward_only=True,
                    multimodule_communicator=None,
                    multimodule_pg_collection=pg_collection,
                    offload_colocated_encoders=offload_encoders,
                    bubble_engine=None,
                    scalable_dp=scalable_dp,
                )
                if is_last_stage and loss_dicts:
                    for loss_dict in loss_dicts:
                        if not isinstance(loss_dict, dict):
                            continue
                        for key, val in loss_dict.items():
                            if isinstance(val, tuple) and len(val) == 2:
                                num, den = val
                            elif isinstance(val, torch.Tensor) and val.numel() == 2:
                                num, den = val[0], val[1]
                            else:
                                num = val
                                den = (
                                    torch.ones_like(val)
                                    if isinstance(val, torch.Tensor)
                                    else 1.0
                                )
                            if key not in total_loss_dict:
                                total_loss_dict[key] = [num, den]
                            else:
                                total_loss_dict[key][0] = total_loss_dict[key][0] + num
                                total_loss_dict[key][1] = total_loss_dict[key][1] + den

        averaged: dict[str, Any] = {}
        for key, (num, den) in total_loss_dict.items():
            if isinstance(num, torch.Tensor) and isinstance(den, torch.Tensor):
                averaged[key] = torch.where(
                    den > 0, num / torch.clamp(den, min=1e-12), torch.zeros_like(num)
                )
            else:
                averaged[key] = num / den if den else 0.0

        timers("evaluate").stop()
        if averaged and is_last_stage:
            summary = " | ".join(
                f"{k}: {float(v.item()) if isinstance(v, torch.Tensor) else float(v):.6f}"
                for k, v in averaged.items()
            )
            logger.info("Validation %s | %s", prefix, summary)
            if (
                write_to_tensorboard
                and getattr(state, "tensorboard_logger", None) is not None
            ):
                step = getattr(getattr(state, "train_state", None), "step", 0)
                for k, v in averaged.items():
                    val_f = float(v.item()) if isinstance(v, torch.Tensor) else float(v)
                    state.tensorboard_logger.add_scalar(f"validation/{k}", val_f, step)
        return averaged
    finally:
        rerun_state_machine.set_mode(rerun_mode)
        if was_training and hasattr(model, "train"):
            model.train()


def _patch_train_megatron_mimo(original):

    @functools.wraps(original)
    def train_megatron_mimo(
        forward_step_func: Callable,
        model,
        optimizer,
        schedulers: dict,
        train_data_iterator: Iterator,
        valid_data_iterator: Iterator | None,
        global_state,
        megatron_mimo_infra,
        multimodule_communicator,
        checkpoint_manager=None,
        multimodule_pg_collection=None,
        module_to_grid_tuple: list | None = None,
    ) -> None:
        from megatron.bridge.training import train_megatron_mimo as _tm

        dist = _tm.dist
        build_pg_collection_for_schedule = _tm.build_pg_collection_for_schedule
        from megatron.bridge.training.megatron_mimo_parallel_utils import (
            get_active_module_pg as _default_get_active_module_pg,
        )

        get_active_module_pg = getattr(
            _tm, "get_active_module_pg", _default_get_active_module_pg
        )
        get_module_to_grid_tuple = _tm.get_module_to_grid_tuple
        get_num_microbatches = _tm.get_num_microbatches

        timers = global_state.timers
        train_state = global_state.train_state
        cfg = global_state.cfg
        active_observers = list(_TRAIN_OBSERVERS)
        for _obs in active_observers:
            _on_start = getattr(_obs, "on_train_start", None)
            if _on_start is not None:
                _on_start(global_state)
        try:
            train_config = cfg.train
            eval_interval = cfg.validation.eval_interval
            if eval_interval is None:
                eval_interval = train_config.eval_interval
            num_microbatches = get_num_microbatches()
            seq_length = cfg.dataset.seq_length
            micro_batch_size = train_config.micro_batch_size

            wrapped_forward_step_func = _tm.prepare_forward_step_func(
                forward_step_func, global_state
            )
            if module_to_grid_tuple is None:
                module_to_grid_tuple = get_module_to_grid_tuple(
                    model, megatron_mimo_infra
                )
            if multimodule_pg_collection is None:
                multimodule_pg_collection = build_pg_collection_for_schedule(
                    megatron_mimo_infra
                )
            if isinstance(multimodule_pg_collection, list):
                raise RuntimeError(
                    "MultiModuleProcessGroupCollection is required for MegatronMIMO training."
                )

            active_module_name, local_pg_collection = get_active_module_pg(
                megatron_mimo_infra
            )
            if checkpoint_manager is None:
                checkpoint_manager = _tm.DefaultCheckpointManager(cfg.checkpoint)

            total_loss_dict: dict[str, Any] = {}
            history_wct = []
            report_memory_flag = True
            first_scheduler = (
                next(iter(schedulers.values()), None) if schedulers else None
            )

            prof = None
            nsys_nvtx_context = None
            profiling_stopped = False
            should_exit = False
            prof_config = cfg.profiling
            if prof_config and _tm.should_profile_rank(prof_config, dist.get_rank()):
                if prof_config.use_pytorch_profiler:
                    prof = _tm.initialize_pytorch_profiler(
                        prof_config, cfg.logger.tensorboard_dir
                    )
                    prof.start()

            if train_config.manual_gc:
                assert (
                    train_config.manual_gc_interval >= 0
                ), "Manual garbage collection interval must be non-negative"
                gc.disable()
                gc.collect()

            logger.info(f"Rank {dist.get_rank()}: Starting MegatronMIMO training loop")
            timers("interval-time", log_level=0).start(barrier=True)

            while train_state.step < train_config.train_iters:
                checkpoint_manager.finalize_async_saves(
                    state=global_state, blocking=False
                )
                nsys_ctx = _tm.handle_profiling_step(
                    prof_config, train_state.step, dist.get_rank(), prof
                )
                if nsys_ctx is not None:
                    nsys_nvtx_context = nsys_ctx

                timers("iteration-time", log_level=0).start(barrier=False)
                loss_dict, skipped_iter, grad_norm, num_zeros_in_grad = (
                    _tm.train_step_megatron_mimo(
                        forward_step_func=wrapped_forward_step_func,
                        data_iterator=train_data_iterator,
                        model=model,
                        optimizer=optimizer,
                        schedulers=schedulers,
                        global_state=global_state,
                        multimodule_communicator=multimodule_communicator,
                        multimodule_pg_collection=multimodule_pg_collection,
                        infra=megatron_mimo_infra,
                        module_to_grid_tuple=module_to_grid_tuple,
                        num_microbatches=num_microbatches,
                        seq_length=seq_length,
                        micro_batch_size=micro_batch_size,
                    )
                )
                timers("iteration-time").stop(barrier=False)
                iteration_time = timers("iteration-time").elapsed(
                    reset=True, barrier=False
                )
                history_wct.append(iteration_time)

                train_state.step += 1
                train_state.consumed_train_samples += (
                    micro_batch_size * num_microbatches * cfg.data_parallel_size
                )

                learning_rate = None
                if schedulers:
                    sched = next(iter(schedulers.values()))
                    if sched is not None:
                        learning_rate = sched.get_lr(sched.optimizer.param_groups[0])

                if not cfg.logger.skip_train_metrics_log:
                    if optimizer is not None and hasattr(optimizer, "get_loss_scale"):
                        loss_scale = optimizer.get_loss_scale()
                        if hasattr(loss_scale, "item"):
                            loss_scale = loss_scale.item()
                    else:
                        loss_scale = 1.0

                    report_memory_flag = _tm.training_log(
                        loss_dict=loss_dict,
                        total_loss_dict=total_loss_dict,
                        learning_rate=learning_rate,
                        decoupled_learning_rate=None,
                        loss_scale=loss_scale,
                        report_memory_flag=report_memory_flag,
                        skipped_iter=skipped_iter,
                        grad_norm=grad_norm,
                        params_norm=None,
                        num_zeros_in_grad=num_zeros_in_grad,
                        config=cfg,
                        global_state=global_state,
                        history_wct=history_wct,
                        model=[model],
                        pg_collection=local_pg_collection,
                    )

                if (
                    eval_interval
                    and (
                        cfg.validation.start_eval_at_iter is None
                        or train_state.step >= cfg.validation.start_eval_at_iter
                    )
                    and train_state.step % eval_interval == 0
                    and valid_data_iterator is not None
                ):
                    if train_config.manual_gc and train_config.manual_gc_eval:
                        gc.collect()
                    if is_colocated_infra(megatron_mimo_infra) or (
                        multimodule_communicator is None
                        and getattr(multimodule_pg_collection, "pp", None) is not None
                    ):
                        _evaluate_colocated_and_print_results(
                            state=global_state,
                            prefix=f"iteration {train_state.step}",
                            forward_step_func=forward_step_func,
                            data_iterator=valid_data_iterator,
                            model=model,
                            config=cfg,
                            pg_collection=multimodule_pg_collection,
                            write_to_tensorboard=True,
                        )
                    else:
                        _tm.evaluate_and_print_results(
                            state=global_state,
                            prefix=f"iteration {train_state.step}",
                            forward_step_func=forward_step_func,
                            data_iterator=valid_data_iterator,
                            model=[model],
                            config=cfg,
                            verbose=False,
                            write_to_tensorboard=True,
                            p2p_communicator=multimodule_communicator,
                            pg_collection=multimodule_pg_collection,
                        )
                    if train_config.manual_gc and train_config.manual_gc_eval:
                        gc.collect(generation=0)

                _tm.maybe_run_manual_gc(
                    train_config.manual_gc,
                    train_config.manual_gc_interval,
                    train_state.step,
                )

                should_exit = _tm.checkpoint_and_decide_exit(
                    state=global_state,
                    model=[model],
                    optimizer=optimizer,
                    opt_param_scheduler=first_scheduler,
                    num_floating_point_operations_so_far=0,
                    checkpoint_manager=checkpoint_manager,
                    train_data_iterator=train_data_iterator,
                    pg_collection=local_pg_collection,
                    module_name=active_module_name,
                )
                if not profiling_stopped:
                    _tm.handle_profiling_stop(
                        prof_config,
                        train_state.step,
                        dist.get_rank(),
                        prof,
                        nsys_nvtx_context,
                    )
                    profiling_stopped = (
                        prof_config is not None
                        and train_state.step == prof_config.profile_step_end
                    )
                if should_exit:
                    break

            if not should_exit:
                ckpt_config = cfg.checkpoint
                if (
                    ckpt_config.save
                    and train_state.step != 0
                    and ckpt_config.save_interval != 0
                    and (
                        ckpt_config.save_interval is None
                        or train_state.step % ckpt_config.save_interval != 0
                    )
                ):
                    _tm.save_checkpoint_and_time(
                        state=global_state,
                        model=[model],
                        optimizer=optimizer,
                        opt_param_scheduler=first_scheduler,
                        num_floating_point_operations_so_far=0,
                        checkpoint_manager=checkpoint_manager,
                        train_data_iterator=train_data_iterator,
                        pg_collection=local_pg_collection,
                        module_name=active_module_name,
                    )

            if not profiling_stopped:
                _tm.handle_profiling_stop(
                    prof_config,
                    train_state.step,
                    dist.get_rank(),
                    prof,
                    nsys_nvtx_context,
                )

            timers("interval-time").stop()
            logger.info(f"Rank {dist.get_rank()}: MegatronMIMO training completed")
        finally:
            for _obs in reversed(active_observers):
                _on_end = getattr(_obs, "on_train_end", None)
                if _on_end is not None:
                    _on_end(global_state)

    return train_megatron_mimo


PATCHES = (
    AttrPatch(
        id="multi_modal_hetero.bridge.training.parallel_utils.get_active_module_pg",
        target="megatron.bridge.training.megatron_mimo_parallel_utils:get_active_module_pg",
        replace=_patch_get_active_module_pg,
        rebind_prefixes=("megatron.bridge",),
        version_gates=_BRIDGE_GATE,
        rationale="Return language module PG as primary rank PG for colocated MIMO.",
        strategy=(
            "Replace get_active_module_pg keeping exact upstream signature; detect colocated grids via "
            "core._mimo_ops.is_colocated_infra and return the language ProcessGroupCollection without mutating the module."
        ),
        upstream=f"Megatron-Bridge {_BRIDGE_REVIEWED} src/megatron/bridge/training/megatron_mimo_parallel_utils.py:get_active_module_pg",
        remove_when=(
            "Remove once Megatron-Bridge upstream handles colocated topologies in get_active_module_pg."
        ),
    ),
    AttrPatch(
        id="multi_modal_hetero.bridge.training.step.forward_step",
        target="megatron.bridge.training.megatron_mimo_step:forward_step",
        replace=_patch_mimo_forward_step,
        version_gates=_BRIDGE_GATE,
        rationale="Slice colocated microbatches independently per module DP grid and support pre-encoded Phase-2 microbatches.",
        strategy=(
            "Replace forward_step keeping exact upstream signature; delegate colocated per-module DP slicing to "
            "core.dp_helpers and pass Phase-1 embeddings via core._mimo_ops.call_with_precomputed_embeddings."
        ),
        upstream=f"Megatron-Bridge {_BRIDGE_REVIEWED} src/megatron/bridge/training/megatron_mimo_step.py:forward_step",
        remove_when=(
            "Remove once Megatron-Bridge upstream slices colocated per-module DP batches in megatron_mimo_step.forward_step."
        ),
    ),
    AttrPatch(
        id="multi_modal_hetero.bridge.training.setup.setup_megatron_mimo",
        target="megatron.bridge.training.setup_megatron_mimo:setup_megatron_mimo",
        replace=_patch_setup_megatron_mimo,
        rebind_prefixes=("megatron.bridge",),
        version_gates=_BRIDGE_GATE,
        rationale="Skip cross-module MultiModulePipelineCommunicator and sync initial encoder DP weights in colocated MIMO.",
        strategy=(
            "Replace setup_megatron_mimo keeping exact upstream signature; bypass MultiModulePipelineCommunicator "
            "for colocated grids and broadcast initial encoder parameters across DP replicas after model build."
        ),
        upstream=f"Megatron-Bridge {_BRIDGE_REVIEWED} src/megatron/bridge/training/setup_megatron_mimo.py:setup_megatron_mimo",
        remove_when=(
            "Remove once Megatron-Bridge upstream supports colocated MIMO setup and DP parameter synchronization natively."
        ),
    ),
    AttrPatch(
        id="multi_modal_hetero.bridge.training.train.train_step",
        target="megatron.bridge.training.train_megatron_mimo:train_step_megatron_mimo",
        replace=_patch_train_step_megatron_mimo,
        version_gates=_BRIDGE_GATE,
        rationale="Dispatch colocated PP>1 steps into core.colocated_schedule / BubbleScheduleEngine and broadcast loss on CPU.",
        strategy=(
            "Replace train_step_megatron_mimo keeping exact upstream signature; route colocated PP>1 into "
            "three-phase / bubble schedule and detach loss tensors to CPU before broadcast_object_list to avoid MUSA deadlock."
        ),
        upstream=f"Megatron-Bridge {_BRIDGE_REVIEWED} src/megatron/bridge/training/train_megatron_mimo.py:train_step_megatron_mimo",
        remove_when=(
            "Remove once Megatron-Bridge upstream integrates colocated PP>1 scheduling and CPU-safe loss broadcast."
        ),
    ),
    AttrPatch(
        id="multi_modal_hetero.bridge.training.train.train_loop",
        target="megatron.bridge.training.train_megatron_mimo:train_megatron_mimo",
        replace=_patch_train_megatron_mimo,
        rebind_prefixes=("megatron.bridge",),
        version_gates=_BRIDGE_GATE,
        rationale="Use get_active_module_pg and colocated validation in train_megatron_mimo for logging and checkpointing.",
        strategy=(
            "Replace train_megatron_mimo keeping exact upstream signature; resolve active language PG in colocated "
            "mode and route colocated validation through _evaluate_colocated_and_print_results."
        ),
        upstream=f"Megatron-Bridge {_BRIDGE_REVIEWED} src/megatron/bridge/training/train_megatron_mimo.py:train_megatron_mimo",
        remove_when=(
            "Remove once Megatron-Bridge upstream supports colocated MIMO training and validation loops natively."
        ),
    ),
)
