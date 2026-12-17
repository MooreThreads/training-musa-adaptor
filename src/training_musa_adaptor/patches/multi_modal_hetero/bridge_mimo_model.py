"""Zero-edit AttrPatches for Bridge v0.7.1 MIMO model/config/builder/conversion modules.

Targets 5 existing Megatron-Bridge files:
  - megatron.bridge.models.megatron_mimo.megatron_mimo_config
  - megatron.bridge.models.megatron_mimo.megatron_mimo_provider
  - megatron.bridge.models.megatron_mimo.megatron_mimo_builder
  - megatron.bridge.models.megatron_mimo.build_model
  - megatron.bridge.models.megatron_mimo.conversion.orchestrator
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Any

from ..._engine import AttrPatch
from ...integrations.multi_modal_hetero._mimo_ops import is_colocated_config

__all__ = ["PATCHES", "is_colocated_config"]

_BRIDGE_GATE = ("megatron-bridge >=0.7,<0.8", "megatron-core >=0.20,<0.21")
_BRIDGE_REVIEWED = "v0.7.1 (e5e4889a28b9)"
_UNSET: Any = object()


# ── 1. MegatronMIMOParallelismConfig (colocated validation) ─────────────────


def _validate_colocated(cfg: Any, world_size: int) -> None:
    from megatron.core.models.mimo.config.role import MIMO_LANGUAGE_MODULE_KEY

    lang_tp = cfg.module_parallelisms[
        MIMO_LANGUAGE_MODULE_KEY
    ].tensor_model_parallel_size
    for name, parallelism in cfg.module_parallelisms.items():
        if parallelism.data_parallel_size is None:
            raise ValueError("data_parallel_size must be set for colocated deployment.")
        if parallelism.rank_offset != 0 or parallelism.total_ranks != world_size:
            raise ValueError(
                f"Colocated module '{name}' must span all {world_size} ranks "
                f"(rank_offset=0), got rank_offset={parallelism.rank_offset}, "
                f"total_ranks={parallelism.total_ranks}."
            )
        if name != MIMO_LANGUAGE_MODULE_KEY and (
            parallelism.pipeline_model_parallel_size != 1
            or parallelism.context_parallel_size != 1
        ):
            raise ValueError(
                f"Colocated encoder '{name}' must use PP=1 and CP=1, got "
                f"PP={parallelism.pipeline_model_parallel_size}, "
                f"CP={parallelism.context_parallel_size}."
            )
        if (
            name != MIMO_LANGUAGE_MODULE_KEY
            and parallelism.tensor_model_parallel_size != 1
            and parallelism.tensor_model_parallel_size != lang_tp
        ):
            raise ValueError(
                f"Colocated encoder '{name}' tensor_model_parallel_size "
                f"({parallelism.tensor_model_parallel_size}) must be 1 or match "
                f"language tensor_model_parallel_size ({lang_tp}) so per-module "
                "RNG seeding stays aligned with encoder TP groups."
            )


def _patch_parallelism_config_finalize(original):
    @functools.wraps(original)
    def finalize(self, world_size: int) -> None:
        from megatron.core.models.mimo.config.role import MIMO_LANGUAGE_MODULE_KEY

        if MIMO_LANGUAGE_MODULE_KEY not in self.module_parallelisms:
            raise ValueError(
                f"Language module '{MIMO_LANGUAGE_MODULE_KEY}' must be in module_parallelisms. "
                f"Found modules: {list(self.module_parallelisms.keys())}"
            )

        for parallelism in self.module_parallelisms.values():
            parallelism.finalize(None)

        if is_colocated_config(self):
            _validate_colocated(self, world_size)
        else:
            self._validate_heterogeneous(world_size)
        self._validate_encoder_expert_parallelism()
        self._validate_parallelism_constraints()

    return finalize


# ── 2. MegatronMIMOProvider (offload_colocated_encoders + str PP layout) ────


def _patch_mimo_provider_dataclass_fields(original):
    if not isinstance(original, dict) or "offload_colocated_encoders" in original:
        return None
    f: Any = dataclasses.field(default=False)
    f.name = "offload_colocated_encoders"
    f.type = bool
    f._field_type = dataclasses._FIELD  # type: ignore[attr-defined]
    updated = dict(original)
    updated["offload_colocated_encoders"] = f
    return updated


def _patch_mimo_provider_init(original):
    @functools.wraps(original)
    def __init__(
        self,
        standard_provider: object | None = None,
        language_model_spec: Any = None,
        modality_submodules_spec: Any = _UNSET,
        special_token_ids: Any = _UNSET,
        megatron_mimo_parallelism_config: Any = None,
        topology: Any = None,
        module_output_ndim: Any = None,
        _grids: Any = None,
        freeze_language_model: bool = False,
        freeze_modality_encoders: Any = _UNSET,
        freeze_modality_projections: Any = _UNSET,
        fp16: bool = False,
        bf16: bool = True,
        use_cpu_initialization: bool = False,
        init_model_with_meta_device: bool = False,
        offload_colocated_encoders: bool = False,
    ) -> None:
        kwargs: dict[str, Any] = {
            "standard_provider": standard_provider,
            "language_model_spec": language_model_spec,
            "megatron_mimo_parallelism_config": megatron_mimo_parallelism_config,
            "topology": topology,
            "module_output_ndim": module_output_ndim,
            "_grids": _grids,
            "freeze_language_model": freeze_language_model,
            "fp16": fp16,
            "bf16": bf16,
            "use_cpu_initialization": use_cpu_initialization,
            "init_model_with_meta_device": init_model_with_meta_device,
        }
        if modality_submodules_spec is not _UNSET:
            kwargs["modality_submodules_spec"] = modality_submodules_spec
        if special_token_ids is not _UNSET:
            kwargs["special_token_ids"] = special_token_ids
        if freeze_modality_encoders is not _UNSET:
            kwargs["freeze_modality_encoders"] = freeze_modality_encoders
        if freeze_modality_projections is not _UNSET:
            kwargs["freeze_modality_projections"] = freeze_modality_projections
        original(self, **kwargs)
        self.offload_colocated_encoders = bool(offload_colocated_encoders)

    return __init__


def _patch_sync_standard_provider_language_parallelism(original):
    @functools.wraps(original)
    def _sync_standard_provider_language_parallelism(self) -> None:
        original(self)
        standard_provider = self.standard_provider
        if standard_provider is None:
            return
        layout = getattr(standard_provider, "pipeline_model_parallel_layout", None)
        if isinstance(layout, str):
            from megatron.core.transformer.pipeline_parallel_layer_layout import (
                PipelineParallelLayerLayout,
            )

            pp_size = int(standard_provider.pipeline_model_parallel_size)
            standard_provider.pipeline_model_parallel_layout = (
                PipelineParallelLayerLayout(layout, pp_size)
            )

    return _sync_standard_provider_language_parallelism


# ── 3. build_hypercomm_grids (dp_outermost + colocated MoE expert views) ────


def _patch_build_hypercomm_grids(original):
    @functools.wraps(original)
    def build_hypercomm_grids(megatron_mimo_parallelism_config) -> dict[str, object]:
        import torch.distributed as dist
        from megatron.bridge.models.megatron_mimo.megatron_mimo_builder import (
            EXPERT_VIEW_NAME,
        )
        from megatron.core.hyper_comm_grid import HyperCommGrid

        dp_outermost = is_colocated_config(megatron_mimo_parallelism_config)

        grids: dict[str, HyperCommGrid] = {}
        for (
            module_name,
            parallelism,
        ) in megatron_mimo_parallelism_config.module_parallelisms.items():
            sizes = {
                "tp": parallelism.tensor_model_parallel_size,
                "cp": parallelism.context_parallel_size,
                "dp": parallelism.data_parallel_size,
                "pp": parallelism.pipeline_model_parallel_size,
            }
            dim_names = (
                ["tp", "cp", "pp", "dp"] if dp_outermost else ["tp", "cp", "dp", "pp"]
            )
            backend = (
                "gloo"
                if dist.is_initialized() and dist.get_backend() == "gloo"
                else "nccl"
            )
            grid = HyperCommGrid(
                shape=[sizes[d] for d in dim_names],
                dim_names=dim_names,
                rank_offset=parallelism.rank_offset,
                backend=backend,
            )
            expert_sizes = {
                "expt_tp": parallelism.expert_tensor_parallel_size,
                "ep": parallelism.expert_model_parallel_size,
                "expt_dp": parallelism.expert_data_parallel_size,
                "pp": parallelism.pipeline_model_parallel_size,
            }
            dense_span = sizes["tp"] * sizes["cp"]
            pp_before_ep = False
            if (
                dp_outermost
                and sizes["pp"] > 1
                and expert_sizes["expt_tp"] * expert_sizes["ep"] != dense_span
            ):
                if expert_sizes["expt_tp"] == 1 and expert_sizes["ep"] == 1:
                    expert_sizes["expt_tp"] = dense_span
                    expert_sizes["expt_dp"] = sizes["dp"]
                elif expert_sizes["expt_tp"] == dense_span:
                    pp_before_ep = True
                else:
                    raise ValueError(
                        f"Colocated module '{module_name}' with PP > 1 needs "
                        f"expert_tensor_parallel_size * expert_model_parallel_size == "
                        f"tensor_model_parallel_size * context_parallel_size ({dense_span}), got "
                        f"{expert_sizes['expt_tp']} * {expert_sizes['ep']}."
                    )
            expert_dim_names = (
                (
                    ["expt_tp", "pp", "ep", "expt_dp"]
                    if pp_before_ep
                    else ["expt_tp", "ep", "pp", "expt_dp"]
                )
                if dp_outermost
                else ["expt_tp", "ep", "expt_dp", "pp"]
            )
            grid.register_view(
                EXPERT_VIEW_NAME,
                shape=[expert_sizes[d] for d in expert_dim_names],
                dim_names=expert_dim_names,
                shared_dims=["pp"],
            )

            # Create all required process groups in a stable order on every rank.
            for dims in (
                ["tp"],
                ["cp"],
                ["pp"],
                ["dp"],
                ["dp", "cp"],
                ["tp", "cp"],
                ["tp", "pp"],
                ["tp", "dp", "cp"],
                ["tp", "cp", "dp", "pp"],
            ):
                _ = grid.create_pg(dims)

            for dims in (
                ["ep"],
                ["expt_tp"],
                ["expt_dp"],
                ["expt_tp", "ep"],
                ["expt_tp", "ep", "pp"],
            ):
                _ = grid.create_pg(dims, view=EXPERT_VIEW_NAME)

            grids[module_name] = grid

        return grids

    return build_hypercomm_grids


# ── 4. build_model._set_per_module_random_seeds ─────────────────────────────


def _patch_set_per_module_random_seeds(original):
    @functools.wraps(original)
    def _set_per_module_random_seeds(infra, *, seed: int) -> None:
        import random

        import numpy as np
        import torch
        from megatron.bridge.models.megatron_mimo import build_model as _bm
        from megatron.bridge.training.megatron_mimo_parallel_utils import (
            get_active_module_pg,
        )

        dist = _bm.dist
        tensor_parallel = _bm.tensor_parallel

        current_rank = dist.get_rank()
        tp_rank = 0
        pp_rank = 0
        ep_rank = 0
        etp_rank = 0
        # Keep distinct per-PP-stage seeds from the active (language) module PG
        # so language PP stages never initialize with correlated weights;
        # setup_megatron_mimo broadcasts replicated encoder weights across DP.
        _, pg_collection = get_active_module_pg(infra)
        if pg_collection is not None:
            tp_rank = dist.get_group_rank(pg_collection.tp, current_rank)
            pp_rank = dist.get_group_rank(pg_collection.pp, current_rank)
            ep_rank = dist.get_group_rank(pg_collection.ep, current_rank)
            etp_rank = dist.get_group_rank(pg_collection.expt_tp, current_rank)

        pp_seed = seed + (100 * pp_rank)
        random.seed(pp_seed)
        np.random.seed(pp_seed)
        torch.manual_seed(pp_seed)
        if torch.cuda.device_count() > 0:
            tensor_parallel.model_parallel_cuda_manual_seed(
                pp_seed,
                tp_rank=tp_rank,
                ep_rank=ep_rank,
                etp_rank=etp_rank,
            )

    return _set_per_module_random_seeds


# ── 5. MegatronMIMOBridge._model_bridge (packed MoE expert weight loading) ──


def _patch_mimo_bridge_model_bridge(original_prop):
    orig_fget = original_prop.fget

    def _model_bridge(self):
        bridge = orig_fget(self)
        if hasattr(getattr(self.hf_pretrained, "state", None), "source"):
            bridge.hf_pretrained = self.hf_pretrained
        return bridge

    return property(
        _model_bridge, original_prop.fset, original_prop.fdel, original_prop.__doc__
    )


PATCHES = (
    AttrPatch(
        id="multi_modal_hetero.bridge.mimo.config.finalize",
        target="megatron.bridge.models.megatron_mimo.megatron_mimo_config:MegatronMIMOParallelismConfig.finalize",
        replace=_patch_parallelism_config_finalize,
        version_gates=_BRIDGE_GATE,
        rationale="Validate colocated MIMO parallelism configs where every module spans the whole world.",
        strategy=(
            "Replace finalize with exact upstream signature; preserve upstream's mandatory language-module "
            "check, then route colocated configs through module-local _validate_colocated without mutating the class."
        ),
        upstream=f"Megatron-Bridge {_BRIDGE_REVIEWED} src/megatron/bridge/models/megatron_mimo/megatron_mimo_config.py:MegatronMIMOParallelismConfig.finalize",
        remove_when=(
            "Remove once Megatron-Bridge upstream validates colocated MIMO topologies in MegatronMIMOParallelismConfig.finalize."
        ),
    ),
    AttrPatch(
        id="multi_modal_hetero.bridge.mimo.provider.init",
        target="megatron.bridge.models.megatron_mimo.megatron_mimo_provider:MegatronMIMOProvider.__init__",
        replace=_patch_mimo_provider_init,
        version_gates=_BRIDGE_GATE,
        rationale="Accept offload_colocated_encoders kwarg in MegatronMIMOProvider.__init__ preserving class identity.",
        strategy=(
            "Wrap __init__ with all 15 explicit upstream dataclass parameters plus trailing optional "
            "offload_colocated_encoders=False (no *args/**kwargs collapse); forward exact kwargs to original."
        ),
        upstream=f"Megatron-Bridge {_BRIDGE_REVIEWED} src/megatron/bridge/models/megatron_mimo/megatron_mimo_provider.py:MegatronMIMOProvider.__init__",
        remove_when=(
            "Remove once Megatron-Bridge upstream adds offload_colocated_encoders to MegatronMIMOProvider."
        ),
    ),
    AttrPatch(
        id="multi_modal_hetero.bridge.mimo.provider.dataclass_fields",
        target="megatron.bridge.models.megatron_mimo.megatron_mimo_provider:MegatronMIMOProvider.__dataclass_fields__",
        replace=_patch_mimo_provider_dataclass_fields,
        requires=("multi_modal_hetero.bridge.mimo.provider.init",),
        version_gates=_BRIDGE_GATE,
        rationale="Reversibly expose offload_colocated_encoders in MegatronMIMOProvider.__dataclass_fields__ so dataclasses.replace works before and after uninstall.",
        strategy=(
            "Return a copied dict adding the offload_colocated_encoders Field descriptor so Engine.uninstall "
            "restores the original __dataclass_fields__ cleanly."
        ),
        upstream=f"Megatron-Bridge {_BRIDGE_REVIEWED} src/megatron/bridge/models/megatron_mimo/megatron_mimo_provider.py:MegatronMIMOProvider.__dataclass_fields__",
        remove_when=(
            "Remove together with multi_modal_hetero.bridge.mimo.provider.init once upstream defines offload_colocated_encoders."
        ),
    ),
    AttrPatch(
        id="multi_modal_hetero.bridge.mimo.provider.sync_parallelism",
        target="megatron.bridge.models.megatron_mimo.megatron_mimo_provider:MegatronMIMOProvider._sync_standard_provider_language_parallelism",
        replace=_patch_sync_standard_provider_language_parallelism,
        version_gates=_BRIDGE_GATE,
        rationale="Parse string pipeline_model_parallel_layout into PipelineParallelLayerLayout.",
        strategy=(
            "Wrap _sync_standard_provider_language_parallelism with exact upstream signature; delegate to "
            "original then instantiate PipelineParallelLayerLayout when pipeline_model_parallel_layout is a string."
        ),
        upstream=f"Megatron-Bridge {_BRIDGE_REVIEWED} src/megatron/bridge/models/megatron_mimo/megatron_mimo_provider.py:MegatronMIMOProvider._sync_standard_provider_language_parallelism",
        remove_when=(
            "Remove once Megatron-Bridge upstream converts string pipeline_model_parallel_layout in MIMO providers."
        ),
    ),
    AttrPatch(
        id="multi_modal_hetero.bridge.mimo.builder.build_hypercomm_grids",
        target="megatron.bridge.models.megatron_mimo.megatron_mimo_builder:build_hypercomm_grids",
        replace=_patch_build_hypercomm_grids,
        rebind_prefixes=("megatron.bridge",),
        version_gates=_BRIDGE_GATE,
        rationale="Use dp-outermost grid ordering and matching expert views for colocated MIMO with PP>1/EP>1.",
        strategy=(
            "Replace build_hypercomm_grids with exact upstream signature; for colocated configs use "
            "[tp, cp, pp, dp] and aligned expert view layouts while preserving upstream non-colocated layout."
        ),
        upstream=f"Megatron-Bridge {_BRIDGE_REVIEWED} src/megatron/bridge/models/megatron_mimo/megatron_mimo_builder.py:build_hypercomm_grids",
        remove_when=(
            "Remove once Megatron-Bridge upstream builds dp-outermost grids and colocated expert views natively."
        ),
    ),
    AttrPatch(
        id="multi_modal_hetero.bridge.mimo.build_model.set_seeds",
        target="megatron.bridge.models.megatron_mimo.build_model:_set_per_module_random_seeds",
        replace=_patch_set_per_module_random_seeds,
        version_gates=_BRIDGE_GATE,
        rationale="Select language PG via get_active_module_pg when setting RNG seeds in colocated MIMO.",
        strategy=(
            "Replace _set_per_module_random_seeds with exact upstream signature; use get_active_module_pg(infra) "
            "so colocated ranks preserve distinct per-PP-stage seeds (1234/1334/...) while encoder DP weights "
            "synchronize via _sync_colocated_dp_initial_params in setup_megatron_mimo."
        ),
        upstream=f"Megatron-Bridge {_BRIDGE_REVIEWED} src/megatron/bridge/models/megatron_mimo/build_model.py:_set_per_module_random_seeds",
        remove_when=(
            "Remove once Megatron-Bridge upstream uses get_active_module_pg in _set_per_module_random_seeds."
        ),
    ),
    AttrPatch(
        id="multi_modal_hetero.bridge.mimo.orchestrator.model_bridge",
        target="megatron.bridge.models.megatron_mimo.conversion.orchestrator:MegatronMIMOBridge._model_bridge",
        replace=_patch_mimo_bridge_model_bridge,
        version_gates=_BRIDGE_GATE,
        rationale="Attach hf_pretrained to route-local model bridge so packed MoE experts (Qwen3.5-35B-A3B) load properly.",
        strategy=(
            "Wrap property getter preserving fset/fdel/__doc__; forward self.hf_pretrained to the route-local "
            "bridge when hf_pretrained.state.source is present."
        ),
        upstream=f"Megatron-Bridge {_BRIDGE_REVIEWED} src/megatron/bridge/models/megatron_mimo/conversion/orchestrator.py:MegatronMIMOBridge._model_bridge",
        remove_when=(
            "Remove once Megatron-Bridge upstream propagates hf_pretrained to MegatronMIMOBridge._model_bridge."
        ),
    ),
)
