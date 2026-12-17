"""Example-local reversible runtime hooks for the ViT-in-PP-bubble launcher.

All hooks live strictly outside the installed ``training_musa_adaptor`` package
(under ``examples/multi_modal_hetero/vit_bubble/``), do not instantiate a second
patch engine, and never patch targets owned by TMA's main engine
(``train_megatron_mimo`` / ``train_step_megatron_mimo`` are observed through
``bridge_mimo_train.register_colocated_train_observer`` instead).
"""

from __future__ import annotations

import functools
import importlib
import inspect
import json
import os
import sys
import time
from collections.abc import Callable, Iterable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any

from vit_bubble.config import MusaOpsConfig, is_musa_runtime
from vit_bubble.event_logging import emit as _emit


@dataclass(frozen=True)
class _LocalPatchSpec:
    """Example-local reversible attribute patch."""

    id: str
    target: str
    replace: Callable[[Any], Any]
    rebind_prefixes: tuple[str, ...] = ()


_INSTALLED_GROUPS: set[str] = set()
_APPLIED_IDS: set[str] = set()
_RESTORE_STACK: list[tuple[Any, str, Any]] = []
_UNSET_LAYER_TYPE: Any = object()


def get_applied_vit_bubble_patch_ids() -> tuple[str, ...]:
    """Return IDs of currently active example-local vit_bubble runtime hooks."""
    return tuple(sorted(_APPLIED_IDS))


def _resolve_target(target: str) -> tuple[Any, str]:
    mod_name, attr_path = target.split(":", 1)
    obj: Any = importlib.import_module(mod_name)
    parts = attr_path.split(".")
    for part in parts[:-1]:
        obj = getattr(obj, part)
    return obj, parts[-1]


def _apply_local_patches(patches: Iterable[_LocalPatchSpec]) -> None:
    """Apply example-local patches in order, recording exact originals for LIFO rollback."""
    for spec in patches:
        if spec.id in _APPLIED_IDS:
            continue
        owner, attr_name = _resolve_target(spec.target)
        orig = getattr(owner, attr_name)
        replacement = spec.replace(orig)
        setattr(owner, attr_name, replacement)
        _RESTORE_STACK.append((owner, attr_name, orig))
        if spec.rebind_prefixes:
            for mod_name, mod in list(sys.modules.items()):
                if mod is None or mod is owner:
                    continue
                if any(
                    mod_name == p or mod_name.startswith(p + ".")
                    for p in spec.rebind_prefixes
                ):
                    try:
                        if getattr(mod, attr_name, None) is orig:
                            setattr(mod, attr_name, replacement)
                            _RESTORE_STACK.append((mod, attr_name, orig))
                    except Exception:
                        pass
        _APPLIED_IDS.add(spec.id)


def uninstall_vit_bubble_ops() -> None:
    """Undo every example-local vit_bubble hook in reverse order and clear observers."""
    while _RESTORE_STACK:
        owner, attr_name, orig = _RESTORE_STACK.pop()
        try:
            setattr(owner, attr_name, orig)
        except Exception:
            pass
    _APPLIED_IDS.clear()
    _INSTALLED_GROUPS.clear()
    from training_musa_adaptor.integrations.multi_modal_hetero import (
        colocated_schedule as _cs,
    )
    from training_musa_adaptor.patches.multi_modal_hetero import (
        bridge_mimo_train as _bmt,
    )

    _cs.set_free_modality_inputs_after_p1(False)
    _bmt.clear_colocated_passthrough_keys()
    _bmt.clear_colocated_train_observers()


def _acc():
    import torch

    return getattr(torch, "musa", None) or torch.cuda


# ── Phase A: Optional rank-0 packed TileLang GDN warmup ─────────────────────


def install_kernel_policies(cfg: MusaOpsConfig, *, packed_schedule: bool) -> None:
    """Run rank-0 packed TileLang GDN warmup before model/distributed init."""
    if "kernel_policies" in _INSTALLED_GROUPS:
        return
    _INSTALLED_GROUPS.add("kernel_policies")

    if is_musa_runtime() and packed_schedule and cfg.packed_gdn_warmup:
        from vit_bubble.musa_ops import packed_warmup

        packed_warmup.warm_before_training()


# ── Phase B: Schedule-wrapping hooks ────────────────────────────────────────


def _build_dl_prefetch_patch(prefetch_factor: int) -> _LocalPatchSpec:
    def _replace(original):
        @functools.wraps(original)
        def _prefetch_dl(*args, **kwargs):
            if kwargs.get("num_workers", 0) > 0:
                kwargs.setdefault("prefetch_factor", prefetch_factor)
            return original(*args, **kwargs)

        return _prefetch_dl

    return _LocalPatchSpec(
        id="vit_bubble.bridge.data.samplers.dataloader_prefetch",
        target="megatron.bridge.data.samplers:DataLoader",
        replace=_replace,
        rebind_prefixes=("megatron.bridge.data",),
    )


def install_schedule_wrappers(cfg: MusaOpsConfig) -> None:
    """Configure Phase-1 input release and optional DataLoader prefetch_factor."""
    if "schedule_wrappers" in _INSTALLED_GROUPS:
        return
    _INSTALLED_GROUPS.add("schedule_wrappers")

    if cfg.dl_prefetch is not None:
        _apply_local_patches((_build_dl_prefetch_patch(cfg.dl_prefetch),))

    if cfg.free_modality_inputs_after_p1:
        from training_musa_adaptor.integrations.multi_modal_hetero import (
            colocated_schedule as _cs,
        )

        _cs.set_free_modality_inputs_after_p1(True)


# ── Phase C: Model, Layout, Recompute, and Optimizer Hooks ────────────


def _build_mimo_layout_patches() -> tuple[_LocalPatchSpec, ...]:
    """Propagate MIMO per-module pp_rank into PipelineParallelLayerLayout lookups."""
    cur_pp: list[int | None] = [None]

    def _replace_block_init(original):
        @functools.wraps(original)
        def __init__(
            self,
            config,
            spec,
            post_layer_norm: bool = True,
            pre_process: bool = True,
            post_process: bool = True,
            pg_collection=None,
            vp_stage: int | None = None,
            name: str | None = None,
        ):
            if (
                pg_collection is not None
                and getattr(pg_collection, "pp", None) is not None
            ):
                cur_pp[0] = pg_collection.pp.rank()
            return original(
                self,
                config,
                spec,
                post_layer_norm=post_layer_norm,
                pre_process=pre_process,
                post_process=post_process,
                pg_collection=pg_collection,
                vp_stage=vp_stage,
                name=name,
            )

        return __init__

    def _make_layout_replacer(method_name: str):
        def _replace(original):
            @functools.wraps(original)
            def _wrapped(
                self,
                layer_type: Any = _UNSET_LAYER_TYPE,
                vp_stage: int | None = None,
                pp_rank: int | None = None,
            ):
                if pp_rank is None and cur_pp[0] is not None:
                    pp_rank = cur_pp[0]
                if layer_type is _UNSET_LAYER_TYPE:
                    return original(self, vp_stage=vp_stage, pp_rank=pp_rank)
                return original(
                    self, layer_type=layer_type, vp_stage=vp_stage, pp_rank=pp_rank
                )

            _wrapped.__name__ = method_name
            return _wrapped

        return _replace

    patches: list[_LocalPatchSpec] = [
        _LocalPatchSpec(
            id="vit_bubble.mcore.transformer.block.init_pp_rank",
            target="megatron.core.transformer.transformer_block:TransformerBlock.__init__",
            replace=_replace_block_init,
        )
    ]
    for method_name in (
        "get_layer_offset",
        "get_num_layers_to_build",
        "get_layer_id_list",
    ):
        patches.append(
            _LocalPatchSpec(
                id=f"vit_bubble.mcore.transformer.layout.{method_name}",
                target="megatron.core.transformer.pipeline_parallel_layer_layout:"
                f"PipelineParallelLayerLayout.{method_name}",
                replace=_make_layout_replacer(method_name),
            )
        )
    return tuple(patches)


def _build_vision_config_patch(cfg: MusaOpsConfig) -> _LocalPatchSpec:
    def _replace(original):
        @functools.wraps(original)
        def get_vision_model_config(hf_config, megatron_config=None):
            vcfg = original(hf_config, megatron_config=megatron_config)
            if (
                megatron_config is not None
                and getattr(megatron_config, "attention_backend", None) is not None
            ):
                vcfg.attention_backend = megatron_config.attention_backend
            if cfg.vit_grad_accum_fusion and megatron_config is not None:
                vcfg.gradient_accumulation_fusion = bool(
                    getattr(megatron_config, "gradient_accumulation_fusion", False)
                )
            if cfg.vit_rc_layers is not None and vcfg.recompute_granularity == "full":
                vcfg.recompute_method = "block"
                vcfg.recompute_num_layers = cfg.vit_rc_layers
            return vcfg

        return get_vision_model_config

    return _LocalPatchSpec(
        id="vit_bubble.bridge.qwen3_vl.vision_config.gaf_recompute",
        target="megatron.bridge.models.qwen_vl.modelling_qwen3_vl.transformer_config:get_vision_model_config",
        replace=_replace,
        rebind_prefixes=("megatron.bridge.models.qwen_vl",),
    )


def _build_opt_state_dtype_patches(opt_state_dtype: str) -> tuple[_LocalPatchSpec, ...]:
    step_n = [0]

    def _resolve_dt():
        import torch

        return {"fp16": torch.float16, "fp32": torch.float32}[opt_state_dtype]

    def _replace_pretrain(original):
        @functools.wraps(original)
        def pretrain_megatron_mimo(
            cfg, forward_step_func, build_data_iterators_fn, global_state=None
        ):
            dt = _resolve_dt()
            opt = cfg.optimizer
            opt.use_precision_aware_optimizer = True
            opt.exp_avg_dtype = dt
            opt.exp_avg_sq_dtype = dt
            opt.store_param_remainders = False
            return original(
                cfg,
                forward_step_func,
                build_data_iterators_fn,
                global_state=global_state,
            )

        return pretrain_megatron_mimo

    def _inner_optimizers(opt_obj):
        outs = []
        for mo in getattr(opt_obj, "_active_optimizers", [opt_obj]):
            for co in getattr(mo, "chained_optimizers", [mo]):
                inner = getattr(co, "optimizer", None)
                if inner is not None:
                    outs.append(inner)
        return outs

    class _Fp16PreinitObserver:
        def __init__(self) -> None:
            self._orig_step: Any = None
            self._patched_opt: Any = None

        def on_before_train_step(self, optimizer: Any, global_state: Any) -> None:
            if (
                opt_state_dtype == "fp16"
                and global_state.train_state.step == 0
                and optimizer is not None
            ):
                acc = _acc()
                orig_step = optimizer.step
                self._orig_step = orig_step
                self._patched_opt = optimizer

                def _preinit_step(*sa, **sk):
                    acc.synchronize()
                    acc.empty_cache()
                    for inner in _inner_optimizers(optimizer):
                        if not hasattr(inner, "initialize_state"):
                            continue
                        init_sig = inspect.signature(inner.initialize_state)
                        needs_rem = len(init_sig.parameters) >= 2
                        store_rem = bool(
                            getattr(inner, "store_param_remainders", False)
                        )
                        for g in inner.param_groups:
                            for prm in g["params"]:
                                if len(inner.state[prm]) == 0:
                                    if needs_rem:
                                        inner.initialize_state(prm, store_rem)
                                    else:
                                        inner.initialize_state(prm)
                    acc.synchronize()
                    acc.empty_cache()
                    optimizer.step = orig_step
                    return orig_step(*sa, **sk)

                optimizer.step = _preinit_step

        def on_after_train_step(self, optimizer: Any, global_state: Any) -> None:
            if self._patched_opt is not None and self._orig_step is not None:
                self._patched_opt.step = self._orig_step
                self._patched_opt = None
                self._orig_step = None

    from training_musa_adaptor.patches.multi_modal_hetero import (
        bridge_mimo_train as _bmt,
    )

    _bmt.register_colocated_train_observer(_Fp16PreinitObserver())

    return (
        _LocalPatchSpec(
            id="vit_bubble.bridge.training.pretrain.opt_state_dtype",
            target="megatron.bridge.training.pretrain_megatron_mimo:pretrain_megatron_mimo",
            replace=_replace_pretrain,
            rebind_prefixes=("megatron.bridge.training",),
        ),
    )


def _build_opt_foreach_scale_patches() -> tuple[_LocalPatchSpec, ...]:
    orig_apply_holder: list[Any] = [None]
    chk = [False]

    def _flush(self):
        import torch
        from vit_bubble.musa_ops.fp16scale_batch import batch_rescale

        pend = getattr(self, "_fe_pend", None)
        if not pend:
            return
        self._fe_pend = []
        by: dict[str, list] = {}
        for name, u, sc, scale in pend:
            by.setdefault(name, []).append((u, sc, scale))
        orig_apply = orig_apply_holder[0]
        for name, items in by.items():
            dtype = self.name_to_dtype_map[name]
            mr = self.dtype_to_range_map[dtype]
            if mr.device != items[0][1].device:
                mr = mr.to(items[0][1].device)
                self.dtype_to_range_map[dtype] = mr
            if not chk[0] and orig_apply is not None:
                k_chk = min(4, len(items))
                ref = [
                    (u.clone(), sc.clone(), scale.clone())
                    for u, sc, scale in items[:k_chk]
                ]
                for u, sc, scale in ref:
                    orig_apply(self, name, u, sc, scale)
            batch_rescale(
                [i[0] for i in items],
                [i[1] for i in items],
                [i[2] for i in items],
                mr,
            )
            if not chk[0] and orig_apply is not None:
                ok = all(
                    torch.equal(r[1], i[1]) and torch.equal(r[2], i[2])
                    for r, i in zip(ref, items[:k_chk], strict=True)
                )
                if not ok:
                    raise RuntimeError("fp16scale batch mismatch")
                chk[0] = True

    def _replace_get_unscaled(original):
        @functools.wraps(original)
        def get_unscaled_state(self, param, state_name, skip_unscale: bool = False):
            import torch
            from vit_bubble.musa_ops.fp16scale_batch import batch_unscale

            if (
                skip_unscale
                or not getattr(self, "_fe_in_step", False)
                or self.name_to_dtype_map[state_name] != torch.float16
            ):
                return original(self, param, state_name, skip_unscale=skip_unscale)
            _flush(self)
            cache = self._fe_cache
            key = (id(param), state_name)
            if key not in cache:
                grp = self._fe_gidx.get(id(param))
                if grp is None:
                    self._fe_gidx = {
                        id(q): gi
                        for gi, g in enumerate(self.param_groups)
                        for q in g["params"]
                    }
                    grp = self._fe_gidx[id(param)]
                done = self._fe_done
                ps = []
                for q in self.param_groups[grp]["params"]:
                    g = (
                        getattr(q, "decoupled_grad", None)
                        if self.use_decoupled_grad
                        else q.grad
                    )
                    st = self.state[q]
                    if (
                        g is not None
                        and state_name in st
                        and (id(q), state_name) not in done
                    ):
                        ps.append(q)
                if not any(q is param for q in ps):
                    done.add(key)
                    return original(self, param, state_name, skip_unscale=skip_unscale)
                outs = batch_unscale(
                    [self.state[q][state_name] for q in ps],
                    [self._scales[q][state_name] for q in ps],
                )
                for q, u in zip(ps, outs, strict=True):
                    cache[(id(q), state_name)] = u
                    done.add((id(q), state_name))
            return cache.pop(key)

        return get_unscaled_state

    def _replace_apply_scale(original):
        orig_apply_holder[0] = original

        @functools.wraps(original)
        def _apply_scale(self, state_name, unscaled_state, scaled_state, scale):
            import torch

            if (
                getattr(self, "_fe_in_step", False)
                and self.name_to_dtype_map[state_name] == torch.float16
            ):
                self._fe_pend.append((state_name, unscaled_state, scaled_state, scale))
                return None
            return original(self, state_name, unscaled_state, scaled_state, scale)

        return _apply_scale

    def _replace_step(original):
        @functools.wraps(original)
        def step(self, closure=None, grad_scaler=None):
            self._fe_in_step = True
            self._fe_pend = []
            self._fe_cache = {}
            self._fe_done = set()
            if not hasattr(self, "_fe_gidx"):
                self._fe_gidx = {}
            try:
                return original(self, closure=closure, grad_scaler=grad_scaler)
            finally:
                _flush(self)
                self._fe_in_step = False
                self._fe_cache = {}
                self._fe_done = set()

        return step

    return (
        _LocalPatchSpec(
            id="vit_bubble.te.fused_adam.apply_scale",
            target="transformer_engine.pytorch.optimizers.fused_adam:FusedAdam._apply_scale",
            replace=_replace_apply_scale,
        ),
        _LocalPatchSpec(
            id="vit_bubble.te.fused_adam.get_unscaled_state",
            target="transformer_engine.pytorch.optimizers.fused_adam:FusedAdam.get_unscaled_state",
            replace=_replace_get_unscaled,
        ),
        _LocalPatchSpec(
            id="vit_bubble.te.fused_adam.step",
            target="transformer_engine.pytorch.optimizers.fused_adam:FusedAdam.step",
            replace=_replace_step,
        ),
    )


def _build_stage_recompute_patch(cfg: MusaOpsConfig) -> _LocalPatchSpec:
    ks = dict(cfg.stage_recompute_layers)
    idx_map = {st: frozenset(idxs) for st, idxs in cfg.stage_recompute_indices.items()}
    hidden_target = cfg.stage_recompute_hidden
    vit_rc_layers = cfg.vit_rc_layers
    noted_idx: set[int] = set()

    def _replace(original):
        @functools.wraps(original)
        def _checkpointed_forward(
            self,
            hidden_states,
            attention_mask,
            context,
            context_mask,
            rotary_pos_emb,
            attention_bias,
            packed_seq_params,
            padding_mask,
            use_inner_fp8_context,
            visual_pos_masks=None,
            deepstack_visual_embeds=None,
        ):
            from megatron.core import parallel_state as ps
            from megatron.core import tensor_parallel
            from megatron.core.fp8_utils import get_fp8_context

            def _call_orig():
                return original(
                    self,
                    hidden_states,
                    attention_mask,
                    context,
                    context_mask,
                    rotary_pos_emb,
                    attention_bias,
                    packed_seq_params,
                    padding_mask,
                    use_inner_fp8_context,
                    visual_pos_masks=visual_pos_masks,
                    deepstack_visual_embeds=deepstack_visual_embeds,
                )

            mcfg = self.config
            pg = getattr(getattr(self, "pg_collection", None), "pp", None)
            pp_rank = (
                pg.rank() if pg is not None else ps.get_pipeline_model_parallel_rank()
            )
            is_llm = bool(getattr(mcfg, "num_moe_experts", None)) or (
                hidden_target is not None and mcfg.hidden_size == hidden_target
            )
            if not is_llm:
                if vit_rc_layers is not None:
                    saved_v = (mcfg.recompute_method, mcfg.recompute_num_layers)
                    mcfg.recompute_method = "block"
                    mcfg.recompute_num_layers = vit_rc_layers
                    try:
                        return _call_orig()
                    finally:
                        mcfg.recompute_method, mcfg.recompute_num_layers = saved_v
                return _call_orig()

            if pp_rank in idx_map:
                rc_set = idx_map[pp_rank]
                if pp_rank not in noted_idx:
                    noted_idx.add(pp_rank)
                    _emit(
                        "[vb_v2_stage_rc_indices]",
                        json.dumps(
                            {
                                "rank": os.getenv("RANK"),
                                "stage": pp_rank,
                                "num_layers": self.num_layers_per_pipeline_rank,
                                "checkpointed_indices": sorted(rc_set),
                            }
                        ),
                        flush=True,
                    )
                ds_tuple = (
                    tuple(deepstack_visual_embeds) if deepstack_visual_embeds else ()
                )

                def _custom(idx: int):
                    def _fwd(hs, am, ctx, cm, rope, pm, vpm, *ds_args):
                        ds_list = list(ds_args) if ds_args else None
                        layer = self._get_layer(idx)
                        inner_fp8 = (
                            get_fp8_context(mcfg, layer.layer_number - 1)
                            if use_inner_fp8_context
                            else nullcontext()
                        )
                        with inner_fp8:
                            hs, ctx = layer(
                                hidden_states=hs,
                                attention_mask=am,
                                context=ctx,
                                context_mask=cm,
                                rotary_pos_emb=rope,
                                attention_bias=attention_bias,
                                inference_context=None,
                                packed_seq_params=packed_seq_params,
                                padding_mask=pm,
                            )
                            if self.pre_process and ds_list is not None:
                                l_no = layer.layer_number - 1
                                if l_no in range(len(ds_list)):
                                    hs = self._deepstack_process(hs, vpm, ds_list[l_no])
                        return hs, ctx

                    return _fwd

                for layer_idx in range(self.num_layers_per_pipeline_rank):
                    if layer_idx in rc_set:
                        hidden_states, context = tensor_parallel.checkpoint(
                            _custom(layer_idx),
                            mcfg.distribute_saved_activations,
                            hidden_states,
                            attention_mask,
                            context,
                            context_mask,
                            rotary_pos_emb,
                            padding_mask,
                            visual_pos_masks,
                            *ds_tuple,
                        )
                    else:
                        hidden_states, context = _custom(layer_idx)(
                            hidden_states,
                            attention_mask,
                            context,
                            context_mask,
                            rotary_pos_emb,
                            padding_mask,
                            visual_pos_masks,
                            *ds_tuple,
                        )
                return hidden_states

            if pp_rank not in ks:
                return _call_orig()
            saved = (mcfg.recompute_method, mcfg.recompute_num_layers)
            mcfg.recompute_method, mcfg.recompute_num_layers = "block", ks[pp_rank]
            try:
                return _call_orig()
            finally:
                mcfg.recompute_method, mcfg.recompute_num_layers = saved

        return _checkpointed_forward

    return _LocalPatchSpec(
        id="vit_bubble.bridge.qwen3_vl.block.stage_recompute",
        target="megatron.bridge.models.qwen_vl.modelling_qwen3_vl.transformer_block:Qwen3VLTransformerBlock._checkpointed_forward",
        replace=_replace,
    )


def _install_vision_and_llm_ops(cfg: MusaOpsConfig) -> None:
    patches: list[_LocalPatchSpec] = []
    if cfg.vit_grad_accum_fusion or cfg.vit_rc_layers is not None:
        patches.append(_build_vision_config_patch(cfg))
    if cfg.stage_recompute_layers or cfg.stage_recompute_indices:
        patches.append(_build_stage_recompute_patch(cfg))
    _apply_local_patches(patches)


def install_model_and_optimizer_patches(cfg: MusaOpsConfig) -> None:
    """Install layout, optimizer, and vision/LLM runtime example-local hooks."""
    if "model_opt_patches" in _INSTALLED_GROUPS:
        return
    _INSTALLED_GROUPS.add("model_opt_patches")

    patches: list[_LocalPatchSpec] = []
    if cfg.mimo_layout_patch:
        patches.extend(_build_mimo_layout_patches())
    if cfg.opt_state_dtype:
        patches.extend(_build_opt_state_dtype_patches(cfg.opt_state_dtype))
    if cfg.opt_foreach_scale:
        patches.extend(_build_opt_foreach_scale_patches())
    if cfg.vit_grad_accum_fusion or cfg.vit_rc_layers is not None:
        patches.append(_build_vision_config_patch(cfg))
    if cfg.stage_recompute_layers or cfg.stage_recompute_indices:
        patches.append(_build_stage_recompute_patch(cfg))
    _apply_local_patches(patches)


def install_mvbench_window_patches(planner_cfg: object, K: int) -> None:
    """Install MVBench ``DecoupledMVBenchWindowCollate`` + ``FlatWindowLoader`` via example-local hooks."""
    if "mvbench_window" in _INSTALLED_GROUPS:
        return
    _INSTALLED_GROUPS.add("mvbench_window")

    from vit_bubble.schedule.data_pipeline import (
        DECOUPLED_BWD_INPUTS_KEY,
        P1_WIN_SHARD_KEY,
        P3_WIN_SHARD_KEY,
        REPLICA_GRIDS_KEY,
        DecoupledMVBenchWindowCollate,
        FlatWindowLoader,
    )

    from training_musa_adaptor.patches.multi_modal_hetero.bridge_mimo_train import (
        register_colocated_passthrough_keys,
    )

    register_colocated_passthrough_keys(
        (
            P1_WIN_SHARD_KEY,
            P3_WIN_SHARD_KEY,
            REPLICA_GRIDS_KEY,
            DECOUPLED_BWD_INPUTS_KEY,
        )
    )

    def _replace_build_loader(original):
        @functools.wraps(original)
        def _build_window_loader(*args, **kwargs):
            collate = kwargs.get("collate_fn")
            if (
                collate is not None
                and hasattr(collate, "encoder_dp_rank")
                and hasattr(collate, "language_dp_size")
            ):
                kwargs["collate_fn"] = DecoupledMVBenchWindowCollate(
                    collate,
                    K=K,
                    language_dp_size=collate.language_dp_size,
                    encoder_dp_size=collate.encoder_dp_size,
                    planner_cfg=planner_cfg,
                )
                kwargs["micro_batch_size"] = int(kwargs["micro_batch_size"]) * K
                return FlatWindowLoader(original(*args, **kwargs))
            return original(*args, **kwargs)

        return _build_window_loader

    def _replace_window_dl(original):
        @functools.wraps(original)
        def _window_dl(*args, **kwargs):
            if (
                isinstance(kwargs.get("collate_fn"), DecoupledMVBenchWindowCollate)
                and kwargs.get("num_workers", 0) > 0
            ):
                kwargs["prefetch_factor"] = int(
                    os.environ.get("VB_V2_MVBENCH_WIN_PREFETCH", "1")
                )
            return original(*args, **kwargs)

        return _window_dl

    _apply_local_patches(
        (
            _LocalPatchSpec(
                id="vit_bubble.bridge.data.samplers.mvbench_window_loader",
                target="megatron.bridge.data.samplers:build_pretraining_data_loader",
                replace=_replace_build_loader,
                rebind_prefixes=("megatron.bridge",),
            ),
            _LocalPatchSpec(
                id="vit_bubble.bridge.data.samplers.mvbench_window_prefetch",
                target="megatron.bridge.data.samplers:DataLoader",
                replace=_replace_window_dl,
                rebind_prefixes=("megatron.bridge.data",),
            ),
        )
    )


def install_entry_runtime_patches(
    *,
    musa_cfg: MusaOpsConfig,
    packed_schedule: bool,
    executed_steps: int | None,
) -> None:
    """Install launcher pretrain config, optional B20 data hook, and step timer observer."""
    if "entry_runtime" in _INSTALLED_GROUPS:
        return
    _INSTALLED_GROUPS.add("entry_runtime")

    def _replace_pretrain(original):
        @functools.wraps(original)
        def pretrain_megatron_mimo(
            cfg, forward_step_func, build_data_iterators_fn, global_state=None
        ):
            import torch

            cfg.optimizer.params_dtype = torch.bfloat16
            cfg.optimizer.fp8_recipe = "tensorwise"
            if os.environ.get("VB_DISABLE_CHECKPOINT_SAVE", "").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            ):
                cfg.checkpoint.save = None
            cfg.checkpoint.save_rng = True
            cfg.checkpoint.async_save = False
            if packed_schedule:
                from vit_bubble.data.b20_training import run as b20_run

                return b20_run(
                    original,
                    cfg,
                    (forward_step_func, build_data_iterators_fn),
                    {"global_state": global_state},
                )
            return original(
                cfg,
                forward_step_func,
                build_data_iterators_fn,
                global_state=global_state,
            )

        return pretrain_megatron_mimo

    _apply_local_patches(
        (
            _LocalPatchSpec(
                id="vit_bubble.bridge.training.pretrain.launcher_config",
                target="megatron.bridge.training.pretrain_megatron_mimo:pretrain_megatron_mimo",
                replace=_replace_pretrain,
                rebind_prefixes=("megatron.bridge.training",),
            ),
        )
    )

    if executed_steps is not None:

        class _EntryStepTimerObserver:
            def __init__(self) -> None:
                self._old_iters: int | None = None
                self._step_num: int = 0
                self._step_begin: float | None = None
                self._tracker: Any = None
                self._active: bool = False

            def on_train_start(self, global_state: Any) -> None:
                cfg = global_state.cfg
                self._old_iters = cfg.train.train_iters
                cfg.train.train_iters = executed_steps
                self._step_num = 0
                self._active = True
                tracker = None
                if (
                    os.environ.get("VB_V2_LOG_TFLOPS", "1") != "0"
                    and os.environ.get("RANK", "0") == "0"
                ):
                    try:
                        from vit_bubble.metrics.tflops import StepTflopsTracker

                        tracker = StepTflopsTracker.from_env()
                    except Exception:
                        tracker = None
                self._tracker = tracker

            def on_before_train_step(self, optimizer: Any, global_state: Any) -> None:
                if not self._active:
                    return
                self._step_begin = time.perf_counter()
                maybe_release_cache(musa_cfg)

            def on_after_train_step(self, optimizer: Any, global_state: Any) -> None:
                if not self._active or self._step_begin is None:
                    return
                wall_s = time.perf_counter() - self._step_begin
                self._step_begin = None
                self._step_num += 1
                if self._tracker is not None:
                    try:
                        tf_rec = self._tracker.record_step(self._step_num, wall_s)
                        _emit("[vb_tflops]", json.dumps(tf_rec), flush=True)
                    except Exception:
                        pass

            def on_train_end(self, global_state: Any) -> None:
                if self._old_iters is not None:
                    global_state.cfg.train.train_iters = self._old_iters
                    self._old_iters = None
                self._active = False
                if self._tracker is not None:
                    self._tracker.close()
                    self._tracker = None

        from training_musa_adaptor.patches.multi_modal_hetero import (
            bridge_mimo_train as _bmt,
        )

        _bmt.register_colocated_train_observer(_EntryStepTimerObserver())


def maybe_release_cache(cfg: MusaOpsConfig) -> dict[str, Any] | None:
    """Release allocator cache either unconditionally or only above reserved watermark."""
    mode = cfg.step_cache_release_mode
    if mode == "off":
        return None
    acc = _acc()
    reserved = acc.memory_reserved()
    if mode == "watermark" and reserved < int(
        cfg.step_cache_release_watermark_gb * 1e9
    ):
        return {"skipped_below_watermark": True, "reserved_bytes": reserved}
    t0 = time.perf_counter()
    before = {"allocated": acc.memory_allocated(), "reserved": reserved}
    acc.empty_cache()
    after = {"allocated": acc.memory_allocated(), "reserved": acc.memory_reserved()}
    return {
        "host_seconds": time.perf_counter() - t0,
        "before_bytes": before,
        "after_bytes": after,
    }


@contextmanager
def _adaptive_vit_recompute(mimo_model: Any, total_patches: int):
    """Adaptive ViT recompute during decoupled fresh F+B (calibrated on S5000 80 GiB).

    Because decoupled backward runs in post-LLM bubbles with ~36-39 GB free VRAM (S1-S7)
    and ~27.5 GB free VRAM (S0), we safely drop ViT activation recompute for typical
    microbatches and switch cleanly to block / uniform recompute only for oversized packs:
      - ``<= 22,000`` patches: no recompute (peak <= 24.5 GB, saves ~40-65 ms/mb)
      - ``<= 32,000`` patches: block 9 layers (peak <= 24.0 GB)
      - ``> 32,000`` patches:  uniform 9 layers (peak <= 15.0 GB)
    Controlled by ``VB_V2_DECOUPLED_VIT_RC`` (``adaptive`` | ``keep`` | ``none``).
    """
    mode = os.environ.get("VB_V2_DECOUPLED_VIT_RC", "adaptive").strip().lower()
    if mode == "keep":
        yield
        return

    norc_max = int(os.environ.get("VB_V2_DECOUPLED_NORC_MAX_PATCHES", "29000"))
    blk9_max = int(os.environ.get("VB_V2_DECOUPLED_BLK9_MAX_PATCHES", "36000"))

    target: tuple[str | None, str | None, int | None]
    if mode == "none" or total_patches <= norc_max:
        target = (None, None, None)
    elif total_patches <= blk9_max:
        target = ("full", "block", 9)
    else:
        target = ("full", "uniform", 9)

    saved: list[tuple[Any, Any, Any, Any]] = []
    seen: set[int] = set()
    submodules = getattr(mimo_model, "modality_submodules", None) or {}
    for sub in submodules.values():
        if sub is None:
            continue
        for mod in sub.modules():
            cfg = getattr(mod, "config", None)
            if (
                cfg is not None
                and id(cfg) not in seen
                and hasattr(cfg, "recompute_granularity")
            ):
                seen.add(id(cfg))
                saved.append(
                    (
                        cfg,
                        cfg.recompute_granularity,
                        getattr(cfg, "recompute_method", None),
                        getattr(cfg, "recompute_num_layers", None),
                    )
                )
                cfg.recompute_granularity = target[0]
                if target[1] is not None:
                    cfg.recompute_method = target[1]
                if target[2] is not None:
                    cfg.recompute_num_layers = target[2]
    try:
        yield
    finally:
        for cfg, gran, meth, nlay in saved:
            cfg.recompute_granularity = gran
            if hasattr(cfg, "recompute_method"):
                cfg.recompute_method = meth
            if hasattr(cfg, "recompute_num_layers"):
                cfg.recompute_num_layers = nlay
