"""Explicit typed configuration for the ViT-in-PP-bubble engine and runtime hooks."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field


def _env_bool(env: Mapping[str, str], name: str, default: bool = False) -> bool:
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw.strip())


def is_musa_runtime(env: Mapping[str, str] | None = None) -> bool:
    """Return True when running on a MUSA PyTorch runtime (e.g. MTT S5000).

    Supports explicit ``VB_BACKEND=cuda`` or ``VB_BACKEND=musa`` override for
    testing and cross-backend diagnostics.
    """
    e = os.environ if env is None else env
    override = e.get("VB_BACKEND", "").strip().lower()
    if override == "cuda":
        return False
    if override == "musa":
        return True
    try:
        import torch
    except Exception:
        return False
    return hasattr(torch, "musa")


@dataclass(frozen=True)
class MusaOpsConfig:
    """Explicit opt-in switches for ViT-in-Bubble runtime hooks and memory tuning."""

    # Vision config & per-stage LLM recompute controls
    vit_grad_accum_fusion: bool = True
    vit_rc_layers: int | None = None
    stage_recompute_layers: dict[int, int] = field(default_factory=dict)
    stage_recompute_indices: dict[int, tuple[int, ...]] = field(default_factory=dict)
    stage_recompute_hidden: int | None = 5120

    # Optimizer & memory hooks
    opt_state_dtype: str = ""
    opt_foreach_scale: bool = False
    opt_state_block: int = 4096
    vit_offload_enabled: bool = True
    vit_offload_act: bool = True
    vit_offload_phase2_act: bool = True
    vit_offload_params: bool = True
    vit_offload_lead: int = 2
    vit_offload_ledger: bool = True
    vit_offload_memdir: str = ""
    free_modality_inputs_after_p1: bool = True
    step_cache_release_mode: str = "watermark"  # "off" | "always" | "watermark"
    step_cache_release_watermark_gb: float = 76.0

    # Serialized rank-0 packed GDN cache warmup (opt-in on MUSA)
    packed_gdn_warmup: bool = False

    # MIMO PP layout pp_rank propagation
    mimo_layout_patch: bool = True

    # DataLoader tuning
    dl_prefetch: int | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> MusaOpsConfig:
        """Build typed runtime hook config from environment variables."""
        e = os.environ if env is None else env
        stage_rc: dict[int, int] = {}
        for r in range(16):
            raw = e.get(f"STAGE{r}_RC_LAYERS", "").strip()
            if raw != "":
                stage_rc[r] = int(raw)

        stage_rc_indices: dict[int, tuple[int, ...]] = {}
        idx_raw = e.get("VB_V2_STAGE_RC_INDICES", "").strip()
        if idx_raw:
            for item in idx_raw.split(";"):
                item = item.strip()
                if not item:
                    continue
                st_s, lays_s = item.split(":", 1)
                lays = tuple(int(x.strip()) for x in lays_s.split(",") if x.strip())
                stage_rc_indices[int(st_s.strip())] = lays

        vit_rc_raw = e.get("VIT_RC_LAYERS", "").strip()
        hidden_raw = e.get("STAGERC_HIDDEN", "5120").strip()
        pf_raw = e.get("DL_PREFETCH", "").strip()

        cache_mode = e.get("VB_V2_CACHE_RELEASE_MODE", "").strip().lower()
        if not cache_mode:
            cache_mode = (
                "always"
                if _env_bool(e, "BD_STEP_CACHE_RELEASE", False)
                else "watermark"
            )

        opt_dtype = e.get("OPT_STATE_DTYPE", "").strip()

        return cls(
            vit_grad_accum_fusion=_env_bool(e, "VIT_GAF", True),
            vit_rc_layers=int(vit_rc_raw) if vit_rc_raw else None,
            stage_recompute_layers=stage_rc,
            stage_recompute_indices=stage_rc_indices,
            stage_recompute_hidden=int(hidden_raw) if hidden_raw else None,
            opt_state_dtype=opt_dtype,
            opt_foreach_scale=_env_bool(e, "OPT_FOREACH_SCALE", opt_dtype == "fp16"),
            opt_state_block=_env_int(e, "OPT_STATE_BLOCK", 4096),
            vit_offload_enabled=_env_bool(e, "VB_V2_OFFLOAD", True),
            vit_offload_act=_env_bool(e, "VB_V2_OFFLOAD_ACT", True),
            vit_offload_phase2_act=_env_bool(e, "VB_V2_OFFLOAD_P2_ACT", True),
            vit_offload_params=_env_bool(e, "VB_V2_OFFLOAD_PARAMS", True),
            vit_offload_lead=_env_int(e, "VB_V2_OFFLOAD_LEAD", 2),
            vit_offload_ledger=_env_bool(e, "VITOFF_LEDGER", True),
            vit_offload_memdir=e.get("VITOFF_MEMDIR", ""),
            free_modality_inputs_after_p1=_env_bool(e, "VB_V2_FREE_INPUTS", True),
            step_cache_release_mode=cache_mode,
            step_cache_release_watermark_gb=float(
                e.get("VB_V2_CACHE_WATERMARK_GB", "76.0")
            ),
            packed_gdn_warmup=_env_bool(e, "VB_PACKED_GDN_WARMUP", False),
            mimo_layout_patch=_env_bool(e, "VB_V2_MIMO_LAYOUT", True),
            dl_prefetch=int(pf_raw) if pf_raw else None,
        )


@dataclass(frozen=True)
class EngineConfig:
    """Configuration for the online ViT-in-PP-bubble schedule engine."""

    mode: str = "own"  # "off" | "own"
    sync_mode: str = "device"  # "device" | "stream"
    dataset_kind: str = "dcvlm_b20"  # "dcvlm_b20" | "mvbench"
    planner_mode: str = "decoupled_winplan"  # "decoupled_winplan" | "no_bubble"

    # Performance vs diagnostic toggles
    global_fetch_barrier: str = "first_step"  # "always" | "first_step" | "never"
    global_encode_barrier: str = "first_step"  # "always" | "first_step" | "never"
    record_memory: bool = True
    record_vb_time: bool = False

    # Execution bounds
    executed_steps: int | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> EngineConfig:
        """Build typed engine config from environment variables."""
        e = os.environ if env is None else env
        iters_raw = e.get("BD_ITERS", "").strip()

        dataset_kind = (
            "dcvlm_b20" if _env_bool(e, "DCVLM_B20_SCHEDULE", False) else "mvbench"
        )
        planner_mode = (
            e.get("VB_V2_PLANNER", "decoupled_winplan").strip() or "decoupled_winplan"
        )

        return cls(
            mode=e.get("VB_MODE", "own"),
            sync_mode=e.get("VB_SYNC", "device"),
            dataset_kind=dataset_kind,
            planner_mode=planner_mode,
            global_fetch_barrier=e.get("VB_V2_FETCH_BARRIER", "first_step"),
            global_encode_barrier=e.get("VB_V2_ENCODE_BARRIER", "first_step"),
            record_memory=_env_bool(e, "BD_RECORD_MEMORY", True),
            record_vb_time=_env_bool(e, "VB_TIME", False),
            executed_steps=int(iters_raw) if iters_raw else None,
        )
