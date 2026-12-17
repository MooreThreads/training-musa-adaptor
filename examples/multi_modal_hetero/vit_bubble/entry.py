"""Unified single-file entrypoint for vit_bubble v2 (no 19-file runpy chain).

Installs:
  1. Verified TileLang / L2 / Core optimizer policies (``install_kernel_policies``)
  2. Unified ``BubbleScheduleEngine`` (single-layer hook on ``colocated_schedule`` & ``P2PCommunicator``)
  3. Schedule wrappers (``free_modality_inputs_after_p1``, optional ``dl_prefetch`` / ``phase_timer``)
  4. Model, attention, RoPE, and FP16 optimizer patches (``install_model_and_optimizer_patches``)
  5. Dataset plumbing (DCVLM B20 packed or MVBench OwnerCollate) & bounded step timing
  6. Invokes ``finetune_qwen35_vl.py`` directly.
"""

from __future__ import annotations

import json
import logging
import os
import runpy
import sys
from pathlib import Path


def _compute_pp_node_logical_rank(
    *,
    tp: int,
    pp: int,
    node: int,
    local: int,
    nloc: int,
    world: int,
) -> int:
    """Map physical ``(node, local)`` GPU to logical dp-outermost ``[tp, pp, dp]`` rank.

    Supports both ``pp == nnodes`` (e.g. PP=2, EP=8 on 2x8 nodes) and multi-stage-per-node
    geometries where ``pp`` is a multiple of ``nnodes`` (e.g. PP=4, EP=4 or PP=8, EP=2 on 2x8
    nodes). Within each node, GPUs are partitioned into ``stages_per_node = pp // nnodes``
    contiguous stage blocks of ``dp_per_stage = nloc // stages_per_node`` ranks so EP stays
    100% intra-node for DeepEP and adjacent PP hops stay intra-node whenever possible.
    """
    if world % nloc != 0:
        raise ValueError(
            f"MIMO_RANKMAP=pp_node invalid geometry: world={world} nloc={nloc}"
        )
    nnodes = world // nloc
    if pp % nnodes != 0:
        raise ValueError(
            f"MIMO_RANKMAP=pp_node requires pp % nnodes == 0, got pp={pp} nnodes={nnodes} world={world}"
        )
    stages_per_node = pp // nnodes
    if nloc % (stages_per_node * tp) != 0:
        raise ValueError(
            f"MIMO_RANKMAP=pp_node invalid geometry: nloc={nloc} stages_per_node={stages_per_node} tp={tp}"
        )
    ranks_per_stage = nloc // stages_per_node
    local_stage = local // ranks_per_stage
    in_stage = local % ranks_per_stage
    stage = node * stages_per_node + local_stage
    dp_idx = in_stage // tp
    tp_idx = in_stage % tp
    return tp_idx + tp * (stage + pp * dp_idx)


def _apply_mimo_rankmap() -> None:
    """Optional pre-init rank remapping for colocated MoE + PP (e.g. PP=2 EP=8, PP=4 EP=4)."""
    if os.environ.get("MIMO_RANKMAP") != "pp_node":
        return
    import socket

    tp, pp = int(os.environ["TP"]), int(os.environ["PP"])
    node, local = int(os.environ["GROUP_RANK"]), int(os.environ["LOCAL_RANK"])
    nloc, world = int(os.environ["LOCAL_WORLD_SIZE"]), int(os.environ["WORLD_SIZE"])
    old_rank = int(os.environ["RANK"])
    new_rank = _compute_pp_node_logical_rank(
        tp=tp, pp=pp, node=node, local=local, nloc=nloc, world=world
    )
    os.environ["RANK"] = str(new_rank)
    print(
        "[rankmap_actual]",
        json.dumps(
            {
                "host": socket.gethostname(),
                "node": node,
                "local": local,
                "torchrun_rank": old_rank,
                "logical_rank": new_rank,
            }
        ),
        flush=True,
    )


def _install_mvbench_decoupled_window_collate(planner_cfg: object, K: int) -> None:
    """Install ``DecoupledMVBenchWindowCollate`` + ``FlatWindowLoader`` via vit_bubble launcher hooks."""
    from vit_bubble.musa_ops.patches import install_mvbench_window_patches

    install_mvbench_window_patches(planner_cfg, K)


def _resolve_train_script(vit_bubble_root: Path) -> Path:
    """Locate ``finetune_qwen35_vl.py`` across wheel installs and source checkouts."""
    explicit = os.environ.get("VB_TRAIN_SCRIPT", "").strip()
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(
                f"VB_TRAIN_SCRIPT does not point to an existing file: {p}"
            )
        return p

    candidates: list[Path] = [
        vit_bubble_root.parent / "qwen35/finetune_qwen35_vl.py",
        vit_bubble_root.parent / "finetune_qwen35_vl.py",
        Path.cwd() / "examples/multi_modal_hetero/qwen35/finetune_qwen35_vl.py",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        "Could not locate finetune_qwen35_vl.py (checked: "
        f"{searched}). When running from an installed wheel outside a repo "
        "checkout, set VB_TRAIN_SCRIPT=/path/to/finetune_qwen35_vl.py."
    )


def _parse_float_tuple(raw: str) -> tuple[float, ...] | None:
    raw = raw.strip()
    if not raw:
        return None
    return tuple(float(x.strip()) for x in raw.split(",") if x.strip())


def _build_decoupled_planner(eng_cfg: object, min_b_hook: int | None):
    """Instantiate ``DecoupledWinPlanPlanner`` from environment knobs."""
    from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule.planner import (
        DEFAULT_BWD_MS_PER_KPATCH,
        DEFAULT_COUPLED_BWD_MS_PER_KPATCH,
        DEFAULT_FWD_MS_PER_KPATCH,
        DecoupledPlannerConfig,
        DecoupledWinPlanPlanner,
    )

    stages = int(os.environ.get("VB_V2_STAGES", "8"))
    mbs = int(os.environ.get("VB_V2_MICROBATCHES", "32"))
    s0_max_raw = os.environ.get("VB_V2_S0_MAX_AW0_MBS", "").strip()
    late_bwd_raw = os.environ.get("VB_V2_LATE_BWD_CAP_MS", "").strip()
    cfg = DecoupledPlannerConfig(
        stages=stages,
        microbatches=mbs,
        phase1_winplan=os.environ.get("VB_V2_P1_WINPLAN", "1") == "1",
        phase3_winplan=os.environ.get("VB_V2_P3_WINPLAN", "1") == "1",
        hybrid_coupled_p2=os.environ.get("VB_V2_HYBRID_COUPLED_P2", "1") == "1",
        p3_tail_count=int(os.environ.get("VB_V2_P3_TAIL_COUNT", "1")),
        min_b_hook=(stages - 1) if min_b_hook is None else min_b_hook,
        balance_mode=os.environ.get("VB_V2_BALANCE_MODE", "patches").strip()
        or "patches",
        fwd_ms_per_kpatch=float(
            os.environ.get("VB_V2_FWD_MS_PER_KPATCH", str(DEFAULT_FWD_MS_PER_KPATCH))
        ),
        coupled_bwd_ms_per_kpatch=float(
            os.environ.get(
                "VB_V2_COUPLED_BWD_MS_PER_KPATCH",
                str(DEFAULT_COUPLED_BWD_MS_PER_KPATCH),
            )
        ),
        bwd_ms_per_kpatch=float(
            os.environ.get("VB_V2_BWD_MS_PER_KPATCH", str(DEFAULT_BWD_MS_PER_KPATCH))
        ),
        pre_cap_ms=_parse_float_tuple(os.environ.get("VB_V2_PRE_CAP_MS", "")),
        aw0_cap_ms=_parse_float_tuple(os.environ.get("VB_V2_AW0_CAP_MS", "")),
        bwd_cap_ms=_parse_float_tuple(os.environ.get("VB_V2_BWD_CAP_MS", "")),
        late_bwd_cap_ms=float(late_bwd_raw) if late_bwd_raw else None,
        s0_max_aw0_mbs=int(s0_max_raw) if s0_max_raw else None,
        enable_s0_d0=os.environ.get("VB_V2_ENABLE_S0_D0", "0") == "1",
        enable_remote_bd=os.environ.get("VB_V2_ENABLE_REMOTE_BD", "0") == "1",
        cd_hook_cap_ms_s0=float(os.environ.get("VB_V2_CD_HOOK_CAP_S0_MS", "160.0")),
        cd_hook_cap_ms_remote=float(
            os.environ.get("VB_V2_CD_HOOK_CAP_REMOTE_MS", "150.0")
        ),
        cd_chunk_ms_per_kpatch=float(
            os.environ.get("VB_V2_CD_CHUNK_MS_PER_KPATCH", "24.5")
        ),
        remote_cd_min_hook=int(os.environ.get("VB_V2_REMOTE_CD_MIN_HOOK", "1")),
        s1_cd_min_hook=int(os.environ.get("VB_V2_S1_CD_MIN_HOOK", "2")),
        owner_b_knapsack=os.environ.get("VB_V2_OWNER_B_KNAPSACK", "1") == "1",
        norc_max_patches=int(
            os.environ.get("VB_V2_DECOUPLED_NORC_MAX_PATCHES", "29000")
        ),
        s7_norc_max_patches=int(os.environ.get("VB_V2_S7_NORC_MAX_PATCHES", "25000")),
        allow_p1_spill=os.environ.get("VB_V2_ALLOW_P1_SPILL", "1") == "1",
        force_winplan_sharding=os.environ.get("VB_V2_FORCE_WINPLAN", "0") == "1",
        no_bubble=(
            os.environ.get("VB_V2_PLANNER", "decoupled_winplan").strip() == "no_bubble"
        ),
    )
    return DecoupledWinPlanPlanner(cfg)


def main() -> None:
    from training_musa_adaptor.integrations import multi_modal_hetero

    multi_modal_hetero.enable()
    """Install v2 MUSA patches + unified BubbleScheduleEngine and launch training."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    _apply_mimo_rankmap()

    vit_bubble_root = Path(__file__).resolve().parent
    examples_pkg_root = str(vit_bubble_root.parent)
    if examples_pkg_root not in sys.path:
        sys.path.insert(0, examples_pkg_root)

    from vit_bubble.config import EngineConfig, MusaOpsConfig, is_musa_runtime

    if is_musa_runtime() and os.environ.get("BD_PRIVATE_TILELANG_CACHE_DIR"):
        if (
            os.environ.get("TILELANG_CACHE_DIR")
            != os.environ["BD_PRIVATE_TILELANG_CACHE_DIR"]
        ):
            raise RuntimeError("Environment setup replaced the private TileLang cache.")
    from vit_bubble.musa_ops.patches import (
        _adaptive_vit_recompute,
        install_entry_runtime_patches,
        install_kernel_policies,
        install_model_and_optimizer_patches,
        install_schedule_wrappers,
        uninstall_vit_bubble_ops,
    )

    from training_musa_adaptor.integrations import multi_modal_hetero as _tm_reg
    from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule import (
        BubbleEncoderOffload,
        BubbleEngineConfig,
        BubbleScheduleEngine,
        EncoderOffloadConfig,
    )

    musa_cfg = MusaOpsConfig.from_env()
    eng_cfg = EngineConfig.from_env()
    packed_schedule = eng_cfg.dataset_kind == "dcvlm_b20"

    # 1. Kernel policies & GDN startup compilation
    install_kernel_policies(musa_cfg, packed_schedule=packed_schedule)

    # 2. Native MCore DecoupledWinPlanPlanner + BubbleScheduleEngine + BubbleEncoderOffload
    min_b_hook_raw = os.environ.get("VB_V2_MIN_B_HOOK", "").strip()
    min_b_hook = int(min_b_hook_raw) if min_b_hook_raw else None

    if eng_cfg.mode != "own":
        planner = None
        _tm_reg.set_colocated_bubble_engine(None)
    else:
        planner = _build_decoupled_planner(eng_cfg, min_b_hook)
        offloader = None
        if musa_cfg.vit_offload_enabled:
            offloader = BubbleEncoderOffload(
                EncoderOffloadConfig(
                    offload_activations=musa_cfg.vit_offload_act,
                    offload_phase2_activations=musa_cfg.vit_offload_phase2_act,
                    offload_params=musa_cfg.vit_offload_params,
                    restore_lead=musa_cfg.vit_offload_lead,
                    record_memory_stats=musa_cfg.vit_offload_ledger,
                )
            )
        async_decoder = None
        if os.environ.get("DCVLM_B20_ASYNC_DECODE", "0") == "1" or (
            eng_cfg.dataset_kind == "dcvlm_b20"
            and eng_cfg.planner_mode in ("decoupled_winplan", "no_bubble")
        ):
            from vit_bubble.schedule.data_pipeline import AsyncB20ImagePrefetcher

            default_workers = (
                "4" if eng_cfg.planner_mode == "decoupled_winplan" else "2"
            )
            async_decoder = AsyncB20ImagePrefetcher(
                tar_root=os.environ.get("DCVLM_TAR_ROOT", "/ipfs/datasets/dcvlm"),
                processor_path=os.environ.get("HF_PROC"),
                max_workers=int(
                    os.environ.get("DCVLM_B20_ASYNC_WORKERS", default_workers)
                ),
            )
        mcore_eng_cfg = BubbleEngineConfig(
            planner_config=planner.cfg,
            max_p1_win_patches=int(os.environ.get("VB_V2_P1_WIN_MAX_PATCHES", "60000")),
            max_p3_win_patches=int(os.environ.get("VB_V2_P3_WIN_MAX_PATCHES", "24000")),
            async_b_send=os.environ.get("VB_V2_ASYNC_B_SEND", "1") == "1",
            sync_mode="stream" if eng_cfg.sync_mode == "stream" else "blocking",
            global_fetch_barrier=eng_cfg.global_fetch_barrier,
            global_encode_barrier=eng_cfg.global_encode_barrier,
            record_timing=eng_cfg.record_vb_time,
        )
        engine = BubbleScheduleEngine(
            mcore_eng_cfg,
            planner,
            offloader=offloader,
            async_decoder=async_decoder,
            encode_context=_adaptive_vit_recompute,
        )
        _tm_reg.set_colocated_bubble_engine(engine)

    # 3. Schedule wrappers (free_modality_inputs + optional dl_prefetch) — MUST follow engine.install()
    install_schedule_wrappers(musa_cfg)

    # 4. Model, attention, RoPE, and optimizer patches
    install_model_and_optimizer_patches(musa_cfg)

    # 5. Non-packed dataset collate (DecoupledMVBenchWindowCollate)
    if not packed_schedule and eng_cfg.mode == "own" and planner is not None:
        _install_mvbench_decoupled_window_collate(planner.cfg, planner.m)

    # 6. Pretrain BF16 optimizer config + DCVLM B20 data hook + bounded timing loop (Engine-managed)
    install_entry_runtime_patches(
        musa_cfg=musa_cfg,
        packed_schedule=packed_schedule,
        executed_steps=eng_cfg.executed_steps,
    )

    # 7. Run finetune_qwen35_vl.py directly (or trace wrapper if TRACE_ON=1)
    script = str(_resolve_train_script(vit_bubble_root))
    try:
        if os.environ.get("TRACE_ON") == "1":
            os.environ.setdefault("TRACE_ARM", "mimo")
            os.environ.setdefault("TAG", os.environ.get("RUN_NAME", "mmh_trace"))
            os.environ["TRACE_ORIG_ENTRY"] = script
            sys.argv[0] = script
            runpy.run_path(
                str(vit_bubble_root / "scripts/entry_trace.py"), run_name="__main__"
            )
        else:
            sys.argv[0] = script
            runpy.run_path(script, run_name="__main__")
    finally:
        uninstall_vit_bubble_ops()


if __name__ == "__main__":
    main()
