"""Pure-CPU unit tests for the online ViT-in-PP-bubble scheduler, offload v2, and presets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule.ir import (
    BackwardPlacement,
    GradDelivery,
    MicrobatchSpec,
    StepSchedule,
    validate_schedule,
)
from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule.planner import (
    DecoupledPlannerConfig,
    DecoupledWinPlanPlanner,
)
from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule.transport import (
    ChunkLedger,
)

_EXAMPLES_MMH_DIR = str(
    Path(__file__).resolve().parents[2] / "examples/multi_modal_hetero"
)
if _EXAMPLES_MMH_DIR not in sys.path:
    sys.path.insert(0, _EXAMPLES_MMH_DIR)

from vit_bubble.config import EngineConfig, MusaOpsConfig  # noqa: E402


def test_validator_rejects_invalid_schedules():
    """Negative contract checks: causality violations, duplicate hooks, invalid carriers."""
    # 1. Early gradient carrier precedes B(mb, 0) completion (carrier < mb + P)
    bad_specs = [
        MicrobatchSpec(
            mb=j,
            owner=j % 4,
            grad_delivery=GradDelivery("local" if j % 4 == 0 else "p3"),
        )
        for j in range(8)
    ]
    bad_specs[1] = MicrobatchSpec(
        mb=1,
        owner=1,
        grad_delivery=GradDelivery("fwd_relay", carrier=4),  # needs >= 1+4 = 5!
        chunk_placements=(BackwardPlacement(0, "owner_b", 0),),
    )
    with pytest.raises(ValueError, match="fwd_relay carrier"):
        validate_schedule(
            StepSchedule(stages=4, microbatches=8, specs=tuple(bad_specs))
        )

    # 2. Embedding carrier arrives too late (k > mb - P)
    bad_specs2 = [
        MicrobatchSpec(
            mb=j,
            owner=j % 4,
            grad_delivery=GradDelivery("local" if j % 4 == 0 else "p3"),
        )
        for j in range(8)
    ]
    bad_specs2[5] = MicrobatchSpec(
        mb=5,
        owner=1,
        forward_slot="aw0",
        emb_carrier=2,  # needs <= 5-4 = 1!
        grad_delivery=GradDelivery("p3"),
    )
    with pytest.raises(ValueError, match="emb_carrier"):
        validate_schedule(
            StepSchedule(stages=4, microbatches=8, specs=tuple(bad_specs2))
        )

    # 3. Duplicate cd_hook on same stage
    bad_specs3 = [
        MicrobatchSpec(mb=j, owner=0, grad_delivery=GradDelivery("local"))
        for j in range(8)
    ]
    bad_specs3[0] = MicrobatchSpec(
        mb=0,
        owner=0,
        grad_delivery=GradDelivery("local"),
        chunks=2,
        chunk_placements=(
            BackwardPlacement(0, "cd_hook", 0),
            BackwardPlacement(1, "cd_hook", 0),
        ),
    )
    with pytest.raises(ValueError, match="occupied more than once"):
        validate_schedule(
            StepSchedule(stages=4, microbatches=8, specs=tuple(bad_specs3))
        )


def test_chunk_ledger_exact_once_and_config_defaults():
    ledger = ChunkLedger(2)
    with pytest.raises(RuntimeError):
        ledger.complete(0)  # before receive
    ledger.receive()
    with pytest.raises(RuntimeError):
        ledger.receive()  # duplicate receive
    ledger.complete(0)
    assert ledger.remaining() == [1]
    with pytest.raises(RuntimeError):
        ledger.finish()
    ledger.complete(1)
    ledger.finish()

    # Perf defaults (backend-aware: packed_gdn_warmup defaults True on MUSA, False on CUDA)

    mcfg = MusaOpsConfig.from_env({})
    assert mcfg.vit_offload_enabled is True
    # Under TMA 3.0.0, packed_gdn_warmup is opt-in via VB_PACKED_GDN_WARMUP=1.
    assert mcfg.packed_gdn_warmup is False
    assert (
        MusaOpsConfig.from_env({"VB_PACKED_GDN_WARMUP": "1"}).packed_gdn_warmup is True
    )
    mcfg_rc = MusaOpsConfig.from_env({"VB_V2_STAGE_RC_INDICES": "5:1,2,3,5"})
    assert mcfg_rc.stage_recompute_indices == {5: (1, 2, 3, 5)}
    ecfg = EngineConfig.from_env({})
    assert ecfg.global_fetch_barrier == "first_step"


def test_offload_v2_schedule_order_and_triggers():
    """BubbleVitOffload derives backward order and restore trigger index from DecoupledWinPlanPlanner schedules."""
    from training_musa_adaptor.integrations.multi_modal_hetero.encoder_offload import (
        BubbleEncoderOffload,
        EncoderOffloadConfig,
    )

    planner = DecoupledWinPlanPlanner(
        DecoupledPlannerConfig(
            stages=8,
            microbatches=64,
            min_b_hook=1,
            p3_tail_count=1,
            allow_p1_spill=True,
        )
    )
    grids = [tuple((1, 44, 44) for _ in range(10)) for _ in range(64)]
    for st in range(8):
        sched = planner.build_schedule(stage=st, grids_by_mb=grids)
        validate_schedule(sched)
        off = BubbleEncoderOffload(
            EncoderOffloadConfig(
                offload_activations=True,
                offload_phase2_activations=True,
                offload_params=True,
                restore_lead=2,
            )
        )
        off.active = True
        off.configure_step_schedule(sched, st)
        if st == 7:
            assert off.restore_trigger_bwd is None
        else:
            assert off.restore_trigger_bwd is not None
            assert 1 <= off.restore_trigger_bwd <= 64


def test_winplan_partition_and_row_conservation():
    """WinPlan shards both atomic images (DCVLM) and multi-frame videos (MVBench) with exact row conservation."""
    from training_musa_adaptor.integrations.multi_modal_hetero.colocated_winplan import (
        plan_window_subset,
    )

    # Case 1: DCVLM-style mixed image packs across mb 0..7 with one empty mb
    dcvlm_grids = [
        ((1, 20, 20), (1, 40, 40), (1, 30, 30)),
        ((1, 50, 50),),
        (),  # empty text-only mb
        ((1, 24, 32), (1, 16, 16), (1, 24, 24), (1, 28, 28)),
        ((1, 36, 36), (1, 20, 24)),
        ((1, 18, 24), (1, 44, 36)),
        ((1, 32, 32),),
        ((1, 28, 36), (1, 22, 22)),
    ]
    wp = plan_window_subset(
        dcvlm_grids, [0, 1, 3, 4, 5, 6, 7], 8, balance_mode="patches"
    )
    assert sum(wp.slot_rows) == wp.total_rows
    assert sum(wp.mb_rows) == wp.total_rows
    mb_offs = wp.mb_row_offsets()
    assert mb_offs[7][1] == wp.total_rows
    assert wp.slot_row_offsets()[-1][1] == wp.total_rows
    # Every original image appears in exact order across concatenated slot segments
    reconstructed = [
        (seg.mb, seg.entry_idx, seg.t_lo, seg.t_hi, seg.h, seg.w)
        for slot in wp.slot_segments
        for seg in slot
    ]
    expected = [
        (mb, idx, 0, t, h, w)
        for mb in [0, 1, 3, 4, 5, 6, 7]
        for idx, (t, h, w) in enumerate(dcvlm_grids[mb])
    ]
    assert reconstructed == expected

    # Case 2: MVBench-style dense 48-frame videos (t=24, h=30, w=40) across 8 mbs -> perfect 1.000 balance!
    mv_grids = [((24, 30, 40),) for _ in range(8)]
    wp_mv = plan_window_subset(mv_grids, list(range(8)), 8, balance_mode="patches")
    assert all(r == 24 * 30 * 40 // 4 for r in wp_mv.slot_rows)
    assert max(wp_mv.slot_patches) == 24 * 30 * 40
    # 2 trailing MVBench videos sharded across 8 stages -> each stage gets 6 temporal units (7,200 patches = 1,800 rows)!
    wp_p3 = plan_window_subset(mv_grids, [6, 7], 8, balance_mode="patches")
    assert wp_p3.slot_rows == (1800,) * 8
    assert sum(wp_p3.slot_rows) == 2 * 7200


def test_decoupled_winplan_dcvlm_mvbench_and_skew_schedules():
    """DecoupledWinPlanPlanner produces identical, validated schedules across all 8 stages for DCVLM, MVBench, and skew."""
    from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule.planner import (
        DecoupledPlannerConfig,
        DecoupledWinPlanPlanner,
    )
    from training_musa_adaptor.integrations.multi_modal_hetero.encoder_offload import (
        BubbleEncoderOffload,
        EncoderOffloadConfig,
    )

    planner = DecoupledWinPlanPlanner(
        DecoupledPlannerConfig(stages=8, microbatches=32, p3_tail_count=2, min_b_hook=6)
    )

    # 1. DCVLM-like variable packs with empty mb
    dcvlm_grids = [
        (
            ()
            if j in (4, 19)
            else tuple((1, 24 + 4 * ((j + k) % 5), 28) for k in range(3 + (j % 4)))
        )
        for j in range(32)
    ]
    scheds = [
        planner.build_schedule(stage=s, grids_by_mb=dcvlm_grids) for s in range(8)
    ]
    for sched in scheds:
        validate_schedule(sched)
        assert sched == scheds[0]
    s0 = scheds[0]
    assert s0.phase1_winplan is not None
    assert s0.phase3_winplan is not None
    assert 31 in s0.p3_winplan_mbs and len(s0.p3_winplan_mbs) >= 2
    # Hybrid mode couples eligible Phase-2 mbs while keeping Phase-1/3 decoupled & balanced!
    assert any(
        not sp.is_decoupled_bwd for sp in s0.specs if not sp.empty and sp.mb >= 8
    )
    assert any(sp.is_decoupled_bwd for sp in s0.specs if not sp.empty and sp.mb < 8)
    # Offload v2 must schedule restore on every stage participating in phase3_winplan
    for st in range(8):
        off = BubbleEncoderOffload(
            EncoderOffloadConfig(
                offload_activations=False, offload_params=True, restore_lead=2
            )
        )
        off.active = True
        off.configure_step_schedule(s0, st)
        if st < 7 and s0.phase3_winplan.slot_rows[st] > 0:
            assert off.restore_trigger_bwd is not None

    # Pure-decoupled mode (hybrid_coupled_p2=False) places all Phase-2 forwards in aw0 with zero pre!
    pure_planner = DecoupledWinPlanPlanner(
        DecoupledPlannerConfig(
            stages=8,
            microbatches=32,
            p3_tail_count=2,
            min_b_hook=7,
            hybrid_coupled_p2=False,
        )
    )
    pure_s0 = pure_planner.build_schedule(stage=0, grids_by_mb=dcvlm_grids)
    validate_schedule(pure_s0)
    assert all(len(pure_s0.pre_mbs(st)) == 0 for st in range(8))
    assert any(
        sp.owner != sp.effective_bwd_owner for sp in pure_s0.specs if not sp.empty
    )

    # 2. MVBench uniform heavy videos: 32 x (24, 30, 40)
    mv_grids = [((24, 30, 40),) for _ in range(32)]
    mv_sched = planner.build_schedule(stage=0, grids_by_mb=mv_grids)
    validate_schedule(mv_sched)
    # Uniform Phase-1 videos auto-select coupled whole-mb Phase 1 (zero skew -> saves recompute!),
    # while Phase-3 winplan splits the trailing videos equally across all 8 stages!
    assert mv_sched.phase1_winplan is None
    assert mv_sched.phase3_winplan is not None
    assert max(mv_sched.phase3_winplan.slot_rows) == min(
        mv_sched.phase3_winplan.slot_rows
    )
    # Trace-calibrated non-overflowing ob_win caps (20.8 ms/kp coupled bwd vs [500..3460] ms)
    # place 19 heavy 28.8kp videos cleanly inside owner_b with zero S0 cooldown spin, sharding
    # the remaining 13 equally across all 8 stages!
    assert len(mv_sched.p3_winplan_mbs) <= 14

    # 2b. Skewed MVBench (variable video lengths in Phase 1) -> auto-activates Phase-1 WinPlan!
    mv_skew_grids = [((12 + 4 * (j % 4), 30, 40),) for j in range(32)]
    mv_skew_sched = planner.build_schedule(stage=0, grids_by_mb=mv_skew_grids)
    validate_schedule(mv_skew_sched)
    assert mv_skew_sched.phase1_winplan is not None
    assert mv_skew_sched.phase3_winplan is not None

    # 3. Extreme skew: 8 empty + 8 heavy video + 16 light images
    skew_grids = (
        [() for _ in range(8)]
        + [((24, 30, 40),) for _ in range(8)]
        + [((1, 20, 20),) for _ in range(16)]
    )
    skew_sched = planner.build_schedule(stage=0, grids_by_mb=skew_grids)
    validate_schedule(skew_sched)
    assert skew_sched.phase1_winplan is None  # all mb 0..7 are empty
    assert skew_sched.phase3_winplan is not None


def test_decoupled_ir_rejects_bad_winplan_conservation():
    """validate_schedule rejects corrupted WindowShardPlan row totals or non-P3 mbs."""
    from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule.planner import (
        DecoupledPlannerConfig,
        DecoupledWinPlanPlanner,
    )
    from training_musa_adaptor.integrations.multi_modal_hetero.colocated_winplan import (
        WindowShardPlan,
    )

    planner = DecoupledWinPlanPlanner(
        DecoupledPlannerConfig(stages=8, microbatches=32, p3_tail_count=1)
    )
    # Use skewed Phase-1 grids so phase1_winplan is active!
    grids = [((1, 16 + 4 * (j % 4), 24),) * 4 for j in range(32)]
    sched = planner.build_schedule(stage=0, grids_by_mb=grids)
    wp1 = sched.phase1_winplan
    bad_wp = WindowShardPlan(
        mbs=wp1.mbs,
        stages=8,
        slot_segments=wp1.slot_segments,
        slot_rows=(999,) + wp1.slot_rows[1:],
        mb_rows=wp1.mb_rows,
        slot_patches=wp1.slot_patches,
        slot_weights=wp1.slot_weights,
        total_rows=wp1.total_rows,
    )
    bad_sched = StepSchedule(
        stages=sched.stages,
        microbatches=sched.microbatches,
        specs=sched.specs,
        phase1_winplan=bad_wp,
        phase3_winplan=sched.phase3_winplan,
    )
    with pytest.raises(ValueError, match="row conservation"):
        validate_schedule(bad_sched)

    # Also test adaptive ViT recompute context restores original config cleanly
    import types

    from vit_bubble.musa_ops.patches import _adaptive_vit_recompute

    cfg_obj = types.SimpleNamespace(
        recompute_granularity="full", recompute_method="uniform", recompute_num_layers=9
    )
    sub_mod = types.SimpleNamespace(
        modules=lambda: [types.SimpleNamespace(config=cfg_obj)]
    )
    fake_model = types.SimpleNamespace(modality_submodules={"images": sub_mod})

    with _adaptive_vit_recompute(fake_model, 18000):
        assert cfg_obj.recompute_granularity is None
    assert (
        cfg_obj.recompute_granularity,
        cfg_obj.recompute_method,
        cfg_obj.recompute_num_layers,
    ) == (
        "full",
        "uniform",
        9,
    )

    with _adaptive_vit_recompute(fake_model, 32000):
        assert (
            cfg_obj.recompute_granularity,
            cfg_obj.recompute_method,
            cfg_obj.recompute_num_layers,
        ) == (
            "full",
            "block",
            9,
        )
    assert (
        cfg_obj.recompute_granularity,
        cfg_obj.recompute_method,
        cfg_obj.recompute_num_layers,
    ) == (
        "full",
        "uniform",
        9,
    )

    with _adaptive_vit_recompute(fake_model, 38000):
        assert (
            cfg_obj.recompute_granularity,
            cfg_obj.recompute_method,
            cfg_obj.recompute_num_layers,
        ) == (
            "full",
            "uniform",
            9,
        )
    assert (
        cfg_obj.recompute_granularity,
        cfg_obj.recompute_method,
        cfg_obj.recompute_num_layers,
    ) == (
        "full",
        "uniform",
        9,
    )

    # Deadlock safety check: validate_schedule MUST reject b_hook < P - bwd_owner (e.g., S1 at hook 6 on P=8)
    bad_specs = list(sched.specs)
    bad_specs[25] = MicrobatchSpec(
        mb=25,
        owner=0,
        bwd_owner=1,
        decoupled=True,
        forward_slot="aw0",
        emb_carrier=None,
        grad_delivery=GradDelivery("b_hook", b_hook=6),
        chunks=1,
        chunk_placements=(BackwardPlacement(0, "owner_b", 6),),
    )
    deadlock_sched = StepSchedule(
        stages=8,
        microbatches=32,
        specs=tuple(bad_specs),
        phase1_winplan=sched.phase1_winplan,
        phase3_winplan=sched.phase3_winplan,
    )
    with pytest.raises(ValueError, match="deadlock"):
        validate_schedule(deadlock_sched)


def test_qwen35_35b_pp2_schedules_ownership_and_presets(monkeypatch, tmp_path):
    """Verify PP=2 EP=8 (m=16, ldp=8, edp=16) schedules across uniform, 4x skew, and DCVLM B20."""
    from vit_bubble.scripts import prepare_run

    cfg = DecoupledPlannerConfig(
        stages=2,
        microbatches=16,
        pre_cap_ms=(0.0, 260.0),
        aw0_cap_ms=(300.0, 0.0),
        bwd_cap_ms=(0.0, 620.0),
        p3_tail_count=1,
        min_b_hook=1,
    )
    planner = DecoupledWinPlanPlanner(cfg)

    uniform_grids = [((24, 30, 40),) for _ in range(16)]
    s_uni = planner.build_schedule(stage=0, grids_by_mb=uniform_grids)
    validate_schedule(s_uni)
    assert s_uni.phase1_winplan is None
    assert len(s_uni.aw0_mbs(0)) == 1
    assert len(s_uni.pre_mbs(1)) == 1
    assert len(s_uni.p3_compute_mbs(0)) == 7 and len(s_uni.p3_compute_mbs(1)) == 7
    assert s_uni.phase3_winplan is not None and s_uni.phase3_winplan.slot_rows == (
        3600,
        3600,
    )

    skew_grids = [((24 if j % 2 == 0 else 6, 30, 40),) for j in range(16)]
    s_skew = planner.build_schedule(stage=0, grids_by_mb=skew_grids)
    validate_schedule(s_skew)
    assert s_skew.phase3_winplan is not None
    assert (
        abs(s_skew.phase3_winplan.slot_rows[0] - s_skew.phase3_winplan.slot_rows[1])
        == 0
    )

    dcvlm_grids = [
        (
            ((1, 28, 36), (1, 32, 40), (1, 24, 30))
            if j % 3 != 0
            else ((1, 40, 44), (1, 36, 36))
        )
        for j in range(16)
    ]
    s_dcvlm = planner.build_schedule(stage=0, grids_by_mb=dcvlm_grids)
    validate_schedule(s_dcvlm)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_run.py",
            "--preset",
            "qwen35-35b-dcvlm",
            "--output",
            str(tmp_path / "p35"),
            "--dry-run",
        ],
    )
    ns = prepare_run.parse_args()
    spec = prepare_run.build_spec(ns)
    assert spec["environment"]["MIMO_RANKMAP"] == "pp_node"
    assert spec["environment"]["GDN_HEADS"] == "32"
    assert "language=tp=1,cp=1,pp=2,dp=8,ep=8,rank_offset=0" in spec["arguments"]


def test_pp_node_rankmap_pp2_pp4_pp8_and_p4_winplan():
    """Verify generalized pp_node rankmap keeps EP intra-node for PP=2/4/8 and P=4 WinPlan is valid."""
    from vit_bubble.entry import _compute_pp_node_logical_rank

    from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule.ir import (
        validate_schedule,
    )
    from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule.planner import (
        DecoupledPlannerConfig,
        DecoupledWinPlanPlanner,
    )

    # PP=2, EP=8 on 2x8: Node 0 -> even logical ranks (S0), Node 1 -> odd logical ranks (S1)
    m2 = [
        _compute_pp_node_logical_rank(tp=1, pp=2, node=n, local=loc, nloc=8, world=16)
        for n in range(2)
        for loc in range(8)
    ]
    assert sorted(m2) == list(range(16))
    assert m2[:8] == [0, 2, 4, 6, 8, 10, 12, 14]
    assert m2[8:] == [1, 3, 5, 7, 9, 11, 13, 15]

    # PP=4, EP=4 on 2x8: Node 0 GPU 0..3 -> S0 [0,4,8,12], GPU 4..7 -> S1 [1,5,9,13];
    #                     Node 1 GPU 0..3 -> S2 [2,6,10,14], GPU 4..7 -> S3 [3,7,11,15]
    m4 = [
        _compute_pp_node_logical_rank(tp=1, pp=4, node=n, local=loc, nloc=8, world=16)
        for n in range(2)
        for loc in range(8)
    ]
    assert sorted(m4) == list(range(16))
    assert m4[0:4] == [0, 4, 8, 12]
    assert m4[4:8] == [1, 5, 9, 13]
    assert m4[8:12] == [2, 6, 10, 14]
    assert m4[12:16] == [3, 7, 11, 15]

    # PP=8, EP=2 on 2x8: each pair of adjacent local GPUs is one stage's EP=2 group
    m8 = [
        _compute_pp_node_logical_rank(tp=1, pp=8, node=n, local=loc, nloc=8, world=16)
        for n in range(2)
        for loc in range(8)
    ]
    assert sorted(m8) == list(range(16))
    for s in range(8):
        assert m8[2 * s : 2 * s + 2] == [s, s + 8]

    # DecoupledWinPlanPlanner on P=4, m=32 (35B DCVLM PP=4 EP=4)
    planner = DecoupledWinPlanPlanner(
        DecoupledPlannerConfig(
            stages=4,
            microbatches=32,
            min_b_hook=3,
            p3_tail_count=1,
        )
    )
    dcvlm_grids = [
        (
            ((1, 28, 36), (1, 32, 40), (1, 24, 30))
            if j % 3 != 0
            else ((1, 40, 44), (1, 36, 36))
        )
        for j in range(32)
    ]
    sched = planner.build_schedule(stage=0, grids_by_mb=dcvlm_grids)
    validate_schedule(sched)


def test_pp8_large_gbs_p1_spill_and_zero_bubble_winplan(monkeypatch, tmp_path):
    """Verify PP=8 large-GBS Phase-1 spill, zero-bubble WinPlan, and GBS 128/256 presets."""
    from vit_bubble.data.b20_training import pack_range
    from vit_bubble.scripts import prepare_run

    assert pack_range(
        split="formal_500", consumed=0, steps=32, count=32000, gbs=64
    ) == (0, 2048)
    assert pack_range(
        split="formal_500", consumed=0, steps=16, count=32000, gbs=128
    ) == (0, 2048)
    assert pack_range(
        split="formal_500", consumed=0, steps=8, count=32000, gbs=256
    ) == (0, 2048)

    heavy_grids_128 = [tuple((1, 44, 44) for _ in range(12)) for _ in range(128)]
    planner_128 = DecoupledWinPlanPlanner(
        DecoupledPlannerConfig(
            stages=8,
            microbatches=128,
            min_b_hook=7,
            p3_tail_count=1,
            allow_p1_spill=True,
        )
    )
    sched_128 = planner_128.build_schedule(stage=0, grids_by_mb=heavy_grids_128)
    validate_schedule(sched_128)
    assert len(sched_128.pre_mbs(7)) <= 5
    p1_cnt_128 = sum(
        1 for sp in sched_128.specs if not sp.empty and sp.forward_slot == "phase1"
    )
    assert p1_cnt_128 > 8

    heavy_grids_64 = [
        tuple((1, 40 + 4 * ((j + k) % 3), 44) for k in range(10 + (j % 4)))
        for j in range(64)
    ]
    for force_wp in (False, True):
        zb_planner = DecoupledWinPlanPlanner(
            DecoupledPlannerConfig(
                stages=8,
                microbatches=64,
                min_b_hook=7,
                p3_tail_count=1,
                pre_cap_ms=(0.0,) * 8,
                aw0_cap_ms=(0.0,) * 8,
                bwd_cap_ms=(0.0,) * 8,
                late_bwd_cap_ms=0.0,
                allow_p1_spill=True,
                force_winplan_sharding=force_wp,
            )
        )
        zb_sched = zb_planner.build_schedule(stage=0, grids_by_mb=heavy_grids_64)
        validate_schedule(zb_sched)
        assert len(zb_sched.phase2_mbs) == 0
        assert all(not sp.uses_owner_b for sp in zb_sched.specs)
        assert all(
            sp.forward_slot == "phase1" and sp.uses_p3_compute for sp in zb_sched.specs
        )
        if force_wp:
            assert zb_sched.phase1_winplan is not None
            assert zb_sched.phase3_winplan is not None
            assert len(zb_sched.p1_winplan_mbs) == 64
            assert len(zb_sched.p3_winplan_mbs) == 64

    for preset_name, exp_gbs in (
        ("qwen38-27b-dcvlm-gbs64", "64"),
        ("qwen38-27b-dcvlm-gbs128", "128"),
        ("qwen38-27b-dcvlm-gbs256", "256"),
        ("qwen38-27b-dcvlm-nobubble", "128"),
    ):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prepare_run.py",
                "--preset",
                preset_name,
                "--output",
                str(tmp_path / preset_name),
                "--dry-run",
            ],
        )
        ns = prepare_run.parse_args()
        spec = prepare_run.build_spec(ns)
        assert spec["environment"]["GBS"] == exp_gbs
        assert spec["environment"]["VB_V2_PLANNER"] == "decoupled_winplan"


def test_phase1_aw0_balancing_bwd_caps_and_p3_norc_defaults():
    """Verify trace-calibrated aw0 headroom balancing, non-overflowing bwd caps, and P3 norc chunk limit."""
    import types

    from vit_bubble.musa_ops.patches import _adaptive_vit_recompute

    from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule.planner import (
        DEFAULT_AW0_CAP_MS_P8,
        DEFAULT_BWD_CAP_MS_P8,
        DecoupledPlannerConfig,
        DecoupledWinPlanPlanner,
    )

    # 1. GBS 128 (m=64) DCVLM-like variable packs (~22.5K patches/pack):
    #    aw0 must balance across S0..S5 by headroom instead of piling 15 mbs onto S0 and S1!
    grids_64 = [tuple((1, 44, 44) for _ in range(10 + (j % 4))) for j in range(64)]
    planner = DecoupledWinPlanPlanner(
        DecoupledPlannerConfig(stages=8, microbatches=64, min_b_hook=7, p3_tail_count=1)
    )
    sched = planner.build_schedule(stage=0, grids_by_mb=grids_64)
    validate_schedule(sched)

    aw0_counts = [len(sched.aw0_mbs(s)) for s in range(8)]
    aw0_used = sched.metadata["aw0_used_ms"]
    bwd_used = sched.metadata["bwd_used_ms"]
    # Headroom balancing: S0/S1 stay strictly below 13 mbs and S2/S3 absorb substantial work
    assert aw0_counts[0] <= 13 and aw0_counts[1] <= 11
    assert aw0_counts[2] >= 6 and aw0_counts[3] >= 4
    # Every stage stays strictly within calibrated aw0 caps and never overflows bwd caps when
    # holding a late b_hook (zero S0 cooldown MCCL spin!), and stays <= true ob_win everywhere!
    late_bwd = sched.metadata["late_bwd_used_ms"]
    true_ob_win = (0.0, 516.0, 1036.0, 1560.0, 2061.0, 2535.0, 3061.0, 3540.0)
    for s in range(8):
        assert aw0_used[s] <= DEFAULT_AW0_CAP_MS_P8[s] + 1e-3
        if late_bwd[s] > 0.0:
            assert bwd_used[s] <= DEFAULT_BWD_CAP_MS_P8[s] + 1e-3
        else:
            assert bwd_used[s] <= true_ob_win[s] + 1e-3

    # 2. Default p3_win sub-chunk cap (24,000) must stay <= norc_max (29,000) so _adaptive_vit_recompute
    #    selects recompute_granularity=None instead of falling back to triple-forward uniform-9!
    cfg_obj = types.SimpleNamespace(
        recompute_granularity="full", recompute_method="uniform", recompute_num_layers=9
    )
    sub_mod = types.SimpleNamespace(
        modules=lambda: [types.SimpleNamespace(config=cfg_obj)]
    )
    fake_model = types.SimpleNamespace(modality_submodules={"images": sub_mod})
    with _adaptive_vit_recompute(fake_model, 24000):
        assert cfg_obj.recompute_granularity is None


def test_cached_loader_early_predecode_zero_late_stall_and_payload_apply(
    monkeypatch, tmp_path
):
    """Verify decoupled_winplan pre-decodes p1/pre/aw0 strictly in early prefetched slots (< dl_wk*dl_pf)
    with zero JPEG decoding at late mb_idx, uses pack_meta(), and preserves preslice metadata.
    """
    import json
    import sqlite3

    import numpy as np
    import torch
    from vit_bubble.data.cached_loader import CachedPackedDataset
    from vit_bubble.schedule.data_pipeline import (
        DEFERRED_SPECS_KEY,
        P1_WIN_SHARD_KEY,
        PREDECODED_MB_KEY,
        AsyncB20ImagePrefetcher,
        CpuDeferredVisualPayload,
    )

    # Build a minimal valid B20 packed cache (m=64, ldp=2 -> 128 packs)
    n_packs, width = 128, 16
    (tmp_path / "DONE.json").write_text(
        json.dumps({"status": "PASS", "packs": n_packs, "width": width})
    )
    for key, dtype, shape in [
        ("input_ids", np.int32, (n_packs, width)),
        ("labels", np.int32, (n_packs, width)),
        ("loss_mask", np.uint8, (n_packs, width)),
        ("position_ids", np.int32, (n_packs, 3, width)),
    ]:
        arr = np.memmap(tmp_path / f"{key}.bin", mode="w+", dtype=dtype, shape=shape)
        arr[:] = 1
        arr.flush()
    db = sqlite3.connect(tmp_path / "packs.sqlite")
    db.execute("CREATE TABLE packs (pack_id INTEGER PRIMARY KEY, json TEXT)")
    for pid in range(n_packs):
        mb = pid // 2
        imgs = [
            {
                "shard": "000001",
                "member": f"m{pid}_{k}.jpg",
                "offset": 0,
                "bytes": 1,
                "width": 16,
                "height": 16,
                "grid": [1, 44, 44],
            }
            for k in range(10 + (mb % 3))
        ]
        info = {
            "length": 16,
            "lengths": [16],
            "vision_tokens": 4,
            "loss_tokens": 4,
            "samples": [1],
            "images": imgs,
        }
        db.execute(
            "INSERT INTO packs (pack_id, json) VALUES (?, ?)", (pid, json.dumps(info))
        )
    db.commit()
    db.close()

    monkeypatch.setenv("VB_V2_PLANNER", "decoupled_winplan")
    monkeypatch.setenv("VB_V2_STAGES", "8")
    monkeypatch.setenv("VB_V2_MICROBATCHES", "64")
    monkeypatch.setenv("DL_PREFETCH", "4")
    monkeypatch.setenv("DCVLM_B20_NUM_WORKERS", "2")
    monkeypatch.setenv("VB_V2_MIN_B_HOOK", "7")

    for stage in (0, 6, 7):
        ds = CachedPackedDataset(
            str(tmp_path),
            arm="mimo",
            language_dp=2,
            encoder_dp_rank=stage,
            encoder_dp_size=16,
        )
        decode_calls_by_mb = {}
        current_mb = [0]

        def _fake_images(
            specs, *, receipts=None, _calls=decode_calls_by_mb, _mb=current_mb
        ):
            n_p = sum(s["grid"][0] * s["grid"][1] * s["grid"][2] for s in specs)
            _calls[_mb[0]] = _calls.get(_mb[0], 0) + 1
            return torch.zeros((n_p, 1536), dtype=torch.float32), torch.tensor(
                [s["grid"] for s in specs], dtype=torch.long
            )

        # Force cache init then swap self._images with counter
        from vit_bubble.data.cached_loader import PackedCache

        ds._cache = PackedCache(str(tmp_path))
        ds._images = _fake_images
        # Verify pack_meta works without memmap copy
        meta0 = ds._cache.pack_meta(0)
        assert len(meta0["images"]) == 10
        predecoded_targets = set()
        got_p1_win = False
        for mb in range(64):
            current_mb[0] = mb
            batch = ds.collate_fn([2 * mb, 2 * mb + 1])
            if P1_WIN_SHARD_KEY in batch:
                assert mb == 0 and isinstance(
                    batch[P1_WIN_SHARD_KEY], CpuDeferredVisualPayload
                )
                got_p1_win = True
            if PREDECODED_MB_KEY in batch:
                assert mb < 8  # strictly inside dl_wk * dl_pf = 2 * 4 = 8!
                t_mb, payload = batch[PREDECODED_MB_KEY]
                assert isinstance(payload, CpuDeferredVisualPayload)
                predecoded_targets.add(t_mb)
            # Late microbatches (mb >= 8) must trigger ZERO JPEG decodes!
            if mb >= 8:
                assert (
                    mb not in decode_calls_by_mb
                ), f"stage {stage} decoded synchronously at late mb {mb}!"
        assert got_p1_win
        assert len(predecoded_targets) > 0

    # Verify CpuDeferredVisualPayload.apply_to_modality_inputs preserves preslice metadata
    payload = CpuDeferredVisualPayload(torch.ones((4, 1536)), torch.tensor([[1, 2, 2]]))
    mi = {
        "images": {
            "qwen_visual": {
                "hidden_states": torch.empty((0, 1536)),
                "grid_thw": torch.empty((0, 3), dtype=torch.long),
                "encoder_presliced_range": torch.tensor([0, 1]),
                "images_per_sample": torch.tensor([1, 1]),
            }
        }
    }
    out_mi = payload.apply_to_modality_inputs(mi, torch.device("cpu"))
    assert out_mi["images"]["qwen_visual"]["hidden_states"].shape == (4, 1536)
    assert out_mi["images"]["qwen_visual"]["encoder_presliced_range"].tolist() == [0, 1]

    # Verify AsyncB20ImagePrefetcher uses background decode + pin cleanly
    pref = AsyncB20ImagePrefetcher(tar_root=str(tmp_path), max_workers=2)
    pref._decoders = [
        lambda specs: (
            torch.ones((len(specs) * 4, 1536)),
            torch.tensor([s["grid"] for s in specs], dtype=torch.long),
        )
        for _ in range(2)
    ]
    fake_batches = [
        {
            "modality_inputs": {
                "images": {"qwen_visual": {DEFERRED_SPECS_KEY: [{"grid": [1, 2, 2]}]}}
            }
        }
    ]
    assert pref.submit_step([0], fake_batches) == 1
    res = pref.resolve(0, fake_batches[0]["modality_inputs"], torch.device("cpu"))
    assert res["images"]["qwen_visual"]["hidden_states"].shape == (4, 1536)
    pref.shutdown()


def test_p0_knapsack_dynamic_hook_gbs256_and_p1_decoupled_cd_chunks():
    """Verify P0 (knapsack owner_b, dynamic zero-spin b_hook, GBS256 WinPlan P3) and P1 (decoupled S0 D0 + remote B->D)."""
    import types

    import torch
    from vit_bubble.schedule.data_pipeline import CpuDeferredVisualPayload

    from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule.engine import (
        BubbleEngineConfig,
        BubbleScheduleEngine,
    )
    from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule.planner import (
        DecoupledPlannerConfig,
        DecoupledWinPlanPlanner,
    )
    from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule.transport import (
        ChunkLedger,
        TaskRuntimeState,
    )
    from training_musa_adaptor.integrations.multi_modal_hetero.encoder_offload import (
        BubbleEncoderOffload,
        EncoderOffloadConfig,
    )

    # 1. GBS 128 (m=64) with P0 + P1 enabled: S0 D0 + S1..S5 remote B->D, zero cd_hook on S6, valid across all 8 stages
    grids_64 = [tuple((1, 44, 44) for _ in range(10 + (j % 4))) for j in range(64)]
    pl64 = DecoupledWinPlanPlanner(
        DecoupledPlannerConfig(
            stages=8,
            microbatches=64,
            min_b_hook=1,
            p3_tail_count=1,
            enable_s0_d0=True,
            enable_remote_bd=True,
        )
    )
    sched64 = pl64.build_schedule(stage=0, grids_by_mb=grids_64)
    validate_schedule(sched64)
    assert len(sched64.cd_hook_tasks(0)) >= 4  # S0 D0 uses multiple cooldown hooks
    assert (
        sum(len(sched64.cd_hook_tasks(s)) for s in range(1, 6)) >= 10
    )  # Remote S1..S5 B->D populated
    assert (
        sched64.cd_hook_tasks(6) == {}
    )  # S6 (memory peak stage) MUST stay at 0 cd_hooks!
    assert sched64.metadata["cd_hook_chunks"] >= 14
    # Verify BubbleVitOffload places remote restore strictly inside cooldown (> m - w) when first_cd_hook >= 1
    for s in range(1, 6):
        cd_s = sched64.cd_hook_tasks(s)
        if cd_s:
            assert min(cd_s) >= 1
            off = BubbleEncoderOffload(
                EncoderOffloadConfig(
                    offload_activations=True,
                    offload_phase2_activations=True,
                    offload_params=True,
                    restore_lead=2,
                )
            )
            off.active = True
            off.configure_step_schedule(sched64, s)
            w = 8 - s - 1
            assert (
                off.restore_trigger_bwd is not None
                and off.restore_trigger_bwd >= (64 - w) + 1
            )

    # 2. GBS 256 (m=128) non-uniform DCVLM packs: P0 must use balanced P3 WinPlan instead of forced coupled P1->P3!
    grids_128 = [
        tuple((1, 40 + 4 * ((j + k) % 3), 44) for k in range(10 + (j % 4)))
        for j in range(128)
    ]
    pl128 = DecoupledWinPlanPlanner(
        DecoupledPlannerConfig(
            stages=8,
            microbatches=128,
            min_b_hook=1,
            p3_tail_count=1,
            enable_s0_d0=True,
            enable_remote_bd=True,
        )
    )
    sched128 = pl128.build_schedule(stage=0, grids_by_mb=grids_128)
    validate_schedule(sched128)
    assert sched128.phase1_winplan is not None
    assert sched128.phase3_winplan is not None
    assert all(
        sp.is_decoupled_bwd
        for sp in sched128.specs
        if not sp.empty and sp.uses_p3_compute
    )

    # 3. GBS 64 (m=32) with P0 + P1: dynamic b_hook + cd_hooks shrink P3 tail cleanly
    grids_32 = [tuple((1, 44, 44) for _ in range(10 + (j % 4))) for j in range(32)]
    pl32 = DecoupledWinPlanPlanner(
        DecoupledPlannerConfig(
            stages=8,
            microbatches=32,
            min_b_hook=1,
            p3_tail_count=1,
            enable_s0_d0=True,
            enable_remote_bd=True,
        )
    )
    sched32 = pl32.build_schedule(stage=0, grids_by_mb=grids_32)
    validate_schedule(sched32)
    assert len(sched32.p3_winplan_mbs) <= 5

    # 4. End-to-end CPU execution test of multi-chunk decoupled _run_chunk_backward (gradient exactness!)
    cd_mb = sched64.metadata["cd_hook_mbs"][0]
    sp_cd = sched64.spec_of(cd_mb)
    assert sp_cd.is_decoupled_bwd and sp_cd.chunks >= 2 and sp_cd.chunk_cuts is not None

    # Build synthetic visual payload matching grids_64[cd_mb]
    g_tensor = torch.tensor(grids_64[cd_mb], dtype=torch.long)
    tot_p = int(g_tensor.prod(dim=-1).sum().item())
    tot_r = tot_p // 4
    hs_cpu = torch.randn((tot_p, 8), dtype=torch.float32)
    grad_full = torch.randn((tot_r, 4), dtype=torch.float32)
    weight = torch.nn.Parameter(torch.randn((8, 4), dtype=torch.float32))

    class _PoolSubmodule:
        def forward(self, encoder_inputs):
            hs = encoder_inputs["qwen_visual"]["hidden_states"]
            # Pool 4 patches -> 1 row linearly so gradient wrt weight is exact sum over chunks!
            pooled = hs.view(-1, 4, 8).mean(dim=1)
            return pooled @ weight

    class _MockModel:
        modality_submodules = {"images": _PoolSubmodule()}

    # Reference whole-pack backward
    ref_out = _PoolSubmodule().forward(
        encoder_inputs={"qwen_visual": {"hidden_states": hs_cpu, "grid_thw": g_tensor}}
    )
    torch.autograd.backward(ref_out, grad_tensors=grad_full)
    ref_grad = weight.grad.detach().clone()
    weight.grad = None

    eng = BubbleScheduleEngine(BubbleEngineConfig(), pl64)
    eng.schedule = sched64
    eng.model = _MockModel()
    eng.key = "images"
    eng.transport = types.SimpleNamespace(
        stage=sp_cd.effective_bwd_owner, dev=torch.device("cpu")
    )
    eng.tasks = {cd_mb: TaskRuntimeState(ledger=ChunkLedger(sp_cd.chunks))}
    eng.tasks[cd_mb].ledger.receive()
    eng.tasks[cd_mb].grad = grad_full
    eng.bwd_inputs[cd_mb] = (CpuDeferredVisualPayload(hs_cpu, g_tensor), None)

    for c in range(sp_cd.chunks):
        eng._run_chunk_backward(cd_mb, c, f"test_cd_c{c}")
    eng.tasks[cd_mb].ledger.finish()
    assert cd_mb not in eng.bwd_inputs
    assert eng.tasks[cd_mb].grad is None
    assert torch.allclose(weight.grad, ref_grad, atol=1e-4, rtol=1e-4)


def test_tflops_metrics_and_trace_calibrated_s1_s7_memory_guards(tmp_path):
    """Verify exact no-padding/no-recompute TFLOPS calculator and S1/S7 trace-calibrated memory guards."""
    import json
    import sqlite3

    from vit_bubble.metrics.tflops import (
        QWEN35_27B_SPEC,
        QWEN35_35B_A3B_SPEC,
        StepTflopsTracker,
        pack_effective_flops,
        resolve_flops_spec,
    )

    from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule.planner import (
        DEFAULT_BWD_MS_PER_KPATCH,
        DecoupledPlannerConfig,
        DecoupledWinPlanPlanner,
    )

    # 1. Exact Qwen3.8-27B analytical FLOPs sanity check (no padding, no recompute):
    #    1 pack with 8,000 valid tokens (4 docs of 2000 tokens) + 12 images of (1, 44, 44) = 23,232 patches
    llm_f, vit_f, n_tok, n_pat = pack_effective_flops(
        [2000, 2000, 2000, 2000], [(1, 44, 44)] * 12, QWEN35_27B_SPEC
    )
    assert n_tok == 8000 and n_pat == 12 * 44 * 44
    # Active non-emb LLM params ~25.6B -> 6 * 25.6e9 * 8000 ~= 1.23e15 FLOPs (+ attn/GDN -> ~1.28e15)
    assert 1.15e15 < llm_f < 1.50e15
    # Qwen3.5 ViT (~0.45B params, 23,232 patches + Varlen full-attn) -> ~75.9e12 FLOPs
    assert 5.0e13 < vit_f < 1.1e14
    # Verify NO padding: adding zero-length docs changes nothing
    llm_f2, vit_f2, n_tok2, n_pat2 = pack_effective_flops(
        [2000, 2000, 2000, 2000, 0, 0], [(1, 44, 44)] * 12
    )
    assert llm_f2 == llm_f and vit_f2 == vit_f and n_tok2 == n_tok and n_pat2 == n_pat

    # 1b. Exact Qwen3.6-35B-A3B MoE FLOPs sanity check (~2.94B active non-emb LLM params + 27L ViT)
    llm_35, vit_35, nt35, np35 = pack_effective_flops(
        [2000, 2000, 2000, 2000], [(1, 44, 44)] * 12, QWEN35_35B_A3B_SPEC
    )
    assert nt35 == 8000 and np35 == 12 * 44 * 44
    # 6 * ~2.94e9 * 8000 ~= 1.41e14 (+ causal attn & GDN state -> ~1.5-1.9e14)
    assert 1.2e14 < llm_35 < 2.2e14
    assert 5.0e13 < vit_35 < 1.1e14 and vit_35 < vit_f  # out_hidden_size 2048 < 5120
    assert resolve_flops_spec("35b_a3b") == QWEN35_35B_A3B_SPEC
    assert (
        resolve_flops_spec(
            run_spec={"arguments": ["--hf-model", "/models/Qwen3.6-35B-A3B"]}
        )
        == QWEN35_35B_A3B_SPEC
    )
    assert (
        resolve_flops_spec(
            run_spec={"arguments": ["--hf-model", "/models/Qwen3.8-27B"]}
        )
        == QWEN35_27B_SPEC
    )

    # 2. StepTflopsTracker against synthetic packs.sqlite
    db = sqlite3.connect(tmp_path / "packs.sqlite")
    db.execute("CREATE TABLE packs (pack_id INTEGER PRIMARY KEY, json TEXT)")
    for pid in range(128):
        info = {
            "length": 8000,
            "lengths": [2000, 2000, 2000, 2000],
            "images": [{"grid": [1, 44, 44]}] * 12,
        }
        db.execute(
            "INSERT INTO packs (pack_id, json) VALUES (?, ?)", (pid, json.dumps(info))
        )
    db.commit()
    db.close()
    tr = StepTflopsTracker(tmp_path, gbs=64, world_size=16, split="formal_500")
    rec = tr.record_step(1, step_seconds=28.5)
    tr.close()
    assert (
        rec["gbs"] == 64
        and rec["world_size"] == 16
        and rec["valid_tokens"] == 64 * 8000
    )
    assert 160.0 < rec["eff_tflops_per_gpu"] < 220.0
    assert (
        abs(
            rec["eff_tflops_per_gpu"]
            - (rec["llm_tflops_per_gpu"] + rec["vit_tflops_per_gpu"])
        )
        <= 0.05
    )

    # 3. Trace-calibrated defaults: bwd_ms=22.6, cd_chunk=24.5, S1 cd_hook >= 2, S7 decoupled norc <= 25K!
    assert DEFAULT_BWD_MS_PER_KPATCH == 22.60
    grids_64 = [
        tuple((1, 44, 44) for _ in range(14 if j % 5 == 0 else (9 + (j % 4))))
        for j in range(64)
    ]
    pl = DecoupledWinPlanPlanner(
        DecoupledPlannerConfig(
            stages=8,
            microbatches=64,
            min_b_hook=1,
            enable_s0_d0=True,
            enable_remote_bd=True,
        )
    )
    sched = pl.build_schedule(stage=0, grids_by_mb=grids_64)
    validate_schedule(sched)
    s1_cd = sched.cd_hook_tasks(1)
    assert all(
        h >= 2 for h in s1_cd
    ), f"S1 cd_hook must start at >= 2 for memory safety, got {sorted(s1_cd)}"
    assert not sched.cd_hook_tasks(6), "S6 must keep 0 cd_hooks"
    for sp in sched.specs:
        if (
            not sp.empty
            and sp.uses_owner_b
            and sp.effective_bwd_owner == 7
            and sp.is_decoupled_bwd
        ):
            p_mb = sum(t * h * w for t, h, w in grids_64[sp.mb])
            assert (
                p_mb <= 25000
            ), f"S7 decoupled owner_b mb {sp.mb} has {p_mb} > 25000 patches!"


def test_prepare_run_all_presets_clean_pythonpath(tmp_path):
    """All release presets generate clean specs with zero legacy probe/simumax/plan dependencies."""
    from vit_bubble.scripts import prepare_run

    expected_presets = {
        "qwen38-27b-dcvlm-gbs64",
        "qwen38-27b-dcvlm-gbs128",
        "qwen38-27b-dcvlm-gbs256",
        "qwen38-27b-dcvlm-nobubble",
        "qwen35-35b-dcvlm",
    }
    assert set(prepare_run.PRESETS) == expected_presets

    for name in sorted(expected_presets):
        args = (
            prepare_run.parse_args_from_list(name, tmp_path / name)
            if hasattr(prepare_run, "parse_args_from_list")
            else None
        )
        if args is None:
            import argparse

            ns = argparse.Namespace(
                preset=name,
                output=str(tmp_path / name),
                master_addr="10.20.35.20",
                master_port=36920,
                iters=5,
                arm_name=None,
                trace_step=None,
                dry_run=True,
                local_scratch="/data/vit_bubble_runs",
                python_bin="/opt/venv/bin/python3",
                env_script="/opt/env/musa_env.sh",
                megatron_lm="/workspace/Megatron-LM",
                hf_home="/workspace/hf_home",
                hf_model="/ipfs/models/Qwen3.8-27B",
                processor_path="/workspace/models/Qwen3.8-27B-video",
                pretrained_checkpoint="/workspace/ckpt/Qwen3.8-27B-mimo",
                dataset_path="/ipfs/datasets/dcvlm",
                dcvlm_cache="/workspace/datasets/metadata_b20_32000",
            )
            spec = prepare_run.build_spec(ns)
        blob = json.dumps(spec)
        assert "vb_bd_codex" not in blob
        assert "simumax" not in blob
        assert "BD_PLAN_PATH" not in spec["environment"]
        assert spec["environment"]["VB_V2_LOG_TFLOPS"] == "1"
        assert spec["environment"]["MCCL_BUFFSIZE"] == "1048576"
        assert spec["arguments"][0].endswith("/vit_bubble/entry.py")
        if name.startswith("qwen38-27b"):
            assert spec["environment"]["VB_V2_STAGE_RC_INDICES"] == "5:1,2,3,5"
            assert spec["environment"]["STAGE0_RC_LAYERS"] == "7"
        if name == "qwen38-27b-dcvlm-gbs256":
            assert spec["environment"]["VB_V2_P3_WIN_MAX_PATCHES"] == "16000"


def test_cuda_backend_gating_and_no_musa_imports(monkeypatch, tmp_path):
    """Under VB_BACKEND=cuda, MUSA-only defaults turn off and no MUSA packages are imported."""
    import sys

    from vit_bubble.config import MusaOpsConfig, is_musa_runtime
    from vit_bubble.data import b20_training
    from vit_bubble.musa_ops import packed_warmup

    assert is_musa_runtime({"VB_BACKEND": "cuda"}) is False
    assert is_musa_runtime({"VB_BACKEND": "musa"}) is True

    musa_cfg = MusaOpsConfig.from_env(
        {"VB_BACKEND": "musa", "VB_PACKED_GDN_WARMUP": "1", "OPT_STATE_DTYPE": "fp16"}
    )
    assert musa_cfg.opt_state_dtype == "fp16"
    assert musa_cfg.opt_foreach_scale is True
    assert musa_cfg.packed_gdn_warmup is True

    cuda_cfg = MusaOpsConfig.from_env({"VB_BACKEND": "cuda"})
    assert cuda_cfg.packed_gdn_warmup is False
    assert cuda_cfg.opt_state_dtype == ""
    assert cuda_cfg.opt_foreach_scale is False
    # Generic schedule / offload / layout hooks stay enabled on CUDA
    assert cuda_cfg.vit_offload_enabled is True
    assert cuda_cfg.vit_grad_accum_fusion is True
    assert cuda_cfg.free_modality_inputs_after_p1 is True
    assert cuda_cfg.mimo_layout_patch is True

    # Poison MUSA-only modules so any import attempt fails immediately.
    monkeypatch.setenv("VB_BACKEND", "cuda")
    monkeypatch.setenv("DCVLM_B20_PACKED_STARTUP", str(tmp_path / "should_not_run"))
    for mod_name in (
        "mate",
        "torch_musa_op_extension",
        "torch_musa_op_extension.attention",
        "training_musa_adaptor",
        "training_musa_adaptor.ops",
        "training_musa_adaptor.ops.attention",
        "training_musa_adaptor.patches",
        "training_musa_adaptor.patches.megatron",
        "training_musa_adaptor.patches.megatron.attention",
    ):
        monkeypatch.setitem(sys.modules, mod_name, None)

    # None of these may touch MUSA modules or create warmup files under CUDA.
    packed_warmup.warm_before_training()
    assert not (tmp_path / "should_not_run").exists()

    b20_training.install_packed_gdn()

    import os
    import subprocess
    import sys

    # Run _install_vision_and_llm_ops in a clean subprocess so importing optional
    # megatron.core hooks never leaks megatron/nvidia_resiliency_ext/torchada
    # into the shared pytest host process.
    sub_code = (
        "import sys\n"
        "for m in ("
        "'mate', 'torch_musa_op_extension', 'torch_musa_op_extension.attention', "
        "'training_musa_adaptor.ops', 'training_musa_adaptor.ops.attention', "
        "'training_musa_adaptor.patches', 'training_musa_adaptor.patches.megatron', "
        "'training_musa_adaptor.patches.megatron.attention'):\n"
        "    sys.modules[m] = None\n"
        "from vit_bubble.config import MusaOpsConfig\n"
        "from vit_bubble.musa_ops import patches\n"
        "musa_cfg = MusaOpsConfig.from_env({'VB_BACKEND': 'musa', 'VB_PACKED_GDN_WARMUP': '1', 'OPT_STATE_DTYPE': 'fp16'})\n"
        "patches.install_kernel_policies(musa_cfg, packed_schedule=True)\n"
        "forced_cfg = MusaOpsConfig(vit_grad_accum_fusion=False, vit_rc_layers=None, stage_recompute_layers={}, stage_recompute_indices={})\n"
        "patches._install_vision_and_llm_ops(forced_cfg)\n"
    )
    sub_env = dict(os.environ)
    sub_env["PYTHONPATH"] = (
        f"{_EXAMPLES_MMH_DIR}:{sub_env['PYTHONPATH']}"
        if sub_env.get("PYTHONPATH")
        else _EXAMPLES_MMH_DIR
    )
    sub_env["VB_BACKEND"] = "cuda"
    sub_env["DCVLM_B20_PACKED_STARTUP"] = str(tmp_path / "should_not_run")
    res = subprocess.run(
        [sys.executable, "-c", sub_code],
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    assert not (tmp_path / "should_not_run").exists()


def test_prepare_run_cuda_presets(tmp_path):
    """All presets under --backend cuda emit clean CUDA specs with zero MUSA/MCCL/TileLang env vars."""
    import argparse

    from vit_bubble.scripts import prepare_run

    for name in sorted(prepare_run.PRESETS):
        ns = argparse.Namespace(
            preset=name,
            backend="cuda",
            opt_state_dtype=None,
            ep_sms=None,
            output=str(tmp_path / f"cuda_{name}"),
            master_addr="10.0.0.1",
            master_port=36920,
            iters=5,
            arm_name=None,
            trace_step=None,
            dry_run=True,
            local_scratch="/tmp/vit_bubble_runs",
            python_bin="",
            env_script="/opt/env/musa_env.sh",
            megatron_lm="/workspace/Megatron-LM",
            hf_home="/workspace/hf_home",
            hf_model="/workspace/models/Qwen3.8-27B",
            processor_path="/workspace/models/Qwen3.8-27B",
            pretrained_checkpoint="/workspace/ckpt/Qwen3.8-27B-mimo",
            dataset_path="/workspace/datasets/dcvlm",
            dcvlm_cache="/workspace/datasets/metadata_b20_32000",
        )
        spec = prepare_run.build_spec(ns)
        env = spec["environment"]
        assert spec["backend"] == "cuda"
        assert spec["python_bin"] == "python3"
        assert spec["env_script"] == ""
        assert env["VB_BACKEND"] == "cuda"
        assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
        assert env["CUDA_DEVICE_MAX_CONNECTIONS"] == "1"
        assert env["OPT_STATE_DTYPE"] == ""
        assert env["VIT_HEAD_PAD"] == "0"
        assert env["VB_PACKED_GDN_WARMUP"] == "0"
        for forbidden in (
            "MCCL_BUFFSIZE",
            "MCCL_GDR_OFF_HOSTS",
            "MUSA_LAUNCH_BLOCKING",
            "PYTORCH_MUSA_ALLOC_CONF",
            "TILELANG_CACHE_DIR",
            "BD_PRIVATE_TILELANG_CACHE_DIR",
            "DCVLM_B20_PACKED_STARTUP",
            "VITBATCH_DIRECT",
            "VITROPE_BF16_IO",
            "VB_V2_VIT_VARLEN_DIRECT",
        ):
            assert forbidden not in env, f"{forbidden} leaked into CUDA preset {name}"
        if name == "qwen35-35b-dcvlm":
            assert env["EP_SMS"] == "20"
            assert "moe_flex_dispatcher_num_sms=20" in spec["arguments"]


def test_split_p2p_waves_and_run_batch_p2p(monkeypatch):
    """_split_p2p_waves isolates duplicate (op, peer, group) ops symmetrically across peers."""
    from types import SimpleNamespace

    from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule import (
        engine as eng_mod,
    )

    # Single op per (op, peer, group) stays a single wave.
    single = [
        SimpleNamespace(op="isend", peer=1, group="pp", tag="f"),
        SimpleNamespace(op="irecv", peer=1, group="pp", tag="b"),
    ]
    assert len(eng_mod._split_p2p_waves(single)) == 1

    # Stage 0 (1 isend + 2 irecv to peer 1) vs Stage 1 (1 irecv + 2 isend to peer 0)
    # must split into identical 2-wave counts with matching tags per wave.
    s0_ops = [
        SimpleNamespace(op="isend", peer=1, group="pp", tag="f"),
        SimpleNamespace(op="irecv", peer=1, group="pp", tag="b"),
        SimpleNamespace(op="irecv", peer=1, group="pp", tag="emb14"),
    ]
    s1_ops = [
        SimpleNamespace(op="irecv", peer=0, group="pp", tag="f"),
        SimpleNamespace(op="isend", peer=0, group="pp", tag="b"),
        SimpleNamespace(op="isend", peer=0, group="pp", tag="emb14"),
    ]
    w0 = eng_mod._split_p2p_waves(s0_ops)
    w1 = eng_mod._split_p2p_waves(s1_ops)
    assert [[o.tag for o in w] for w in w0] == [["f", "b"], ["emb14"]]
    assert [[o.tag for o in w] for w in w1] == [["f", "b"], ["emb14"]]

    # Verify _run_batch_p2p waits on earlier waves and returns the last wave when wait=False.
    calls: list[list[str]] = []
    waited: list[str] = []

    class _FakeReq:
        def __init__(self, tag: str):
            self.tag = tag

        def wait(self) -> None:
            waited.append(self.tag)

    def _fake_batch(ops):
        tags = [o.tag for o in ops]
        calls.append(tags)
        return [_FakeReq(t) for t in tags]

    monkeypatch.setattr(eng_mod.dist, "batch_isend_irecv", _fake_batch)
    tail_reqs = eng_mod._run_batch_p2p(s0_ops, wait=False)
    assert calls == [["f", "b"], ["emb14"]]
    assert waited == ["f", "b"]
    assert [r.tag for r in tail_reqs] == ["emb14"]

    calls.clear()
    waited.clear()
    assert eng_mod._run_batch_p2p(s0_ops, wait=True) == []
    assert waited == ["f", "b", "emb14"]


def test_no_bubble_planner_round_robin():
    """DecoupledPlannerConfig(no_bubble=True) builds a coupled Phase-1/Phase-3 round-robin plan."""
    from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule.planner import (
        DecoupledPlannerConfig,
        DecoupledWinPlanPlanner,
    )

    planner = DecoupledWinPlanPlanner(
        DecoupledPlannerConfig(stages=4, microbatches=12, no_bubble=True)
    )
    grids = [() if j == 5 else [(1, 16, 16)] for j in range(12)]
    sched = planner.build_schedule(stage=0, grids_by_mb=grids)
    assert sched.phase1_winplan is None
    assert sched.phase3_winplan is None
    for sp in sched.specs:
        assert sp.owner == sp.mb % 4
        assert sp.forward_slot == "phase1"
        assert not sp.is_decoupled_bwd
        if sp.mb == 5:
            assert sp.empty
            assert sp.grad_delivery.kind == "empty"
        else:
            assert not sp.empty
            assert sp.grad_delivery.kind == ("local" if sp.owner == 0 else "p3")
            assert len(sp.chunk_placements) == 1
            assert sp.chunk_placements[0].where == "p3"


def test_b20_install_packed_gdn_casts_fp32_beta_for_tilelang(monkeypatch):
    """install_packed_gdn casts Core 0.20 FP32 beta to BF16 when TileLang GDN is active."""
    import sys
    import types

    import torch
    from vit_bubble import config as vb_cfg
    from vit_bubble.data import b20_training

    seen: dict[str, torch.dtype] = {}

    def _fake_gdn(q, k, v, g, beta, *, cu_seqlens=None, **kwargs):
        seen["beta"] = beta.dtype
        return q, None

    _fake_gdn._training_musa_adaptor_tk_gdn = True  # type: ignore[attr-defined]
    fake_mod = types.ModuleType("megatron.core.ssm.gated_delta_net")
    fake_mod.chunk_gated_delta_rule = _fake_gdn  # type: ignore[attr-defined]

    monkeypatch.setattr(vb_cfg, "is_musa_runtime", lambda: True)
    monkeypatch.setitem(sys.modules, "megatron.core.ssm.gated_delta_net", fake_mod)
    monkeypatch.delitem(
        sys.modules, "megatron.core.ssm.gated_delta_net.common", raising=False
    )
    monkeypatch.delitem(
        sys.modules, "megatron.core.ssm.gated_delta_net.gdn", raising=False
    )

    b20_training.install_packed_gdn()
    q = torch.zeros((1, 8, 2, 4), dtype=torch.bfloat16)
    g = torch.zeros((1, 8, 2), dtype=torch.float32)
    beta = torch.zeros((1, 8, 2), dtype=torch.float32)
    fake_mod.chunk_gated_delta_rule(q, q, q, g, beta, cu_seqlens=None)
    assert seen["beta"] is torch.bfloat16


def test_bridge_mimo_train_passthrough_and_local_helpers():
    """bridge_mimo_train keeps helpers module-local (zero setattr on megatron_mimo_step) and supports passthrough keys."""
    import inspect

    from training_musa_adaptor.patches.multi_modal_hetero import bridge_mimo_train

    src_prep = inspect.getsource(bridge_mimo_train.prepare_colocated_microbatch)
    src_p3 = inspect.getsource(bridge_mimo_train._colocated_three_phase)
    assert "_slice_batch_for_colocated(" in src_prep
    assert "_step._slice_batch_for_colocated" not in src_prep
    assert "prepare_colocated_microbatch(" in src_p3
    assert "_step.prepare_colocated_microbatch" not in src_p3
    assert "colocated_language_forward_step" in src_p3
    assert "_step.colocated_language_forward_step" not in src_p3
    assert callable(bridge_mimo_train.register_colocated_passthrough_keys)
    assert callable(bridge_mimo_train.clear_colocated_passthrough_keys)
