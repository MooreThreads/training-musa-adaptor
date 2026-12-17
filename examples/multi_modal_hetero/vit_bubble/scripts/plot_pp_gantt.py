"""Parse per-rank Chrome traces, render per-stage PP Gantt charts, and print bubble calibration metrics.

Supports arbitrary world_size and pp_stages (e.g. single-node 8-GPU PP=4 / PP=8,
or multi-node 16-GPU PP=8), both mimo_bubble/* (Bubble+Offload) and NoBubble
baseline traces.

Usage::

    # 1. Parse all rank traces + render Gantt overview + print bubble summary
    python -m vit_bubble.scripts.plot_pp_gantt \
        --trace-run /path/to/bubble_run \
        --arm-label "Bubble + Offload"

    # 2. Side-by-side comparison vs NoBubble baseline + auto-calibration env recommendations
    python -m vit_bubble.scripts.plot_pp_gantt \
        --trace-run /path/to/bubble_run \
        --baseline-trace-run /path/to/nobubble_run \
        --arm-label "Bubble + Offload" \
        --baseline-label "NoBubble (WinPlan)"
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

COLORS = {
    "LLM F": "#a6b9d1",
    "LLM B": "#707f9f",
    "ViT F phase1 span": "#edbe80",
    "ViT F at A hook": "#129e90",
    "ViT B/D hook": "#5d76b5",
    "ViT B in P3": "#9a58a0",
    "PP communication span": "#6c8384",
    "vision transfer or gather": "#b77c40",
    "optimizer CPU": "#44454b",
}

PARSE_SCRIPT = Path(__file__).resolve().parent / "parse_bd_trace.py"
_RANK_FILE_RE = re.compile(r"^(.*)_rank(\d+)\.pt\.trace\.json$")


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _discover_traces(traces_dir: Path) -> tuple[str, list[int]]:
    matches: list[tuple[int, str]] = []
    for p in sorted(traces_dir.glob("*_rank*.pt.trace.json")):
        m = _RANK_FILE_RE.match(p.name)
        if m:
            matches.append((int(m.group(2)), m.group(1)))
    if not matches:
        raise FileNotFoundError(f"No *_rank*.pt.trace.json found under {traces_dir}")
    prefix = matches[0][1]
    ranks = sorted(r for r, pref in matches if pref == prefix)
    return prefix, ranks


def _detect_pp_stages_from_meta(
    traces_dir: Path, ranks: list[int], override: int | None
) -> int:
    if override is not None and override > 0:
        return override
    meta0 = traces_dir / f"meta_rank{ranks[0]}.jsonl"
    if meta0.is_file():
        for line in meta0.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("event") == "export_done":
                pr = row.get("parallel_rank") or {}
                pp = int(pr.get("mimo_pp_size") or pr.get("ps_pp_size") or 0)
                if pp > 0:
                    return pp
    return 8 if len(ranks) >= 8 and len(ranks) % 8 == 0 else len(ranks)


def parse_trace_run(
    run_dir: Path,
    analysis_dir: Path,
    *,
    pp_stages: int | None = None,
    steps: str | None = None,
) -> tuple[int, int]:
    """Parse all rank Chrome traces in parallel via parse_bd_trace.py."""
    traces_dir = run_dir / "traces" if (run_dir / "traces").is_dir() else run_dir
    analysis_dir.mkdir(parents=True, exist_ok=True)
    prefix, ranks = _discover_traces(traces_dir)
    pp = _detect_pp_stages_from_meta(traces_dir, ranks, pp_stages)
    world_size = len(ranks)
    if world_size % pp != 0:
        raise ValueError(f"world_size={world_size} is not divisible by pp_stages={pp}")
    num_dp = world_size // pp

    def _run_rank(rank: int, ref: Path | None) -> None:
        cmd = [
            sys.executable,
            str(PARSE_SCRIPT),
            str(traces_dir / f"{prefix}_rank{rank}.pt.trace.json"),
            str(traces_dir / f"meta_rank{rank}.jsonl"),
            str(rank),
            str(analysis_dir / f"r{rank}.json"),
        ]
        if ref is not None:
            cmd.append(str(ref))
        cmd.extend(["--pp-stages", str(pp)])
        if steps:
            cmd.extend(["--steps", steps])
        subprocess.run(cmd, check=True)

    # Parse stage-0 reference rank of each DP replica first, then remaining ranks in parallel
    stage0_ranks = [dp * pp for dp in range(num_dp)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, num_dp)) as ex:
        list(ex.map(lambda r: _run_rank(r, None), stage0_ranks))

    non_stage0 = [
        (r, analysis_dir / f"r{(r // pp) * pp}.json") for r in ranks if r % pp != 0
    ]
    if non_stage0:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(16, len(non_stage0))
        ) as ex:
            futs = [ex.submit(_run_rank, r, ref) for r, ref in non_stage0]
            for f in futs:
                f.result()
    return world_size, pp


def _load_analysis(analysis_dir: Path) -> tuple[list[dict[str, Any]], int, int]:
    rank_files = sorted(
        analysis_dir.glob("r*.json"),
        key=lambda p: int(p.stem[1:]) if p.stem[1:].isdigit() else 10**9,
    )
    rank_files = [p for p in rank_files if p.stem[1:].isdigit()]
    if not rank_files:
        raise FileNotFoundError(f"No r<rank>.json files found under {analysis_dir}")
    ranks = [_read(p) for p in rank_files]
    world_size = len(ranks)
    pp = int(ranks[0].get("pp_stages") or (8 if world_size % 8 == 0 else world_size))
    return ranks, world_size, pp


def _resolve_step(ranks: list[dict[str, Any]], step: int | None) -> int:
    available = sorted(int(k) for k in ranks[0]["steps"].keys())
    if not available:
        raise RuntimeError("No parsed steps found in analysis JSON")
    if step is None:
        return available[-1]
    if step not in available:
        raise ValueError(f"Requested step={step} not in available steps {available}")
    return step


def _vit_color_name(item: dict[str, Any]) -> str:
    role = item.get("role")
    if role == "vit_fwd_p1":
        return "ViT F phase1 span"
    if role == "vit_fwd_bubble":
        return "ViT F at A hook"
    if role == "vit_bwd_bubble":
        return "ViT B/D hook"
    if role == "vit_bwd_p3":
        return "ViT B in P3"
    k = item.get("kind", "")
    if k in ("p3_bwd", "p3_win_bwd", "p3_win"):
        return "ViT B in P3"
    if "bwd" in k or k == "owner_b":
        return "ViT B/D hook"
    if k.startswith("bubble_enc"):
        return "ViT F at A hook"
    return "ViT F phase1 span"


def compute_bubble_summary(
    ranks: list[dict[str, Any]],
    step: int,
    pp: int,
    *,
    is_baseline_nobubble: bool = False,
) -> dict[str, Any]:
    """Compute per-stage bubble widths, ViT bubble-hiding ratios, and calibration suggestions."""
    world_size = len(ranks)
    num_dp = world_size // pp
    step_k = str(step)

    replicas = []
    stage_pre_ms: list[list[float]] = [[] for _ in range(pp)]
    stage_aw0_ms: list[list[float]] = [[] for _ in range(pp)]
    stage_ob_ms: list[list[float]] = [[] for _ in range(pp)]

    tot_vit_fwd_all = 0.0
    tot_vit_fwd_in_pp = 0.0
    tot_vit_fwd_bubble_role = 0.0
    tot_vit_bwd_all = 0.0
    tot_vit_bwd_in_pp = 0.0
    tot_vit_bwd_bubble_role = 0.0
    tot_vit_fwd_patches = 0

    for dp in range(num_dp):
        sub = ranks[dp * pp : (dp + 1) * pp]
        ds = [r["steps"][step_k] for r in sub]
        step_s = (ds[0]["S1"] - ds[0]["S0"]) / 1e6
        head_s = (ds[0]["llm_start"] - ds[0]["S0"]) / 1e6
        llm_s = (ds[0]["llm_end"] - ds[0]["llm_start"]) / 1e6
        tail_s = (ds[0]["S1"] - ds[0]["llm_end"]) / 1e6
        opt_spans = ds[0]["phases"].get("optimizer/step", {}).get("cpu", [])
        opt_s = sum(b - a for a, b in opt_spans) / 1e6
        fin_spans = ds[0]["phases"].get("grad/finalize", {}).get("cpu", [])
        fin_s = sum(b - a for a, b in fin_spans) / 1e6

        per_stage = []
        for s_idx, d in enumerate(ds):
            pre_ms = max(0.0, d.get("raw_start_bubble_s", 0.0) * 1000.0)
            aw0_ms = max(0.0, d.get("aw0_win_s", 0.0) * 1000.0)
            ob_ms = max(0.0, d.get("raw_end_bubble_s", 0.0) * 1000.0)
            stage_pre_ms[s_idx].append(pre_ms)
            stage_aw0_ms[s_idx].append(aw0_ms)
            stage_ob_ms[s_idx].append(ob_ms)

            vit_f_p1 = 0.0
            vit_f_bub = 0.0
            vit_f_in_pp = 0.0
            vit_b_bub = 0.0
            vit_b_p3 = 0.0
            vit_b_in_pp = 0.0
            for v in d.get("vit", ()):
                cname = _vit_color_name(v)
                busy = float(v.get("busy_s", 0.0))
                in_pp = float(v.get("inside_pp_busy_s", 0.0))
                if cname == "ViT F phase1 span":
                    vit_f_p1 += busy
                    vit_f_in_pp += in_pp
                elif cname == "ViT F at A hook":
                    vit_f_bub += busy
                    vit_f_in_pp += in_pp
                elif cname == "ViT B/D hook":
                    vit_b_bub += busy
                    vit_b_in_pp += in_pp
                else:
                    vit_b_p3 += busy
                    vit_b_in_pp += in_pp

            tot_vit_fwd_all += vit_f_p1 + vit_f_bub
            tot_vit_fwd_in_pp += vit_f_in_pp
            tot_vit_fwd_bubble_role += vit_f_bub
            tot_vit_bwd_all += vit_b_bub + vit_b_p3
            tot_vit_bwd_in_pp += vit_b_in_pp
            tot_vit_bwd_bubble_role += vit_b_bub
            tot_vit_fwd_patches += int(d.get("vit_fwd_patches") or 0)

            per_stage.append(
                {
                    "stage": s_idx,
                    "rank": sub[s_idx]["rank"],
                    "pre_win_ms": round(pre_ms, 1),
                    "aw0_win_ms": round(aw0_ms, 1),
                    "ob_win_ms": round(ob_ms, 1),
                    "vit_fwd_p1_ms": round(vit_f_p1 * 1000.0, 1),
                    "vit_fwd_bubble_ms": round(vit_f_bub * 1000.0, 1),
                    "vit_bwd_bubble_ms": round(vit_b_bub * 1000.0, 1),
                    "vit_bwd_p3_ms": round(vit_b_p3 * 1000.0, 1),
                    "vit_inside_pp_ms": round((vit_f_in_pp + vit_b_in_pp) * 1000.0, 1),
                }
            )

        replicas.append(
            {
                "dp": dp,
                "step_s": round(step_s, 3),
                "head_s": round(head_s, 3),
                "llm_pp_s": round(llm_s, 3),
                "tail_s": round(tail_s, 3),
                "grad_finalize_s": round(fin_s, 3),
                "optimizer_s": round(opt_s, 3),
                "stages": per_stage,
            }
        )

    avg_pre = [round(sum(xs) / len(xs), 1) for xs in stage_pre_ms]
    avg_aw0 = [round(sum(xs) / len(xs), 1) for xs in stage_aw0_ms]
    avg_ob = [round(sum(xs) / len(xs), 1) for xs in stage_ob_ms]

    # Recommended safety-margined calibration caps (most accurate when measured on a NoBubble run)
    rec_pre = [
        round(avg_pre[s] * 0.55, 0) if s >= pp // 2 and avg_pre[s] >= 250.0 else 0.0
        for s in range(pp)
    ]
    rec_aw0 = [round(avg_aw0[s] * 0.80, 0) if s < pp - 1 else 0.0 for s in range(pp)]
    rec_bwd = [round(avg_ob[s] * 0.90, 0) if s > 0 else 0.0 for s in range(pp)]
    rec_late = round(rec_bwd[1], 0) if pp >= 2 else 0.0

    fwd_ms_per_kpatch = (
        round((tot_vit_fwd_all * 1000.0) / (tot_vit_fwd_patches / 1000.0), 2)
        if tot_vit_fwd_patches > 0
        else None
    )
    bwd_ms_per_kpatch = (
        round((tot_vit_bwd_all * 1000.0) / (tot_vit_fwd_patches / 1000.0), 2)
        if tot_vit_fwd_patches > 0 and tot_vit_bwd_all > 0
        else None
    )

    tot_vit_all = tot_vit_fwd_all + tot_vit_bwd_all
    tot_vit_in_pp = tot_vit_fwd_in_pp + tot_vit_bwd_in_pp
    return {
        "step": step,
        "world_size": world_size,
        "pp_stages": pp,
        "num_dp": num_dp,
        "is_baseline_nobubble": is_baseline_nobubble,
        "has_device_kernels": all(
            r["steps"][step_k].get("has_device_kernels", True) for r in ranks
        ),
        "replicas": replicas,
        "measured_avg_windows_ms": {
            "pre_win_ms": avg_pre,
            "aw0_win_ms": avg_aw0,
            "ob_win_ms": avg_ob,
        },
        "vit_gpu_busy_summary": {
            "vit_fwd_total_s": round(tot_vit_fwd_all, 3),
            "vit_fwd_bubble_role_s": round(tot_vit_fwd_bubble_role, 3),
            "vit_fwd_inside_pp_s": round(tot_vit_fwd_in_pp, 3),
            "vit_fwd_hidden_pct": (
                round(100.0 * tot_vit_fwd_in_pp / tot_vit_fwd_all, 1)
                if tot_vit_fwd_all > 0
                else 0.0
            ),
            "vit_bwd_total_s": round(tot_vit_bwd_all, 3),
            "vit_bwd_bubble_role_s": round(tot_vit_bwd_bubble_role, 3),
            "vit_bwd_inside_pp_s": round(tot_vit_bwd_in_pp, 3),
            "vit_bwd_hidden_pct": (
                round(100.0 * tot_vit_bwd_in_pp / tot_vit_bwd_all, 1)
                if tot_vit_bwd_all > 0
                else 0.0
            ),
            "vit_total_s": round(tot_vit_all, 3),
            "vit_inside_pp_s": round(tot_vit_in_pp, 3),
            "vit_total_hidden_pct": (
                round(100.0 * tot_vit_in_pp / tot_vit_all, 1)
                if tot_vit_all > 0
                else 0.0
            ),
            "vit_fwd_patches_total": tot_vit_fwd_patches,
            "measured_fwd_ms_per_kpatch": fwd_ms_per_kpatch,
            "measured_bwd_ms_per_kpatch": bwd_ms_per_kpatch,
        },
        "recommended_calibration_env": {
            "VB_V2_PRE_CAP_MS": ",".join(str(int(x)) for x in rec_pre),
            "VB_V2_AW0_CAP_MS": ",".join(str(int(x)) for x in rec_aw0),
            "VB_V2_BWD_CAP_MS": ",".join(str(int(x)) for x in rec_bwd),
            "VB_V2_LATE_BWD_CAP_MS": str(int(rec_late)),
            "VB_V2_FWD_MS_PER_KPATCH": (
                str(fwd_ms_per_kpatch) if fwd_ms_per_kpatch is not None else "7.40"
            ),
            "VB_V2_BWD_MS_PER_KPATCH": (
                str(bwd_ms_per_kpatch) if bwd_ms_per_kpatch is not None else "22.60"
            ),
        },
    }


def _print_summary(
    label: str, summary: dict[str, Any], *, show_calibration: bool = True
) -> None:
    print(
        f"\n==================== {label} (Step {summary['step']}, WS={summary['world_size']}, PP={summary['pp_stages']}) ===================="
    )
    for rep in summary["replicas"]:
        print(
            f"  DP{rep['dp']}: step={rep['step_s']:.3f}s | head(P1)={rep['head_s']:.3f}s | "
            f"LLM_PP={rep['llm_pp_s']:.3f}s | tail(P3+opt)={rep['tail_s']:.3f}s "
            f"(finalize={rep['grad_finalize_s']:.3f}s, opt={rep['optimizer_s']:.3f}s)"
        )
        for st in rep["stages"]:
            print(
                f"    S{st['stage']}(r{st['rank']}): pre={st['pre_win_ms']:6.1f}ms aw0={st['aw0_win_ms']:6.1f}ms "
                f"ob={st['ob_win_ms']:6.1f}ms | ViT[F_p1={st['vit_fwd_p1_ms']:6.1f} F_bub={st['vit_fwd_bubble_ms']:6.1f} "
                f"B_bub={st['vit_bwd_bubble_ms']:6.1f} B_p3={st['vit_bwd_p3_ms']:6.1f} in_pp={st['vit_inside_pp_ms']:6.1f}ms]"
            )
    v = summary["vit_gpu_busy_summary"]
    print(
        f"  ViT Busy (all ranks): Fwd={v['vit_fwd_total_s']:.3f}s (inside PP: {v['vit_fwd_inside_pp_s']:.3f}s / {v['vit_fwd_hidden_pct']:.1f}%, A-hook={v['vit_fwd_bubble_role_s']:.3f}s) | "
        f"Bwd={v['vit_bwd_total_s']:.3f}s (inside PP: {v['vit_bwd_inside_pp_s']:.3f}s / {v['vit_bwd_hidden_pct']:.1f}%, B/D-hook={v['vit_bwd_bubble_role_s']:.3f}s) | "
        f"Total hidden in PP={v['vit_total_hidden_pct']:.1f}%"
    )
    if v["measured_fwd_ms_per_kpatch"] is not None:
        print(
            f"  ViT Throughput: patches={v['vit_fwd_patches_total']}, "
            f"measured_fwd={v['measured_fwd_ms_per_kpatch']} ms/kpatch, "
            f"measured_bwd={v['measured_bwd_ms_per_kpatch']} ms/kpatch"
        )
    if not summary.get("has_device_kernels", True):
        print(
            "  NOTE: Trace lacks device kernel events (CPU annotation spans only). Capture 1 step (e.g. TRACE_STEPS=3) for exact device calibration."
        )
    elif show_calibration:
        w = summary["measured_avg_windows_ms"]
        rec = summary["recommended_calibration_env"]
        note = (
            "(from pure NoBubble LLM windows)"
            if summary["is_baseline_nobubble"]
            else "(estimated from active run; use NoBubble trace for cleanest LLM-only caps)"
        )
        print(f"  Measured avg windows {note}:")
        print(
            f"    pre_win_ms={w['pre_win_ms']}  aw0_win_ms={w['aw0_win_ms']}  ob_win_ms={w['ob_win_ms']}"
        )
        print("  Recommended calibration env exports:")
        for k, val in rec.items():
            print(f"    export {k}={val}")


def draw_panel(
    ax,
    ranks: list[dict[str, Any]],
    step: int,
    view: str,
    arm_label: str,
    pp: int,
    *,
    xlim_override: tuple[float, float] | None = None,
) -> None:
    """Draw one PP-stage Gantt panel for a single DP replica."""
    ds = [r["steps"][str(step)] for r in ranks]
    dp = ranks[0].get("dp_rank", ranks[0]["rank"] // pp)
    origin = ds[0]["llm_end"] if view == "tail" else ds[0]["S0"]
    step_s = (ds[0]["S1"] - ds[0]["S0"]) / 1e6
    head_s = (ds[0]["llm_start"] - ds[0]["S0"]) / 1e6
    tail_s = (ds[0]["S1"] - ds[0]["llm_end"]) / 1e6
    llm_s = (ds[0]["llm_end"] - ds[0]["llm_start"]) / 1e6

    if xlim_override is not None:
        limit = xlim_override
    else:
        limit = {
            "head": (0.0, max(2.5, min(step_s, head_s + llm_s * 0.45))),
            "full": (0.0, max((d["S1"] - origin) / 1e6 for d in ds) + 0.25),
            "tail": (-max(2.0, llm_s * 0.40), max(1.5, tail_s + 0.25)),
        }[view]

    def bar(span, stage, name, *, dist=0.0, height=0.44, highlight=False, label=None):
        a, b = ((v - origin) / 1e6 for v in span)
        if b <= limit[0] or a >= limit[1]:
            return
        ax.broken_barh(
            [(a, b - a)],
            (stage + dist - height / 2, height),
            facecolors=COLORS[name],
            edgecolors="#101e2d" if highlight else "none",
            linewidth=0.85 if highlight else 0.0,
            zorder=3,
        )
        if (
            label
            and (min(b, limit[1]) - max(a, limit[0])) / max(1e-6, limit[1] - limit[0])
            > 0.025
        ):
            ax.text(
                (max(a, limit[0]) + min(b, limit[1])) / 2,
                stage + dist,
                label,
                color=(
                    "white"
                    if name in ("ViT F at A hook", "ViT B in P3", "ViT B/D hook")
                    else "#282321"
                ),
                ha="center",
                va="center",
                fontsize=7.0,
                fontweight="bold",
                clip_on=True,
                zorder=4,
            )

    for stage, d in enumerate(ds):
        for e in d["ops"]:
            bar(e["span"], stage, "LLM " + e["kind"])
        for e in d["vit"]:
            name = _vit_color_name(e)
            mb = e.get("mb")
            lbl = (
                str(mb)
                if (view != "full" and mb is not None and name != "ViT F phase1 span")
                else None
            )
            bar(e["span"], stage, name, label=lbl)
        for b in d.get("batches", ()):
            if b.get("device_span"):
                bar(
                    b["device_span"],
                    stage,
                    (
                        "PP communication span"
                        if b["role"] == "pp"
                        else "vision transfer or gather"
                    ),
                    dist=0.30,
                    height=0.10,
                )
        for c in d.get("collectives", ()):
            if (
                c.get("group_size")
                and c["group_size"] >= pp
                and "AllGather" in c["name"]
            ):
                bar(
                    c["span"],
                    stage,
                    "vision transfer or gather",
                    dist=0.30,
                    height=0.10,
                )
        for span in d.get("phases", {}).get("optimizer/step", {}).get("cpu", ()):
            bar(span, stage, "optimizer CPU", dist=0.43, height=0.08)

    if view == "head":
        ax.axvline(
            (ds[0]["llm_start"] - origin) / 1e6,
            color="#554656",
            linestyle="--",
            linewidth=0.9,
            zorder=5,
        )
    elif view == "tail":
        ax.axvline(0.0, color="#554656", linestyle="--", linewidth=0.9, zorder=5)
    else:
        ax.axvline(
            (ds[0]["llm_start"] - origin) / 1e6,
            color="#554656",
            linestyle="--",
            linewidth=0.8,
            zorder=5,
        )
        ax.axvline(
            (ds[0]["llm_end"] - origin) / 1e6,
            color="#554656",
            linestyle="--",
            linewidth=0.8,
            zorder=5,
        )

    sub_stat = (
        f"head={head_s:.2f}s"
        if view == "head"
        else (
            f"tail={tail_s:.2f}s"
            if view == "tail"
            else f"step={step_s:.2f}s  (head={head_s:.2f}s, LLM={llm_s:.2f}s, tail={tail_s:.2f}s)"
        )
    )
    ax.set_title(
        f"{arm_label}  |  DP{dp} (r{ranks[0]['rank']}..r{ranks[-1]['rank']})  |  {sub_stat}",
        fontsize=9.5,
        pad=6,
    )
    ax.set_yticks(range(pp))
    ax.set_yticklabels([f"S{i}" for i in range(pp)], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(*limit)
    ax.set_ylim(pp - 0.35, -0.65)
    span_x = limit[1] - limit[0]
    tick = 1.0 if span_x <= 12 else 2.0 if span_x <= 25 else 5.0
    ax.xaxis.set_major_locator(MultipleLocator(tick))
    ax.grid(axis="x", color="#e2e8f0", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


def render_figures(
    analysis_dir: Path,
    out_dir: Path,
    *,
    step: int | None = None,
    arm_label: str = "Bubble + Offload",
    baseline_dir: Path | None = None,
    baseline_label: str = "NoBubble",
) -> dict[str, Any]:
    """Render overview Gantt figure, optional side-by-side comparison, and save JSON summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#cbd5e1"})
    comb, world_size, pp = _load_analysis(analysis_dir)
    step = _resolve_step(comb, step)
    num_dp = world_size // pp

    summary = compute_bubble_summary(
        comb,
        step,
        pp,
        is_baseline_nobubble=(
            baseline_dir is None
            and not any(
                _vit_color_name(v) in ("ViT F at A hook", "ViT B/D hook")
                for r in comb
                for v in r["steps"][str(step)]["vit"]
            )
        ),
    )
    _print_summary(arm_label, summary, show_calibration=True)

    # 1. Single-arm 3 x num_dp overview (Full + Head + Tail across all DP replicas)
    fig = plt.figure(figsize=(max(11.0, 9.0 * num_dp), max(9.0, 2.2 * pp + 3.0)))
    gs = fig.add_gridspec(
        3, num_dp, height_ratios=[1.05, 1.0, 1.0], hspace=0.45, wspace=0.14
    )
    full_max = max(
        (
            comb[pp * dp]["steps"][str(step)]["S1"]
            - comb[pp * dp]["steps"][str(step)]["S0"]
        )
        / 1e6
        for dp in range(num_dp)
    )
    head_max = max(
        (
            comb[pp * dp]["steps"][str(step)]["llm_start"]
            - comb[pp * dp]["steps"][str(step)]["S0"]
        )
        / 1e6
        + 0.42
        * (
            comb[pp * dp]["steps"][str(step)]["llm_end"]
            - comb[pp * dp]["steps"][str(step)]["llm_start"]
        )
        / 1e6
        for dp in range(num_dp)
    )
    tail_left = -max(
        2.0,
        max(
            0.40
            * (
                comb[pp * dp]["steps"][str(step)]["llm_end"]
                - comb[pp * dp]["steps"][str(step)]["llm_start"]
            )
            / 1e6
            for dp in range(num_dp)
        ),
    )
    tail_right = max(
        1.5,
        max(
            (
                comb[pp * dp]["steps"][str(step)]["S1"]
                - comb[pp * dp]["steps"][str(step)]["llm_end"]
            )
            / 1e6
            + 0.25
            for dp in range(num_dp)
        ),
    )

    for dp in range(num_dp):
        sub = comb[pp * dp : pp * (dp + 1)]
        draw_panel(
            fig.add_subplot(gs[0, dp]),
            sub,
            step,
            "full",
            f"Full Step · {arm_label}",
            pp,
            xlim_override=(0.0, full_max + 0.3),
        )
        draw_panel(
            fig.add_subplot(gs[1, dp]),
            sub,
            step,
            "head",
            f"Head (Warmup) · {arm_label}",
            pp,
            xlim_override=(0.0, min(full_max, head_max)),
        )
        draw_panel(
            fig.add_subplot(gs[2, dp]),
            sub,
            step,
            "tail",
            f"Tail (Cooldown + P3) · {arm_label}",
            pp,
            xlim_override=(tail_left, tail_right),
        )

    fig.suptitle(
        f"{arm_label} Per-Stage PP Gantt (PP={pp}, DP={num_dp})  |  Step {step}",
        y=0.985,
        fontsize=14,
        fontweight="bold",
    )
    fig.legend(
        handles=[Patch(facecolor=c, label=n) for n, c in COLORS.items()],
        loc="lower center",
        frameon=False,
        ncol=5,
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.subplots_adjust(top=0.92, bottom=0.08, left=0.055, right=0.99)
    overview_path = out_dir / f"gantt_overview_step{step}.png"
    fig.savefig(overview_path, dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"SAVED {overview_path}")

    report: dict[str, Any] = {"arm": summary}

    # 2. Optional side-by-side comparison vs baseline
    if baseline_dir is not None:
        base, b_ws, b_pp = _load_analysis(baseline_dir)
        b_step = step if str(step) in base[0]["steps"] else _resolve_step(base, None)
        base_summary = compute_bubble_summary(
            base, b_step, b_pp, is_baseline_nobubble=True
        )
        _print_summary(baseline_label, base_summary, show_calibration=True)
        report["baseline"] = base_summary

        arms = {baseline_label: (base, b_pp, b_step), arm_label: (comb, pp, step)}
        full_cmp_max = max(
            (
                ranks[r_pp * dp]["steps"][str(r_step)]["S1"]
                - ranks[r_pp * dp]["steps"][str(r_step)]["S0"]
            )
            / 1e6
            for ranks, r_pp, r_step in arms.values()
            for dp in range(len(ranks) // r_pp)
        )
        head_cmp_max = max(
            (
                ranks[r_pp * dp]["steps"][str(r_step)]["llm_start"]
                - ranks[r_pp * dp]["steps"][str(r_step)]["S0"]
            )
            / 1e6
            + 0.42
            * (
                ranks[r_pp * dp]["steps"][str(r_step)]["llm_end"]
                - ranks[r_pp * dp]["steps"][str(r_step)]["llm_start"]
            )
            / 1e6
            for ranks, r_pp, r_step in arms.values()
            for dp in range(len(ranks) // r_pp)
        )
        tail_cmp_right = max(
            (
                ranks[r_pp * dp]["steps"][str(r_step)]["S1"]
                - ranks[r_pp * dp]["steps"][str(r_step)]["llm_end"]
            )
            / 1e6
            + 0.3
            for ranks, r_pp, r_step in arms.values()
            for dp in range(len(ranks) // r_pp)
        )

        rows = max(len(ranks) // r_pp for ranks, r_pp, _ in arms.values())
        for view, xlim in [
            ("head", (0.0, min(full_cmp_max, head_cmp_max))),
            ("tail", (tail_left, max(1.8, tail_cmp_right))),
            ("full", (0.0, full_cmp_max + 0.35)),
        ]:
            fig, axs = plt.subplots(
                rows, 2, figsize=(16.5, max(4.8, 3.8 * rows)), squeeze=False
            )
            for col, (lbl, (ranks, r_pp, r_step)) in enumerate(arms.items()):
                r_dp = len(ranks) // r_pp
                for dp in range(r_dp):
                    draw_panel(
                        axs[dp, col],
                        ranks[r_pp * dp : r_pp * (dp + 1)],
                        r_step,
                        view,
                        lbl,
                        r_pp,
                        xlim_override=xlim,
                    )
            fig.suptitle(
                f"{baseline_label} vs {arm_label}  |  {view}  |  step {step}",
                y=0.98,
                fontsize=14,
                fontweight="bold",
            )
            xlabel = (
                "Seconds from each replica's stage 0 LLM backward end"
                if view == "tail"
                else "Seconds from each replica's stage 0 step entry"
            )
            fig.supxlabel(xlabel, y=0.095, fontsize=10)
            fig.legend(
                handles=[Patch(facecolor=c, label=n) for n, c in COLORS.items()],
                loc="lower center",
                frameon=False,
                ncol=5,
                fontsize=8.5,
                bbox_to_anchor=(0.5, 0.015),
            )
            fig.subplots_adjust(
                top=0.89, bottom=0.17, left=0.06, right=0.99, hspace=0.40, wspace=0.14
            )
            out_png = out_dir / f"compare_{view}_step{step}.png"
            fig.savefig(out_png, dpi=160, facecolor="white", bbox_inches="tight")
            plt.close(fig)
            print(f"SAVED {out_png}")

    summary_path = out_dir / f"bubble_summary_step{step}.json"
    summary_path.write_text(json.dumps(report, indent=2))
    print(f"SAVED {summary_path}")
    return report


def main() -> None:
    """CLI entrypoint for trace parsing, bubble analysis, and PP Gantt rendering."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--trace-run",
        type=Path,
        default=None,
        help="Raw trace run directory containing traces/.",
    )
    p.add_argument(
        "--baseline-trace-run",
        type=Path,
        default=None,
        help="Optional baseline trace run directory to parse & compare.",
    )
    p.add_argument(
        "--analysis", type=Path, default=None, help="Parsed r0..rN.json directory."
    )
    p.add_argument(
        "--baseline-analysis",
        type=Path,
        default=None,
        help="Optional parsed baseline r0..rN.json directory.",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Directory for rendered PNG figures and summary JSON.",
    )
    p.add_argument(
        "--step",
        type=int,
        default=None,
        help="Step number to render (defaults to last captured step).",
    )
    p.add_argument(
        "--pp-stages",
        type=int,
        default=None,
        help="Override PP stages (auto-detected from trace metadata by default).",
    )
    p.add_argument(
        "--steps",
        type=str,
        default=None,
        help="Optional comma-separated steps to parse.",
    )
    p.add_argument("--arm-label", default="Bubble + Offload")
    p.add_argument("--baseline-label", default="NoBubble")
    p.add_argument("--parse-only", action="store_true")
    args = p.parse_args()

    analysis_dir = args.analysis
    if args.trace_run is not None:
        analysis_dir = analysis_dir or (args.trace_run / "analysis")
        parse_trace_run(
            args.trace_run, analysis_dir, pp_stages=args.pp_stages, steps=args.steps
        )

    baseline_dir = args.baseline_analysis
    if args.baseline_trace_run is not None:
        baseline_dir = baseline_dir or (args.baseline_trace_run / "analysis")
        parse_trace_run(
            args.baseline_trace_run,
            baseline_dir,
            pp_stages=args.pp_stages,
            steps=args.steps,
        )

    if args.parse_only:
        return
    if analysis_dir is None:
        raise ValueError("Provide --analysis or --trace-run")
    out_dir = args.output or (
        args.trace_run / "figures"
        if args.trace_run
        else analysis_dir.parent / "figures"
    )
    render_figures(
        analysis_dir,
        out_dir,
        step=args.step,
        arm_label=args.arm_label,
        baseline_dir=baseline_dir,
        baseline_label=args.baseline_label,
    )


if __name__ == "__main__":
    main()
