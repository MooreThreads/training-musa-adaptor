"""Parse per-rank Chrome traces from entry_trace.py into compact bubble-analysis JSON.

Supports both mimo_bubble/* (TMA / MCore BubbleScheduleEngine) and legacy
vb/* record_function prefixes, as well as NoBubble (VB_MODE=off) runs
via vit/fwd and mimo/enc_bwd fallback annotations. Automatically adapts
to arbitrary pp_stages, world_size, microbatch count, and captured
step indices.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import json
import math
import re
from pathlib import Path
from typing import Any

_MB_VIT_RE = re.compile(
    r"^(?:mimo_bubble|vb)/"
    r"(enc_p1|enc_p1_ng|enc_p1_chunked|enc_split|enc_d0|"
    r"bubble_enc|bubble_enc_ng|bubble_enc_chunked|"
    r"owner_b|bubble_bwd|d0_bwd|bd_bwd|p3_bwd)"
    r"_mb(\d+)(?:_c(\d+))?$"
)
_WIN_VIT_RE = re.compile(
    r"^(?:mimo_bubble|vb)/" r"(enc_p1_win|p3_win_bwd|p3_win)_s(\d+)(?:_c(\d+))?$"
)
_STEP_RE = re.compile(r"^cv0/step(\d+)$")
_COMM_RE = re.compile(r"mccl|nccl", re.I)
_COLL_RE = re.compile(r"ReduceScatter|AllGather|AllReduce", re.I)

PHASE_NAMES = (
    "mimo/enc_fwd",
    "mimo/enc_bwd",
    "mimo/llm",
    "grad/finalize",
    "optimizer/step",
    "grad/zero",
    "mimo/sched",
    "data/get_batch",
    "data/prepare",
    "data/async_resolve",
    "mimo_bubble/b_send",
    "mimo_bubble/b_send_drain",
    "offload/commit",
    "offload/ensure_loaded",
    "offload/reload",
    "offload/prefetch",
)


def merge_intervals(intervals: list[list[float]]) -> list[list[float]]:
    out: list[list[float]] = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(b, out[-1][1])
        else:
            out.append([a, b])
    return out


def duration_s(intervals: list[list[float]]) -> float:
    return sum(b - a for a, b in merge_intervals(intervals)) / 1e6


def clipped(intervals: list[list[float]], a: float, b: float) -> list[list[float]]:
    return [[max(x, a), min(y, b)] for x, y in intervals if y > a and x < b]


def _classify_vit_role(kind: str) -> str:
    if kind in (
        "enc_p1",
        "enc_p1_ng",
        "enc_p1_chunked",
        "enc_p1_win",
        "enc_split",
        "enc_d0",
    ):
        return "vit_fwd_p1"
    if kind in ("bubble_enc", "bubble_enc_ng", "bubble_enc_chunked"):
        return "vit_fwd_bubble"
    if kind in ("owner_b", "bubble_bwd", "d0_bwd", "bd_bwd"):
        return "vit_bwd_bubble"
    return "vit_bwd_p3"


def _detect_topology(
    export: dict[str, Any], rank: int, pp_stages_override: int | None
) -> tuple[int, int, int, int]:
    pr = export.get("parallel_rank") or {}
    he = export.get("host_env") or {}
    world_size = int(pr.get("world_size") or he.get("WORLD_SIZE") or 8)
    pp_stages = pp_stages_override or int(
        pr.get("mimo_pp_size") or pr.get("ps_pp_size") or 0
    )
    if pp_stages <= 0:
        pp_stages = 8 if world_size >= 8 else world_size
    stage = pr.get("mimo_pp_rank")
    if stage is None:
        stage = pr.get("ps_pp_rank")
    if stage is None:
        stage = rank % pp_stages
    dp_rank = pr.get("mimo_lang_dp_rank")
    if dp_rank is None:
        dp_rank = pr.get("ps_dp_rank")
    if dp_rank is None:
        dp_rank = rank // pp_stages
    return world_size, int(pp_stages), int(stage), int(dp_rank)


def parse_trace(
    trace_path: str | Path,
    meta_path: str | Path,
    rank: int,
    out_path: str | Path,
    ref_path: str | Path | None = None,
    *,
    pp_stages_override: int | None = None,
    steps_override: list[int] | None = None,
) -> dict[str, Any]:
    raw = json.loads(Path(trace_path).read_text())
    base = raw.get("baseTimeNanoseconds", 0) / 1000.0
    pg = {
        str(p["pg_name"]): p
        for p in raw.get("distributedInfo", {}).get("pg_config", [])
    }
    ev = [e for e in raw["traceEvents"] if e.get("ph") == "X"]
    del raw
    for e in ev:
        e["ts"] += base

    best: dict[tuple[str, Any], dict[str, Any]] = {}
    noid: list[dict[str, Any]] = []
    for e in ev:
        if e.get("cat") != "user_annotation" or e.get("tid") == 0:
            continue
        eid = e.get("args", {}).get("External id")
        if eid is None:
            noid.append(e)
            continue
        key = (e["name"], eid)
        if key not in best or e["ts"] < best[key]["ts"]:
            best[key] = e
    ann = list(best.values()) + noid
    by: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for e in ann:
        by[e["name"]].append(e)
    for es in by.values():
        es.sort(key=lambda x: x["ts"])

    kern = [e for e in ev if e.get("cat") == "kernel"]
    copies = [e for e in ev if e.get("cat") == "gpu_memcpy"]
    launches = sorted(
        (
            e
            for e in ev
            if "runtime" in str(e.get("cat"))
            and e.get("args", {}).get("correlation") is not None
        ),
        key=lambda x: x["ts"],
    )
    lts = [e["ts"] for e in launches]
    corr: dict[Any, list[dict[str, Any]]] = collections.defaultdict(list)
    for k in kern + copies:
        corr[k.get("args", {}).get("correlation")].append(k)

    def is_comm(e: dict[str, Any]) -> bool:
        return bool(_COMM_RE.search(e.get("name", "")))

    def iv_of(es: list[dict[str, Any]]) -> list[list[float]]:
        return merge_intervals([[e["ts"], e["ts"] + e.get("dur", 0.0)] for e in es])

    def device_events(a: float, b: float) -> list[dict[str, Any]]:
        ks: dict[int, dict[str, Any]] = {}
        lo = bisect.bisect_left(lts, a)
        hi = bisect.bisect_right(lts, b)
        for launch in launches[lo:hi]:
            for k in corr.get(launch["args"]["correlation"], ()):
                ks[id(k)] = k
        return list(ks.values())

    def span_of(ks: list[dict[str, Any]]) -> list[float] | None:
        if not ks:
            return None
        return [min(k["ts"] for k in ks), max(k["ts"] + k.get("dur", 0.0) for k in ks)]

    def inside(e: dict[str, Any], s0: float, s1: float) -> bool:
        return e["ts"] >= s0 - 1.0 and e["ts"] + e.get("dur", 0.0) <= s1 + 1.0

    def annotation_dev(e: dict[str, Any]) -> list[dict[str, Any]]:
        return device_events(e["ts"], e["ts"] + e.get("dur", 0.0))

    metas = [
        json.loads(line)
        for line in Path(meta_path).read_text().splitlines()
        if line.strip()
    ]
    export = next(v for v in metas if v.get("event") == "export_done")
    if not export.get("ok"):
        raise RuntimeError(f"Trace export failed for rank {rank}: {export}")

    world_size, pp_stages, stage, dp_rank = _detect_topology(
        export, rank, pp_stages_override
    )
    ref = json.loads(Path(ref_path).read_text()) if ref_path else None

    available_steps = sorted(
        int(sm.group(1)) for name in by if (sm := _STEP_RE.match(name)) is not None
    )
    if steps_override:
        steps = [s for s in steps_override if s in available_steps]
    else:
        meta_steps = [int(s) for s in (export.get("steps") or [])]
        steps = [s for s in meta_steps if s in available_steps] or available_steps
    if not steps:
        raise RuntimeError(f"No cv0/step* annotations found in {trace_path}")

    result: dict[str, Any] = {
        "rank": rank,
        "world_size": world_size,
        "pp_stages": pp_stages,
        "stage": stage,
        "dp_rank": dp_rank,
        "host": export.get("host"),
        "runtime_trace_bytes": export.get("bytes"),
        "calibration": export.get("calibration"),
        "steps": {},
    }

    for step in steps:
        sc = max(by[f"cv0/step{step}"], key=lambda x: x["dur"])
        s0, s1 = sc["ts"], sc["ts"] + sc["dur"]

        def anns(name: str, _s0: float = s0, _s1: float = s1) -> list[dict[str, Any]]:
            return [e for e in by.get(name, ()) if inside(e, _s0, _s1)]

        has_dev_kernels = bool(kern and launches)
        ops: list[dict[str, Any]] = []
        for kind, name in (("F", "llm/fwd"), ("B", "llm/bwd")):
            for j, e in enumerate(anns(name)):
                if has_dev_kernels:
                    ks = [
                        k
                        for k in annotation_dev(e)
                        if k.get("cat") == "kernel" and not is_comm(k)
                    ]
                    sp = span_of(ks)
                    if sp is None:
                        continue
                    busy = duration_s(iv_of(ks))
                else:
                    sp = [e["ts"], e["ts"] + e.get("dur", 0.0)]
                    busy = e.get("dur", 0.0) / 1e6
                ops.append({"kind": kind, "mb": j, "span": sp, "busy_s": busy})
        m = len([o for o in ops if o["kind"] == "F"])
        ops.sort(key=lambda o: o["span"][0])
        ownstart = min((o["span"][0] for o in ops), default=s0)
        ownend = max((o["span"][1] for o in ops), default=s1)

        if ref is not None and str(step) in ref.get("steps", {}):
            window = ref["steps"][str(step)]["pp_window"]
            origin = ref["steps"][str(step)]["S0"]
        else:
            window = [ownstart, ownend]
            origin = s0

        vit: list[dict[str, Any]] = []
        for name, es in by.items():
            m_mb = _MB_VIT_RE.match(name)
            m_win = _WIN_VIT_RE.match(name) if m_mb is None else None
            if m_mb is None and m_win is None:
                continue
            if m_mb is not None:
                kind, j_s, c_s = m_mb.groups()
                mb_val: int | None = int(j_s)
                chunk_val: int | None = int(c_s) if c_s is not None else None
            else:
                assert m_win is not None
                kind, _st_s, c_s = m_win.groups()
                mb_val = None
                chunk_val = int(c_s) if c_s is not None else None
            for e in es:
                if not inside(e, s0, s1):
                    continue
                ks = [
                    k
                    for k in annotation_dev(e)
                    if k.get("cat") == "kernel" and not is_comm(k)
                ]
                sp = span_of(ks)
                if sp is None:
                    continue
                ki = iv_of(ks)
                vit.append(
                    {
                        "kind": kind,
                        "role": _classify_vit_role(kind),
                        "mb": mb_val,
                        "chunk": chunk_val,
                        "span": sp,
                        "busy_s": duration_s(ki),
                        "inside_pp_busy_s": duration_s(
                            clipped(ki, window[0], window[1])
                        ),
                        "after_pp_busy_s": duration_s(clipped(ki, window[1], math.inf)),
                        "before_pp_busy_s": duration_s(
                            clipped(ki, -math.inf, window[0])
                        ),
                    }
                )

        # Fallback for NoBubble (VB_MODE=off) runs without mimo_bubble/* annotations
        if not vit:
            llm_spans = anns("mimo/llm")
            llm_cpu_end = max(
                (e["ts"] + e.get("dur", 0.0) for e in llm_spans), default=window[1]
            )
            for fallback_kind, ann_name in (
                ("enc_p1", "vit/fwd"),
                ("p3_bwd", "mimo/enc_bwd"),
            ):
                raw_es = [
                    e
                    for e in anns(ann_name)
                    if not (fallback_kind == "p3_bwd" and e["ts"] < llm_cpu_end - 1.0)
                ]
                # Drop nested annotations (e.g. inner checkpoint autograd.backward inside outer encoder backward)
                top_es: list[dict[str, Any]] = []
                max_end = -math.inf
                for e in sorted(raw_es, key=lambda x: (x["ts"], -x.get("dur", 0.0))):
                    e_end = e["ts"] + e.get("dur", 0.0)
                    if e_end <= max_end + 1.0:
                        continue
                    top_es.append(e)
                    max_end = e_end
                for j, e in enumerate(top_es):
                    if has_dev_kernels:
                        ks = [
                            k
                            for k in annotation_dev(e)
                            if k.get("cat") == "kernel" and not is_comm(k)
                        ]
                        sp = span_of(ks)
                        if sp is None:
                            continue
                        ki = iv_of(ks)
                    else:
                        sp = [e["ts"], e["ts"] + e.get("dur", 0.0)]
                        ki = [sp]
                    vit.append(
                        {
                            "kind": fallback_kind,
                            "role": _classify_vit_role(fallback_kind),
                            "mb": j,
                            "chunk": None,
                            "span": sp,
                            "busy_s": duration_s(ki),
                            "inside_pp_busy_s": duration_s(
                                clipped(ki, window[0], window[1])
                            ),
                            "after_pp_busy_s": duration_s(
                                clipped(ki, window[1], math.inf)
                            ),
                            "before_pp_busy_s": duration_s(
                                clipped(ki, -math.inf, window[0])
                            ),
                        }
                    )
        vit.sort(key=lambda o: o["span"][0])

        timers: list[dict[str, Any]] = []
        for name, es in by.items():
            if not name.startswith("vbtime/"):
                continue
            for e in es:
                if not inside(e, s0, s1):
                    continue
                ks = annotation_dev(e)
                ck = [k for k in ks if k.get("cat") == "kernel" and is_comm(k)]
                nk = [k for k in ks if k.get("cat") == "kernel" and not is_comm(k)]
                timers.append(
                    {
                        "kind": name[7:],
                        "cpu_span": [e["ts"], e["ts"] + e["dur"]],
                        "device_span": span_of(ks),
                        "comm_span": span_of(ck),
                        "compute_busy_s": duration_s(iv_of(nk)),
                        "comm_union_s": duration_s(iv_of(ck)),
                    }
                )

        batches: list[dict[str, Any]] = []
        for z in metas:
            if z.get("kind") != "vbcomm" or z.get("step") != step:
                continue
            es = anns(z["label"])
            if not es:
                continue
            e = es[0]
            ks = [
                k for k in annotation_dev(e) if k.get("cat") == "kernel" and is_comm(k)
            ]
            batches.append(
                {
                    "label": z["label"],
                    "role": z["role"],
                    "timers": z["timers"],
                    "ops": z["ops"],
                    "cpu_span": [e["ts"], e["ts"] + e["dur"]],
                    "device_span": span_of(ks),
                    "comm_union_s": duration_s(iv_of(ks)),
                    "kernels": [
                        [k["ts"], k["ts"] + k.get("dur", 0.0), k["name"]] for k in ks
                    ],
                }
            )

        phases: dict[str, Any] = {}
        for name in PHASE_NAMES:
            es = anns(name)
            ks_map = {id(k): k for e in es for k in annotation_dev(e)}
            ks = list(ks_map.values())
            ck = [k for k in ks if k.get("cat") == "kernel" and is_comm(k)]
            nk = [k for k in ks if k.get("cat") == "kernel" and not is_comm(k)]
            phases[name] = {
                "cpu": [[e["ts"], e["ts"] + e["dur"]] for e in es],
                "device_span": span_of(ks),
                "compute_busy_s": duration_s(iv_of(nk)),
                "comm_union_s": duration_s(iv_of(ck)),
                "comm_kernel_sum_s": sum(k.get("dur", 0.0) for k in ck) / 1e6,
                "longest_comm": sorted(
                    [[k["ts"], k["ts"] + k.get("dur", 0.0), k["name"]] for k in ck],
                    key=lambda z: z[1] - z[0],
                    reverse=True,
                )[:8],
            }

        collectives: list[dict[str, Any]] = []
        for k in kern:
            if not (s0 <= k["ts"] <= s1) or not _COLL_RE.search(k.get("name", "")):
                continue
            z = k.get("args", {})
            group = pg.get(str(z.get("Process Group Name")), {})
            dt = z.get("dtype")
            size = 4 if dt == "Float" else 2 if dt in ("BFloat16", "Half") else None
            in_nelems = z.get("In msg nelems")
            collectives.append(
                {
                    "name": k["name"],
                    "span": [k["ts"], k["ts"] + k.get("dur", 0.0)],
                    "duration_ms": k.get("dur", 0.0) / 1000.0,
                    "group_size": z.get("Group size"),
                    "dtype": dt,
                    "pg_name": z.get("Process Group Name"),
                    "group_ranks": group.get("ranks"),
                    "input_nelems": in_nelems,
                    "output_nelems": z.get("Out msg nelems"),
                    "input_bytes": (
                        in_nelems * size
                        if size and isinstance(in_nelems, int)
                        else None
                    ),
                }
            )

        gaps = [
            [a["span"][1], b["span"][0]]
            for a, b in zip(ops, ops[1:], strict=False)
            if b["span"][0] > a["span"][1]
        ]
        first_b = next((o for o in ops if o["kind"] == "B"), None)
        aw0_win_s = 0.0
        if first_b is not None:
            prev_f = [
                o
                for o in ops
                if o["kind"] == "F" and o["span"][1] <= first_b["span"][0]
            ]
            if prev_f:
                aw0_win_s = max(0.0, (first_b["span"][0] - prev_f[-1]["span"][1]) / 1e6)
        # Match vit/fwd meta rows with vit/fwd annotations to separate forward-only patches
        # from decoupled F+B recompute forward passes inside owner_b / p3 backward.
        vit_fwd_metas = [
            z for z in metas if z.get("kind") == "vit/fwd" and z.get("step") == step
        ]
        vit_fwd_anns = anns("vit/fwd")
        bwd_cpu_spans = [
            (e["ts"], e["ts"] + e.get("dur", 0.0))
            for name, es in by.items()
            if (
                (
                    (_mb_m := _MB_VIT_RE.match(name)) is not None
                    and _classify_vit_role(_mb_m.group(1)).startswith("vit_bwd")
                )
                or (
                    (_win_m := _WIN_VIT_RE.match(name)) is not None
                    and _classify_vit_role(_win_m.group(1)).startswith("vit_bwd")
                )
            )
            for e in es
            if inside(e, s0, s1)
        ]
        if vit_fwd_metas and len(vit_fwd_metas) == len(vit_fwd_anns) and bwd_cpu_spans:
            vit_fwd_patches = 0
            vit_recompute_patches = 0
            for z, ae in zip(vit_fwd_metas, vit_fwd_anns, strict=True):
                np_val = int(z.get("n_patches") or 0)
                in_bwd = any(a - 1.0 <= ae["ts"] <= b + 1.0 for a, b in bwd_cpu_spans)
                if in_bwd:
                    vit_recompute_patches += np_val
                else:
                    vit_fwd_patches += np_val
        else:
            vit_fwd_patches = sum(int(z.get("n_patches") or 0) for z in vit_fwd_metas)
            vit_recompute_patches = 0
        result["steps"][str(step)] = {
            "m": m,
            "S0": s0,
            "S1": s1,
            "origin": origin,
            "pp_window": window,
            "llm_start": ownstart,
            "llm_end": ownend,
            "raw_end_bubble_s": (window[1] - ownend) / 1e6,
            "raw_start_bubble_s": (ownstart - window[0]) / 1e6,
            "aw0_win_s": aw0_win_s,
            "has_device_kernels": has_dev_kernels,
            "vit_fwd_patches": vit_fwd_patches,
            "vit_recompute_patches": vit_recompute_patches,
            "ops": ops,
            "vit": vit,
            "timers": timers,
            "batches": batches,
            "phases": phases,
            "inter_llm_gaps": gaps,
            "collectives": collectives,
        }

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(result, separators=(",", ":")))
    print(
        f"PARSED rank={rank} stage={stage}/{pp_stages} dp={dp_rank} steps={steps} bytes={Path(out_path).stat().st_size}",
        flush=True,
    )
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace_path", type=Path)
    p.add_argument("meta_path", type=Path)
    p.add_argument("rank", type=int)
    p.add_argument("out_path", type=Path)
    p.add_argument("ref_path", type=Path, nargs="?", default=None)
    p.add_argument("--pp-stages", type=int, default=None)
    p.add_argument(
        "--steps",
        type=str,
        default=None,
        help="Comma-separated step numbers (auto-detected if omitted).",
    )
    args = p.parse_args()
    steps = [int(x) for x in args.steps.split(",") if x.strip()] if args.steps else None
    parse_trace(
        args.trace_path,
        args.meta_path,
        args.rank,
        args.out_path,
        args.ref_path,
        pp_stages_override=args.pp_stages,
        steps_override=steps,
    )


if __name__ == "__main__":
    main()
