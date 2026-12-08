#!/usr/bin/env python3
"""Run Megatron-Bridge unit tests on MUSA, one test file per pytest process.

Mirrors upstream ``tests/unit_tests/Launch_Unit_Tests_Core.sh``: plain pytest (no
torchrun), two visible devices per worker, ``tests/unit_tests`` minus ``diffusion``,
marker ``not pleasefixme``.  ``addopts`` is cleared (upstream's ``--pyargs`` would
reinterpret the file path) and every file runs in its own process, so the
module-level ``sys.modules`` mocking in ``test_compare_mask_handling.py`` cannot leak
into other files.  Four workers each own a pair of cards.

  --bridge   Megatron-Bridge source tree (for example v0.4.2); put on PYTHONPATH as
             ``<bridge>/src``, not installed
  --ml       Megatron-LM checkout supplying Megatron-Core (for example core_v0.19.0)
  --python   interpreter to use; defaults to the one running this script
  --engine   new  = training-musa-adaptor (activated through tma_pytest)
             none = no patches, the stock image
  --out      sweep directory; results/<slug>.json + .log, manifest.json

Megatron-Core reaches the tests through a shim directory (a ``megatron`` link and
dist-info for both selected checkouts) generated under ``<out>/mcore_shim``; the whole Megatron
checkout is not put on the path because its ``examples/`` and ``tools/`` would shadow
Bridge's own.  Each worker runs from its own scratch directory because Bridge's
conftest creates and removes ``./nemo_experiments`` in the working directory.
Results use sweep_megatron.py's record schema.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mcore_shim import bridge_version, make_shim, mcore_version  # noqa: E402
from sweep_megatron import (  # noqa: E402
    REPO_SRC,
    gpus_busy,
    parse_counts,
    parse_summary,
    set_engine_env,
    slugify,
)

DEFAULT_GROUPS = "0,1;2,3;4,5;6,7"


def bridge_slug(rel: str) -> str:
    return slugify(rel.replace("tests/unit_tests/", "tests/"))


def build_env(args, devices: str, index: int) -> dict:
    env = os.environ.copy()
    # upstream runs ``python -m pytest`` from the Bridge root, which puts that root on
    # sys.path (tests import ``scripts.performance``); append it since cwd is scratch
    parts = [str(args.bridge / "src"), str(args.shim), str(args.bridge)]
    if args.engine == "new":
        parts += [str(REPO_SRC), str(HERE)]  # the adaptor, and the tma_pytest module
    parts.extend(str(path) for path in args.extra_pythonpath)
    env["PYTHONPATH"] = ":".join(parts)
    # keep the Bridge release tree byte-for-byte untouched (no __pycache__ dirs)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # unbuffered so a file killed on timeout still leaves everything it printed
    env["PYTHONUNBUFFERED"] = "1"
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "1"
    set_engine_env(env, args.engine)
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    env["MUSA_VISIBLE_DEVICES"] = devices
    env["CUDA_VISIBLE_DEVICES"] = devices
    # distinct default rendezvous ports per worker; tests that hard-code 29500 still
    # collide across workers, so main() re-runs those files alone afterwards
    env["MASTER_PORT"] = str(29500 + 10 * index)
    return env


def run_one(args, rel: str, devices: str, index: int) -> dict:
    slug = bridge_slug(rel)
    results = args.out / "results"
    cwd = args.scratch / devices.replace(",", "_")
    cwd.mkdir(parents=True, exist_ok=True)
    env = build_env(args, devices, index)
    module = "tma_pytest" if args.engine == "new" else "pytest"
    cmd = [
        str(args.python), "-m", module, str(args.bridge / rel), "--rootdir", str(args.bridge),
        "-o", "addopts=", "-q", "--tb=long", "-ra", "-p", "no:cacheprovider",
        "-m", "not pleasefixme",
    ]
    # stream straight to the log file: on a timeout the killed process group may keep
    # a pipe open, and reading it back would lose everything printed before the hang
    logf = results / f"{slug}.log"
    t0 = time.time()
    with open(logf, "w") as fh:
        proc = subprocess.Popen(
            cmd, cwd=str(cwd), env=env, stdout=fh,
            stderr=subprocess.STDOUT, text=True, start_new_session=True,
        )
        timed_out = False
        try:
            rc = proc.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(os.getpgid(proc.pid), sig)
                except Exception:
                    pass
                try:
                    proc.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    pass
            rc = 124
            fh.write(f"\n[sweep_bridge] TIMEOUT after {args.timeout}s\n")
    dur = time.time() - t0

    text = logf.read_text(errors="replace")
    lines = text.splitlines()
    record = {
        "slug": slug,
        "path": rel,
        "tag": "",
        "rc": rc,
        "timed_out": timed_out,
        "teardown_hang": False,
        "pytest_summary": next(
            (l.strip() for l in reversed(lines[-30:]) if " in " in l and parse_counts(l)), None
        ),
        "duration_s": round(dur, 1),
        "counts": parse_counts(text),
        "summary": parse_summary(text),
        "tail": lines[-8:],
        "devices": devices,
    }
    (results / f"{slug}.json").write_text(json.dumps(record, indent=2))
    return record


def status_of(rec: dict) -> str:
    return "TIMEOUT" if rec["timed_out"] else ("PASS" if rec["rc"] == 0 else "FAIL")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bridge", type=Path, required=True, help="Megatron-Bridge source tree")
    ap.add_argument("--ml", type=Path, required=True, help="Megatron-LM checkout (Megatron-Core)")
    ap.add_argument("--python", type=Path, default=Path(sys.executable))
    ap.add_argument("--engine", choices=("new", "none"), required=True)
    ap.add_argument("--out", type=Path, required=True, help="sweep dir; results go to <out>/results")
    ap.add_argument("--list", help="file of test paths relative to the Bridge root")
    ap.add_argument("--only", help="substring filter on path")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--groups", default=DEFAULT_GROUPS, help="device pairs, e.g. '0,1;2,3'")
    ap.add_argument("--workers", type=int, default=0, help="default: one per device group")
    ap.add_argument("--scratch", type=Path, help="per-worker working dirs (default <out>/scratch)")
    ap.add_argument("--extra-pythonpath", type=Path, action="append", default=[],
                    help="append a directory of test dependencies after the selected sources (repeatable)")
    ap.add_argument("--force", action="store_true", help="re-run files that already have a result")
    ap.add_argument("--allow-busy", action="store_true")
    args = ap.parse_args()

    args.bridge, args.ml, args.out = args.bridge.resolve(), args.ml.resolve(), args.out.resolve()
    args.extra_pythonpath = [p.resolve(strict=True) for p in args.extra_pythonpath]
    args.scratch = (args.scratch or args.out / "scratch").resolve()
    groups = [g.strip() for g in args.groups.split(";") if g.strip()]
    workers = args.workers or len(groups)
    groups = groups[:workers]

    busy = gpus_busy()
    if busy and not args.allow_busy:
        print(f"refusing to start: devices in use {busy}", flush=True)
        return 2

    (args.out / "results").mkdir(parents=True, exist_ok=True)
    args.shim = make_shim(args.ml, args.out / "mcore_shim", args.bridge)

    if args.list:
        rels = [l.strip() for l in Path(args.list).read_text().splitlines() if l.strip()]
    else:
        rels = sorted(
            str(p.relative_to(args.bridge))
            for p in (args.bridge / "tests" / "unit_tests").rglob("test_*.py")
            if "/diffusion/" not in str(p)
        )
    if args.only:
        rels = [r for r in rels if args.only in r]
    if args.limit:
        rels = rels[: args.limit]

    manifest = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "argv": sys.argv,
        "bridge": str(args.bridge),
        "ml": str(args.ml),
        "megatron_core_version": mcore_version(args.ml),
        "megatron_bridge_version": bridge_version(args.bridge),
        "shim": str(args.shim),
        "extra_pythonpath": [str(p) for p in args.extra_pythonpath],
        "python": str(args.python),
        "engine": args.engine,
        "timeout": args.timeout,
        "groups": groups,
        "files": len(rels),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    todo: "queue.Queue[tuple[int, str]]" = queue.Queue()
    for i, rel in enumerate(rels, 1):
        if (args.out / "results" / f"{bridge_slug(rel)}.json").exists() and not args.force:
            print(f"[{i}/{len(rels)}] skip (done) {bridge_slug(rel)}", flush=True)
            continue
        todo.put((i, rel))

    lock = threading.Lock()

    def worker(index: int, devices: str) -> None:
        while True:
            try:
                i, rel = todo.get_nowait()
            except queue.Empty:
                return
            rec = run_one(args, rel, devices, index)
            with lock:
                print(
                    f"[{i}/{len(rels)}] {status_of(rec)} rc={rec['rc']} {rec['duration_s']}s "
                    f"{rec['counts']} dev={devices} :: {rec['slug']}",
                    flush=True,
                )

    threads = [threading.Thread(target=worker, args=(n, g)) for n, g in enumerate(groups)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Several Bridge tests hard-code MASTER_PORT=29500, so two workers can race for it.
    # Keep the colliding record as evidence and re-run that file alone.
    if len(groups) > 1:
        collided = args.out / "results_port_collision"
        for i, rel in enumerate(rels, 1):
            slug = bridge_slug(rel)
            log = args.out / "results" / f"{slug}.log"
            if not log.exists() or "EADDRINUSE" not in log.read_text(errors="replace"):
                continue
            collided.mkdir(exist_ok=True)
            for suffix in (".json", ".log"):
                src = args.out / "results" / f"{slug}{suffix}"
                (collided / src.name).write_bytes(src.read_bytes())
            rec = run_one(args, rel, groups[0], 0)
            print(
                f"[{i}/{len(rels)}] serial-retry {status_of(rec)} rc={rec['rc']} "
                f"{rec['duration_s']}s {rec['counts']} :: {rec['slug']}",
                flush=True,
            )
    print(f"finished; results in {args.out / 'results'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
