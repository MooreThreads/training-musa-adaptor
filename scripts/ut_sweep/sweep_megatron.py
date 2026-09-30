#!/usr/bin/env python3
"""Run upstream Megatron-LM unit tests on MUSA, one test file per torchrun session.

  --ml       Megatron-LM checkout under test (for example core_v0.19.0)
  --python   interpreter to use; defaults to the one running this script
  --engine   new  = training-musa-adaptor (activated through tma_pytest)
             none = no patches, the stock image
  --out      sweep directory; results/<slug>.json + logs/ + manifest.json
  --meta     optional directory holding a megatron_core-<ver>.dist-info; by default
             one is generated under <out>/meta from the checkout's package_info.py,
             so the adaptor's version gates see the checkout's real version

Every test file runs in its own 8-rank torchrun session with `-o addopts=`, a 900 s
cap and a 120 s teardown grace, so a hang in one file cannot stall the sweep.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

NPROC = 8
#: After pytest prints its final summary, give torchrun this long to exit
#: before declaring a teardown hang.  The test results are already complete.
TEARDOWN_GRACE = 120
SUMMARY_LINE_RE = re.compile(r"\bin \d+(?:\.\d+)?s")
SUMMARY_KIND_RE = re.compile(r"(passed|failed|error|errors|skipped|warning|no tests ran)")
COUNT_RE = re.compile(
    r"(\d+)\s+(passed|failed|error|errors|skipped|xfailed|xpassed|deselected|warnings?)\b"
)
SUMMARY_RE = re.compile(r"^(FAILED|ERROR|SKIPPED|XFAIL|XPASS)\s+(\S+)(?:\s+-\s+(.*))?$")

NEW_PREFIX = "TRAINING_MUSA_ADAPTOR"
OLD_PREFIX = "MEGATRON_MUSA_PATCH"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mcore_shim import mcore_version, write_dist_info  # noqa: E402

#: this repository's src/, so the adaptor is importable without installing it
REPO_SRC = HERE.parents[1] / "src"


def pytest_summary_line(logd: Path) -> str | None:
    """Return pytest's final summary line from rank 0's stdout, if present."""
    files = sorted(logd.glob("*/attempt_*/0/stdout.log"))
    if not files:
        return None
    try:
        lines = files[-1].read_text(errors="replace").splitlines()
    except OSError:
        return None
    for line in reversed(lines[-30:]):
        if SUMMARY_LINE_RE.search(line) and SUMMARY_KIND_RE.search(line):
            return line.strip()
    return None


def rc_from_summary(line: str) -> int:
    counts = parse_counts(line)
    return 1 if (counts.get("failed", 0) or counts.get("error", 0)) else 0


def slugify(rel: str, tag: str = "") -> str:
    slug = rel.replace("tests/", "").replace("/", "__")
    if slug.endswith(".py"):
        slug = slug[:-3]
    return slug + (f"__{tag}" if tag else "")


def parse_counts(text: str) -> dict:
    counts: dict[str, int] = {}
    # the final "===== 3 failed, 10 passed, 2 skipped in 12.3s =====" line
    for line in text.splitlines()[::-1]:
        if re.search(r"=+.*\bin\b.*s.*=+", line) or re.match(
            r"^\d+ (passed|failed|error|skipped)", line.strip()
        ):
            for num, kind in COUNT_RE.findall(line):
                counts[kind.rstrip("s") if kind.startswith("error") else kind] = int(num)
            if counts:
                break
    return counts


def normalize_nodeid(nodeid: str) -> str:
    """Drop any directory prefix before ``tests/unit_tests/``.

    pytest prints node ids relative to its working directory, which differs between
    sweeps (Bridge workers run from scratch directories), so the same test would get
    different ids in two runs and show up as both a regression and a fix."""
    _head, sep, tail = nodeid.rpartition("tests/unit_tests/")
    return sep + tail if sep else nodeid


def parse_summary(text: str) -> list[dict]:
    """Extract FAILED/ERROR/SKIPPED lines from pytest's short summary."""
    items: list[dict] = []
    in_summary = False
    for line in text.splitlines():
        if "short test summary info" in line:
            in_summary = True
            continue
        if in_summary:
            if line.startswith("=") and "short test summary" not in line:
                if re.match(r"^=+ ", line):
                    break
            m = SUMMARY_RE.match(line.strip())
            if m:
                items.append(
                    {
                        "status": m.group(1),
                        "nodeid": normalize_nodeid(m.group(2)),
                        "reason": m.group(3) or "",
                    }
                )
    return items


def pytest_module(args) -> str:
    """Module that runs pytest: tma_pytest activates the adaptor first."""
    return "tma_pytest" if args.engine == "new" else "pytest"


def set_engine_env(env: dict, engine: str) -> None:
    """new: training-musa-adaptor on; none: no patches at all."""
    for prefix in (NEW_PREFIX, OLD_PREFIX):
        for key in list(env):
            if key.startswith(prefix):
                env.pop(key)
    # tma_pytest activates the adaptor explicitly, so no entry point is needed.
    env[f"{NEW_PREFIX}_ENABLED"] = "1" if engine == "new" else "0"
    # some containers also have the legacy megatron-musa-patch installed with a
    # torch.backends entry point; keep it inert so it cannot mix into either run
    env[OLD_PREFIX] = "0"
    env[f"{OLD_PREFIX}_AUTOLOAD"] = "0"


def build_env(args) -> dict:
    env = os.environ.copy()
    parts = [args.meta, str(args.ml)]
    if args.engine == "new":
        parts += [str(REPO_SRC), str(HERE)]  # the adaptor, and the tma_pytest module
    env["PYTHONPATH"] = ":".join(parts)
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "1"
    env["MEGATRON_LM_PATH"] = str(args.ml)
    set_engine_env(env, args.engine)
    for item in args.env or ():
        key, _, value = item.partition("=")
        env[key] = value
    return env


def run_one(args, rel: str, tag: str, marker: str, extra: list[str]) -> dict:
    logs, results = args.out / "logs", args.out / "results"
    slug = slugify(rel, tag)
    logd = logs / slug
    if logd.exists():
        shutil.rmtree(logd)
    logd.mkdir(parents=True, exist_ok=True)
    resfile = results / f"{slug}.json"

    env = build_env(args)
    cmd = [
        str(args.python), "-m", "torch.distributed.run", "--standalone",
        f"--nproc_per_node={NPROC}", "--log-dir", str(logd), "--redirects", "3",
        "-m", pytest_module(args), rel, "-o", "addopts=", "-q", "--tb=long", "-ra",
        "-p", "no:cacheprovider", "-m", marker,
    ] + extra

    def kill_group(sig=signal.SIGTERM) -> None:
        try:
            os.killpg(os.getpgid(proc.pid), sig)
        except Exception:
            pass

    def reap(grace: int = 90) -> None:
        try:
            proc.communicate(timeout=grace)
        except Exception:
            kill_group(signal.SIGKILL)
            try:
                proc.communicate(timeout=30)
            except Exception:
                pass

    t0 = time.time()
    proc = subprocess.Popen(
        cmd, cwd=str(args.ml), env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, start_new_session=True,
    )
    timed_out = False
    teardown_hang = False
    pytest_line = None
    done_at = None
    while True:
        rc = proc.poll()
        if rc is not None:
            break
        now = time.time()
        if pytest_line is None:
            line = pytest_summary_line(logd)
            if line:
                pytest_line = line
                done_at = now
        elif now - done_at > TEARDOWN_GRACE:
            teardown_hang = True
            kill_group(signal.SIGTERM)
            reap()
            rc = rc_from_summary(pytest_line)
            break
        if now - t0 > args.timeout:
            timed_out = True
            kill_group(signal.SIGTERM)
            reap()
            rc = 124
            break
        time.sleep(5)
    try:
        console, _ = proc.communicate(timeout=30)
    except Exception:
        console = ""
    dur = time.time() - t0

    (results / f"{slug}.console.log").write_text(console or "")

    r0s = sorted(logd.glob("*/attempt_*/0/stdout.log"))
    text = r0s[-1].read_text(errors="replace") if r0s else ""
    if pytest_line is None and not timed_out:
        # The process can exit between two polls: pick the final summary line
        # up from the log instead of reporting a finished file as a crash.
        pytest_line = pytest_summary_line(logd)
    if not text:
        e0s = sorted(logd.glob("*/attempt_*/0/stderr.log"))
        if e0s:
            text = e0s[-1].read_text(errors="replace")
    counts = parse_counts(text)
    summary = parse_summary(text)
    short = text.splitlines()[-8:] if text else []

    if text:
        (results / f"{slug}.log").write_text(text)
    if rc == 0:
        keep = r0s[-1] if r0s else None
        for f in logd.glob("*/attempt_*/*/*.log"):
            if keep is None or f != keep:
                try:
                    f.unlink()
                except OSError:
                    pass

    record = {
        "slug": slug,
        "path": rel,
        "tag": tag,
        "rc": rc,
        "timed_out": timed_out,
        "teardown_hang": teardown_hang,
        "pytest_summary": pytest_line,
        "duration_s": round(dur, 1),
        "counts": counts,
        "summary": summary,
        "tail": short,
        "log_dir": str(logd),
    }
    resfile.write_text(json.dumps(record, indent=2))
    return record


def gpus_busy(threshold_mib: int = 1024) -> list[str]:
    """Devices already holding memory (another job) -- measured, not assumed."""
    try:
        out = subprocess.run(
            ["mthreads-gmi"], capture_output=True, text=True, timeout=60
        ).stdout
    except Exception:
        return ["mthreads-gmi unavailable"]
    busy = []
    for line in out.splitlines():
        m = re.match(r"^(\d+)\s+MTT.*?(\d+)MiB\((\d+)MiB\)", line.strip())
        if m and int(m.group(2)) > threshold_mib:
            busy.append(f"gpu{m.group(1)}={m.group(2)}MiB")
    return busy


def write_manifest(args, tasks) -> None:
    probe = (
        "import importlib.metadata as m,json,sys\n"
        "names=['torch','torch_musa','torchada','transformer_engine','apex','mate',"
        "'flash-attn','emerging-optimizers','nvidia-resiliency-ext','pytest','pytest-mock',"
        "'megatron-core','training-musa-adaptor','megatron-musa-patch','transformers']\n"
        "v={}\n"
        "for n in names:\n"
        "    try: v[n]=m.version(n)\n"
        "    except Exception: v[n]=None\n"
        "print(json.dumps({'python':sys.version.split()[0],'versions':v}))\n"
    )
    env = build_env(args)
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    try:
        info = json.loads(
            subprocess.run(
                [str(args.python), "-c", probe], env=env, capture_output=True,
                text=True, timeout=120,
            ).stdout.strip().splitlines()[-1]
        )
    except Exception as exc:  # noqa: BLE001 - manifest is diagnostic
        info = {"error": repr(exc)}
    manifest = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "argv": sys.argv,
        "ml": str(args.ml),
        "python": str(args.python),
        "meta": args.meta,
        "engine": args.engine,
        "pytest_module": pytest_module(args),
        "timeout": args.timeout,
        "files": len(tasks),
        "env_overrides": {
            k: v for k, v in build_env(args).items()
            if k.startswith((NEW_PREFIX, OLD_PREFIX)) or k in ("PYTHONPATH", "MEGATRON_LM_PATH")
        },
        **info,
    }
    path = args.out / "manifest.json"
    if path.exists():
        path = args.out / f"manifest.{int(time.time())}.json"
    path.write_text(json.dumps(manifest, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ml", type=Path, required=True, help="Megatron-LM checkout under test")
    ap.add_argument("--python", type=Path, default=Path(sys.executable))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--meta", default="", help="dir with a megatron_core dist-info (default: generated)")
    ap.add_argument("--engine", choices=("new", "none"), required=True)
    ap.add_argument("--env", action="append", help="extra KEY=VALUE for the runs")
    ap.add_argument("--list", help="file containing relative test paths")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--only", help="substring filter on path")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="re-run even if result exists")
    ap.add_argument("--allow-busy", action="store_true")
    ap.add_argument("--experimental", action="store_true", help="run experimental marker pass")
    args = ap.parse_args()

    args.ml = args.ml.resolve()
    args.out = args.out.resolve()
    (args.out / "logs").mkdir(parents=True, exist_ok=True)
    (args.out / "results").mkdir(parents=True, exist_ok=True)
    if not args.meta:
        args.meta = str(write_dist_info(args.out / "meta", mcore_version(args.ml)))

    busy = gpus_busy()
    if busy and not args.allow_busy:
        print(f"refusing to start: devices in use {busy}", flush=True)
        return 2

    if args.list:
        rels = [line.strip() for line in Path(args.list).read_text().splitlines() if line.strip()]
    else:
        rels = sorted(
            str(p.relative_to(args.ml))
            for p in (args.ml / "tests" / "unit_tests").rglob("test_*.py")
        )
    if args.only:
        rels = [r for r in rels if args.only in r]

    tasks: list[tuple[str, str, str, list[str]]] = []
    if args.experimental:
        for rel in rels:
            body = (args.ml / rel).read_text(errors="replace")
            if "mark.experimental" in body:
                tasks.append((rel, "exp", "experimental", ["--experimental"]))
    else:
        for rel in rels:
            tasks.append((rel, "", "not experimental", []))
    if args.limit:
        tasks = tasks[: args.limit]

    write_manifest(args, tasks)
    done = 0
    for i, (rel, tag, marker, extra) in enumerate(tasks, 1):
        slug = slugify(rel, tag)
        resfile = args.out / "results" / f"{slug}.json"
        if resfile.exists() and not args.force:
            print(f"[{i}/{len(tasks)}] skip (done) {slug}", flush=True)
            continue
        rec = run_one(args, rel, tag, marker, extra)
        done += 1
        status = "TIMEOUT" if rec["timed_out"] else ("PASS" if rec["rc"] == 0 else "FAIL")
        print(
            f"[{i}/{len(tasks)}] {status} rc={rec['rc']} {rec['duration_s']}s "
            f"{rec['counts']} :: {slug}",
            flush=True,
        )
    print(f"finished {done} new run(s); results in {args.out / 'results'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
