"""Keep each torchrun worker's node outcomes, first traceback and exit status."""

from __future__ import annotations

import json
import os
from pathlib import Path


def _rank_dir():
    error_file = os.environ.get("TORCHELASTIC_ERROR_FILE")
    return Path(error_file).parent if error_file else None


def _bind_local_device(musa, environ):
    if musa is None or "LOCAL_RANK" not in environ:
        return None
    rank = int(environ["LOCAL_RANK"])
    world = int(environ["LOCAL_WORLD_SIZE"])
    count = musa.device_count()
    if count == 0:
        # The sweep also supports explicitly masked CPU-only checks.
        return {"local_rank": rank, "visible_devices": 0, "device": None}
    if not 0 <= rank < world <= count:
        raise RuntimeError(
            f"Core sweep needs one visible MUSA device per local worker "
            f"(LOCAL_RANK={rank}, LOCAL_WORLD_SIZE={world}, device_count={count})"
        )
    musa.set_device(rank)
    current = musa.current_device()
    if current != rank:
        raise RuntimeError(f"Core sweep worker {rank} selected MUSA device {current}")
    return {
        "local_rank": rank,
        "visible_devices": count,
        "device": current,
        "visibility_mask": environ.get("MUSA_VISIBLE_DEVICES"),
    }


def pytest_load_initial_conftests():
    # Bind before Core imports and before test collection can allocate tensors.
    if os.environ.get("TMA_SWEEP_BIND_LOCAL_RANK") != "1":
        return
    import torch

    assignment = _bind_local_device(getattr(torch, "musa", None), os.environ)
    rank_dir = _rank_dir()
    if assignment is not None and rank_dir is not None:
        tmp = rank_dir / "worker-device.tmp"
        tmp.write_text(json.dumps(assignment))
        tmp.replace(rank_dir / "worker-device.json")


def _record(report, when):
    rank_dir = _rank_dir()
    if rank_dir is None or (when != "call" and report.passed):
        return
    row = {"nodeid": report.nodeid, "phase": when, "outcome": report.outcome}
    if hasattr(report, "wasxfail"):
        row["wasxfail"] = str(report.wasxfail)
    if report.skipped and isinstance(report.longrepr, tuple):
        row["reason"] = str(report.longrepr[-1])
    with (rank_dir / "pytest-outcomes.jsonl").open("a") as stream:
        stream.write(json.dumps(row) + "\n")
    if not report.failed:
        return
    try:
        stream = (rank_dir / "pytest-first-failure.log").open("x")
    except FileExistsError:
        return
    with stream:
        stream.write(f"{report.nodeid} [{when}]\n")
        stream.write(report.longreprtext)
        stream.write("\n")


def pytest_collectreport(report):
    _record(report, "collect")


def pytest_runtest_logreport(report):
    _record(report, report.when)


def pytest_sessionfinish(session, exitstatus):
    rank_dir = _rank_dir()
    if rank_dir is not None:
        status = {
            "exitstatus": int(exitstatus),
            "testscollected": session.testscollected,
        }
        tmp = rank_dir / "pytest-exit.tmp"
        tmp.write_text(json.dumps(status) + "\n")
        tmp.replace(rank_dir / "pytest-exit.json")
