"""CI limits must reach worker processes without changing the caller or coverage."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LIMITS = ROOT / "scripts/ci/_resource_limits.sh"
POOL_VARS = [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "RAYON_NUM_THREADS",
]
SNAPSHOT = """
import json, os
print(json.dumps({
    'affinity': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
    'nice': os.getpriority(os.PRIO_PROCESS, 0) if hasattr(os, 'getpriority') else None,
    'env': {name: os.environ.get(name) for name in
            ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'RAYON_NUM_THREADS', 'MAX_JOBS',
             'BLACK_NUM_WORKERS', 'PYTEST_XDIST_AUTO_NUM_WORKERS']},
}))
"""


def _env(**overrides):
    env = {k: v for k, v in os.environ.items() if not k.startswith("TMA_CI_")}
    env.update({name: "128" for name in POOL_VARS})
    env.update({"MAX_JOBS": "128", "BLACK_NUM_WORKERS": "128"})
    env.update(overrides)
    return env


def _probe(env):
    code = (
        "import json, subprocess, sys\n"
        + "parent = json.loads(subprocess.check_output([sys.executable, '-c', "
        + repr(SNAPSHOT)
        + "]))\n"
        + "child = json.loads(subprocess.check_output([sys.executable, '-c', "
        + repr(SNAPSHOT)
        + "]))\n"
        + "print(json.dumps({'parent': parent, 'child': child}))\n"
    )
    return subprocess.run(
        [
            "bash",
            "-c",
            'set -euo pipefail; source "$1"; python3 -c "$2"',
            "ci-resource-test",
            str(LIMITS),
            code,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )


def _physical_groups(cpus):
    groups = {}
    for cpu in cpus:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            key = tuple(
                int((topology / name).read_text())
                for name in ("physical_package_id", "core_id")
            )
            if min(key) < 0:
                return [{cpu} for cpu in cpus]
        except (OSError, ValueError):
            return [{cpu} for cpu in cpus]
        groups.setdefault(key, set()).add(cpu)
    return list(groups.values())


def _assert_default_reservation(before, after):
    groups = _physical_groups(before)
    selected = set(after)
    assert selected and selected.issubset(before)
    # Every physical core's allowed SMT siblings are kept or excluded together.
    assert all(not (group & selected) or group.issubset(selected) for group in groups)
    assert sum(not (group & selected) for group in groups) == min(4, len(groups) - 1)


def test_limits_override_inherited_pools_and_reach_descendants():
    before = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    result = _probe(_env())
    assert result.returncode == 0, result.stderr
    record = json.loads(result.stdout)
    for state in record.values():
        if state["affinity"] is not None:
            _assert_default_reservation(before, state["affinity"])
        if state["nice"] is not None:
            assert state["nice"] >= 10
        assert all(state["env"][name] == "1" for name in POOL_VARS)
        assert 1 <= int(state["env"]["MAX_JOBS"]) <= 2
        assert 1 <= int(state["env"]["BLACK_NUM_WORKERS"]) <= 2
        assert state["env"]["PYTEST_XDIST_AUTO_NUM_WORKERS"] == "1"
    assert record["parent"]["affinity"] == record["child"]["affinity"]
    if before is not None:
        assert os.sched_getaffinity(0) == before


def test_smaller_budget_clamps_threads_to_available_cpus():
    result = _probe(_env(TMA_CI_MAX_CPUS="1", TMA_CI_NUM_THREADS="8"))
    assert result.returncode == 0, result.stderr
    state = json.loads(result.stdout)["child"]
    if state["affinity"] is not None:
        assert len(state["affinity"]) == 1
    assert all(state["env"][name] == "1" for name in POOL_VARS)
    assert state["env"]["MAX_JOBS"] == "1"


@pytest.mark.parametrize(
    "name,value",
    [
        ("TMA_CI_MAX_CPUS", "0"),
        ("TMA_CI_MAX_CPUS", "auto"),
        ("TMA_CI_NUM_THREADS", "-1"),
        ("TMA_CI_RESERVED_CORES", "-1"),
    ],
)
def test_invalid_budget_fails_before_the_command(name, value):
    result = _probe(_env(**{name: value}))
    assert result.returncode != 0
    assert name in result.stderr
    assert not result.stdout.strip()


@pytest.mark.parametrize("options", [[], ["--live"]])
def test_unit_entry_keeps_full_collection_and_worker_exit(tmp_path, options):
    capture = tmp_path / "capture.json"
    fake = tmp_path / "python3"
    fake.write_text(
        f"#!{sys.executable}\n"
        "import json,os,sys\n"
        "from pathlib import Path\n"
        "if sys.argv[1:] and sys.argv[1] == '-':\n"
        "    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n"
        f"Path({str(capture)!r}).write_text(json.dumps({{"
        "'argv':sys.argv[1:],'omp':os.environ.get('OMP_NUM_THREADS'),"
        "'affinity':list(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None}))\n"
        "raise SystemExit(17)\n"
    )
    fake.chmod(0o755)
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/ci/unit-tests.sh"), *options],
        env=_env(PATH=str(tmp_path) + os.pathsep + os.environ["PATH"]),
        capture_output=True,
        text=True,
        timeout=20,
        start_new_session=True,  # Deterministically exercise the no-terminal path.
    )
    assert result.returncode == 17, result.stderr
    state = json.loads(capture.read_text())
    assert state["argv"] == ["-u", "-m", "pytest", "tests", "-v"]
    assert state["omp"] == "1"
    if state["affinity"] is not None:
        _assert_default_reservation(os.sched_getaffinity(0), state["affinity"])


@pytest.mark.skipif(os.name != "posix", reason="controlling-terminal test needs POSIX")
def test_live_progress_survives_hook_capture_before_worker_finishes(tmp_path):
    import pty
    import select
    import signal

    release = tmp_path / "release"
    captured = tmp_path / "captured"
    fake = tmp_path / "python3"
    fake.write_text(
        f"#!{sys.executable}\n"
        "import os,sys,time\nfrom pathlib import Path\n"
        "if sys.argv[1:2] == ['-']:\n"
        "    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n"
        "print('TEST_STARTED', end='', flush=True)\n"
        f"while not Path({str(release)!r}).exists(): time.sleep(0.02)\n"
        "print(' TEST_FINISHED', flush=True)\n"
        "raise SystemExit(17)\n"
    )
    fake.chmod(0o755)
    # Like pre-commit, this driver buffers the hook's pipes until it exits.
    driver = (
        "import subprocess,sys\nfrom pathlib import Path\n"
        f"r=subprocess.run({['bash', str(ROOT / 'scripts/ci/unit-tests.sh'), '--live']!r},"
        "stdin=subprocess.DEVNULL, capture_output=True)\n"
        f"Path({str(captured)!r}).write_bytes(r.stdout+r.stderr)\n"
        "sys.exit(r.returncode)\n"
    )
    pid, terminal = pty.fork()
    if pid == 0:
        os.execve(
            sys.executable,
            [sys.executable, "-c", driver],
            _env(PATH=str(tmp_path) + os.pathsep + os.environ["PATH"]),
        )

    output = bytearray()
    status = None
    try:
        deadline = time.monotonic() + 20
        while b"TEST_STARTED" not in output and time.monotonic() < deadline:
            if select.select([terminal], [], [], 0.1)[0]:
                output.extend(os.read(terminal, 4096))
        assert b"TEST_STARTED" in output, output
        assert b"TEST_FINISHED" not in output
        assert not captured.exists(), "hook must still be running"
        release.touch()
        while time.monotonic() < deadline:
            ended, result = os.waitpid(pid, os.WNOHANG)
            if ended:
                status = result
                break
            time.sleep(0.02)
        assert status is not None, "hook did not finish"
        assert os.waitstatus_to_exitcode(status) == 17
        assert b"TEST_STARTED TEST_FINISHED" in captured.read_bytes()
    finally:
        if status is None:
            os.killpg(pid, signal.SIGTERM)
            os.waitpid(pid, 0)
        os.close(terminal)


def test_zero_reservation_keeps_inherited_cpu_mask():
    result = _probe(_env(TMA_CI_RESERVED_CORES="0"))
    assert result.returncode == 0, result.stderr
    state = json.loads(result.stdout)["child"]
    if state["affinity"] is not None:
        assert set(state["affinity"]) == os.sched_getaffinity(0)


def test_reservation_leaves_one_core_in_small_inherited_mask():
    if not hasattr(os, "sched_setaffinity"):
        return
    allowed = sorted(os.sched_getaffinity(0))[:2]
    code = (
        f"import os; os.sched_setaffinity(0, {allowed!r}); "
        + "os.execvp('bash', ['bash', '-c', "
        + repr('set -euo pipefail; source "$1"; python3 -c "$2"')
        + ", 'small-mask', "
        + repr(str(LIMITS))
        + ", "
        + repr(SNAPSHOT)
        + "])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=_env(),
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    _assert_default_reservation(set(allowed), json.loads(result.stdout)["affinity"])
