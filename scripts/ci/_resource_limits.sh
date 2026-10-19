#!/usr/bin/env bash
# Sourced only by CI entry points: bound their shell and all descendants.
# Do not apply these defaults to the caller's training or interactive shell.

read -r _tma_ci_cpus _tma_ci_threads _tma_ci_jobs < <(
    python3 - "$$" "${TMA_CI_MAX_CPUS:-}" "${TMA_CI_NUM_THREADS:-1}" "${TMA_CI_RESERVED_CORES:-4}" <<'PYTHON'
import os
import sys
from pathlib import Path

pid = int(sys.argv[1])
values = []
for name, value in zip(
    ("TMA_CI_MAX_CPUS", "TMA_CI_NUM_THREADS", "TMA_CI_RESERVED_CORES"), sys.argv[2:]
):
    if name == "TMA_CI_MAX_CPUS" and not value:
        values.append(None)
        continue
    minimum = 0 if name == "TMA_CI_RESERVED_CORES" else 1
    try:
        number = int(value)
    except ValueError:
        sys.exit(f"{name} must be an integer >= {minimum}, got {value!r}")
    if number < minimum:
        sys.exit(f"{name} must be an integer >= {minimum}, got {value!r}")
    values.append(number)
max_cpus, threads, reserve = values

if hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
    available = sorted(os.sched_getaffinity(pid))
    # Group SMT siblings by physical package/core, within the inherited mask.
    # Reserve whole cores round-robin across sockets, leaving at least one.
    cores = {}
    try:
        for cpu in available:
            topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
            package = int((topology / "physical_package_id").read_text())
            core = int((topology / "core_id").read_text())
            if package < 0 or core < 0:
                raise ValueError("unknown physical topology")
            cores.setdefault((package, core), []).append(cpu)
    except (OSError, ValueError):
        cores = {(0, cpu): [cpu] for cpu in available}
        print("[CI] CPU topology unavailable; reserving logical CPUs instead", file=sys.stderr)
    packages = {}
    for key in sorted(cores):
        packages.setdefault(key[0], []).append(key)
    ordered = [
        keys[i]
        for i in range(max(map(len, packages.values())))
        for keys in packages.values()
        if i < len(keys)
    ]
    reserved = set()
    for key in ordered[: min(reserve, len(ordered) - 1)]:
        reserved.update(cores[key])
    selected = [cpu for cpu in available if cpu not in reserved]
    if max_cpus is not None:
        selected = selected[:max_cpus]
    os.sched_setaffinity(pid, selected)
    cpus = len(selected)
    print(f"[CI] excluded CPUs={','.join(map(str, sorted(reserved))) or 'none'}", file=sys.stderr)
else:
    cpus = max(1, (os.cpu_count() or 1) - reserve)
    if max_cpus is not None:
        cpus = min(max_cpus, cpus)
    print("[CI] CPU affinity unavailable; applying thread/worker limits only", file=sys.stderr)
if hasattr(os, "getpriority") and hasattr(os, "setpriority"):
    os.setpriority(os.PRIO_PROCESS, pid, max(10, os.getpriority(os.PRIO_PROCESS, pid)))
print(cpus, min(threads, cpus), min(2, cpus))
PYTHON
)

export TMA_CI_NUM_THREADS="${_tma_ci_threads}"

# Override inherited host-wide pools, e.g. OPENBLAS_NUM_THREADS=128.
export TMA_CI_MAX_CPUS="${_tma_ci_cpus}" TMA_CI_NUM_THREADS="${_tma_ci_threads}"
export OMP_NUM_THREADS="${_tma_ci_threads}" OMP_THREAD_LIMIT="${_tma_ci_threads}"
export MKL_NUM_THREADS="${_tma_ci_threads}" OPENBLAS_NUM_THREADS="${_tma_ci_threads}"
export NUMEXPR_NUM_THREADS="${_tma_ci_threads}" NUMEXPR_MAX_THREADS="${_tma_ci_threads}"
export VECLIB_MAXIMUM_THREADS="${_tma_ci_threads}" BLIS_NUM_THREADS="${_tma_ci_threads}"
export NUMBA_NUM_THREADS="${_tma_ci_threads}" RAYON_NUM_THREADS="${_tma_ci_threads}"
export TF_NUM_INTRAOP_THREADS="${_tma_ci_threads}" TF_NUM_INTEROP_THREADS="${_tma_ci_threads}"
export OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 OMP_PROC_BIND=FALSE
unset GOMP_CPU_AFFINITY KMP_AFFINITY OMP_PLACES
export TOKENIZERS_PARALLELISM=false LOKY_MAX_CPU_COUNT="${_tma_ci_cpus}"

# Bound formatting and extension compilation as well as pytest's descendants.
export MAX_JOBS="${_tma_ci_jobs}" CMAKE_BUILD_PARALLEL_LEVEL="${_tma_ci_jobs}"
export CARGO_BUILD_JOBS="${_tma_ci_jobs}" BLACK_NUM_WORKERS="${_tma_ci_jobs}"
export TORCHINDUCTOR_COMPILE_THREADS="${_tma_ci_jobs}" PYTEST_XDIST_AUTO_NUM_WORKERS=1
printf '[CI] CPU budget=%s, pool threads=%s, build/Black workers=%s\n' \
    "${_tma_ci_cpus}" "${_tma_ci_threads}" "${_tma_ci_jobs}" >&2
