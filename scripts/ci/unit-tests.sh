#!/usr/bin/env bash
# Level 2（git push）与 CI：实际收集整个 tests，不做 marker/目录过滤。
# *_smoke.py 虽不直接被 pytest 收集，仍可能被测试作为子进程启动。
# MUSA/集成用例按各自条件执行；运行前检查设备与 TMA_RUN_INTEGRATION 等开关。
#
# 并行度：pytest 本身串行执行（不依赖 xdist）。占满整机的是每个测试进程里的
# torch / OpenMP / BLAS 默认按物理核数开线程（128 核机器上 torch 默认 64 线程），
# 以子进程启动的测试又继承同一组环境变量。这里给每个进程设置上限明确的线程
# 预算，并降低调度优先级，避免 pre-push 全量测试挤占登录会话导致 SSH 断开。
# 覆盖方式：
#   TMA_UT_THREADS=16 bash scripts/ci/unit-tests.sh   # 显式指定每进程线程预算
#   TMA_UT_THREADS=0  bash scripts/ci/unit-tests.sh   # 不注入线程限制（旧行为）
#   TMA_UT_NICE=0     bash scripts/ci/unit-tests.sh   # 不降低调度优先级
set -euo pipefail
_live=false
if (( $# == 1 )) && [[ "$1" == --live ]]; then
    _live=true
elif (( $# != 0 )); then
    echo "Usage: $0 [--live]" >&2
    exit 2
fi
cd "$(dirname "$0")/../.."
source scripts/ci/_resource_limits.sh

# GNU nproc 会读取 OMP_NUM_THREADS/OMP_THREAD_LIMIT；核数必须按真实可用 CPU 计算。
_cpus=$( (unset OMP_NUM_THREADS OMP_THREAD_LIMIT; nproc) 2>/dev/null \
    || getconf _NPROCESSORS_ONLN 2>/dev/null || true )
if ! [[ "${_cpus:-}" =~ ^[0-9]+$ ]] || (( _cpus < 1 )); then
    _cpus=1
fi

# 默认预算约为总核数的 1/4，并夹在 [1, 8]：128 核 -> 8，16 核 -> 4，4 核 -> 2。
_default_threads=$(( _cpus / 4 ))
if (( _default_threads < 2 && _cpus >= 4 )); then
    _default_threads=2
fi
if (( _default_threads < 1 )); then
    _default_threads=1
fi
if (( _default_threads > 8 )); then
    _default_threads=8
fi

# 显式 TMA_UT_THREADS 优先；否则沿用调用者已设置的 OMP_NUM_THREADS，不造第二套优先级。
_threads=${TMA_UT_THREADS:-${OMP_NUM_THREADS:-$_default_threads}}
if ! [[ "$_threads" =~ ^[0-9]+$ ]]; then
    echo "ERROR: thread budget (TMA_UT_THREADS or OMP_NUM_THREADS) must be a non-negative integer, got '$_threads'" >&2
    exit 2
fi
if (( _threads > _cpus )); then
    _threads=$_cpus
fi

_nice=${TMA_UT_NICE:-10}
if ! [[ "$_nice" =~ ^[0-9]+$ ]]; then
    echo "ERROR: TMA_UT_NICE must be a non-negative integer, got '$_nice'" >&2
    exit 2
fi
if (( _nice > 19 )); then
    _nice=19
fi

if (( _threads > 0 )); then
    # torch 的 CPU 线程池读 OMP_NUM_THREADS；MKL/OpenBLAS/numexpr/vecLib 分别覆盖 numpy 与线性代数。
    export OMP_NUM_THREADS="$_threads"
    export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$_threads}"
    export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$_threads}"
    export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-$_threads}"
    export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-$_threads}"
    echo "==> pytest tests -v (${_threads} threads/process, ${_cpus} cpus, nice +${_nice})"
else
    echo "==> pytest tests -v (thread budget unrestricted, ${_cpus} cpus, nice +${_nice})"
fi

_pytest=(python3 -u -m pytest tests -v)
if (( _nice > 0 )) && command -v nice >/dev/null 2>&1; then
    _pytest=(nice -n "$_nice" "${_pytest[@]}")
fi

# pre-commit buffers both ordinary pipes and its color PTY until completion.
# Mirror to the controlling terminal explicitly; keep stdout for hook reports.
# Without a controlling terminal (CI), use the normal output stream.
if [[ "$_live" == true ]] && { exec 3>/dev/tty; } 2>/dev/null; then
    printf '\n==> Live pytest progress\n' >&3
    "${_pytest[@]}" 2>&1 | tee /dev/fd/3
else
    "${_pytest[@]}"
fi
