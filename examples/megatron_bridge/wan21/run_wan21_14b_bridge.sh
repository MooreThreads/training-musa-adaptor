#!/usr/bin/env bash
# Launch Wan2.1-14B from random weights on one MUSA node.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO="$(cd "${HERE}/../../.." && pwd -P)"
PYTHON_BIN="${PYTHON_BIN:-/opt/venvs/py312/bin/python}"
DATASET_PATH="${DATASET_PATH:-/mnt/his_test/OpenVid-1M-sample/prepared_dataset_wds}"
OUT="${OUT:-/tmp/wan21_14b_${TAG:-$(date +%Y%m%d_%H%M%S)_$$}}"
USE_MOCK="${USE_MOCK:-0}"
MFSDP_V2="${MFSDP_V2:-0}"
ALIGN_CORPUS="${ALIGN_CORPUS:-}"
args=()
# Resolve launcher-owned paths before changing cwd. Other CLI options pass through.
while (($#)); do
    case "$1" in
        --output-path) OUT="${2:?missing output path}"; shift 2 ;;
        --output-path=*) OUT="${1#*=}"; shift ;;
        --dataset-path) DATASET_PATH="${2:?missing dataset path}"; shift 2 ;;
        --dataset-path=*) DATASET_PATH="${1#*=}"; shift ;;
        --mock) USE_MOCK=1; shift ;;
        --mfsdp-v2) MFSDP_V2=1; shift ;;
        *) args+=("$1"); shift ;;
    esac
done

command -v "${PYTHON_BIN}" >/dev/null || { echo "Missing interpreter: ${PYTHON_BIN}" >&2; exit 1; }
OUT="$(realpath -m "${OUT}")"
[[ "${OUT}" != "${REPO}" && "${OUT}" != "${REPO}/"* ]] || { echo "Choose an OUT outside the adaptor repository" >&2; exit 1; }
[[ ! -e "${OUT}/train.log" ]] || { echo "Choose a new OUT; train.log already exists in ${OUT}" >&2; exit 1; }
if [[ -n "${ALIGN_CORPUS}" ]]; then
    ALIGN_CORPUS="$(realpath -m "${ALIGN_CORPUS}")"
    [[ -f "${ALIGN_CORPUS}/manifest.json" ]] || { echo "Missing ${ALIGN_CORPUS}/manifest.json" >&2; exit 1; }
    MFSDP_V2=1
else
    case "${USE_MOCK}" in
        0) DATASET_PATH="$(realpath -m "${DATASET_PATH}")"
           [[ -f "${DATASET_PATH}/.nv-meta/dataset.yaml" ]] || { echo "Missing Energon metadata under ${DATASET_PATH}" >&2; exit 1; } ;;
        1) args=(--mock "${args[@]}") ;;
        *) echo "USE_MOCK must be 0 or 1" >&2; exit 1 ;;
    esac
fi
case "${MFSDP_V2}" in
    0) export CUDA_DEVICE_MAX_CONNECTIONS=1 ;;
    1) unset CUDA_DEVICE_MAX_CONNECTIONS; [[ -n "${ALIGN_CORPUS}" ]] || args=(--mfsdp-v2 "${args[@]}") ;;
    *) echo "MFSDP_V2 must be 0 or 1" >&2; exit 1 ;;
esac

source_args=()
source_paths=""
if [[ -n "${MBRIDGE_PATH:-}" ]]; then
    MBRIDGE_PATH="$(realpath "${MBRIDGE_PATH}")"
    [[ -f "${MBRIDGE_PATH}/src/megatron/bridge/package_info.py" ]] || { echo "Invalid MBRIDGE_PATH" >&2; exit 1; }
    source_args+=(--bridge "${MBRIDGE_PATH}")
    source_paths="${MBRIDGE_PATH}/src:"
fi
if [[ -n "${MEGATRON_LM_PATH:-}" ]]; then
    MEGATRON_LM_PATH="$(realpath "${MEGATRON_LM_PATH}")"
    [[ -f "${MEGATRON_LM_PATH}/megatron/core/package_info.py" ]] || { echo "Invalid MEGATRON_LM_PATH" >&2; exit 1; }
fi
cd "${REPO}"
mkdir -p "${OUT}"
export TORCHDYNAMO_DISABLE="${TORCHDYNAMO_DISABLE:-1}" PYTHONDONTWRITEBYTECODE=1
unset TORCH_DEVICE_BACKEND_AUTOLOAD
export LD_LIBRARY_PATH="/usr/local/musa/lib:/usr/local/musa/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export MUSA_EXECUTION_TIMEOUT=3200000 MUSA_BLOCK_SCHEDULE_MODE=1 OMP_NUM_THREADS=8
export MCCL_IB_DISABLE=1 MCCL_PROTOS=2 MCCL_ALGOS=1 MCCL_BUFFSIZE=20971520 MCCL_MAX_NCHANNELS=14 MCCL_CHECK_POINTERS=0
export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True
export NVTE_FLASH_ATTN=1 NVTE_FUSED_ATTN=0 NVTE_UNFUSED_ATTN=0
# Submit each ring send/receive pair together on MCCL, including during recompute.
export NVTE_BATCH_MHA_P2P_COMM="${NVTE_BATCH_MHA_P2P_COMM:-1}"

# Bridge calls make in megatron.core.datasets on every launch. Build in OUT so
# even a source override or a wheel missing the Makefile remains read-only.
interpreter="$(command -v "${PYTHON_BIN}")"
export PATH="$(dirname "${interpreter}"):$(dirname "$(realpath "${interpreter}")"):${PATH}"
"${PYTHON_BIN}" - "${MEGATRON_LM_PATH:-}" "${OUT}/core_build" <<'PYCORE'
import filecmp
import shutil
import sys
from importlib.util import find_spec
from pathlib import Path

checkout, build = sys.argv[1:]
source = Path(checkout) / "megatron/core" if checkout else Path(find_spec("megatron.core").origin).parent
source = source.resolve()
datasets = source / "datasets"
makefile = datasets / "Makefile"
if not makefile.is_file():
    reference = Path("/home/Megatron-LM-v0.20.1/megatron/core/datasets")
    if not (reference / "Makefile").is_file() or not all(
        filecmp.cmp(reference / name, datasets / name, shallow=False)
        for name in ("utils.py", "helpers.cpp")
    ):
        raise SystemExit("Missing matching dataset Makefile. Set MEGATRON_LM_PATH to the Core checkout.")
    makefile = reference / "Makefile"
target = Path(build) / "megatron/core"
shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
if not (target / "datasets/Makefile").is_file():
    shutil.copy2(makefile, target / "datasets/Makefile")
print(f"Core build source={source} Makefile={makefile} copy={target}", flush=True)
PYCORE
shim=$("${PYTHON_BIN}" -B "${REPO}/scripts/ut_sweep/mcore_shim.py" --out "${OUT}/mcore_shim" \
    --ml "${OUT}/core_build" "${source_args[@]}")
source_paths+="${shim}:"
export PYTHONPATH="${source_paths}${REPO}/src${PYTHONPATH:+:${PYTHONPATH}}"
{
    "${PYTHON_BIN}" - <<'PY'
from importlib.metadata import version
from importlib.util import find_spec

for name in ("megatron.bridge", "megatron.core"):
    print(f"{name} {version(name.replace('.', '-'))} from {find_spec(name).origin}", flush=True)
PY
} 2>&1 | tee "${OUT}/train.log"

if [[ -n "${ALIGN_CORPUS}" ]]; then
    "${PYTHON_BIN}" -m torch.distributed.run --standalone --nproc_per_node="${NPROC_PER_NODE:-8}" \
        "${HERE}/accuracy/align_mfsdp.py" --device musa --corpus "${ALIGN_CORPUS}" \
        --output-path "${OUT}" --train-iters "${TRAIN_ITERS:-10}" "${args[@]}" 2>&1 | tee -a "${OUT}/train.log"
else
    "${PYTHON_BIN}" -m torch.distributed.run --standalone --nproc_per_node="${NPROC_PER_NODE:-8}" \
        "${HERE}/pretrain_wan21.py" --dataset-path "${DATASET_PATH}" --output-path "${OUT}" \
        --train-iters "${TRAIN_ITERS:-20}" --global-batch-size "${GLOBAL_BATCH_SIZE:-2}" \
        --micro-batch-size "${MICRO_BATCH_SIZE:-1}" --seq-length "${SEQ_LENGTH:-40000}" \
        --packing-buffer-size "${PACKING_BUFFER_SIZE:-200}" --num-workers "${NUM_WORKERS:-8}" \
        --save-interval "${SAVE_INTERVAL:-0}" "${args[@]}" 2>&1 | tee -a "${OUT}/train.log"
fi
