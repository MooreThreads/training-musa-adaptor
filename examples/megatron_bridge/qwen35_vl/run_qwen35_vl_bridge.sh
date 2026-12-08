#!/usr/bin/env bash
# Qwen3.5-4B on Megatron-Bridge 0.4.2 or 0.6.2, running on training-musa-adaptor.
# Uses the image's own python3 with pip-installed Megatron-Bridge / Megatron-Core;
# MBRIDGE_PATH / MEGATRON_LM_PATH optionally put source checkouts in front of them.
#   bash run_qwen35_vl_bridge.sh                         # 8 cards, TP2 PP1, 20 steps
#   TRAIN_ITERS=1000 bash run_qwen35_vl_bridge.sh         # stress run
#   bash run_qwen35_vl_bridge.sh train.global_batch_size=32   # Hydra override
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${HERE}/../../.." && pwd)"

# Optional source checkouts; unset means the installed megatron-bridge / megatron-core.
MBRIDGE_PATH="${MBRIDGE_PATH:-}"
MEGATRON_LM_PATH="${MEGATRON_LM_PATH:-}"
# Required local inputs; fail before creating output or launching workers.
MODEL_PATH="${MODEL_PATH:-/ipfs/models/Qwen3.5-4B}"
: "${DATASET_ROOT:?Set DATASET_ROOT to the prepared LLaVA-Pretrain directory}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
# Optional GDN TileLang source, independent of whether it has been pip-installed.
TORCH_MUSA_OP_EXTENSION_PATH="${TORCH_MUSA_OP_EXTENSION_PATH:-}"

command -v "${PYTHON_BIN}" >/dev/null || { echo "[ERROR] interpreter not found: ${PYTHON_BIN}" >&2; exit 1; }
for path_var in MODEL_PATH DATASET_ROOT ${MBRIDGE_PATH:+MBRIDGE_PATH} ${MEGATRON_LM_PATH:+MEGATRON_LM_PATH}; do
    input_path="${!path_var}"
    [[ -d "${input_path}" ]] || { echo "[ERROR] ${path_var} is not a directory: ${input_path}" >&2; exit 1; }
    # A source shim symlink must not depend on the output directory's location.
    printf -v "${path_var}" '%s' "$(cd "${input_path}" && pwd)"
done
for required_file in "${MODEL_PATH}/config.json" "${DATASET_ROOT}/blip_laion_cc_sbu_558k.json"; do
    [[ -f "${required_file}" ]] || { echo "[ERROR] required file not found: ${required_file}" >&2; exit 1; }
done
if [[ -n "${MBRIDGE_PATH}" ]]; then
    [[ -f "${MBRIDGE_PATH}/src/megatron/bridge/package_info.py" ]] || { echo "[ERROR] not a Megatron-Bridge checkout: ${MBRIDGE_PATH}" >&2; exit 1; }
fi
PKG_INFO="${MEGATRON_LM_PATH:+${MEGATRON_LM_PATH}/megatron/core/package_info.py}"
if [[ -n "${PKG_INFO}" ]]; then
    [[ -f "${PKG_INFO}" ]] || { echo "[ERROR] required file not found: ${PKG_INFO}" >&2; exit 1; }
fi
if [[ -n "${TORCH_MUSA_OP_EXTENSION_PATH}" ]]; then
    [[ -f "${TORCH_MUSA_OP_EXTENSION_PATH}/torch_musa_op_extension/attention/gated_delta_net.py" ]] || {
        echo "[ERROR] not a torch_musa_op_extension GDN checkout: ${TORCH_MUSA_OP_EXTENSION_PATH}" >&2; exit 1;
    }
    TORCH_MUSA_OP_EXTENSION_PATH="$(cd "${TORCH_MUSA_OP_EXTENSION_PATH}" && pwd)"
fi

TRAIN_ITERS="${TRAIN_ITERS:-20}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}"
TAG="${TAG:-$(date +%Y%m%d_%H%M%S)}"
OUT="${OUT:-$(pwd)/qwen35_vl_bridge_${TAG}}"
mkdir -p "${OUT}"

SOURCE_PATHS="${MBRIDGE_PATH:+${MBRIDGE_PATH}/src}"
if [[ -n "${MBRIDGE_PATH}" || -n "${MEGATRON_LM_PATH}" ]]; then
    source_args=(--out "${OUT}/mcore_shim")
    [[ -z "${MBRIDGE_PATH}" ]] || source_args+=(--bridge "${MBRIDGE_PATH}")
    [[ -z "${MEGATRON_LM_PATH}" ]] || source_args+=(--ml "${MEGATRON_LM_PATH}")
    shim=$("${PYTHON_BIN}" -B "${REPO}/scripts/ut_sweep/mcore_shim.py" "${source_args[@]}")
    SOURCE_PATHS="${SOURCE_PATHS:+${SOURCE_PATHS}:}${shim}"
fi
echo "Model: ${MODEL_PATH}"

# Optional Bridge src / Megatron-Core shim + this repo.
export PYTHONPATH="${SOURCE_PATHS:+${SOURCE_PATHS}:}${REPO}/src${TORCH_MUSA_OP_EXTENSION_PATH:+:$TORCH_MUSA_OP_EXTENSION_PATH}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
# Fail before launching workers when Bridge / Core are neither installed nor overridden.
"${PYTHON_BIN}" - <<'PY' || { echo "[ERROR] install megatron-bridge / megatron-core or set MBRIDGE_PATH / MEGATRON_LM_PATH" >&2; exit 1; }
import importlib.metadata as md
import importlib.util
for module, dist in (("megatron.bridge", "megatron-bridge"), ("megatron.core", "megatron-core")):
    spec = importlib.util.find_spec(module)
    assert spec is not None, module
    try:
        version = md.version(dist)
    except md.PackageNotFoundError:
        version = "(source)"
    print(f"{dist} {version} from {spec.submodule_search_locations[0]}")
PY
export TORCHDYNAMO_DISABLE="${TORCHDYNAMO_DISABLE:-1}"
unset TORCH_DEVICE_BACKEND_AUTOLOAD

# The adaptor activates when megatron.bridge is imported (the automatic
# on-framework channel);
# no activation environment variable is required here.

# MUSA / MCCL runtime and TE flash attention (as in the validated runs).
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export MUSA_EXECUTION_TIMEOUT=3200000 MUSA_BLOCK_SCHEDULE_MODE=1 OMP_NUM_THREADS=8
export MCCL_IB_DISABLE=1 MCCL_PROTOS=2 MCCL_ALGOS=1 MCCL_BUFFSIZE=20971520 MCCL_MAX_NCHANNELS=14 MCCL_CHECK_POINTERS=0
export CUDA_DEVICE_MAX_CONNECTIONS=1 PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True
export NVTE_FLASH_ATTN=1 NVTE_FUSED_ATTN=0 NVTE_UNFUSED_ATTN=0
ulimit -l unlimited 2>/dev/null || true

"${PYTHON_BIN}" -m torch.distributed.run --standalone --nproc_per_node 8 \
    "${HERE}/pretrain_qwen35_vl.py" \
    --model-path "${MODEL_PATH}" \
    --train-data-path "${DATASET_ROOT}/blip_laion_cc_sbu_558k.json" \
    --image-folder "${DATASET_ROOT}" \
    --output-path "${OUT}" \
    --train-iters "${TRAIN_ITERS}" --global-batch-size "${GLOBAL_BATCH_SIZE}" \
    --tp 2 --pp 1 \
    --save-interval 100000 --save-optim false --fp8 false \
    "$@" checkpoint.save=null \
    2>&1 | tee "${OUT}/train.log"
exit "${PIPESTATUS[0]}"
