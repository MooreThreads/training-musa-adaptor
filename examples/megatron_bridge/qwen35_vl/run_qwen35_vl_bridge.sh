#!/usr/bin/env bash
# Qwen3.5-4B on Megatron-Bridge 0.4.2, running on training-musa-adaptor.
# Uses the image's own python3; Bridge, Megatron-Core and this repo are put on PYTHONPATH.
#   bash run_qwen35_vl_bridge.sh                         # 8 cards, TP2 PP1, 20 steps
#   TRAIN_ITERS=1000 bash run_qwen35_vl_bridge.sh         # stress run
#   bash run_qwen35_vl_bridge.sh train.global_batch_size=32   # Hydra override
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${HERE}/../../.." && pwd)"

# Required local inputs; fail before creating output or launching workers.
: "${MBRIDGE_PATH:?Set MBRIDGE_PATH to the Megatron-Bridge checkout}"
: "${MEGATRON_LM_PATH:?Set MEGATRON_LM_PATH to the Megatron-LM checkout}"
MODEL_PATH="${MODEL_PATH:-/ipfs/models/Qwen3.5-4B}"
: "${DATASET_ROOT:?Set DATASET_ROOT to the prepared LLaVA-Pretrain directory}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
# Optional GDN TileLang source, independent of whether it has been pip-installed.
TORCH_MUSA_OP_EXTENSION_PATH="${TORCH_MUSA_OP_EXTENSION_PATH:-}"

command -v "${PYTHON_BIN}" >/dev/null || { echo "[ERROR] interpreter not found: ${PYTHON_BIN}" >&2; exit 1; }
for path_var in MBRIDGE_PATH MEGATRON_LM_PATH MODEL_PATH DATASET_ROOT; do
    input_path="${!path_var}"
    [[ -d "${input_path}" ]] || { echo "[ERROR] ${path_var} is not a directory: ${input_path}" >&2; exit 1; }
    # A source shim symlink must not depend on the output directory's location.
    printf -v "${path_var}" '%s' "$(cd "${input_path}" && pwd)"
done
PKG_INFO="${MEGATRON_LM_PATH}/megatron/core/package_info.py"
for required_file in "${PKG_INFO}" "${MODEL_PATH}/config.json" "${DATASET_ROOT}/blip_laion_cc_sbu_558k.json"; do
    [[ -f "${required_file}" ]] || { echo "[ERROR] required file not found: ${required_file}" >&2; exit 1; }
done
[[ -d "${MBRIDGE_PATH}/src/megatron/bridge" ]] || { echo "[ERROR] not a Megatron-Bridge checkout: ${MBRIDGE_PATH}" >&2; exit 1; }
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

# Megatron-Core is loaded from source, so pip knows nothing about it. Build a tiny shim dir
# holding (1) a `megatron` link to the checkout's package -- putting the whole checkout on the
# path would expose its examples/ and tools/ and shadow Bridge's own -- and (2) a dist-info
# carrying the version, which the adaptor's version gates read.
pkg_field() { sed -nE "s/^$1[[:space:]]*=[[:space:]]*[\"']?([^\"']*)[\"']?.*/\1/p" "${PKG_INFO}" | head -n1; }
MCORE_VERSION="$(pkg_field MAJOR).$(pkg_field MINOR).$(pkg_field PATCH)$(pkg_field PRE_RELEASE)"
MCORE_SHIM="${OUT}/mcore_shim"
mkdir -p "${MCORE_SHIM}/megatron_core-${MCORE_VERSION}.dist-info"
ln -sfn "${MEGATRON_LM_PATH}/megatron" "${MCORE_SHIM}/megatron"
printf 'Metadata-Version: 2.1\nName: megatron-core\nVersion: %s\n' "${MCORE_VERSION}" \
    > "${MCORE_SHIM}/megatron_core-${MCORE_VERSION}.dist-info/METADATA"
echo "Megatron-Core ${MCORE_VERSION} from ${MEGATRON_LM_PATH}"
echo "Model: ${MODEL_PATH}"

# Bridge src + the Megatron-Core shim + this repo.
export PYTHONPATH="${MBRIDGE_PATH}/src:${MCORE_SHIM}:${REPO}/src${TORCH_MUSA_OP_EXTENSION_PATH:+:$TORCH_MUSA_OP_EXTENSION_PATH}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export TORCHDYNAMO_DISABLE="${TORCHDYNAMO_DISABLE:-1}"
unset TORCH_DEVICE_BACKEND_AUTOLOAD

# The image also carries the legacy megatron-musa-patch, which would auto-load; keep it inert.
export MEGATRON_MUSA_PATCH=0 MEGATRON_MUSA_PATCH_AUTOLOAD=0
export TRAINING_MUSA_ADAPTOR_ENABLED=1        # the launcher activates the adaptor explicitly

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
