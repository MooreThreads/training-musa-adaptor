#!/usr/bin/env bash
# Shared single-node 8x MTT S5000 launcher for Qwen3.5-VL Colocated MIMO
# (WinPlan + ViT-in-PP-Bubble + Async Encoder Offload) via training-musa-adaptor.
# Invoked by run_qwen35_9b.sh / run_qwen35_27b.sh / run_qwen35_35b_a3b.sh.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ADAPTOR="${ADAPTOR:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to a local Qwen3.5-VL HF model directory}"
LANG_COMP="${LANG_COMP:?Set LANG_COMP (e.g. language=tp=1,cp=1,pp=4,dp=2,rank_offset=0)}"
IMG_COMP="${IMG_COMP:?Set IMG_COMP (e.g. images=tp=1,dp=8,rank_offset=0)}"
PP_STAGES="${PP_STAGES:?Set PP_STAGES (e.g. 4 or 8)}"

LANG_DP="${LANG_DP:-$((8 / PP_STAGES))}"
SEQ_LEN="${SEQ_LEN:-8192}"
# In MIMO, --micro-batch-size is the global microbatch across all language DP replicas (1 packed seq / lang DP rank).
MBS="${MBS:-${LANG_DP}}"
GBS="${GBS:-16}"
TRAIN_ITERS="${TRAIN_ITERS:-3}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-0}"
VB_MODE="${VB_MODE:-own}"          # "own" (ViT-in-PP-Bubble) | "off" (NoBubble baseline)
VB_OFFLOAD="${VB_OFFLOAD:-1}"      # 1 (async encoder CPU offload) | 0
MIN_B_HOOK="${MIN_B_HOOK:-$((PP_STAGES - 1))}"
NUM_MBS="${NUM_MBS:-$((GBS / MBS))}"

if [[ -n "${PYTHON_BIN:-}" ]]; then
    PY="${PYTHON_BIN}"
elif [[ -x "/opt/venvs/py312/bin/python" ]]; then
    PY="/opt/venvs/py312/bin/python"
else
    PY="$(command -v python3)"
fi
[[ -x "${PY}" ]] || { echo "[ERROR] Python interpreter not found or not executable: ${PY}" >&2; exit 1; }

# Dataset & DCVLM B20 packed paths (set via environment variables)
DATASET_ROOT="${DATASET_ROOT:?Set DATASET_ROOT to the local DCVLM dataset directory}"
DCVLM_CACHE="${DCVLM_CACHE:?Set DCVLM_CACHE to the DCVLM B20 metadata cache directory}"
DCVLM_B20_GRID_MANIFEST="${DCVLM_B20_GRID_MANIFEST:?Set DCVLM_B20_GRID_MANIFEST to the pack_grids.jsonl.xz manifest}"
HF_PROC="${HF_PROC:-${MODEL_PATH}}"

# Preflight checks before creating output directory or launching workers
[[ -d "${ADAPTOR}/src/training_musa_adaptor/patches/multi_modal_hetero" && -d "${ADAPTOR}/src/training_musa_adaptor/integrations/multi_modal_hetero" ]] || {
    echo "[ERROR] multi_modal_hetero package not found under ADAPTOR=${ADAPTOR}" >&2
    exit 1
}
[[ -d "${MODEL_PATH}" && -f "${MODEL_PATH}/config.json" ]] || {
    echo "[ERROR] MODEL_PATH must be a directory containing config.json: ${MODEL_PATH}" >&2
    exit 1
}
[[ -d "${DATASET_ROOT}" ]] || { echo "[ERROR] DATASET_ROOT directory not found: ${DATASET_ROOT}" >&2; exit 1; }
[[ -d "${DCVLM_CACHE}" ]] || { echo "[ERROR] DCVLM_CACHE directory not found: ${DCVLM_CACHE}" >&2; exit 1; }
[[ -f "${DCVLM_B20_GRID_MANIFEST}" ]] || {
    echo "[ERROR] DCVLM_B20_GRID_MANIFEST file not found: ${DCVLM_B20_GRID_MANIFEST}" >&2
    exit 1
}

MODEL_PATH="$(cd "${MODEL_PATH}" && pwd)"
HF_PROC="$(cd "${HF_PROC}" && pwd)"
DATASET_ROOT="$(cd "${DATASET_ROOT}" && pwd)"
DCVLM_CACHE="$(cd "${DCVLM_CACHE}" && pwd)"

# Output directory: honor OUT directly (matching examples/megatron_bridge/qwen35_vl), else OUT_ROOT/RUN_NAME
DEFAULT_RUN_PREFIX="${DEFAULT_RUN_PREFIX:-qwen35_mimo}"
if [[ -n "${OUT:-}" ]]; then
    OUT_DIR="${OUT}"
    RUN_NAME="${RUN_NAME:-$(basename "${OUT_DIR}")}"
else
    TAG="${TAG:-$(date +%Y%m%d_%H%M%S)}"
    RUN_NAME="${RUN_NAME:-${DEFAULT_RUN_PREFIX}_${TAG}}"
    OUT_ROOT="${OUT_ROOT:-${PWD}/runs}"
    OUT_DIR="${OUT_ROOT}/${RUN_NAME}"
fi
mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

export SEQ="${SEQ_LEN}"
export GBS="${GBS}"
export MBS="${MBS}"
export RUN_NAME="${RUN_NAME}"
export PYTHONPATH="${ADAPTOR}/src:${ADAPTOR}/examples/multi_modal_hetero${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=1
unset TORCH_DEVICE_BACKEND_AUTOLOAD
export TORCHDYNAMO_DISABLE=1

# MUSA / MCCL / TE runtime (validated TMA 3.0.0 settings)
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export MUSA_EXECUTION_TIMEOUT="${MUSA_EXECUTION_TIMEOUT:-3200000}"
export MUSA_BLOCK_SCHEDULE_MODE="${MUSA_BLOCK_SCHEDULE_MODE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MCCL_IB_DISABLE="${MCCL_IB_DISABLE:-1}"
export MCCL_PROTOS="${MCCL_PROTOS:-2}"
export MCCL_ALGOS="${MCCL_ALGOS:-1}"
export MCCL_BUFFSIZE="${MCCL_BUFFSIZE:-20971520}"
export MCCL_MAX_NCHANNELS="${MCCL_MAX_NCHANNELS:-14}"
export MCCL_CHECK_POINTERS="${MCCL_CHECK_POINTERS:-0}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export PYTORCH_MUSA_ALLOC_CONF="${PYTORCH_MUSA_ALLOC_CONF:-expandable_segments:True}"
unset NVTE_FLASH_ATTN NVTE_FUSED_ATTN NVTE_UNFUSED_ATTN
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"

# DCVLM B20 dataset & runtime settings
export DCVLM_B20_SCHEDULE=1
export DCVLM_B20_INPUTS=1
export DCVLM_B20_PACKED_INDEX=1
export DCVLM_PACKED_RUNTIME=1
export DCVLM_B20_SPLIT="${DCVLM_B20_SPLIT:-formal}"
export DCVLM_CACHE="${DCVLM_CACHE}"
export DCVLM_B20_GRID_MANIFEST="${DCVLM_B20_GRID_MANIFEST}"
export DCVLM_TAR_ROOT="${DATASET_ROOT}"
export DCVLM_RUN="${OUT_DIR}"
export DCVLM_B20_FACTORY_RECEIPTS="${OUT_DIR}/packed_factory"
export DCVLM_B20_PACKED_STARTUP="${OUT_DIR}/packed_startup"
export DCVLM_PERF_NO_INPUT_AUDIT=1
export DCVLM_B20_NUM_WORKERS="${DCVLM_B20_NUM_WORKERS:-2}"
export DCVLM_B20_ASYNC_WORKERS="${DCVLM_B20_ASYNC_WORKERS:-2}"
if [[ "${VB_MODE}" == "off" ]]; then
    export DCVLM_B20_ASYNC_DECODE="${DCVLM_B20_ASYNC_DECODE:-0}"
    export VB_V2_PLANNER="${VB_V2_PLANNER:-no_bubble}"
else
    export DCVLM_B20_ASYNC_DECODE="${DCVLM_B20_ASYNC_DECODE:-1}"
    export VB_V2_PLANNER="${VB_V2_PLANNER:-decoupled_winplan}"
fi
export HF_PROC="${HF_PROC}"

# Bubble / WinPlan / Offload settings (out-of-the-box calibrated defaults; override VB_V2_* if needed)
export VB_MODE="${VB_MODE}"
export VB_SYNC="${VB_SYNC:-device}"
export VB_V2_STAGES="${PP_STAGES}"
export VB_V2_MICROBATCHES="${NUM_MBS}"
export VB_V2_MIN_B_HOOK="${MIN_B_HOOK}"
export VB_V2_HYBRID_COUPLED_P2="${VB_V2_HYBRID_COUPLED_P2:-1}"
export VB_V2_P1_WINPLAN="${VB_V2_P1_WINPLAN:-1}"
export VB_V2_P3_WINPLAN="${VB_V2_P3_WINPLAN:-1}"
export VB_V2_ASYNC_B_SEND="${VB_V2_ASYNC_B_SEND:-1}"
export VB_V2_OFFLOAD="${VB_OFFLOAD}"
export VB_V2_OFFLOAD_ACT="${VB_OFFLOAD}"
export VB_V2_OFFLOAD_P2_ACT="${VB_OFFLOAD}"
export VB_V2_OFFLOAD_PARAMS="${VB_OFFLOAD}"
export VB_V2_OFFLOAD_LEAD="${VB_V2_OFFLOAD_LEAD:-2}"
export VB_V2_FREE_INPUTS="${VB_V2_FREE_INPUTS:-1}"
export VB_V2_CACHE_RELEASE_MODE="${VB_V2_CACHE_RELEASE_MODE:-watermark}"
export VB_V2_CACHE_WATERMARK_GB="${VB_V2_CACHE_WATERMARK_GB:-72.0}"
export VB_LEGACY_MUSA_OPS=0
export BD_RECORD_MEMORY=1
export BD_ITERS="${TRAIN_ITERS}"
export TRACE_ON="${TRACE_ON:-0}"
export TRACE_ARM="${TRACE_ARM:-mimo}"
export TRACE_STEPS="${TRACE_STEPS:-3}"
export TRACE_DIR="${TRACE_DIR:-${OUT_DIR}/traces}"
export TAG="${TAG:-${RUN_NAME}}"
export STAGERC_HIDDEN="${STAGERC_HIDDEN:-}"

EXTRA_PROVIDER_ARGS=()
if ! "${PY}" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('fused_weight_gradient_mlp_cuda') else 1)" 2>/dev/null; then
    EXTRA_PROVIDER_ARGS+=(--provider-override gradient_accumulation_fusion=False)
fi
EXTRA_ARGS=(${EXTRA_PROVIDER_ARGS[@]+"${EXTRA_PROVIDER_ARGS[@]}"} "$@")

cd "${OUT_DIR}"
ulimit -l unlimited 2>/dev/null || true

"${PY}" -m torch.distributed.run --standalone --nproc_per_node=8 \
    -m vit_bubble.entry \
    --hf-model "${MODEL_PATH}" \
    --processor-path "${HF_PROC}" \
    --allow-random-init \
    --dataset-path "${DATASET_ROOT}" \
    --schema-adapter video_frames_qa \
    --seq-length "${SEQ_LEN}" \
    --pad-to-seq-length true \
    --train-iters "${TRAIN_ITERS}" \
    --global-batch-size "${GBS}" \
    --micro-batch-size "${MBS}" \
    --seed 1234 \
    --log-interval 1 \
    --dataloader-type single \
    --num-workers 2 \
    --dataloader-start-method spawn \
    --experiment-root "${OUT_DIR}" \
    --run-name "${RUN_NAME}" \
    ${CHECKPOINT_DIR:+--checkpoint-dir "${CHECKPOINT_DIR}"} \
    ${CHECKPOINT_INTERVAL:+--checkpoint-interval "${CHECKPOINT_INTERVAL}"} \
    --component "${LANG_COMP}" \
    --component "${IMG_COMP}" \
    --recompute-granularity "${RECOMPUTE_GRANULARITY:-full}" \
    --recompute-method uniform \
    --recompute-num-layers "${RECOMPUTE_NUM_LAYERS:-1}" \
    --vision-recompute-granularity "${VISION_RECOMPUTE_GRANULARITY:-full}" \
    --vision-recompute-num-layers "${VISION_RECOMPUTE_NUM_LAYERS:-9}" \
    --provider-override sequence_parallel=False \
    --provider-override attention_backend=flash \
    --provider-override cross_entropy_fusion_impl=native \
    --lr "${LR:-2e-5}" \
    --min-lr "${MIN_LR:-2e-6}" \
    "${EXTRA_ARGS[@]}" \
    2>&1 | tee "${OUT_DIR}/train.log"
exit "${PIPESTATUS[0]}"
