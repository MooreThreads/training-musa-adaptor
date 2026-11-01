#!/usr/bin/env bash
# Local MUSA validation of 01_qwen_3.5_9B_1gpu_bs1_ga2_8k.sh.
# Keep actual customer CLI settings; the original filename/comments can differ.
# Only override MAX_STEPS=4 for the bounded validation run.
set -e
set -o pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ADAPTOR_DIR="${ADAPTOR_DIR:-$SCRIPT_DIR/../training-musa-adaptor}"
ADAPTOR_DIR="$(realpath -e -- "$ADAPTOR_DIR")"
export PYTHONPATH="$ADAPTOR_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=1
export TRAINING_MUSA_ADAPTOR_ENABLED=1
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
# One decoder worker per rank keeps the 8-rank job from spawning excessive
# codec threads; override these knobs for a machine-specific benchmark.
export TORCHCODEC_NUM_THREADS="${TORCHCODEC_NUM_THREADS:-2}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-1}"
DATALOADER_PREFETCH_FACTOR="${DATALOADER_PREFETCH_FACTOR:-1}"
DATALOADER_ARGS=(
    --dataloader_num_workers "${DATALOADER_NUM_WORKERS}"
    --dataloader_prefetch_factor "${DATALOADER_PREFETCH_FACTOR}"
    --dataloader_persistent_workers true
    --dataloader_pin_memory true
)

# ---- 视频/分辨率 caps(qwen_vl_utils 口径) + 运行环境 ----
environment_args=(
    "TORCH_GROUPED_MM_DISABLE=1"
    "PYTORCH_MUSA_ALLOC_CONF=${PYTORCH_MUSA_ALLOC_CONF:-expandable_segments:True}"
    "NCCL_CONNECT_TIMEOUT=180000"
    "MAX_PIXELS=501760"
    "VIDEO_MAX_TOKEN_NUM=134"
    "FPS=1"
    "FPS_MAX_FRAMES=64"
    "FORCE_QWENVL_VIDEO_READER=torchcodec"
)
for env in "${environment_args[@]}"; do
    export "$env"
done

# Preserve the executable customer topology: 8 processes on one node.
export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=${MASTER_PORT:-$(shuf -n 1 -i 20000-65000)}
export NNODES=1
export NODE_RANK=0
export NPROC_PER_NODE=8
export WORLD_SIZE=8

BASH_FILENAME=$(basename "$0" .sh)
MODEL_PATH="${MODEL_PATH:-/home/mount/sam.chen/models/Qwen3.5-9B}"
DATASET_ROOT="${DATASET_ROOT:-/home/mount/datasets/NeXTVideo}"
OUTPUT_DIR="${OUTPUT_DIR:-/home/mount/sam.chen/runs/customer-qwen35-9b-validation/output_${BASH_FILENAME}_$(date +%Y%m%d_%H%M%S)}"
mkdir -p -- "$OUTPUT_DIR"
MODEL_PATH="$(realpath -e -- "$MODEL_PATH")"
OUTPUT_DIR="$(realpath -e -- "$OUTPUT_DIR")"
if [[ -z "${TRAIN_DATA:-}" ]]; then
    TRAIN_DATA="$OUTPUT_DIR/train.jsonl"
    python3 "$ADAPTOR_DIR/examples/ms_swift/prepare_dataset.py" \
        --source "$DATASET_ROOT/train.jsonl" --output "$TRAIN_DATA" --check-video
fi
TRAIN_DATA="$(realpath -e -- "$TRAIN_DATA")"
VAL_DATA="${VAL_DATA:-$TRAIN_DATA}"
cd -- "$ADAPTOR_DIR/examples/ms_swift"

# ---- 模型参数(全参训练 LLM；ViT/aligner 冻结) ----
model_args=(
    --model "${MODEL_PATH}"
    --torch_dtype bfloat16
    --tuner_type full
    --freeze_llm false
    --freeze_vit true
    --freeze_aligner true
    --attn_impl sdpa
)

# ---- 训练参数 ----
# Preserve the customer gradient accumulation/checkpointing and max_steps default.
training_args=(
    --max_steps ${MAX_STEPS:-1000}
    --per_device_train_batch_size 1
    --gradient_accumulation_steps 2
    --learning_rate 1e-5
    --warmup_ratio 0.05
    --max_length 8192
    --truncation_strategy delete
    --gradient_checkpointing true
    --logging_steps 1
    --logging_nan_inf_filter false
    --eval_strategy no
    --save_strategy no
    --report_to none
)

other_args=(
    --dataset "${TRAIN_DATA}"
    --dataset_num_proc 4
    --load_from_cache_file false
    --output_dir "${OUTPUT_DIR}"
    "${DATALOADER_ARGS[@]}"
)

echo "==================== Qwen3.5-9B baseline (MUSA, world_size=${WORLD_SIZE}) ===================="
echo "Model:      ${MODEL_PATH}"
echo "Train:      ${TRAIN_DATA}"
echo "Output dir: ${OUTPUT_DIR}"
echo "caps: MAX_PIXELS=${MAX_PIXELS} VIDEO_MAX_TOKEN_NUM=${VIDEO_MAX_TOKEN_NUM} FPS=${FPS} FPS_MAX_FRAMES=${FPS_MAX_FRAMES}"

NPROC_PER_NODE=${NPROC_PER_NODE} \
NNODES=${NNODES} \
NODE_RANK=${NODE_RANK} \
MASTER_ADDR=${MASTER_ADDR} \
MASTER_PORT=${MASTER_PORT} \
swift sft \
    "${model_args[@]}"    \
    "${training_args[@]}" \
    "${other_args[@]}" "$@" 2>&1 | tee "${OUTPUT_DIR}/train.${NODE_RANK}.log"
