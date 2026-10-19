#!/usr/bin/env bash
# Qwen3.5-9B full SFT: Trainer + ZeRO-3, no tensor parallelism.
set -euo pipefail

if [[ "${DRY_RUN:-0}" == 1 && "${CHECK_ONLY:-0}" == 1 ]]; then
  echo "Use DRY_RUN=1 or CHECK_ONLY=1 separately; CHECK_ONLY includes decoding." >&2
  exit 2
fi

EXAMPLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL=qwen3_5
BACKEND=trainer
MODEL_DIR="${MODEL_DIR:-/home/mount/sam.chen/models/Qwen3.5-9B}"
MAX_STEPS="${MAX_STEPS:--1}"
[[ "$MAX_STEPS" =~ ^(-1|[1-9][0-9]*)$ ]] || {
  echo "MAX_STEPS must be -1 or a positive integer" >&2; exit 2;
}
DATASET_ROOT="${DATASET_ROOT:-/home/mount/sam.chen/datasets/NeXTVideo_subset}"
RUN_ROOT="${RUN_ROOT:-/home/mount/sam.chen/runs/nextvideo-full-sft}"
RUN_DIR="${RUN_DIR:-$RUN_ROOT/${MODEL}-${BACKEND}-$(date +%Y%m%d-%H%M%S)-$$}"
MODEL_DIR="$(realpath -e -- "$MODEL_DIR")"
DATASET_ROOT="$(realpath -e -- "$DATASET_ROOT")"
[[ -f "$MODEL_DIR/config.json" && -f "$DATASET_ROOT/train.jsonl" ]] || {
  echo "Missing model config.json or dataset train.jsonl" >&2; exit 2;
}
mkdir -p -- "$RUN_DIR"
RUN_DIR="$(realpath -e -- "$RUN_DIR")"

export TORCH_DEVICE_BACKEND_AUTOLOAD=1
export TRAINING_MUSA_ADAPTOR_ENABLED=1
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=1
export MEGATRON_MUSA_PATCH=0
export MEGATRON_MUSA_PATCH_AUTOLOAD=0
export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=',' read -r -a visible_devices <<< "$MUSA_VISIBLE_DEVICES"
export NPROC_PER_NODE="${NPROC_PER_NODE:-${#visible_devices[@]}}"
export MASTER_PORT="${MASTER_PORT:-29551}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
export FORCE_QWENVL_VIDEO_READER=torchcodec
export TORCHCODEC_NUM_THREADS="${TORCHCODEC_NUM_THREADS:-1}"
export VIDEO_MAX_TOKEN_NUM="${VIDEO_MAX_TOKEN_NUM:-128}"
export FPS_MAX_FRAMES="${FPS_MAX_FRAMES:-16}"
export FPS="${FPS:-1}"
# Keep persistent caches on the data volume; multiprocessing temp files must
# be local to avoid NFS .nfs-file cleanup failures at worker shutdown.
export HF_HOME="${HF_HOME:-$RUN_ROOT/cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$RUN_ROOT/cache/modelscope}"
export TMPDIR="${TMPDIR:-/tmp/training-musa-adaptor-${UID}}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$RUN_ROOT/cache/torch_extensions}"
mkdir -p -- "$HF_HOME" "$HF_DATASETS_CACHE" "$MODELSCOPE_CACHE" "$TMPDIR" "$TORCH_EXTENSIONS_DIR"
# Avoid the workspace root's uninstalled torchada/ namespace shadowing a package.
cd -- "$EXAMPLE_DIR"

prepare_args=(--source "$DATASET_ROOT/train.jsonl" --output "$RUN_DIR/train.jsonl")
if [[ "${DRY_RUN:-0}" != 1 ]]; then
  prepare_args+=(--check-video)
fi
"$PYTHON_BIN" "$EXAMPLE_DIR/prepare_dataset.py" "${prepare_args[@]}"
if [[ "${CHECK_ONLY:-0}" == 1 ]]; then
  echo "Data preparation/video check finished; no model weights loaded."
  exit 0
fi

cmd=("$PYTHON_BIN" -m torch.distributed.run
  --nproc_per_node "$NPROC_PER_NODE" --master_port "$MASTER_PORT"
  "$EXAMPLE_DIR/train_sft.py"
  --model "$MODEL_DIR" --model_type "$MODEL" --template "$MODEL"
  --tuner_type full --freeze_llm false --freeze_vit false --freeze_aligner false
  --dataset "$RUN_DIR/train.jsonl" --split_dataset_ratio 0 --strict true
  --torch_dtype bfloat16 --weight_decay 0.01
  --max_length "${MAX_LENGTH:-4096}" --truncation_strategy delete
  --padding_free false --packing false --lazy_tokenize true
  --dataset_num_proc 1 --dataloader_num_workers 0 --dataloader_pin_memory false
  --dataloader_persistent_workers false
  --save_strategy epoch --logging_steps 1 --seed 42
  --output_dir "$RUN_DIR/checkpoints" --add_version false
)
cmd+=(
  --attn_impl sdpa --deepspeed zero3 --optim adamw_torch
  --num_train_epochs "${NUM_TRAIN_EPOCHS:-1}" --max_steps "$MAX_STEPS"
  --per_device_train_batch_size "${MICRO_BATCH_SIZE:-1}"
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-1}"
  --gradient_checkpointing true
  --learning_rate "${LEARNING_RATE:-1e-5}" --warmup_ratio 0.05
  --lr_scheduler_type cosine --max_grad_norm 1
  --eval_strategy no --save_total_limit 1
  --save_only_model "${SAVE_ONLY_MODEL:-true}" --report_to none
)
cmd+=(--add_non_thinking_prefix true)
cmd+=("$@")
printf 'Command: '; printf '%q ' "${cmd[@]}"; printf '\n'
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  echo "DRY_RUN: annotations checked; decoding, model loading and training not executed."
  exit 0
fi
"${cmd[@]}" 2>&1 | tee "$RUN_DIR/train.log"
