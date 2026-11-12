#!/usr/bin/env bash
# Qwen3.5-9B LoRA SFT: Trainer + ZeRO-3, no tensor parallelism.
set -euo pipefail

DRY_RUN="${DRY_RUN:-0}"
CHECK_ONLY="${CHECK_ONLY:-0}"
[[ "$DRY_RUN" =~ ^[01]$ && "$CHECK_ONLY" =~ ^[01]$ ]] || {
  echo "DRY_RUN and CHECK_ONLY must be 0 or 1" >&2; exit 2;
}
if [[ "$DRY_RUN" == 1 && "$CHECK_ONLY" == 1 ]]; then
  echo "Use DRY_RUN=1 or CHECK_ONLY=1 separately" >&2; exit 2
fi
MAX_STEPS="${MAX_STEPS:-30}"
[[ "$MAX_STEPS" =~ ^(-1|[1-9][0-9]*)$ ]] || {
  echo "MAX_STEPS must be -1 or a positive integer" >&2; exit 2;
}
LORA_RANK="${LORA_RANK:-8}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
[[ "$LORA_RANK" =~ ^[1-9][0-9]*$ ]] || {
  echo "LORA_RANK must be a positive integer" >&2; exit 2;
}
for name in LORA_ALPHA LORA_DROPOUT; do
  [[ "${!name}" =~ ^[0-9]+(\.[0-9]+)?$ ]] || {
    echo "$name must be a nonnegative number" >&2; exit 2;
  }
done
awk -v a="$LORA_ALPHA" 'BEGIN { exit !(a > 0) }' || {
  echo "LORA_ALPHA must be positive" >&2; exit 2;
}
awk -v d="$LORA_DROPOUT" 'BEGIN { exit !(d >= 0 && d < 1) }' || {
  echo "LORA_DROPOUT must be in [0, 1)" >&2; exit 2;
}
EXAMPLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$(command -v -- "${PYTHON_BIN:-python3}")" || {
  echo "Python executable not found" >&2; exit 2;
}
# Keep the interpreter/venv symlink, but anchor relative paths before cd.
PYTHON_BIN="$(realpath -s -e -- "$PYTHON_BIN")"
MODEL=qwen3_5
BACKEND=trainer
MODEL_DIR="${MODEL_DIR:-/mnt/his_test/sam.chen/models/Qwen3.5-9B}"
DATASET_ROOT="${DATASET_ROOT:-${DATA_ROOT:-/mnt/his_test/datasets/NeXTVideo}}"
RUN_ROOT="${RUN_ROOT:-${RUN_DIR:-/mnt/his_test/sam.chen/runs/nextvideo-lora-sft}}"
RUN_DIR="${RUN_DIR:-$RUN_ROOT/${MODEL}-${BACKEND}-$(date +%Y%m%d-%H%M%S)-$$}"

export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=',' read -r -a visible_devices <<< "$MUSA_VISIBLE_DEVICES"
export NPROC_PER_NODE="${NPROC_PER_NODE:-${#visible_devices[@]}}"
export MASTER_PORT="${MASTER_PORT:-29551}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
MAX_LENGTH="${MAX_LENGTH:-4096}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
for name in NPROC_PER_NODE MASTER_PORT MICRO_BATCH_SIZE MAX_LENGTH GRADIENT_ACCUMULATION_STEPS; do
  [[ "${!name}" =~ ^[1-9][0-9]*$ ]] || {
    echo "$name must be a positive integer" >&2; exit 2;
  }
done
if (( NPROC_PER_NODE > ${#visible_devices[@]} )); then
  echo "NPROC_PER_NODE exceeds the number of visible devices" >&2; exit 2
fi
if (( ${#MASTER_PORT} > 5 || MASTER_PORT > 65535 )); then
  echo "MASTER_PORT must be between 1 and 65535" >&2; exit 2
fi

MODEL_DIR="$(realpath -e -- "$MODEL_DIR")"
[[ -f "$MODEL_DIR/config.json" ]] || {
  echo "Missing model config.json: $MODEL_DIR" >&2; exit 2;
}
DATASET_ROOT="$(realpath -e -- "$DATASET_ROOT")"
[[ -f "$DATASET_ROOT/train.jsonl" ]] || {
  echo "Missing annotations: $DATASET_ROOT/train.jsonl" >&2; exit 2;
}
RUN_ROOT="$(realpath -m -- "$RUN_ROOT")"
RUN_DIR="$(realpath -m -- "$RUN_DIR")"
mkdir -p -- "$RUN_DIR"

export TORCH_DEVICE_BACKEND_AUTOLOAD=1
export TRAINING_MUSA_ADAPTOR_ENABLED=1
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export FORCE_QWENVL_VIDEO_READER=torchcodec
export TORCHCODEC_NUM_THREADS="${TORCHCODEC_NUM_THREADS:-1}"
export VIDEO_MAX_TOKEN_NUM="${VIDEO_MAX_TOKEN_NUM:-128}"
export FPS_MAX_FRAMES="${FPS_MAX_FRAMES:-16}"
export FPS="${FPS:-1}"
# Persistent caches follow RUN_ROOT; temporary files default to local storage.
export HF_HOME="${HF_HOME:-$RUN_ROOT/cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$RUN_ROOT/cache/modelscope}"
export TMPDIR="${TMPDIR:-/tmp/training-musa-adaptor-${UID}}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$RUN_ROOT/cache/torch_extensions}"
for cache_var in HF_HOME HF_DATASETS_CACHE MODELSCOPE_CACHE TMPDIR TORCH_EXTENSIONS_DIR; do
  printf -v "$cache_var" '%s' "$(realpath -m -- "${!cache_var}")"
  mkdir -p -- "${!cache_var}"
done
# Avoid uninstalled workspace packages shadowing the installed training stack.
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
  --module swift.cli.sft
  --model "$MODEL_DIR" --model_type "$MODEL" --template "$MODEL"
  --tuner_type lora --target_modules all-linear
  --freeze_llm false --freeze_vit true --freeze_aligner true
  --lora_rank "$LORA_RANK" --lora_alpha "$LORA_ALPHA" --lora_dropout "$LORA_DROPOUT"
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
  --learning_rate "${LEARNING_RATE:-1e-4}" --warmup_ratio 0.05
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
