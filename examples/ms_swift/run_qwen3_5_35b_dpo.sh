#!/usr/bin/env bash
# Qwen3.5-35B-A3B DPO: Megatron, TP=1 and PP=8 by default.
set -euo pipefail

DRY_RUN="${DRY_RUN:-0}"
CHECK_ONLY="${CHECK_ONLY:-0}"
[[ "$DRY_RUN" =~ ^[01]$ && "$CHECK_ONLY" =~ ^[01]$ ]] || {
  echo "DRY_RUN and CHECK_ONLY must be 0 or 1" >&2; exit 2;
}
if [[ "$DRY_RUN" == 1 && "$CHECK_ONLY" == 1 ]]; then
  echo "Use DRY_RUN=1 or CHECK_ONLY=1 separately" >&2; exit 2
fi
MAX_STEPS="${MAX_STEPS:--1}"
[[ "$MAX_STEPS" =~ ^(-1|[1-9][0-9]*)$ ]] || {
  echo "MAX_STEPS must be -1 or a positive integer" >&2; exit 2;
}
EXAMPLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$(command -v -- "${PYTHON_BIN:-python3}")" || {
  echo "Python executable not found" >&2; exit 2;
}
# Keep the interpreter/venv symlink, but anchor relative paths before cd.
PYTHON_BIN="$(realpath -s -e -- "$PYTHON_BIN")"
MODEL_TYPE=qwen3_5_moe
MODEL_DIR="${MODEL_DIR:-/home/mount/models/Qwen3.5-35B-A3B}"
DATA_ROOT="${DATA_ROOT:-${DATASET_ROOT:-/home/mount/sam.chen/datasets/ms_swift_preference}}"
DATA_LIMIT="${DATA_LIMIT:-256}"
SOURCE="${DPO_SOURCE:-$DATA_ROOT/raw_hf2/data/train-00000-of-00001.parquet}"
RUN_ROOT="${RUN_ROOT:-${RUN_DIR:-/home/mount/sam.chen/runs/ms-swift-dpo}}"
RUN_DIR="${RUN_DIR:-$RUN_ROOT/qwen3_5_35b-$(date +%Y%m%d-%H%M%S)-$$}"

export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=',' read -r -a visible_devices <<< "$MUSA_VISIBLE_DEVICES"
export NPROC_PER_NODE="${NPROC_PER_NODE:-${#visible_devices[@]}}"
export MASTER_PORT="${MASTER_PORT:-29561}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
MAX_LENGTH="${MAX_LENGTH:-4096}"
TP="${TP:-1}"
PP="${PP:-8}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-8}"
for name in NPROC_PER_NODE MASTER_PORT MICRO_BATCH_SIZE MAX_LENGTH DATA_LIMIT TP PP GLOBAL_BATCH_SIZE; do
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
if (( NPROC_PER_NODE % (TP * PP) != 0 )); then
  echo "NPROC_PER_NODE must be divisible by TP * PP (CP=1)" >&2; exit 2
fi
DP=$((NPROC_PER_NODE / TP / PP))
if (( GLOBAL_BATCH_SIZE % (MICRO_BATCH_SIZE * DP) != 0 )); then
  echo "GLOBAL_BATCH_SIZE must be divisible by MICRO_BATCH_SIZE * DP" >&2; exit 2
fi

MODEL_DIR="$(realpath -e -- "$MODEL_DIR")"
[[ -f "$MODEL_DIR/config.json" ]] || {
  echo "Missing model config.json: $MODEL_DIR" >&2; exit 2;
}
SOURCE="$(realpath -e -- "$SOURCE")"
[[ -f "$SOURCE" ]] || { echo "Missing source parquet: $SOURCE" >&2; exit 2; }
REF_MODEL_DIR="$(realpath -e -- "${REF_MODEL_DIR:-$MODEL_DIR}")"
[[ -f "$REF_MODEL_DIR/config.json" ]] || {
  echo "Missing reference config.json: $REF_MODEL_DIR" >&2; exit 2;
}
RUN_ROOT="$(realpath -m -- "$RUN_ROOT")"
RUN_DIR="$(realpath -m -- "$RUN_DIR")"
mkdir -p -- "$RUN_DIR"

export TORCH_DEVICE_BACKEND_AUTOLOAD=1
export TRAINING_MUSA_ADAPTOR_ENABLED=1
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=1
export MEGATRON_MUSA_PATCH=0
export MEGATRON_MUSA_PATCH_AUTOLOAD=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
# Policy and reference weights are both resident; the transient 248k-vocab CE
# buffer fragmented the 80 GiB pool. Expandable segments avoid that OOM.
export PYTORCH_MUSA_ALLOC_CONF="${PYTORCH_MUSA_ALLOC_CONF:-expandable_segments:True}"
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

DATA="$RUN_DIR/dpo.jsonl"
"$PYTHON_BIN" "$EXAMPLE_DIR/prepare_text_data.py" dpo --source "$SOURCE" --output "$DATA" --limit "$DATA_LIMIT"
if [[ "$CHECK_ONLY" == 1 ]]; then
  echo "Data check finished; no model weights loaded."
  exit 0
fi

cmd=(
  "$PYTHON_BIN" -m swift.cli._megatron.main rlhf
  --model "$MODEL_DIR"
  --model_type "$MODEL_TYPE"
  --dataset "$DATA"
  --tuner_type full
  --torch_dtype bfloat16
  --max_length "$MAX_LENGTH"
  --tensor_model_parallel_size "$TP"
  --pipeline_model_parallel_size "$PP"
  --context_parallel_size 1
  --sequence_parallel false
  --micro_batch_size "$MICRO_BATCH_SIZE"
  --global_batch_size "$GLOBAL_BATCH_SIZE"
  --recompute_granularity full
  --recompute_method uniform
  --recompute_num_layers 1
  --attention_backend flash
  --use_distributed_optimizer true
  --optimizer_cpu_offload true
  --use_precision_aware_optimizer true
  --optimizer_offload_fraction "${OPTIMIZER_OFFLOAD_FRACTION:-0.5}"
  --lr "${LEARNING_RATE:-1e-5}"
  --lr_warmup_fraction 0.05
  --finetune true
  --check_model false
  --output_dir "$RUN_DIR/checkpoints"
  --save_safetensors false
  --no_save_optim "${SAVE_ONLY_MODEL:-true}"
  --no_save_rng "${SAVE_ONLY_MODEL:-true}"
  --rlhf_type dpo
  --ref_model "$REF_MODEL_DIR"
  --loss_type sigmoid
  --beta "${BETA:-0.1}"
  --rpo_alpha "${RPO_ALPHA:-0.1}"
  --padding_free false
  --packing false
)
if [[ "$MAX_STEPS" == -1 ]]; then
  cmd+=(--num_train_epochs "${NUM_TRAIN_EPOCHS:-1}")
else
  cmd+=(--train_iters "$MAX_STEPS" --lr_decay_iters "$MAX_STEPS" --lr_warmup_iters 0)
fi
echo "Megatron: TP=$TP PP=$PP DP=$DP global_batch=$GLOBAL_BATCH_SIZE"
cmd+=("$@")
printf 'Command: '; printf '%q ' "${cmd[@]}"; printf '\n'
if [[ "$DRY_RUN" == 1 ]]; then
  echo "DRY_RUN: data converted; model loading and training not executed."
  exit 0
fi
"${cmd[@]}" 2>&1 | tee "$RUN_DIR/train.log"
