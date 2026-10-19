#!/usr/bin/env bash
set -euo pipefail
EXAMPLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_DIR="${MODEL_DIR:-/home/mount/models/Qwen3-VL-32B-Instruct}"
MODEL_TYPE=qwen3_vl
DATA_ROOT="${DATA_ROOT:-/home/mount/sam.chen/datasets/ms_swift_preference}"
RUN_ROOT="${RUN_ROOT:-/home/mount/sam.chen/runs/ms-swift-pt}"
RUN_DIR="${RUN_DIR:-$RUN_ROOT/qwen3_vl_32b-$(date +%Y%m%d-%H%M%S)-$$}"
DATA_LIMIT="${DATA_LIMIT:-256}"
MAX_STEPS="${MAX_STEPS:--1}"
[[ -f "$MODEL_DIR/config.json" ]] || exit 2
mkdir -p "$RUN_DIR"; RUN_DIR="$(realpath -e -- "$RUN_DIR")"
export TORCH_DEVICE_BACKEND_AUTOLOAD=1 TRAINING_MUSA_ADAPTOR_ENABLED=1 TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 MEGATRON_MUSA_PATCH=0 MEGATRON_MUSA_PATCH_AUTOLOAD=0
export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"; IFS="," read -r -a DEVICES <<< "$MUSA_VISIBLE_DEVICES"; export NPROC_PER_NODE="${NPROC_PER_NODE:-${#DEVICES[@]}}" MASTER_PORT="${MASTER_PORT:-29561}"
export HF_HOME="${HF_HOME:-$RUN_ROOT/cache/huggingface}" HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$RUN_ROOT/cache/huggingface/datasets}" TMPDIR="${TMPDIR:-/tmp/training-musa-adaptor-${UID}}"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$TMPDIR"; cd "$EXAMPLE_DIR"
DATA="$RUN_DIR/train.jsonl"
SOURCE="${PT_SOURCE:-$DATA_ROOT/raw/wikitext2-train.parquet}"
"$PYTHON_BIN" "$EXAMPLE_DIR/prepare_text_data.py" pt --source "$SOURCE" --output "$DATA" --limit "$DATA_LIMIT"
TP="${TP:-1}"; PP="${PP:-8}"; [[ "$NPROC_PER_NODE" -eq $((TP*PP)) ]] || exit 2
cmd=("$PYTHON_BIN" -m swift.cli._megatron.main pt --model "$MODEL_DIR" --model_type "$MODEL_TYPE" --dataset "$DATA" --tuner_type full --torch_dtype bfloat16 --max_length 4096 --tensor_model_parallel_size "$TP" --pipeline_model_parallel_size "$PP" --context_parallel_size 1 --sequence_parallel false --micro_batch_size 1 --global_batch_size 8 --recompute_granularity full --recompute_method uniform --recompute_num_layers 1 --attention_backend flash --use_distributed_optimizer true --optimizer_cpu_offload true --use_precision_aware_optimizer true --optimizer_offload_fraction 0.5 --lr 1e-5 --lr_warmup_fraction 0.05 --finetune true --check_model false --output_dir "$RUN_DIR/checkpoints" --save_safetensors false --no_save_optim true --no_save_rng true
 --use_chat_template false --loss_scale all --packing false)
if [[ "$MAX_STEPS" == -1 ]]; then
  cmd+=(--num_train_epochs 1)
else
  cmd+=(--train_iters "$MAX_STEPS" --lr_decay_iters "$MAX_STEPS" --lr_warmup_iters 0)
fi
printf 'Command: '; printf '%q ' "${cmd[@]}"; printf '\n'; if [[ "${DRY_RUN:-0}" == 1 ]]; then exit 0; fi; "${cmd[@]}" 2>&1 | tee "$RUN_DIR/train.log"
