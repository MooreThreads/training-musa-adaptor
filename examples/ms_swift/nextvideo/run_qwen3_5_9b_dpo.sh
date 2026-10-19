#!/usr/bin/env bash
set -euo pipefail
EXAMPLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_DIR="${MODEL_DIR:-/home/mount/sam.chen/models/Qwen3.5-9B}"
MODEL_TYPE=qwen3_5
DATA_ROOT="${DATA_ROOT:-/home/mount/sam.chen/datasets/ms_swift_preference}"
RUN_ROOT="${RUN_ROOT:-/home/mount/sam.chen/runs/ms-swift-dpo}"
RUN_DIR="${RUN_DIR:-$RUN_ROOT/qwen3_5_9b-$(date +%Y%m%d-%H%M%S)-$$}"
DATA_LIMIT="${DATA_LIMIT:-256}"
MAX_STEPS="${MAX_STEPS:--1}"
[[ -f "$MODEL_DIR/config.json" ]] || exit 2
mkdir -p "$RUN_DIR"; RUN_DIR="$(realpath -e -- "$RUN_DIR")"
export TORCH_DEVICE_BACKEND_AUTOLOAD=1 TRAINING_MUSA_ADAPTOR_ENABLED=1 TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 MEGATRON_MUSA_PATCH=0 MEGATRON_MUSA_PATCH_AUTOLOAD=0
export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"; IFS="," read -r -a DEVICES <<< "$MUSA_VISIBLE_DEVICES"; export NPROC_PER_NODE="${NPROC_PER_NODE:-${#DEVICES[@]}}" MASTER_PORT="${MASTER_PORT:-29561}"
export HF_HOME="${HF_HOME:-$RUN_ROOT/cache/huggingface}" HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$RUN_ROOT/cache/huggingface/datasets}" TMPDIR="${TMPDIR:-/tmp/training-musa-adaptor-${UID}}"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$TMPDIR"; cd "$EXAMPLE_DIR"
DATA="$RUN_DIR/dpo.jsonl"
SOURCE="${DPO_SOURCE:-$DATA_ROOT/raw_hf2/data/train-00000-of-00001.parquet}"
"$PYTHON_BIN" "$EXAMPLE_DIR/prepare_text_data.py" dpo --source "$SOURCE" --output "$DATA" --limit "$DATA_LIMIT"
cat > "$RUN_DIR/entry.py" <<PY
from swift.pipelines import rlhf_main
import torch
rlhf_main()
if torch.distributed.is_available() and torch.distributed.is_initialized(): torch.musa.synchronize(); torch.distributed.destroy_process_group()
PY
cmd=("$PYTHON_BIN" -m torch.distributed.run --nproc_per_node "$NPROC_PER_NODE" --master_port "$MASTER_PORT" "$RUN_DIR/entry.py" --model "$MODEL_DIR" --model_type "$MODEL_TYPE" --template "$MODEL_TYPE" --dataset "$DATA" --tuner_type full --torch_dtype bfloat16 --max_length 4096 --per_device_train_batch_size 1 --gradient_accumulation_steps 1 --gradient_checkpointing true --deepspeed zero3 --learning_rate 1e-5 --warmup_ratio 0.05 --lr_scheduler_type cosine --dataloader_num_workers 0 --dataloader_persistent_workers false --dataset_num_proc 1 --output_dir "$RUN_DIR/checkpoints" --save_strategy epoch --save_only_model true --add_version false
 --rlhf_type dpo --ref_model "$MODEL_DIR" --loss_type sigmoid --beta 0.1 --rpo_alpha 0.1 --attn_impl sdpa --max_steps "$MAX_STEPS")
printf 'Command: '; printf '%q ' "${cmd[@]}"; printf '\n'; if [[ "${DRY_RUN:-0}" == 1 ]]; then exit 0; fi; "${cmd[@]}" 2>&1 | tee "$RUN_DIR/train.log"
