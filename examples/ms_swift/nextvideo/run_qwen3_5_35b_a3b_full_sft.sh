#!/usr/bin/env bash
# Qwen3.5-35B-A3B MoE full SFT: Megatron, TP=1 and PP=8 by default.
set -euo pipefail

if [[ "${DRY_RUN:-0}" == 1 && "${CHECK_ONLY:-0}" == 1 ]]; then
  echo "Use DRY_RUN=1 or CHECK_ONLY=1 separately; CHECK_ONLY includes decoding." >&2
  exit 2
fi

EXAMPLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL=qwen3_5_moe
BACKEND=megatron
MODEL_DIR="${MODEL_DIR:-/home/mount/models/Qwen3.5-35B-A3B}"
CLI_MODULE=swift.cli._megatron.main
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
export MASTER_PORT="${MASTER_PORT:-29553}"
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

cmd=("$PYTHON_BIN" -m "$CLI_MODULE" sft
  --model "$MODEL_DIR" --model_type "$MODEL" --template qwen3_5 --add_non_thinking_prefix true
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
TP="${TP:-1}"
PP="${PP:-8}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-8}"
for value in "$NPROC_PER_NODE" "$TP" "$PP" "$MICRO_BATCH_SIZE" "$GLOBAL_BATCH_SIZE"; do
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || {
    echo "Megatron worker, parallel and batch sizes must be positive integers" >&2; exit 2;
  }
done
if (( NPROC_PER_NODE % (TP * PP) != 0 )); then
  echo "NPROC_PER_NODE must be divisible by TP * PP (CP=1)" >&2; exit 2
fi
DP=$((NPROC_PER_NODE / TP / PP))
if (( GLOBAL_BATCH_SIZE % (MICRO_BATCH_SIZE * DP) != 0 )); then
  echo "GLOBAL_BATCH_SIZE must be divisible by MICRO_BATCH_SIZE * DP" >&2; exit 2
fi
export CUDA_DEVICE_MAX_CONNECTIONS=1
# 40 decoder layers, five per pipeline stage; expert tensor parallelism stays 1.
cmd+=(
  --bridge_backend mcore-bridge --bf16 true --finetune true --check_model false
  --tensor_model_parallel_size "$TP" --pipeline_model_parallel_size "$PP"
  --context_parallel_size 1 --sequence_parallel false
  --expert_model_parallel_size 1 --expert_tensor_parallel_size 1
  --moe_grouped_gemm true --moe_token_dispatcher_type alltoall
  --moe_permute_fusion false --moe_shared_expert_overlap false
  --moe_aux_loss_coeff 0.001
  --micro_batch_size "$MICRO_BATCH_SIZE" --global_batch_size "$GLOBAL_BATCH_SIZE"
  --attention_backend flash --vit_attn_impl sdpa
  --recompute_granularity full --recompute_method uniform --recompute_num_layers 1
  --vit_gradient_checkpointing true
  --apply_rope_fusion false --masked_softmax_fusion false
  --bias_activation_fusion false --bias_dropout_fusion false
  --gradient_accumulation_fusion false --cross_entropy_loss_fusion false
  --use_distributed_optimizer true --accumulate_allreduce_grads_in_fp32 true
  --optimizer_cpu_offload true --use_precision_aware_optimizer true
  --optimizer_offload_fraction "${OPTIMIZER_OFFLOAD_FRACTION:-0.5}"
  --overlap_grad_reduce false --overlap_param_gather false --tp_comm_overlap false
  --lr "${LEARNING_RATE:-1e-5}" --lr_warmup_fraction 0.05 --lr_decay_style cosine
  --clip_grad 1 --eval_iters 0 --report_to tensorboard
  --save_safetensors false --async_save false --save_total_limit 2
  --no_save_optim "${SAVE_ONLY_MODEL:-true}" --no_save_rng "${SAVE_ONLY_MODEL:-true}"
)
if [[ -n "${PIPELINE_LAYOUT:-}" ]]; then
  cmd+=(--pipeline_model_parallel_layout "$PIPELINE_LAYOUT")
fi
if [[ "$MAX_STEPS" == -1 ]]; then
  cmd+=(--num_train_epochs "${NUM_TRAIN_EPOCHS:-1}")
else
  # Megatron's epoch calculation would otherwise overwrite train_iters.
  cmd+=(--train_iters "$MAX_STEPS")
fi
echo "Megatron: TP=$TP PP=$PP DP=$DP global_batch=$GLOBAL_BATCH_SIZE"
cmd+=("$@")
printf 'Command: '; printf '%q ' "${cmd[@]}"; printf '\n'
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  echo "DRY_RUN: annotations checked; decoding, model loading and training not executed."
  exit 0
fi
"${cmd[@]}" 2>&1 | tee "$RUN_DIR/train.log"
