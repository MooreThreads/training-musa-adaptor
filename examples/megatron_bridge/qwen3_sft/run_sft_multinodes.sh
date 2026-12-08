#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
WORKSPACE_ROOT=${WORKSPACE_ROOT:-${REPO_ROOT:-$PWD}}
WORKSPACE_ROOT=$(cd -- "$WORKSPACE_ROOT" && pwd)
MEGATRON_HOME=${MEGATRON_HOME:-/home/Megatron-LM}
BRIDGE_HOME=${BRIDGE_HOME:-$WORKSPACE_ROOT/Megatron-Bridge}
ACCELERATOR_BACKEND=${ACCELERATOR_BACKEND:-musa}
PYTHON=${PYTHON:-python3}

NPROC_PER_NODE=${NPROC_PER_NODE:-${GPUS_PER_NODE:-8}}
# Job system provides RANK (node rank), WORLD_SIZE (number of nodes) and MASTER_ADDR
NNODES=${NNODES:-${WORLD_SIZE:-1}}
NODE_RANK=${NODE_RANK:-${RANK:-0}}
MASTER_PORT=${MASTER_PORT:-29571}
if (( NNODES > 1 )); then
    : "${MASTER_ADDR:?multi-node launch requires MASTER_ADDR from the job system}"
else
    MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
fi

# --init input: HuggingFace directory or native Megatron checkpoint (root or iter_*).
INIT_CKPT=${INIT_CKPT:-${MODEL_PATH:-/ipfs/models/Qwen3-30B-A3B}}
TOKENIZER_PATH=${TOKENIZER_PATH:-}
CONFIG_FILE=${CONFIG_FILE:-$SCRIPT_DIR/conf/qwen3_30b_a3b_sft_adam.yaml}
DATA_PATH=${DATA_PATH:-$WORKSPACE_ROOT/data/tulu3-sft-mixture-clean}
OUTPUT_DIR=${OUTPUT_DIR:-$WORKSPACE_ROOT/outputs/megatron_bridge_sft}
DRY_RUN=${DRY_RUN:-0}
DEBUG=${DEBUG:-0}
# Whitespace-separated "key=value" config overrides; no shell quoting inside.
EXTRA_ARGS=${EXTRA_ARGS:-}

if [[ ! -d $INIT_CKPT ]]; then
    echo "INIT_CKPT does not exist: $INIT_CKPT" >&2
    exit 1
fi
if [[ -n $TOKENIZER_PATH && ! -d $TOKENIZER_PATH ]]; then
    echo "TOKENIZER_PATH does not exist: $TOKENIZER_PATH" >&2
    exit 1
fi
if [[ ! -f $CONFIG_FILE ]]; then
    echo "CONFIG_FILE does not exist: $CONFIG_FILE" >&2
    exit 1
fi
if [[ ! -d $DATA_PATH ]]; then
    echo "DATA_PATH does not exist: $DATA_PATH (expected \$DATA_PATH/data/train-*.parquet)" >&2
    exit 1
fi
if [[ ! -f "$MEGATRON_HOME/megatron/training/config.py" && ! -f "$MEGATRON_HOME/megatron/training/config/__init__.py" ]]; then
    echo "Selected Megatron-LM lacks megatron/training/config.py required by this Bridge; set MEGATRON_HOME to a compatible checkout." >&2
    exit 1
fi
if [[ ! -f "$BRIDGE_HOME/src/megatron/bridge/training/finetune.py" ]]; then
    echo "Selected Megatron-Bridge lacks src/megatron/bridge/training/finetune.py; set BRIDGE_HOME to a compatible checkout." >&2
    exit 1
fi

export WORKSPACE_ROOT MEGATRON_HOME BRIDGE_HOME ACCELERATOR_BACKEND
export SFT_INIT_CKPT="$INIT_CKPT"
export SFT_MODEL_PATH="${TOKENIZER_PATH:-$INIT_CKPT}"
export SFT_DATA_PATH="$DATA_PATH"
export SFT_OUTPUT_DIR="$OUTPUT_DIR"
# Only the global last rank writes TensorBoard; a per-launch stamp keeps
# restarts in fresh directories without touching checkpoints. Seconds are part
# of the stamp so an immediate restart does not collide with the previous run.
export TENSORBOARD_DIR=${TENSORBOARD_DIR:-"$OUTPUT_DIR/tf_logs/$(date +%Y%m%d-%H%M%S)"}
export SFT_WORLD_SIZE=$((NPROC_PER_NODE * NNODES))
SOURCE_SHIM=$("$PYTHON" -B "$SCRIPT_DIR/../../../scripts/ut_sweep/mcore_shim.py" \
    --ml "$MEGATRON_HOME" --bridge "$BRIDGE_HOME" --out "$OUTPUT_DIR/mcore_shim/node-$NODE_RANK")
export PYTHONPATH="$BRIDGE_HOME/src:$SOURCE_SHIM:$MEGATRON_HOME${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1}
# dataset cache dir: set by DATASETS_CACHE, default under OUTPUT_DIR.
export HF_DATASETS_CACHE=${DATASETS_CACHE:-"$OUTPUT_DIR/datasets_cache"}
export TOKENIZERS_PARALLELISM=false
if [[ "$ACCELERATOR_BACKEND" == musa ]]; then
    export NVTE_FRAMEWORK=musa
    # Drop the stale <0.17 MoE permute patch; see training_musa_adaptor_moe_permute_issue.md.
    export TRAINING_MUSA_ADAPTOR_DISABLE="${TRAINING_MUSA_ADAPTOR_DISABLE:-megatron.moe.permutation.unfused-musa}"
    export USE_DEEPEP_ACE="${USE_DEEPEP_ACE:-1}"
    export SYNC_DEEPEP_A2AV="${SYNC_DEEPEP_A2AV:-1}"
fi

export PYTORCH_MUSA_ALLOC_CONF="expandable_segments:True"

LOG_DIR=${LOG_DIR:-"$OUTPUT_DIR/logs/$(date +%Y%m%d-%H%M%S)"}
mkdir -p -- "$OUTPUT_DIR" "$LOG_DIR"
set -o noclobber
exec 3>"$LOG_DIR/run-node${NODE_RANK}.log"
set +o noclobber

# Checkpoint directory for save and resume: the job system may set CKPT_DIR,
# otherwise it lives under OUTPUT_DIR. The YAMLs read ${oc.env:CKPT_DIR} for
# `checkpoint.save`, so this must be exported before launch.
CKPT_DIR=${CKPT_DIR:-"$OUTPUT_DIR/checkpoints"}
export CKPT_DIR
mkdir -p -- "$CKPT_DIR"
RESUME_ARGS=()
if [[ -f $CKPT_DIR/latest_checkpointed_iteration.txt ]]; then
    RESUME_ARGS+=("checkpoint.load=$CKPT_DIR"
                  "checkpoint.load_optim=true"
                  "checkpoint.load_rng=true")
    if [[ -n ${RESUME_STEP:-} ]]; then
        RESUME_ARGS+=("checkpoint.ckpt_step=$RESUME_STEP")
    fi
    echo "Resuming from existing checkpoint: $CKPT_DIR" >&2
else
    echo "No checkpoint in $CKPT_DIR; training from scratch" >&2
fi

ARGS=(
    --config-file "$CONFIG_FILE"
    --init "$INIT_CKPT"
    --accelerator "$ACCELERATOR_BACKEND"
)
if [[ -n $TOKENIZER_PATH ]]; then
    ARGS+=(--tokenizer-path "$TOKENIZER_PATH")
fi
if [[ ${DRY_RUN} != 0 && ${DRY_RUN,,} != false ]]; then
    ARGS+=(--dry-run)
fi
if [[ ${DEBUG} != 0 && ${DEBUG,,} != false ]]; then
    ARGS+=(--debug)
fi
ARGS+=(${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"})
if [[ -n $EXTRA_ARGS ]]; then
    read -r -a EXTRA_OVERRIDES <<< "$EXTRA_ARGS"
    ARGS+=("${EXTRA_OVERRIDES[@]}")
fi

echo "Launching SFT v2: nodes=$NNODES rank=$NODE_RANK gpus/node=$NPROC_PER_NODE" >&2
echo "  init=$INIT_CKPT" >&2
echo "  config=$CONFIG_FILE" >&2
echo "  ckpt=$CKPT_DIR" >&2

"$PYTHON" -m torch.distributed.run \
    --nproc_per_node "$NPROC_PER_NODE" \
    --nnodes "$NNODES" \
    --node_rank "$NODE_RANK" \
    --master_addr "$MASTER_ADDR" \
    --master_port "$MASTER_PORT" \
    "$SCRIPT_DIR/finetune_main.py" \
    "${ARGS[@]}" \
    2>&1 | tee /dev/fd/3
