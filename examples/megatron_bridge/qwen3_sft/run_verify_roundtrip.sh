#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
WORKSPACE_ROOT=${WORKSPACE_ROOT:-${REPO_ROOT:-$PWD}}
WORKSPACE_ROOT=$(cd -- "$WORKSPACE_ROOT" && pwd)
MEGATRON_HOME=${MEGATRON_HOME:-/home/Megatron-LM}
BRIDGE_HOME=${BRIDGE_HOME:-$WORKSPACE_ROOT/Megatron-Bridge}
ACCELERATOR_BACKEND=${ACCELERATOR_BACKEND:-musa}
PYTHON=${PYTHON:-python3}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29572}
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d-%H%M%S)}
ROUNDTRIP_MODEL_PATH=${ROUNDTRIP_MODEL_PATH:-${MODEL_PATH:-/ipfs/models/Qwen3-30B-A3B}}
ROUNDTRIP_ROOT=${ROUNDTRIP_ROOT:-$WORKSPACE_ROOT/outputs/megatron_bridge_sft/roundtrip-$RUN_TAG}
ROUNDTRIP_CKPT_PATH=${ROUNDTRIP_CKPT_PATH:-$ROUNDTRIP_ROOT/megatron-checkpoint}
ROUNDTRIP_HF_OUTPUT_DIR=${ROUNDTRIP_HF_OUTPUT_DIR:-$ROUNDTRIP_ROOT/hf-export}
ROUNDTRIP_ASYNC_SAVE=${ROUNDTRIP_ASYNC_SAVE:-1}
ROUNDTRIP_ASYNC_STRATEGY=${ROUNDTRIP_ASYNC_STRATEGY:-auto}
ROUNDTRIP_WORLD_SIZE=$((NPROC_PER_NODE * NNODES))

case "$ROUNDTRIP_ASYNC_SAVE" in
    0|1|true|false|TRUE|FALSE) ;;
    *)
        echo "ROUNDTRIP_ASYNC_SAVE must be 0, 1, true, or false: $ROUNDTRIP_ASYNC_SAVE" >&2
        exit 2
        ;;
esac

case "$ROUNDTRIP_ASYNC_STRATEGY" in
    auto|mcore|nvrx) ;;
    *)
        echo "ROUNDTRIP_ASYNC_STRATEGY must be auto, mcore, or nvrx: $ROUNDTRIP_ASYNC_STRATEGY" >&2
        exit 2
        ;;
esac

export WORKSPACE_ROOT MEGATRON_HOME BRIDGE_HOME ACCELERATOR_BACKEND
export ROUNDTRIP_MODEL_PATH ROUNDTRIP_WORLD_SIZE ROUNDTRIP_ASYNC_SAVE ROUNDTRIP_ASYNC_STRATEGY
SOURCE_SHIM=$("$PYTHON" -B "$SCRIPT_DIR/../../../scripts/ut_sweep/mcore_shim.py" \
    --ml "$MEGATRON_HOME" --bridge "$BRIDGE_HOME" --out "$ROUNDTRIP_ROOT/mcore_shim/node-$NODE_RANK")
export PYTHONPATH="$BRIDGE_HOME/src:$SOURCE_SHIM:$MEGATRON_HOME${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=false
if [[ "$ACCELERATOR_BACKEND" == musa ]]; then
    export NVTE_FRAMEWORK=musa
    export TRAINING_MUSA_ADAPTOR_DISABLE="${TRAINING_MUSA_ADAPTOR_DISABLE:-megatron.moe.permutation.unfused-musa}"
fi

mkdir -p -- "$ROUNDTRIP_ROOT"
set -o noclobber
exec 3>"$ROUNDTRIP_ROOT/run-node${NODE_RANK}.log"
set +o noclobber

run_roundtrip_phase() {
    local phase=$1
    shift
    printf '\n===== %s =====\n' "$phase" | tee /dev/fd/3
    "$PYTHON" -m torch.distributed.run \
        --nproc_per_node "$NPROC_PER_NODE" \
        --nnodes "$NNODES" \
        --node_rank "$NODE_RANK" \
        --master_addr "$MASTER_ADDR" \
        --master_port "$MASTER_PORT" \
        "$SCRIPT_DIR/verify_roundtrip.py" \
        --hf-model-id "$ROUNDTRIP_MODEL_PATH" \
        --tp "${TP:-4}" \
        --pp "${PP:-2}" \
        --ep "${EP:-1}" \
        --etp "${ETP:-1}" \
        --atol "${ATOL:-1e-1}" \
        --rtol "${RTOL:-1e-5}" \
        "$@" \
        2>&1 | tee /dev/fd/3
}

run_roundtrip_phase "phase 1: HF -> Megatron -> save" \
    --output-dir "$ROUNDTRIP_HF_OUTPUT_DIR" \
    --megatron-save-path "$ROUNDTRIP_CKPT_PATH"

run_roundtrip_phase "phase 2: load Megatron -> compare with HF" \
    --megatron-load-path "$ROUNDTRIP_CKPT_PATH" \
    --skip-save

printf '\nRoundtrip verification passed.\nMegatron checkpoint: %s\n' "$ROUNDTRIP_CKPT_PATH" | tee /dev/fd/3
