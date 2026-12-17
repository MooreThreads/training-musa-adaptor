#!/usr/bin/env bash
# Single-node 8x MTT S5000 Colocated MIMO launcher for Qwen3.5-9B (Dense).
# Topology: language (TP=1, CP=1, PP=4, DP=2) + images (TP=1, DP=8), SEQ=8192, MBS=2, GBS=16.
#
# Quick start:
#   bash examples/multi_modal_hetero/qwen35/run_qwen35_9b.sh
# NoBubble baseline:
#   VB_MODE=off VB_OFFLOAD=0 bash examples/multi_modal_hetero/qwen35/run_qwen35_9b.sh
# Single-step trace capture:
#   TRACE_ON=1 TRACE_STEPS=3 bash examples/multi_modal_hetero/qwen35/run_qwen35_9b.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MODEL_PATH="${MODEL_PATH:-/ipfs/models/Qwen3.5-9B}"
export LANG_COMP="${LANG_COMP:-language=tp=1,cp=1,pp=4,dp=2,rank_offset=0}"
export IMG_COMP="${IMG_COMP:-images=tp=1,dp=8,rank_offset=0}"
export PP_STAGES="${PP_STAGES:-4}"
export LANG_DP="${LANG_DP:-2}"
export SEQ_LEN="${SEQ_LEN:-8192}"
export MBS="${MBS:-2}"
export GBS="${GBS:-16}"
export TRAIN_ITERS="${TRAIN_ITERS:-3}"
export VB_MODE="${VB_MODE:-own}"
export VB_OFFLOAD="${VB_OFFLOAD:-1}"
export DEFAULT_RUN_PREFIX="${DEFAULT_RUN_PREFIX:-qwen35_9b_pp4dp2_${VB_MODE}}"

exec bash "${SCRIPT_DIR}/_run_common.sh" "$@"
