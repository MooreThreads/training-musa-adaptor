#!/usr/bin/env bash
set -euo pipefail

# Qwen3.5-VL 35B-A3B video training on the native ms-swift GPTBridge path.
#
# This standalone profile is derived from the validated Qwen3.5 MUSA migration launcher.
# It keeps the vision/GDN/mRoPE/MoE/runtime optimizations and exposes independent
# rollback switches. The full model is built from its HF config by default;
# MODEL_NUM_LAYERS enables an opt-in prefix slice. DeepEP/ACE remains an
# explicit opt-in until this profile has a model-specific multi-node validation.
# Run it on the first host in HOSTFILE, or set MULTINODE_ROLE=worker and invoke
# it on each host with the usual torchrun environment.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(realpath -e -- "${SCRIPT_DIR}/../..")}"
SCRIPT_NAME="$(basename "${BASH_SOURCE[0]}")"
HOSTFILE="${HOSTFILE:-${REPO_ROOT}/hostfile}"
MULTINODE_ROLE="${MULTINODE_ROLE:-auto}"

# S5000 test-plan cases.  Override any individual value from the environment
# when an A/B run needs a different layout.
TEST_CASE="${TEST_CASE:-1n8}"
case "${TEST_CASE}" in
    1n4)
        CASE_NNODES=1
        CASE_CARDS_PER_NODE=4
        PP_SIZE="${PP_SIZE:-1}"
        EP_SIZE="${EP_SIZE:-4}"
        ;;
    2n4)
        CASE_NNODES=2
        CASE_CARDS_PER_NODE=4
        PP_SIZE="${PP_SIZE:-1}"
        EP_SIZE="${EP_SIZE:-4}"
        ;;
    1n8)
        CASE_NNODES=1
        CASE_CARDS_PER_NODE=8
        PP_SIZE="${PP_SIZE:-1}"
        EP_SIZE="${EP_SIZE:-4}"
        ;;
    2n8)
        CASE_NNODES=2
        CASE_CARDS_PER_NODE=8
        PP_SIZE="${PP_SIZE:-1}"
        EP_SIZE="${EP_SIZE:-4}"
        ;;
    *)
        echo "[ERROR] TEST_CASE must be 1n4, 2n4, 1n8 or 2n8; got ${TEST_CASE}" >&2
        exit 2
        ;;
esac
TP_SIZE="${TP_SIZE:-1}"
ETP_SIZE="${ETP_SIZE:-1}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}"

# Current 8×S5000 runnable profile: freeze the LLM, train the visual tower,
# and freeze the aligner. Override the freeze switches only with enough memory.
TUNER_TYPE="${TUNER_TYPE:-full}"
FREEZE_LLM="${FREEZE_LLM:-true}"
FREEZE_VIT="${FREEZE_VIT:-false}"
FREEZE_ALIGNER="${FREEZE_ALIGNER:-true}"

case "${TUNER_TYPE,,}" in
    full) TUNER_TYPE="full" ;;
    *) echo "[ERROR] 35B S5000 test requires TUNER_TYPE=full; got ${TUNER_TYPE}" >&2; exit 2 ;;
esac
for bool_var in FREEZE_LLM FREEZE_VIT FREEZE_ALIGNER; do
    bool_value="${!bool_var}"
    case "${bool_value,,}" in
        1|true|yes|on) printf -v "${bool_var}" '%s' "true" ;;
        0|false|no|off) printf -v "${bool_var}" '%s' "false" ;;
        *) echo "[ERROR] ${bool_var} must be a boolean; got ${bool_value}" >&2; exit 2 ;;
    esac
done

# Use the packages already installed in the current environment.  This script
# intentionally does not discover or import any external Megatron checkout.
MCORE_STACK=installed
MEGATRON_LAUNCH_MODE="${MEGATRON_LAUNCH_MODE:-console}"
MEGATRON_LAUNCH_MODE="${MEGATRON_LAUNCH_MODE,,}"
case "${MEGATRON_LAUNCH_MODE}" in
    auto|module|console) ;;
    *)
        echo "[ERROR] MEGATRON_LAUNCH_MODE must be auto, module or console; got ${MEGATRON_LAUNCH_MODE}" >&2
        exit 2
        ;;
esac
PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHON_BIN
DRY_RUN="${DRY_RUN:-0}"
case "${DRY_RUN,,}" in
    1|true|yes|on) DRY_RUN="1" ;;
    0|false|no|off) DRY_RUN="0" ;;
    *)
        echo "[ERROR] DRY_RUN must be a boolean; got ${DRY_RUN}" >&2
        exit 2
        ;;
esac

MODEL_PATH="${MODEL_PATH:-/mnt/his_test/models/Qwen3.5-35B-A3B}"
DATA_PATH="${DATA_PATH:-/mnt/his_test/datasets/NeXTVideo/train.jsonl}"
if [[ -z "${DATA_COLUMNS+x}" ]]; then
    DATA_COLUMNS='{"messages":"messages","videos":"videos"}'
fi
MODEL_TYPE="${MODEL_TYPE:-qwen3_5_moe}"
EXPECTED_FULL_NUM_LAYERS="40"
EXPECTED_ACE_HIDDEN_SIZE="2048"
EXPECTED_ACE_TOPK="8"
EXPECTED_NUM_EXPERTS="256"
PROFILE_NAME="Qwen3.5-VL 35B-A3B"
# Leave MODEL_NUM_LAYERS unset for all 40 language layers, or set it to a
# positive prefix length. Only MODEL_LAYER_START=0 is supported.
MODEL_NUM_LAYERS="${MODEL_NUM_LAYERS:-}"
MODEL_LAYER_START="${MODEL_LAYER_START:-0}"
if [[ -n "${MODEL_NUM_LAYERS}" && ! "${MODEL_NUM_LAYERS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] MODEL_NUM_LAYERS must be empty or a positive integer; got ${MODEL_NUM_LAYERS}" >&2
    exit 2
fi
if [[ ! "${MODEL_LAYER_START}" =~ ^[0-9]+$ || "${MODEL_LAYER_START}" -ne 0 ]]; then
    echo "[ERROR] only prefix slicing is supported, so MODEL_LAYER_START must be 0; got ${MODEL_LAYER_START}" >&2
    exit 2
fi
ACTIVE_NUM_LAYERS="${MODEL_NUM_LAYERS:-${EXPECTED_FULL_NUM_LAYERS}}"
if (( ACTIVE_NUM_LAYERS > EXPECTED_FULL_NUM_LAYERS )); then
    echo "[ERROR] MODEL_NUM_LAYERS=${ACTIVE_NUM_LAYERS} exceeds the ${EXPECTED_FULL_NUM_LAYERS}-layer HF model." >&2
    exit 2
fi
if [[ -n "${MODEL_NUM_LAYERS}" ]]; then
    MODEL_SCOPE="prefix[0,${ACTIVE_NUM_LAYERS})"
else
    MODEL_SCOPE="full"
fi
# Phase 1 of the Bridge migration enables the native Megatron MTP block and
# validates its forward/backward loss path.  This is intentionally the
# compatibility path: the native multimodal wrapper still re-embeds rolled
# token ids for MTP instead of transporting a visual-fused mtp_decoder_input.
MTP_NUM_LAYERS="${MTP_NUM_LAYERS:-1}"
MTP_LOSS_SCALING_FACTOR="${MTP_LOSS_SCALING_FACTOR:-0.1}"
SKIP_MULTIMODAL_MTP_VALIDATION="${SKIP_MULTIMODAL_MTP_VALIDATION:-1}"
export SKIP_MULTIMODAL_MTP_VALIDATION

TP_SIZE="${TP_SIZE:-1}"
PP_SIZE="${PP_SIZE:-2}"
if (( PP_SIZE > 1 )); then
    DEFAULT_PP_STAGE_LAYERS=$((ACTIVE_NUM_LAYERS / PP_SIZE))
    PP_FIRST_LAYERS="${PP_FIRST_LAYERS:-${DEFAULT_PP_STAGE_LAYERS}}"
    PP_LAST_LAYERS="${PP_LAST_LAYERS:-$((ACTIVE_NUM_LAYERS - DEFAULT_PP_STAGE_LAYERS * (PP_SIZE - 1)))}"
else
    PP_FIRST_LAYERS="${PP_FIRST_LAYERS:-0}"
    PP_LAST_LAYERS="${PP_LAST_LAYERS:-0}"
fi
CP_SIZE="${CP_SIZE:-1}"
EP_SIZE="${EP_SIZE:-8}"
ETP_SIZE="${ETP_SIZE:-1}"

SEQ_LENGTH="${SEQ_LENGTH:-4096}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}"
TRAIN_ITERS="${TRAIN_ITERS:-30}"
# Current Megatron-Swift accepts only steps/epoch.  A very large step interval
# preserves the historical "no checkpoint during the bounded test" behavior.
SAVE_STRATEGY="${SAVE_STRATEGY:-steps}"
FINETUNE="${FINETUNE:-true}"
PERFORM_INITIALIZATION="${PERFORM_INITIALIZATION:-false}"
VIT_GRADIENT_CHECKPOINTING="${VIT_GRADIENT_CHECKPOINTING:-false}"
DATASET_SHUFFLE="${DATASET_SHUFFLE:-true}"
TRAIN_DATALOADER_SHUFFLE="${TRAIN_DATALOADER_SHUFFLE:-true}"
for bool_var in FINETUNE PERFORM_INITIALIZATION VIT_GRADIENT_CHECKPOINTING DATASET_SHUFFLE TRAIN_DATALOADER_SHUFFLE; do
    bool_value="${!bool_var}"
    case "${bool_value,,}" in
        1|true|yes|on) printf -v "${bool_var}" '%s' "true" ;;
        0|false|no|off) printf -v "${bool_var}" '%s' "false" ;;
        *)
            echo "[ERROR] ${bool_var} must be a boolean; got ${bool_value}" >&2
            exit 2
            ;;
    esac
done
LR="${LR:-1e-5}"
MIN_LR="${MIN_LR:-1e-6}"
LR_WARMUP_ITERS="${LR_WARMUP_ITERS:-0}"
LR_DECAY_ITERS="${LR_DECAY_ITERS:-${TRAIN_ITERS}}"
ATTENTION_BACKEND="${ATTENTION_BACKEND:-flash}"
# Qwen3.5 vision patch-embedding optimization switch:
#   1 (default): replace the equivalent Conv3d forward with F.linear.
#   0:           keep the original Hugging Face Conv3d forward for rollback/A-B tests.
# The value can be changed here or overridden when launching, for example:
#   QWEN3_5_PATCH_EMBED_LINEAR=0 bash run_qwen3_5_35b_a3b_optimized_video.sh
QWEN3_5_PATCH_EMBED_LINEAR="${QWEN3_5_PATCH_EMBED_LINEAR:-1}"
# Qwen3.5 vision RoPE optimization switch:
#   1 (default): apply the rotation with the MUSA torch.rope kernel.
#   0:           keep the original Hugging Face eager RoPE for rollback/A-B tests.
#   QWEN3_5_VISION_ROPE_ACCEL=0 bash run_qwen3_5_35b_a3b_optimized_video.sh
QWEN3_5_VISION_ROPE_ACCEL="${QWEN3_5_VISION_ROPE_ACCEL:-1}"
# The adaptor preserves the requested dense mRoPE fusion configuration.
# Disable mcore_bridge.qwen35.mrope-rope-fusion via TRAINING_MUSA_ADAPTOR_DISABLE
# to restore upstream config handling.
APPLY_ROPE_FUSION=true
MOE_GROUPED_GEMM="${MOE_GROUPED_GEMM:-1}"
# Fuse MoE expert-side token permute/unpermute; exported to every worker below.
MOE_PERMUTE_FUSION="${MOE_PERMUTE_FUSION:-1}"

case "${QWEN3_5_PATCH_EMBED_LINEAR,,}" in
    1|true|yes|on) QWEN3_5_PATCH_EMBED_LINEAR="1" ;;
    0|false|no|off) QWEN3_5_PATCH_EMBED_LINEAR="0" ;;
    *)
        echo "[ERROR] QWEN3_5_PATCH_EMBED_LINEAR must be a boolean; got ${QWEN3_5_PATCH_EMBED_LINEAR}" >&2
        exit 2
        ;;
esac
export QWEN3_5_PATCH_EMBED_LINEAR

# Normalize here rather than leaving it to the Python side: an unrecognized value
# would be read as "disabled" without any error, silently losing the optimization.
case "${QWEN3_5_VISION_ROPE_ACCEL,,}" in
    1|true|yes|on) QWEN3_5_VISION_ROPE_ACCEL="1" ;;
    0|false|no|off) QWEN3_5_VISION_ROPE_ACCEL="0" ;;
    *)
        echo "[ERROR] QWEN3_5_VISION_ROPE_ACCEL must be a boolean; got ${QWEN3_5_VISION_ROPE_ACCEL}" >&2
        exit 2
        ;;
esac
export QWEN3_5_VISION_ROPE_ACCEL



# Match the validated Bridge recipe: keep optimizer parameters/state on
# CPU and use the expandable MUSA allocator.  Both remain explicit switches so
# an A/B run can restore the former ms-swift settings without editing code.
OPTIMIZER_CPU_OFFLOAD="${OPTIMIZER_CPU_OFFLOAD:-0}"
OPTIMIZER_OFFLOAD_FRACTION="${OPTIMIZER_OFFLOAD_FRACTION:-1.0}"
PYTORCH_MUSA_ALLOC_CONF="${PYTORCH_MUSA_ALLOC_CONF:-expandable_segments:True}"
case "${OPTIMIZER_CPU_OFFLOAD,,}" in
    1|true|yes|on) OPTIMIZER_CPU_OFFLOAD="true" ;;
    0|false|no|off) OPTIMIZER_CPU_OFFLOAD="false" ;;
    *)
        echo "[ERROR] OPTIMIZER_CPU_OFFLOAD must be a boolean; got ${OPTIMIZER_CPU_OFFLOAD}" >&2
        exit 2
        ;;
esac
if ! python - "${OPTIMIZER_OFFLOAD_FRACTION}" <<'PY'
import sys

try:
    fraction = float(sys.argv[1])
except ValueError as exc:
    raise SystemExit(1) from exc
raise SystemExit(0 if 0.0 < fraction <= 1.0 else 1)
PY
then
    echo "[ERROR] OPTIMIZER_OFFLOAD_FRACTION must be in (0, 1]; got ${OPTIMIZER_OFFLOAD_FRACTION}" >&2
    exit 2
fi
if [[ "${OPTIMIZER_CPU_OFFLOAD}" != "true" && "${OPTIMIZER_OFFLOAD_FRACTION}" != "1.0" ]]; then
    echo "[ERROR] OPTIMIZER_OFFLOAD_FRACTION only applies when OPTIMIZER_CPU_OFFLOAD=1." >&2
    exit 2
fi
export OPTIMIZER_CPU_OFFLOAD OPTIMIZER_OFFLOAD_FRACTION PYTORCH_MUSA_ALLOC_CONF

# Pin grad-accum fusion so H20/S5000 do not silently diverge when apex is missing.
GRADIENT_ACCUMULATION_FUSION="${GRADIENT_ACCUMULATION_FUSION:-true}"
case "${GRADIENT_ACCUMULATION_FUSION,,}" in
    1|true|yes|on) GRADIENT_ACCUMULATION_FUSION="true" ;;
    0|false|no|off) GRADIENT_ACCUMULATION_FUSION="false" ;;
    *)
        echo "[ERROR] GRADIENT_ACCUMULATION_FUSION must be a boolean; got ${GRADIENT_ACCUMULATION_FUSION}" >&2
        exit 2
        ;;
esac
export GRADIENT_ACCUMULATION_FUSION

# Reuse the validated Bridge communication path: flex dispatcher + DeepEP
# + the MUSA ACE preallocated permute/unpermute buffers.  Keep DeepEP and ACE as
# separate switches so the communication backend and ACE workspace can be A/B
# tested without any silent fallback.
USE_DEEPEP="${USE_DEEPEP:-0}"
USE_DEEPEP_ACE="${USE_DEEPEP_ACE:-0}"
ENABLE_EXPERIMENTAL="${ENABLE_EXPERIMENTAL:-${USE_DEEPEP_ACE}}"
MOE_DEEPEP_NUM_SMS="${MOE_DEEPEP_NUM_SMS:-20}"
DEEPEP_ACE_TOPK="${DEEPEP_ACE_TOPK:-${EXPECTED_ACE_TOPK}}"
# The validated profile reserves three sequence lengths.  The capacity
# guard below still fails closed if a dispatch ever exceeds this bound.
DEEPEP_ACE_TOKEN_MULT="${DEEPEP_ACE_TOKEN_MULT:-4}"
DEEPEP_ACE_EXPECTED_HIDDEN_SIZE="${DEEPEP_ACE_EXPECTED_HIDDEN_SIZE:-${EXPECTED_ACE_HIDDEN_SIZE}}"
DEEPEP_ACE_NUM_BUFFERS="${DEEPEP_ACE_NUM_BUFFERS:-1}"
DEEPEP_ACE_API_MODE="${DEEPEP_ACE_API_MODE:-auto}"
DEEPEP_ACE_API_MODE="${DEEPEP_ACE_API_MODE,,}"
DEEPEP_REQUIRE_INTRANODE_EP="${DEEPEP_REQUIRE_INTRANODE_EP:-1}"

case "${USE_DEEPEP,,}" in
    1|true|yes|on) USE_DEEPEP="1" ;;
    0|false|no|off) USE_DEEPEP="0" ;;
    *)
        echo "[ERROR] USE_DEEPEP must be a boolean; got ${USE_DEEPEP}" >&2
        exit 2
        ;;
esac
case "${USE_DEEPEP_ACE,,}" in
    1|true|yes|on) USE_DEEPEP_ACE="1" ;;
    0|false|no|off) USE_DEEPEP_ACE="0" ;;
    *)
        echo "[ERROR] USE_DEEPEP_ACE must be a boolean; got ${USE_DEEPEP_ACE}" >&2
        exit 2
        ;;
esac
case "${ENABLE_EXPERIMENTAL,,}" in
    1|true|yes|on) ENABLE_EXPERIMENTAL="1" ;;
    0|false|no|off) ENABLE_EXPERIMENTAL="0" ;;
    *)
        echo "[ERROR] ENABLE_EXPERIMENTAL must be a boolean; got ${ENABLE_EXPERIMENTAL}" >&2
        exit 2
        ;;
esac
case "${DEEPEP_REQUIRE_INTRANODE_EP,,}" in
    1|true|yes|on) DEEPEP_REQUIRE_INTRANODE_EP="1" ;;
    0|false|no|off) DEEPEP_REQUIRE_INTRANODE_EP="0" ;;
    *)
        echo "[ERROR] DEEPEP_REQUIRE_INTRANODE_EP must be a boolean; got ${DEEPEP_REQUIRE_INTRANODE_EP}" >&2
        exit 2
        ;;
esac
if [[ "${USE_DEEPEP_ACE}" == "1" && "${USE_DEEPEP}" != "1" ]]; then
    echo "[ERROR] USE_DEEPEP_ACE=1 requires USE_DEEPEP=1." >&2
    exit 2
fi
if [[ "${USE_DEEPEP_ACE}" == "1" && "${ENABLE_EXPERIMENTAL}" != "1" ]]; then
    echo "[ERROR] USE_DEEPEP_ACE=1 requires ENABLE_EXPERIMENTAL=1." >&2
    exit 2
fi
if ! [[ "${MOE_DEEPEP_NUM_SMS}" =~ ^[1-9][0-9]*$ ]] || (( MOE_DEEPEP_NUM_SMS % 2 != 0 )); then
    echo "[ERROR] MOE_DEEPEP_NUM_SMS must be a positive even integer; got ${MOE_DEEPEP_NUM_SMS}" >&2
    exit 2
fi
if [[ "${USE_DEEPEP_ACE}" == "1" ]]; then
    if [[ "${DEEPEP_ACE_TOPK}" != "${EXPECTED_ACE_TOPK}" ]]; then
        echo "[ERROR] ${PROFILE_NAME} requires DEEPEP_ACE_TOPK=${EXPECTED_ACE_TOPK}; got ${DEEPEP_ACE_TOPK}" >&2
        exit 2
    fi
    if ! [[ "${DEEPEP_ACE_TOKEN_MULT}" =~ ^[1-9][0-9]*$ ]]; then
        echo "[ERROR] DEEPEP_ACE_TOKEN_MULT must be a positive integer; got ${DEEPEP_ACE_TOKEN_MULT}" >&2
        exit 2
    fi
    if ! [[ "${DEEPEP_ACE_EXPECTED_HIDDEN_SIZE}" =~ ^[1-9][0-9]*$ ]]; then
        echo "[ERROR] DEEPEP_ACE_EXPECTED_HIDDEN_SIZE must be a positive integer; got ${DEEPEP_ACE_EXPECTED_HIDDEN_SIZE}" >&2
        exit 2
    fi
    if ! [[ "${DEEPEP_ACE_NUM_BUFFERS}" =~ ^[1-9][0-9]*$ ]]; then
        echo "[ERROR] DEEPEP_ACE_NUM_BUFFERS must be a positive integer; got ${DEEPEP_ACE_NUM_BUFFERS}" >&2
        exit 2
    fi
    case "${DEEPEP_ACE_API_MODE}" in
        auto|native|legacy) ;;
        *)
            echo "[ERROR] DEEPEP_ACE_API_MODE must be auto, native or legacy; got ${DEEPEP_ACE_API_MODE}" >&2
            exit 2
            ;;
    esac
fi
DEEPEP_ACE_TOKEN_CAPACITY="${DEEPEP_ACE_TOKEN_CAPACITY:-$((SEQ_LENGTH * DEEPEP_ACE_TOKEN_MULT))}"
if ! [[ "${DEEPEP_ACE_TOKEN_CAPACITY}" =~ ^[1-9][0-9]*$ ]] || \
        (( DEEPEP_ACE_TOKEN_CAPACITY < SEQ_LENGTH * DEEPEP_ACE_TOKEN_MULT )); then
    echo "[ERROR] DEEPEP_ACE_TOKEN_CAPACITY must be an integer >= SEQ_LENGTH*DEEPEP_ACE_TOKEN_MULT ($((SEQ_LENGTH * DEEPEP_ACE_TOKEN_MULT))); got ${DEEPEP_ACE_TOKEN_CAPACITY}" >&2
    exit 2
fi

if [[ "${USE_DEEPEP}" == "1" ]]; then
    MOE_TOKEN_DISPATCHER_TYPE="flex"
    DEEPEP_ARGS=(
        --moe_enable_deepep true
        --moe_token_dispatcher_type "${MOE_TOKEN_DISPATCHER_TYPE}"
        --moe_deepep_num_sms "${MOE_DEEPEP_NUM_SMS}"
    )
else
    MOE_TOKEN_DISPATCHER_TYPE="alltoall"
    DEEPEP_ARGS=(
        --moe_enable_deepep false
        --moe_token_dispatcher_type "${MOE_TOKEN_DISPATCHER_TYPE}"
    )
fi

export USE_DEEPEP USE_DEEPEP_ACE ENABLE_EXPERIMENTAL MOE_DEEPEP_NUM_SMS
export DEEPEP_ACE_TOPK DEEPEP_ACE_TOKEN_MULT DEEPEP_ACE_TOKEN_CAPACITY
export DEEPEP_ACE_EXPECTED_HIDDEN_SIZE DEEPEP_ACE_NUM_BUFFERS DEEPEP_ACE_API_MODE
export DEEPEP_REQUIRE_INTRANODE_EP SEQ_LENGTH
export SWIFT_DEEPEP_ACE_CAPACITY_GUARD="${USE_DEEPEP_ACE}"

# Recompute is disabled for the performance-alignment profile. The full and
# selective policies remain explicit rollback/A-B options.
RECOMPUTE_POLICY="${RECOMPUTE_POLICY:-baseline}"
RECOMPUTE_GRANULARITY="${RECOMPUTE_GRANULARITY:-none}"
RECOMPUTE_POLICY="${RECOMPUTE_POLICY,,}"
RECOMPUTE_GRANULARITY="${RECOMPUTE_GRANULARITY,,}"
case "${RECOMPUTE_POLICY}" in
    baseline)
        case "${RECOMPUTE_GRANULARITY}" in
            full)
                RECOMPUTE_ARGS=(
                    --recompute_granularity full
                    --recompute_method uniform
                    --recompute_num_layers 1
                )
                RECOMPUTE_SUMMARY="LLM=full(uniform,1); MTP=full(uniform,1)"
                ;;
            none)
                RECOMPUTE_ARGS=(--recompute_granularity none)
                RECOMPUTE_SUMMARY="LLM=none; MTP=none"
                ;;
            *)
                echo "[ERROR] RECOMPUTE_POLICY=baseline requires RECOMPUTE_GRANULARITY=full or none; got ${RECOMPUTE_GRANULARITY}" >&2
                exit 2
                ;;
        esac
        ;;
    llm_mtp_selective_moe_act)
        if [[ "${RECOMPUTE_GRANULARITY}" != "full" ]]; then
            echo "[ERROR] RECOMPUTE_POLICY=llm_mtp_selective_moe_act requires the rollback baseline RECOMPUTE_GRANULARITY=full; got ${RECOMPUTE_GRANULARITY}" >&2
            exit 2
        fi
        # Select only the expert activation.  Selecting the whole `moe` module
        # would replay token dispatch/combine (and DeepEP when enabled) during
        # backward.  MTP shares this TransformerConfig and the last LLM MoE
        # layer spec, so the same component-level policy applies to it as well.
        RECOMPUTE_ARGS=(
            --recompute_granularity selective
            --recompute_modules moe_act
        )
        RECOMPUTE_SUMMARY="LLM=selective(moe_act); MTP=selective(moe_act)"
        ;;
    *)
        echo "[ERROR] RECOMPUTE_POLICY must be baseline or llm_mtp_selective_moe_act; got ${RECOMPUTE_POLICY}" >&2
        exit 2
        ;;
esac

# MCore implements moe_act component recompute in GroupedMLP/TEGroupedMLP.  The
# current MUSA Transformer Engine exposes GroupedLinear, so use TEGroupedMLP;
# the legacy third-party `grouped_gemm` Python package is not required.
case "${MOE_GROUPED_GEMM,,}" in
    1|true|yes|on) MOE_GROUPED_GEMM="true" ;;
    0|false|no|off) MOE_GROUPED_GEMM="false" ;;
    *)
        echo "[ERROR] MOE_GROUPED_GEMM must be a boolean; got ${MOE_GROUPED_GEMM}" >&2
        exit 2
        ;;
esac
case "${MOE_PERMUTE_FUSION,,}" in
    1|true|yes|on) MOE_PERMUTE_FUSION="true" ;;
    0|false|no|off) MOE_PERMUTE_FUSION="false" ;;
    *)
        echo "[ERROR] MOE_PERMUTE_FUSION must be a boolean; got ${MOE_PERMUTE_FUSION}" >&2
        exit 2
        ;;
esac
export MOE_GROUPED_GEMM MOE_PERMUTE_FUSION
if [[ "${RECOMPUTE_POLICY}" == "llm_mtp_selective_moe_act" && "${MOE_GROUPED_GEMM}" != "true" ]]; then
    echo "[ERROR] selective moe_act recompute requires MOE_GROUPED_GEMM=true in MCore." >&2
    exit 2
fi

NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
NPROC_PER_NODE="${NPROC_PER_NODE:-${CASE_CARDS_PER_NODE}}"
MASTER_PORT="${MASTER_PORT:-29511}"
# The worker containers expose their SSH daemons on a dedicated port.  Keep
# this configurable so the launcher does not accidentally enter the sibling
# qwen35_dev container on the host's default SSH port.
SSH_PORT="${SSH_PORT:-62219}"
RUN_TIMESTAMP="${RUN_TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"
OUTPUT_PATH="${OUTPUT_PATH:-${REPO_ROOT}/output/qwen3_5_35b_a3b_video_${RUN_TIMESTAMP}}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/logs/qwen3_5_35b_a3b_${RUN_TIMESTAMP}_node${NODE_RANK}}"

# Optional PyTorch/MUSA profiler. It is disabled by default, so the normal
# training path remains unchanged. The default directory is shared by both
# nodes; each global rank writes a distinct trace file below it.
export ENABLE_PROFILER="${ENABLE_PROFILER:-0}"
export PROFILER_SAVE_DIR="${PROFILER_SAVE_DIR:-${REPO_ROOT}/logs/qwen3_5_35b_a3b_${RUN_TIMESTAMP}/profiler}"
export PROFILER_WARMUP_STEPS="${PROFILER_WARMUP_STEPS:-2}"
export PROFILER_ACTIVE_STEPS="${PROFILER_ACTIVE_STEPS:-1}"
export PROFILER_REPEAT_NUM="${PROFILER_REPEAT_NUM:-1}"
export PROFILER_FREQ="${PROFILER_FREQ:-4}"
export PROFILER_RECORD_SHAPES="${PROFILER_RECORD_SHAPES:-1}"
export PROFILER_PROFILE_MEMORY="${PROFILER_PROFILE_MEMORY:-1}"
export PROFILER_WITH_STACK="${PROFILER_WITH_STACK:-1}"
export PROFILER_WITH_MODULES="${PROFILER_WITH_MODULES:-1}"
# Comma-separated global ranks. Rank 0 is a low-overhead default; use 0,8 to
# capture one rank on each of the two eight-process nodes.
export PROFILER_RANKS="${PROFILER_RANKS:-0,8}"

# These are environment-driven by ms-swift's Qwen vision template. Keep the
# video case aligned with SFT_ALL: exactly eight frames and a 134-token/frame
# visual budget. MAX_PIXELS is also passed through the CLI for the generic
# multimodal/image path; VIDEO_MAX_TOKEN_NUM is the effective video cap.
export FPS="${FPS:-2.0}"
export FPS_MIN_FRAMES="${FPS_MIN_FRAMES:-8}"
export FPS_MAX_FRAMES="${FPS_MAX_FRAMES:-8}"
export VIDEO_MAX_TOKEN_NUM="${VIDEO_MAX_TOKEN_NUM:-134}"
export MAX_PIXELS="${MAX_PIXELS:-501760}"
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-256}"

# Preserve the existing MUSA runtime libraries.  In particular, do not replace
# LD_LIBRARY_PATH with the FFmpeg directories: doing so hides libmufft.so.
export LD_LIBRARY_PATH="/usr/local/musa/lib:/usr/local/musa/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
TORCHCODEC_FFMPEG_LIB_DIR="${TORCHCODEC_FFMPEG_LIB_DIR:-${REPO_ROOT}/.local_ffmpeg_libs}"
if [[ -d "${TORCHCODEC_FFMPEG_LIB_DIR}" ]]; then
    export LD_LIBRARY_PATH="${TORCHCODEC_FFMPEG_LIB_DIR}:${REPO_ROOT}/.torchcodec_ffmpeg_av15/av.libs:/usr/local/lib/python3.10/dist-packages/opencv_python_headless.libs:${LD_LIBRARY_PATH}"
fi

export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=1
export TRAINING_MUSA_ADAPTOR_ENABLED=1
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=1
export ACCELERATOR_BACKEND="musa"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export TORCHCODEC_NUM_THREADS="${TORCHCODEC_NUM_THREADS:-2}"
SWIFT_USE_MCORE_GDN="${SWIFT_USE_MCORE_GDN:-0}"
case "${SWIFT_USE_MCORE_GDN,,}" in
    1|true|yes|on) SWIFT_USE_MCORE_GDN="1" ;;
    0|false|no|off) SWIFT_USE_MCORE_GDN="0" ;;
    *)
        echo "[ERROR] SWIFT_USE_MCORE_GDN must be a boolean; got ${SWIFT_USE_MCORE_GDN}" >&2
        exit 2
        ;;
esac
# The installed mcore-bridge uses USE_MCORE_GDN. Match the former S5000
# SWIFT_USE_MCORE_GDN=0 profile: use the HF GDN path, whose module-local chunk
# binding is replaced by the adaptor TileLang dispatcher.
USE_MCORE_GDN="${USE_MCORE_GDN:-0}"
case "${USE_MCORE_GDN,,}" in
    1|true|yes|on) USE_MCORE_GDN="1" ;;
    0|false|no|off) USE_MCORE_GDN="0" ;;
    *)
        echo "[ERROR] USE_MCORE_GDN must be a boolean; got ${USE_MCORE_GDN}" >&2
        exit 2
        ;;
esac
# Registered GDN patches use TRAINING_MUSA_ADAPTOR_DISABLE for opt-out.
# HF GDN compile remains an unregistered development module.
export SWIFT_USE_MCORE_GDN USE_MCORE_GDN
USE_FLA_GDN_TILELANG_MUSA="${USE_FLA_GDN_TILELANG_MUSA:-0}"
case "${USE_FLA_GDN_TILELANG_MUSA,,}" in
    1|true|yes|on) USE_FLA_GDN_TILELANG_MUSA="1" ;;
    0|false|no|off) USE_FLA_GDN_TILELANG_MUSA="0" ;;
    *)
        echo "[ERROR] USE_FLA_GDN_TILELANG_MUSA must be a boolean; got ${USE_FLA_GDN_TILELANG_MUSA}" >&2
        exit 2
        ;;
esac
export USE_FLA_GDN_TILELANG_MUSA
export FLA_GDN_TILELANG_MUSA_PACKED_POLICY="${FLA_GDN_TILELANG_MUSA_PACKED_POLICY:-error}"
case "${FLA_GDN_TILELANG_MUSA_PACKED_POLICY}" in
    error|fallback) ;;
    *)
        echo "[ERROR] FLA_GDN_TILELANG_MUSA_PACKED_POLICY must be error or fallback; got ${FLA_GDN_TILELANG_MUSA_PACKED_POLICY}" >&2
        exit 2
        ;;
esac
export FLA_TILELANG="${FLA_TILELANG:-0}"
export MUSA_LAUNCH_BLOCKING="${MUSA_LAUNCH_BLOCKING:-0}"
export MUSA_EXECUTION_TIMEOUT="${MUSA_EXECUTION_TIMEOUT:-3200000}"
export SWIFT_PLAIN_STEP_LOG="${SWIFT_PLAIN_STEP_LOG:-1}"

run_mcore_preflight() {
    if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
        echo "[ERROR] PYTHON_BIN is not executable or not on PATH: ${PYTHON_BIN}" >&2
        return 1
    fi

    if [[ "${MCORE_STACK}" == "installed" ]]; then
        "${PYTHON_BIN}" - <<'PY'
import importlib.metadata
import platform
import swift
import megatron.core
import torch
import torch_musa

actual = str(megatron.core.__version__)
expected = '0.19.2'
if actual != expected:
    raise SystemExit(f'[mcore-preflight] FAILED: installed mcore {actual!r} != {expected!r}')
print(f'[mcore-preflight] host={platform.node()} stack=installed')
print(f'[mcore-preflight] swift={swift.__file__}')
print(f'[mcore-preflight] mcore={megatron.core.__file__} version={actual}')
print(f'[mcore-preflight] torch={torch.__version__} torch_musa={getattr(torch_musa, "__version__", "unknown")}')
print('[mcore-preflight] OK')
PY
        return
    fi


}

parse_hostfile() {
    HOSTS=()
    SLOTS=()
    [[ -f "${HOSTFILE}" ]] || return 0
    while read -r host rest || [[ -n "${host}" ]]; do
        [[ -z "${host}" || "${host}" == \#* ]] && continue
        slot=8
        if [[ "${rest}" =~ slots=([0-9]+) ]]; then
            slot="${BASH_REMATCH[1]}"
        fi
        HOSTS+=("${host}")
        SLOTS+=("${slot}")
    done < "${HOSTFILE}"
}

is_local_host() {
    local target="$1"
    [[ "${target}" == localhost || "${target}" == 127.0.0.1 ]] && return 0
    local ips=" $(hostname -I 2>/dev/null || true) "
    [[ "${ips}" == *" ${target} "* ]]
}

write_shared_env() {
    local env_file="$1"
    mkdir -p "$(dirname "${env_file}")"
    {
        printf 'export REPO_ROOT=%q\n' "${REPO_ROOT}"
        printf 'export MEGATRON_LAUNCH_MODE=%q\n' "${MEGATRON_LAUNCH_MODE}"
        printf 'export PYTHON_BIN=%q\n' "${PYTHON_BIN}"
        printf 'export DRY_RUN=%q\n' "${DRY_RUN}"
        printf 'export MODEL_PATH=%q\n' "${MODEL_PATH}"
        printf 'export DATA_PATH=%q\n' "${DATA_PATH}"
        printf 'export DATA_COLUMNS=%q\n' "${DATA_COLUMNS}"
        printf 'export MODEL_TYPE=%q\n' "${MODEL_TYPE}"
        printf 'export TEST_CASE=%q\n' "${TEST_CASE}"
        printf 'export TUNER_TYPE=%q\n' "${TUNER_TYPE}"
        printf 'export FREEZE_LLM=%q\n' "${FREEZE_LLM}"
        printf 'export FREEZE_VIT=%q\n' "${FREEZE_VIT}"
        printf 'export FREEZE_ALIGNER=%q\n' "${FREEZE_ALIGNER}"
        printf 'export MODEL_NUM_LAYERS=%q\n' "${MODEL_NUM_LAYERS}"
        printf 'export MODEL_LAYER_START=%q\n' "${MODEL_LAYER_START}"
        printf 'export MTP_NUM_LAYERS=%q\n' "${MTP_NUM_LAYERS}"
        printf 'export MTP_LOSS_SCALING_FACTOR=%q\n' "${MTP_LOSS_SCALING_FACTOR}"
        printf 'export SKIP_MULTIMODAL_MTP_VALIDATION=%q\n' "${SKIP_MULTIMODAL_MTP_VALIDATION}"
        printf 'export TP_SIZE=%q\n' "${TP_SIZE}"
        printf 'export PP_SIZE=%q\n' "${PP_SIZE}"
        printf 'export PP_FIRST_LAYERS=%q\n' "${PP_FIRST_LAYERS}"
        printf 'export PP_LAST_LAYERS=%q\n' "${PP_LAST_LAYERS}"
        printf 'export CP_SIZE=%q\n' "${CP_SIZE}"
        printf 'export EP_SIZE=%q\n' "${EP_SIZE}"
        printf 'export ETP_SIZE=%q\n' "${ETP_SIZE}"
        printf 'export SEQ_LENGTH=%q\n' "${SEQ_LENGTH}"
        printf 'export MICRO_BATCH_SIZE=%q\n' "${MICRO_BATCH_SIZE}"
        printf 'export GLOBAL_BATCH_SIZE=%q\n' "${GLOBAL_BATCH_SIZE}"
        printf 'export TRAIN_ITERS=%q\n' "${TRAIN_ITERS}"
        printf 'export SAVE_STRATEGY=%q\n' "${SAVE_STRATEGY}"
        printf 'export FINETUNE=%q\n' "${FINETUNE}"
        printf 'export PERFORM_INITIALIZATION=%q\n' "${PERFORM_INITIALIZATION}"
        printf 'export VIT_GRADIENT_CHECKPOINTING=%q\n' "${VIT_GRADIENT_CHECKPOINTING}"
        printf 'export DATASET_SHUFFLE=%q\n' "${DATASET_SHUFFLE}"
        printf 'export TRAIN_DATALOADER_SHUFFLE=%q\n' "${TRAIN_DATALOADER_SHUFFLE}"
        printf 'export LR=%q\n' "${LR}"
        printf 'export MIN_LR=%q\n' "${MIN_LR}"
        printf 'export LR_WARMUP_ITERS=%q\n' "${LR_WARMUP_ITERS}"
        printf 'export LR_DECAY_ITERS=%q\n' "${LR_DECAY_ITERS}"
        printf 'export ATTENTION_BACKEND=%q\n' "${ATTENTION_BACKEND}"
        printf 'export QWEN3_5_PATCH_EMBED_LINEAR=%q\n' "${QWEN3_5_PATCH_EMBED_LINEAR}"
        printf 'export QWEN3_5_VISION_ROPE_ACCEL=%q\n' "${QWEN3_5_VISION_ROPE_ACCEL}"
        printf 'export OPTIMIZER_CPU_OFFLOAD=%q\n' "${OPTIMIZER_CPU_OFFLOAD}"
        printf 'export OPTIMIZER_OFFLOAD_FRACTION=%q\n' "${OPTIMIZER_OFFLOAD_FRACTION}"
        printf 'export GRADIENT_ACCUMULATION_FUSION=%q\n' "${GRADIENT_ACCUMULATION_FUSION}"
        printf 'export PYTORCH_MUSA_ALLOC_CONF=%q\n' "${PYTORCH_MUSA_ALLOC_CONF}"
        printf 'export RECOMPUTE_POLICY=%q\n' "${RECOMPUTE_POLICY}"
        printf 'export RECOMPUTE_GRANULARITY=%q\n' "${RECOMPUTE_GRANULARITY}"
        printf 'export MOE_GROUPED_GEMM=%q\n' "${MOE_GROUPED_GEMM}"
        printf 'export MOE_PERMUTE_FUSION=%q\n' "${MOE_PERMUTE_FUSION}"
        printf 'export USE_DEEPEP=%q\n' "${USE_DEEPEP}"
        printf 'export USE_DEEPEP_ACE=%q\n' "${USE_DEEPEP_ACE}"
        printf 'export ENABLE_EXPERIMENTAL=%q\n' "${ENABLE_EXPERIMENTAL}"
        printf 'export MOE_DEEPEP_NUM_SMS=%q\n' "${MOE_DEEPEP_NUM_SMS}"
        printf 'export DEEPEP_ACE_TOPK=%q\n' "${DEEPEP_ACE_TOPK}"
        printf 'export DEEPEP_ACE_TOKEN_MULT=%q\n' "${DEEPEP_ACE_TOKEN_MULT}"
        printf 'export DEEPEP_ACE_TOKEN_CAPACITY=%q\n' "${DEEPEP_ACE_TOKEN_CAPACITY}"
        printf 'export DEEPEP_ACE_EXPECTED_HIDDEN_SIZE=%q\n' "${DEEPEP_ACE_EXPECTED_HIDDEN_SIZE}"
        printf 'export DEEPEP_ACE_NUM_BUFFERS=%q\n' "${DEEPEP_ACE_NUM_BUFFERS}"
        printf 'export DEEPEP_ACE_API_MODE=%q\n' "${DEEPEP_ACE_API_MODE}"
        printf 'export DEEPEP_REQUIRE_INTRANODE_EP=%q\n' "${DEEPEP_REQUIRE_INTRANODE_EP}"
        printf 'export SWIFT_DEEPEP_ACE_CAPACITY_GUARD=%q\n' "${SWIFT_DEEPEP_ACE_CAPACITY_GUARD}"
        printf 'export SWIFT_USE_MCORE_GDN=%q\n' "${SWIFT_USE_MCORE_GDN}"
        printf 'export USE_MCORE_GDN=%q\n' "${USE_MCORE_GDN}"
        printf 'export USE_FLA_GDN_TILELANG_MUSA=%q\n' "${USE_FLA_GDN_TILELANG_MUSA}"
        printf 'export FLA_GDN_TILELANG_MUSA_PACKED_POLICY=%q\n' "${FLA_GDN_TILELANG_MUSA_PACKED_POLICY}"
        printf 'export RUN_TIMESTAMP=%q\n' "${RUN_TIMESTAMP}"
        printf 'export OUTPUT_PATH=%q\n' "${OUTPUT_PATH}"
        printf 'export ENABLE_PROFILER=%q\n' "${ENABLE_PROFILER}"
        printf 'export PROFILER_SAVE_DIR=%q\n' "${PROFILER_SAVE_DIR}"
        printf 'export PROFILER_WARMUP_STEPS=%q\n' "${PROFILER_WARMUP_STEPS}"
        printf 'export PROFILER_ACTIVE_STEPS=%q\n' "${PROFILER_ACTIVE_STEPS}"
        printf 'export PROFILER_REPEAT_NUM=%q\n' "${PROFILER_REPEAT_NUM}"
        printf 'export PROFILER_FREQ=%q\n' "${PROFILER_FREQ}"
        printf 'export PROFILER_RECORD_SHAPES=%q\n' "${PROFILER_RECORD_SHAPES}"
        printf 'export PROFILER_PROFILE_MEMORY=%q\n' "${PROFILER_PROFILE_MEMORY}"
        printf 'export PROFILER_WITH_STACK=%q\n' "${PROFILER_WITH_STACK}"
        printf 'export PROFILER_WITH_MODULES=%q\n' "${PROFILER_WITH_MODULES}"
        printf 'export PROFILER_RANKS=%q\n' "${PROFILER_RANKS}"
        printf 'export FPS=%q\n' "${FPS}"
        printf 'export FPS_MIN_FRAMES=%q\n' "${FPS_MIN_FRAMES}"
        printf 'export FPS_MAX_FRAMES=%q\n' "${FPS_MAX_FRAMES}"
        printf 'export VIDEO_MAX_TOKEN_NUM=%q\n' "${VIDEO_MAX_TOKEN_NUM}"
        printf 'export MAX_PIXELS=%q\n' "${MAX_PIXELS}"
        printf 'export IMAGE_MAX_TOKEN_NUM=%q\n' "${IMAGE_MAX_TOKEN_NUM}"
        printf 'export SWIFT_PLAIN_STEP_LOG=%q\n' "${SWIFT_PLAIN_STEP_LOG}"
    } > "${env_file}"
}

run_launcher_preflight() {
    local env_file="$1"
    local combined_log="$2"
    local master_addr="$3"
    local rank host slots devs preflight_cmd

    echo "[launcher] validating mcore stack on every node before torchrun"
    for rank in "${!HOSTS[@]}"; do
        host="${HOSTS[$rank]}"
        slots="${SLOTS[$rank]}"
        devs="$(seq -s, 0 $((slots - 1)))"
        preflight_cmd="cd $(printf %q "${REPO_ROOT}") && source $(printf %q "${env_file}") && MCORE_PREFLIGHT_ONLY=1 MULTINODE_ROLE=worker NNODES=$(printf %q "${#HOSTS[@]}") NODE_RANK=$(printf %q "${rank}") NPROC_PER_NODE=$(printf %q "${slots}") MASTER_ADDR=$(printf %q "${master_addr}") MASTER_PORT=$(printf %q "${MASTER_PORT}") VISIBLE_DEVICES=$(printf %q "${devs}") bash $(printf %q "${SCRIPT_NAME}")"
        if is_local_host "${host}"; then
            if ! bash -lc "${preflight_cmd}" 2>&1 | sed "s/^/[preflight node${rank} ${host}] /" | tee -a "${combined_log}"; then
                echo "[ERROR] mcore preflight failed on node${rank} ${host}" >&2
                return 1
            fi
        else
            if ! ssh -p "${SSH_PORT}" -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=10 "${host}" "${preflight_cmd}" \
                    2>&1 | sed "s/^/[preflight node${rank} ${host}] /" | tee -a "${combined_log}"; then
                echo "[ERROR] mcore preflight failed on node${rank} ${host}" >&2
                return 1
            fi
        fi
    done
    echo "[launcher] mcore preflight passed on all nodes"
}

run_launcher() {
    parse_hostfile
    if [[ "${#HOSTS[@]}" -lt 2 ]]; then
        echo "[ERROR] MULTINODE_ROLE=launcher requires at least two hosts in ${HOSTFILE}" >&2
        exit 1
    fi
    local master_addr="${MASTER_ADDR:-${HOSTS[0]}}"
    local run_dir="${REPO_ROOT}/logs/qwen3_5_35b_a3b_${RUN_TIMESTAMP}"
    local env_file="${run_dir}/workers.env"
    local combined_log="${run_dir}/combined.log"
    mkdir -p "${run_dir}"
    write_shared_env "${env_file}"
    : > "${combined_log}"

    echo "[launcher] hostfile=${HOSTFILE} nnodes=${#HOSTS[@]} master=${master_addr}:${MASTER_PORT} ssh_port=${SSH_PORT}"
    echo "[launcher] mcore_stack=installed expected=0.19.2 launch_mode=${MEGATRON_LAUNCH_MODE}"
    echo "[launcher] output=${OUTPUT_PATH} log=${combined_log}"
    if ! run_launcher_preflight "${env_file}" "${combined_log}" "${master_addr}"; then
        return 1
    fi
    local rank host slots devs remote_cmd status_file
    local pids=()
    for rank in "${!HOSTS[@]}"; do
        host="${HOSTS[$rank]}"
        slots="${SLOTS[$rank]}"
        devs="$(seq -s, 0 $((slots - 1)))"
        status_file="${run_dir}/node${rank}.status"
        remote_cmd="cd $(printf %q "${REPO_ROOT}") && source $(printf %q "${env_file}") && MCORE_PREFLIGHT_DONE=1 MULTINODE_ROLE=worker NNODES=$(printf %q "${#HOSTS[@]}") NODE_RANK=$(printf %q "${rank}") NPROC_PER_NODE=$(printf %q "${slots}") MASTER_ADDR=$(printf %q "${master_addr}") MASTER_PORT=$(printf %q "${MASTER_PORT}") VISIBLE_DEVICES=$(printf %q "${devs}") bash $(printf %q "${SCRIPT_NAME}")"
        if is_local_host "${host}"; then
            (set +e; bash -lc "${remote_cmd}"; code=$?; printf '%s\n' "${code}" > "${status_file}"; exit "${code}") \
                2>&1 | sed "s/^/[node${rank} ${host}] /" | tee -a "${combined_log}" &
        else
            (set +e; ssh -p "${SSH_PORT}" -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=10 "${host}" "${remote_cmd}"; \
                code=$?; printf '%s\n' "${code}" > "${status_file}"; exit "${code}") \
                2>&1 | sed "s/^/[node${rank} ${host}] /" | tee -a "${combined_log}" &
        fi
        pids+=("$!")
    done
    local pid code overall=0
    for pid in "${pids[@]}"; do wait "${pid}" || true; done
    for rank in "${!HOSTS[@]}"; do
        status_file="${run_dir}/node${rank}.status"
        code="missing"
        [[ -f "${status_file}" ]] && read -r code < "${status_file}"
        echo "[launcher] node${rank} ${HOSTS[$rank]} exit=${code}"
        [[ "${code}" == "0" ]] || overall=1
    done
    echo "[launcher] workers finished; combined log: ${combined_log}"
    return "${overall}"
}

if [[ "${MULTINODE_ROLE}" == launcher ]]; then
    if ! run_launcher; then exit 1; fi
    exit 0
elif [[ "${MULTINODE_ROLE}" == auto ]]; then
    if (( CASE_NNODES > 1 )); then
        parse_hostfile
        if [[ "${#HOSTS[@]}" -ne "${CASE_NNODES}" ]]; then
            echo "[ERROR] TEST_CASE=${TEST_CASE} requires ${CASE_NNODES} hosts in ${HOSTFILE}; found ${#HOSTS[@]}." >&2
            exit 1
        fi
        if ! run_launcher; then exit 1; fi
        exit 0
    fi
fi

DEFAULT_VISIBLE_DEVICES="$(seq -s, 0 $((CASE_CARDS_PER_NODE - 1)))"
VISIBLE_DEVICES="${VISIBLE_DEVICES:-${DEFAULT_VISIBLE_DEVICES}}"
export MUSA_VISIBLE_DEVICES="${VISIBLE_DEVICES}"
MASTER_ADDR="${MASTER_ADDR:-localhost}"
export NNODES NODE_RANK NPROC_PER_NODE MASTER_ADDR MASTER_PORT

if [[ "${MCORE_PREFLIGHT_DONE:-0}" != "1" ]]; then
    run_mcore_preflight
fi
if [[ "${MCORE_PREFLIGHT_ONLY:-0}" == "1" ]]; then
    exit 0
fi

if [[ ! -d "${MODEL_PATH}" ]]; then
    echo "[ERROR] MODEL_PATH not found: ${MODEL_PATH}" >&2
    exit 1
fi
if [[ ! -f "${DATA_PATH}" ]]; then
    echo "[ERROR] DATA_PATH not found: ${DATA_PATH}" >&2
    exit 1
fi
# The current NeXTVideo annotation uses a relative `video` column.  Convert it
# with this repository's maintained helper before invoking Megatron; never
# import or execute the historical external project.
DATA_SCHEMA="$(${PYTHON_BIN} - "${DATA_PATH}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding='utf-8') as f:
    row = json.loads(next(line for line in f if line.strip()))
print('video' if 'video' in row and 'videos' not in row else 'prepared')
PY
)"
if [[ "${DATA_SCHEMA}" == video ]]; then
    PREPARED_DATA_PATH="${OUTPUT_PATH}/train.jsonl"
    mkdir -p "${OUTPUT_PATH}"
    if [[ ! -f "${PREPARED_DATA_PATH}" ]]; then
        "${PYTHON_BIN}" "${REPO_ROOT}/examples/ms_swift/prepare_dataset.py" \
            --source "${DATA_PATH}" --output "${PREPARED_DATA_PATH}" --check-video
    fi
    DATA_PATH="${PREPARED_DATA_PATH}"
fi
if (( PP_SIZE > 1 )); then
    if [[ ! "${PP_FIRST_LAYERS}" =~ ^[1-9][0-9]*$ || ! "${PP_LAST_LAYERS}" =~ ^[1-9][0-9]*$ ]]; then
        echo "[ERROR] PP_FIRST_LAYERS and PP_LAST_LAYERS must be positive integers; got ${PP_FIRST_LAYERS}/${PP_LAST_LAYERS}." >&2
        exit 1
    fi
    PP_MIDDLE_STAGES=$((PP_SIZE - 2))
    PP_MIDDLE_LAYERS=$((ACTIVE_NUM_LAYERS - PP_FIRST_LAYERS - PP_LAST_LAYERS))
    if (( PP_MIDDLE_STAGES == 0 )); then
        if (( PP_MIDDLE_LAYERS != 0 )); then
            echo "[ERROR] PP=2 requires PP_FIRST_LAYERS+PP_LAST_LAYERS=${ACTIVE_NUM_LAYERS}; got ${PP_FIRST_LAYERS}+${PP_LAST_LAYERS}." >&2
            exit 1
        fi
    elif (( PP_MIDDLE_LAYERS <= 0 || PP_MIDDLE_LAYERS % PP_MIDDLE_STAGES != 0 )); then
        echo "[ERROR] ${PP_MIDDLE_LAYERS} remaining layers cannot be evenly assigned to ${PP_MIDDLE_STAGES} middle PP stages." >&2
        exit 1
    fi
fi
WORLD_SIZE_TOTAL=$((NNODES * NPROC_PER_NODE))
if (( NNODES != CASE_NNODES || NPROC_PER_NODE != CASE_CARDS_PER_NODE )); then
    echo "[ERROR] TEST_CASE=${TEST_CASE} requires NNODES=${CASE_NNODES} and NPROC_PER_NODE=${CASE_CARDS_PER_NODE}; got ${NNODES}/${NPROC_PER_NODE}." >&2
    exit 1
fi
MIN_PARALLEL_SIZE=$((TP_SIZE * PP_SIZE * EP_SIZE * ETP_SIZE))
if (( WORLD_SIZE_TOTAL < MIN_PARALLEL_SIZE || WORLD_SIZE_TOTAL % MIN_PARALLEL_SIZE != 0 )); then
    echo "[ERROR] world size ${WORLD_SIZE_TOTAL} is incompatible with TP*PP*EP*ETP=${MIN_PARALLEL_SIZE}." >&2
    exit 1
fi

MEGATRON_BIN="$(type -P megatron || true)"
case "${MEGATRON_LAUNCH_MODE}" in
    module)
        MEGATRON_LAUNCH=("${PYTHON_BIN}" -m swift.cli._megatron.main sft)
        ;;
    console)
        if [[ -z "${MEGATRON_BIN}" ]]; then
            echo "[ERROR] MEGATRON_LAUNCH_MODE=console but megatron is not on PATH." >&2
            exit 1
        fi
        MEGATRON_LAUNCH=(megatron sft)
        ;;
    auto)
        if [[ -n "${MEGATRON_BIN}" ]]; then
            MEGATRON_LAUNCH=(megatron sft)
        else
            MEGATRON_LAUNCH=("${PYTHON_BIN}" -m swift.cli._megatron.main sft)
        fi
        ;;
esac

if [[ "${PERFORM_INITIALIZATION}" == "true" ]]; then
    WEIGHT_INIT_SUMMARY="pretrained_finetune=false; random_init=true"
else
    WEIGHT_INIT_SUMMARY="pretrained_finetune=true; random_init=false"
fi

echo "================ ${PROFILE_NAME} OPTIMIZED TRAINING ================"
echo "profile=${PROFILE_NAME} scope=${MODEL_SCOPE} active_layers=${ACTIVE_NUM_LAYERS}/${EXPECTED_FULL_NUM_LAYERS} hidden=${EXPECTED_ACE_HIDDEN_SIZE} experts=${EXPECTED_NUM_EXPERTS} topk=${EXPECTED_ACE_TOPK}"
echo "finetune=${FINETUNE}; perform_initialization=${PERFORM_INITIALIZATION}; mtp_num_layers=${MTP_NUM_LAYERS}; mtp_loss_scaling_factor=${MTP_LOSS_SCALING_FACTOR}; multimodal_mtp_validation_skip=${SKIP_MULTIMODAL_MTP_VALIDATION}"
echo "model=${MODEL_PATH} data=${DATA_PATH} output=${OUTPUT_PATH}"
echo "video_input=fps:${FPS}; frames:${FPS_MIN_FRAMES}-${FPS_MAX_FRAMES}; video_max_token_num:${VIDEO_MAX_TOKEN_NUM}; max_pixels:${MAX_PIXELS}; image_max_token_num:${IMAGE_MAX_TOKEN_NUM}"
echo "mcore_stack=installed; expected=0.19.2; launch_mode=${MEGATRON_LAUNCH_MODE}; launch=${MEGATRON_LAUNCH[*]}"
echo "world=${WORLD_SIZE_TOTAL} TP=${TP_SIZE} PP=${PP_SIZE}(${PP_FIRST_LAYERS}+${PP_LAST_LAYERS}) EP=${EP_SIZE} ETP=${ETP_SIZE}"
echo "${WEIGHT_INIT_SUMMARY}; mtp_num_layers=${MTP_NUM_LAYERS}; mtp_loss_scaling_factor=${MTP_LOSS_SCALING_FACTOR}; multimodal_mtp_validation_skip=${SKIP_MULTIMODAL_MTP_VALIDATION}"
echo "DeepEP=${USE_DEEPEP}; ACE=${USE_DEEPEP_ACE}; enable_experimental=${ENABLE_EXPERIMENTAL}; dispatcher=${MOE_TOKEN_DISPATCHER_TYPE}; deepep_sms=${MOE_DEEPEP_NUM_SMS}; grouped_gemm=${MOE_GROUPED_GEMM}; permute_fusion=${MOE_PERMUTE_FUSION}"
if [[ "${USE_DEEPEP_ACE}" == "1" ]]; then
    echo "DeepEP_ACE=capacity:${DEEPEP_ACE_TOKEN_CAPACITY}(seq=${SEQ_LENGTH}*mult=${DEEPEP_ACE_TOKEN_MULT}),topk:${DEEPEP_ACE_TOPK},hidden:${DEEPEP_ACE_EXPECTED_HIDDEN_SIZE},buffers:${DEEPEP_ACE_NUM_BUFFERS},api_mode:${DEEPEP_ACE_API_MODE},require_intranode:${DEEPEP_REQUIRE_INTRANODE_EP},guard:${SWIFT_DEEPEP_ACE_CAPACITY_GUARD}"
fi
echo "USE_MCORE_GDN=${USE_MCORE_GDN}; HF_GDN_compile=unregistered; FLA_TILELANG=${FLA_TILELANG}; attention_backend=${ATTENTION_BACKEND}"
echo "vision_patch_embed_linear=${QWEN3_5_PATCH_EMBED_LINEAR}; vision_rope_accel=${QWEN3_5_VISION_ROPE_ACCEL}; apply_rope_fusion=${APPLY_ROPE_FUSION}"
echo "recompute_policy=${RECOMPUTE_POLICY}; ${RECOMPUTE_SUMMARY}; ViT=vit_gradient_checkpointing:${VIT_GRADIENT_CHECKPOINTING}"
echo "optimizer_cpu_offload=${OPTIMIZER_CPU_OFFLOAD}; optimizer_offload_fraction=${OPTIMIZER_OFFLOAD_FRACTION}; gradient_accumulation_fusion=${GRADIENT_ACCUMULATION_FUSION}; musa_allocator=${PYTORCH_MUSA_ALLOC_CONF}"
echo "save_strategy=${SAVE_STRATEGY}; plain_step_log=${SWIFT_PLAIN_STEP_LOG}"
echo "profiler=${ENABLE_PROFILER}; save_dir=${PROFILER_SAVE_DIR}; warmup=${PROFILER_WARMUP_STEPS}; active=${PROFILER_ACTIVE_STEPS}; repeat=${PROFILER_REPEAT_NUM}; freq=${PROFILER_FREQ}; ranks=${PROFILER_RANKS}; shapes=${PROFILER_RECORD_SHAPES}; memory=${PROFILER_PROFILE_MEMORY}; stack=${PROFILER_WITH_STACK}; modules=${PROFILER_WITH_MODULES}"
echo "==============================================================="

MEGATRON_ARGS=(
    --model "${MODEL_PATH}"
    --model_type "${MODEL_TYPE}"
    --dataset "${DATA_PATH}"
    --columns "${DATA_COLUMNS}"
    --mtp_num_layers "${MTP_NUM_LAYERS}"
    --mtp_loss_scaling_factor "${MTP_LOSS_SCALING_FACTOR}"
    --tensor_model_parallel_size "${TP_SIZE}"
    --pipeline_model_parallel_size "${PP_SIZE}"
    --context_parallel_size "${CP_SIZE}"
    --expert_model_parallel_size "${EP_SIZE}"
    --expert_tensor_parallel_size "${ETP_SIZE}"
    --micro_batch_size "${MICRO_BATCH_SIZE}"
    --global_batch_size "${GLOBAL_BATCH_SIZE}"
    --train_iters "${TRAIN_ITERS}"
    --lr "${LR}"
    --min_lr "${MIN_LR}"
    --lr_warmup_iters "${LR_WARMUP_ITERS}"
    --lr_decay_iters "${LR_DECAY_ITERS}"
    --bf16 true
    --tuner_type "${TUNER_TYPE}"
    --finetune "${FINETUNE}"
    --perform_initialization "${PERFORM_INITIALIZATION}"
    --save_safetensors false
    --no_save_optim true
    --no_save_rng true
    --freeze_llm "${FREEZE_LLM}"
    --freeze_vit "${FREEZE_VIT}"
    --freeze_aligner "${FREEZE_ALIGNER}"
    --attention_backend "${ATTENTION_BACKEND}"
    --optimizer_cpu_offload "${OPTIMIZER_CPU_OFFLOAD}"
    --optimizer_offload_fraction "${OPTIMIZER_OFFLOAD_FRACTION}"
    --padding_free false
    --packing false
    --moe_grouped_gemm "${MOE_GROUPED_GEMM}"
    "${DEEPEP_ARGS[@]}"
    --moe_permute_fusion "${MOE_PERMUTE_FUSION}"
    --moe_shared_expert_overlap false
    --moe_router_dtype fp32
    --moe_aux_loss_coeff 0.0
    "${RECOMPUTE_ARGS[@]}"
    --vit_gradient_checkpointing "${VIT_GRADIENT_CHECKPOINTING}"
    --apply_rope_fusion "${APPLY_ROPE_FUSION}"
    --cross_entropy_loss_fusion false
    --gradient_accumulation_fusion "${GRADIENT_ACCUMULATION_FUSION}"
    --dataloader_num_workers 4
    --dataset_num_proc 1
    --load_from_cache_file true
    --max_length "${SEQ_LENGTH}"
    --max_pixels "${MAX_PIXELS}"
    --truncation_strategy right
    --dataset_shuffle "${DATASET_SHUFFLE}"
    --train_dataloader_shuffle "${TRAIN_DATALOADER_SHUFFLE}"
    --output_dir "${OUTPUT_PATH}"
    --add_version false
    --save_strategy "${SAVE_STRATEGY}"
    --save_steps "${SAVE_STEPS:-1000000}"
    --logging_steps 1
    --seed 42
)

if [[ -n "${MODEL_NUM_LAYERS}" ]]; then
    MEGATRON_ARGS+=(
        --model_num_layers "${MODEL_NUM_LAYERS}"
        --model_layer_start "${MODEL_LAYER_START}"
    )
fi

if (( PP_SIZE > 1 )); then
    MEGATRON_ARGS+=(
        --decoder_first_pipeline_num_layers "${PP_FIRST_LAYERS}"
        --decoder_last_pipeline_num_layers "${PP_LAST_LAYERS}"
    )
fi

if [[ "${DRY_RUN}" == "1" ]]; then
    printf '[dry-run]'
    printf ' %q' "${MEGATRON_LAUNCH[@]}" "${MEGATRON_ARGS[@]}" "$@"
    printf '\n'
    exit 0
fi

mkdir -p "${LOG_DIR}" "${OUTPUT_PATH}"
"${MEGATRON_LAUNCH[@]}" "${MEGATRON_ARGS[@]}" "$@" 2>&1 | tee "${LOG_DIR}/train.log"
