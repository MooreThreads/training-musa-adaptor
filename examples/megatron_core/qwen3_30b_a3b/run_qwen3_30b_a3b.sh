#!/usr/bin/env bash
# Qwen3-30B-A3B pretraining on pure Megatron-Core 0.20.1 with training-musa-adaptor.
# Uses upstream Megatron-LM pretrain_gpt.py directly (same entry point as the baseline).
#   MEGATRON_LM_PATH=/path/to/Megatron-LM-v0.20.1 \
#   MODEL_PATH=/path/to/Qwen3-30B-A3B-Base \
#   DATA_PATH=/path/to/text_document \
#       bash run_qwen3_30b_a3b.sh
#   TRAIN_ITERS=25 GLOBAL_BATCH_SIZE=64 bash run_qwen3_30b_a3b.sh                # 4K aligned preset (default)
#   SEQ_LENGTH=8192 TRAIN_ITERS=10 bash run_qwen3_30b_a3b.sh                     # 8K / GBS 256 zero-recompute preset
#   bash run_qwen3_30b_a3b.sh --load-hf-weights false --lr 1e-4                  # trailing flags pass through
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${HERE}/../../.." && pwd)"

# Required local paths; DATA_PATH is optional (omitting uses --mock-data).
: "${MEGATRON_LM_PATH:?Set MEGATRON_LM_PATH to the Megatron-LM checkout containing pretrain_gpt.py}"
: "${MODEL_PATH:?Set MODEL_PATH to the local Qwen3-30B-A3B HuggingFace directory}"
DATA_PATH="${DATA_PATH:-}"
DATA_CACHE_PATH="${DATA_CACHE_PATH:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

command -v "${PYTHON_BIN}" >/dev/null || { echo "[ERROR] interpreter not found: ${PYTHON_BIN}" >&2; exit 1; }
for path_var in MEGATRON_LM_PATH MODEL_PATH; do
    input_path="${!path_var}"
    [[ -d "${input_path}" ]] || { echo "[ERROR] ${path_var} is not a directory: ${input_path}" >&2; exit 1; }
    printf -v "${path_var}" '%s' "$(cd "${input_path}" && pwd)"
done
[[ -f "${MEGATRON_LM_PATH}/pretrain_gpt.py" ]] || { echo "[ERROR] required file not found: ${MEGATRON_LM_PATH}/pretrain_gpt.py" >&2; exit 1; }
[[ -f "${MEGATRON_LM_PATH}/megatron/core/package_info.py" ]] || { echo "[ERROR] required file not found: ${MEGATRON_LM_PATH}/megatron/core/package_info.py" >&2; exit 1; }
[[ -f "${MODEL_PATH}/config.json" ]] || { echo "[ERROR] required file not found: ${MODEL_PATH}/config.json" >&2; exit 1; }
if [[ -n "${DATA_PATH}" ]]; then
    for ext in bin idx; do
        [[ -f "${DATA_PATH}.${ext}" ]] || { echo "[ERROR] required dataset file not found: ${DATA_PATH}.${ext}" >&2; exit 1; }
    done
fi

SEQ_LENGTH="${SEQ_LENGTH:-4096}"
if (( SEQ_LENGTH >= 8192 )); then
    GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-256}"
    HEAD_CHUNKS="${HEAD_CHUNKS:-4}"
else
    GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}"
    HEAD_CHUNKS="${HEAD_CHUNKS:-1}"
fi
ASYNC_MV_SWAP_FRAC="${ASYNC_MV_SWAP_FRAC:-1.0}"
ASYNC_SWAP_KEYS="${ASYNC_SWAP_KEYS:-exp_avg,exp_avg_sq,master_param}"
D2H_RELEASE_LAYERS="${D2H_RELEASE_LAYERS:-1,4,7,10,13,16,19,22}"
H2D_PREFETCH_LAYERS="${H2D_PREFETCH_LAYERS:-36,32,28,24,20,16,12,8}"
TRAIN_ITERS="${TRAIN_ITERS:-25}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
TAG="${TAG:-$(date +%Y%m%d_%H%M%S)}"
OUT="${OUT:-$(pwd)/qwen3_30b_a3b_mcore_${TAG}}"
mkdir -p "${OUT}"

shim=$("${PYTHON_BIN}" -B "${REPO}/scripts/ut_sweep/mcore_shim.py" \
    --out "${OUT}/mcore_shim" --ml "${MEGATRON_LM_PATH}")

export PYTHONPATH="${shim}:${MEGATRON_LM_PATH}:${REPO}/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

# Fail before launching workers if Megatron-Core / MATE are unavailable.
"${PYTHON_BIN}" - <<'PY' || { echo "[ERROR] missing megatron-core / mate" >&2; exit 1; }
import importlib.metadata as md
import importlib.util
for module, dist in (
    ("megatron.core", "megatron-core"),
    ("megatron.training", "megatron-core"),
    ("mate", "mate"),
):
    spec = importlib.util.find_spec(module)
    assert spec is not None, module
    try:
        version = md.version(dist)
    except md.PackageNotFoundError:
        version = "(source)"
    loc = spec.submodule_search_locations[0] if spec.submodule_search_locations else spec.origin
    print(f"{module} ({dist} {version}) from {loc}")
PY

# Runtime environment matching the validated 8 x S5000 25-step runs.
# PYTHONSAFEPATH=1 prevents `python -m torch.distributed.run` from prepending CWD to sys.path
# (avoiding shadowing installed packages like torch_musa when launched from a container checkout dir).
export PYTHONSAFEPATH=1
unset TORCH_DEVICE_BACKEND_AUTOLOAD
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export CUDA_HOME="${CUDA_HOME:-/usr/local/musa}"
export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
export NO_VCS_VERSION=1
# MAX_CONNECTIONS=8 lets the async m/v DMA stream overlap with the compute stream (TP=1, CP=1).
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-8}"
export PYTORCH_MUSA_ALLOC_CONF="${PYTORCH_MUSA_ALLOC_CONF:-expandable_segments:True,garbage_collection_threshold:0.85}"
ulimit -l unlimited 2>/dev/null || true

data_args=()
if [[ -n "${DATA_PATH}" ]]; then
    data_args+=(--data-path "${DATA_PATH}" --split 1)
    if [[ -n "${DATA_CACHE_PATH}" ]]; then
        data_args+=(--data-cache-path "${DATA_CACHE_PATH}")
    else
        data_args+=(--data-cache-path "${OUT}/data_cache")
    fi
else
    data_args+=(--mock-data)
fi

gaf_args=()
if ! "${PYTHON_BIN}" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('fused_weight_gradient_mlp_cuda') else 1)"; then
    echo "[qwen3_30b_a3b] fused_weight_gradient_mlp_cuda not installed; passing --no-gradient-accumulation-fusion"
    gaf_args+=(--no-gradient-accumulation-fusion)
    if (( SEQ_LENGTH >= 8192 )); then
        # Without fused wgrad accumulation, extra transient grad buffers add ~2.5 GiB
        # at 8K; selective moe_act recompute offsets this cleanly within 80 GiB.
        gaf_args+=(--recompute-granularity selective --recompute-modules moe_act)
    fi
fi

"${PYTHON_BIN}" -m torch.distributed.run --standalone --nproc_per_node "${NPROC_PER_NODE}" \
    "${HERE}/pretrain_qwen3_30b_a3b.py" \
    --megatron-lm-path "${MEGATRON_LM_PATH}" \
    --hf-model-path "${MODEL_PATH}" \
    --head-chunks "${HEAD_CHUNKS}" \
    --async-mv-swap-frac "${ASYNC_MV_SWAP_FRAC}" \
    --async-swap-keys "${ASYNC_SWAP_KEYS}" \
    --d2h-release-layers "${D2H_RELEASE_LAYERS}" \
    --h2d-prefetch-layers "${H2D_PREFETCH_LAYERS}" \
    --num-layers 48 \
    --hidden-size 2048 \
    --ffn-hidden-size 6144 \
    --num-attention-heads 32 \
    --group-query-attention \
    --num-query-groups 4 \
    --kv-channels 128 \
    --qk-layernorm \
    --seq-length "${SEQ_LENGTH}" \
    --max-position-embeddings 32768 \
    --norm-epsilon 1e-6 \
    --attention-dropout 0 \
    --hidden-dropout 0 \
    --disable-bias-linear \
    --vocab-size 151936 \
    --make-vocab-size-divisible-by 1187 \
    --position-embedding-type rope \
    --rotary-base 1000000 \
    --swiglu \
    --normalization RMSNorm \
    --untie-embeddings-and-output-weights \
    --lr 1.5e-5 \
    --lr-decay-style linear \
    --bf16 \
    --use-distributed-optimizer \
    --use-precision-aware-optimizer \
    --exp-avg-dtype fp32 \
    --exp-avg-sq-dtype fp32 \
    --use-flash-attn \
    --num-experts 128 \
    --moe-router-topk 8 \
    --moe-ffn-hidden-size 768 \
    --moe-aux-loss-coeff 0.001 \
    --moe-router-load-balancing-type aux_loss \
    --moe-grouped-gemm \
    --moe-router-score-function softmax \
    --moe-token-dispatcher-type alltoall \
    --moe-permute-fusion \
    --moe-router-fusion \
    --no-bias-dropout-fusion \
    --no-create-attention-mask-in-dataloader \
    --cross-entropy-loss-fusion \
    --cross-entropy-fusion-impl te \
    --manual-gc \
    --manual-gc-interval 100 \
    --tensor-model-parallel-size 1 \
    --pipeline-model-parallel-size 1 \
    --expert-model-parallel-size 8 \
    --expert-tensor-parallel-size 1 \
    --context-parallel-size 1 \
    --micro-batch-size 1 \
    --global-batch-size "${GLOBAL_BATCH_SIZE}" \
    --train-iters "${TRAIN_ITERS}" \
    --lr-decay-iters "${TRAIN_ITERS}" \
    --eval-iters 0 \
    --eval-interval 1000 \
    --log-interval 1 \
    --log-throughput \
    --transformer-impl transformer_engine \
    --seed 1234 \
    --num-workers 2 \
    --tokenizer-type HuggingFaceTokenizer \
    --tokenizer-model "${MODEL_PATH}" \
    ${gaf_args[@]+"${gaf_args[@]}"} \
    ${data_args[@]+"${data_args[@]}"} \
    "$@" \
    2>&1 | tee "${OUT}/train.log"
exit "${PIPESTATUS[0]}"
