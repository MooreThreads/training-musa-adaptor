#!/usr/bin/env bash
set -uo pipefail

# Self-contained single-machine Qwen3.5-9B SFT benchmark for the MUSA
# platform, adapted from the H20 reference runner (bench_one.sh).  Runs
# INSIDE the local container; each case trains a fixed number of steps,
# logs to a per-case file, then parses trainer throughput
# (train_samples_per_second = data/s) and peak memory (memory(GiB)) into
# results/summary.tsv.
#
# Platform differences vs the H20 reference:
#   * MUSA runtime env vars (MUSA_VISIBLE_DEVICES, PYTORCH_MUSA_ALLOC_CONF,
#     DS_ACCELERATOR=musa, MUSA kernels enabled)
#   * DeepSpeed ZeRO is required: plain DDP would need ~140 GiB/rank for the
#     fp32 AdamW states on the 80 GiB cards.  Default ZERO_STAGE=1 (ZeRO-1,
#     best measured throughput); ZERO_STAGE=2 available.
#   * attn_impl defaults to sdpa (the MUSA-validated path; flash_attention_2
#     needs a separately verified attention provider).
#   * Fixed 8 sampled frames and VIDEO_MAX_PIXELS=501760.
#     Historical workload equivalence still needs its original run metadata.
#
# Usage (inside container):
#   bash bench_qwen35_9b_musa.sh <case_id> [train_iters]
#   bash bench_qwen35_9b_musa.sh 9b_1n8g 30
#   bash bench_qwen35_9b_musa.sh 9b_1n8g_gcfalse_16k 30

CASE_ID="${1:-}"
TRAIN_ITERS="${2:-}"
MEASURE_STEPS="${MEASURE_STEPS:-20}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-${SCRIPT_DIR}}"

MODEL="${MODEL:-/mnt/his_test/sam.chen/models/Qwen3.5-9B}"
PREPARE_DEFAULT_DATA=0
[[ -n "${DATA:-}" ]] || PREPARE_DEFAULT_DATA=1
DATA="${DATA:-/mnt/his_test/datasets/NeXTVideo/train.jsonl}"
DATA_COLUMNS="${DATA_COLUMNS:-{\"messages\":\"messages\",\"video\":\"videos\"}}"
ROOT_IMAGE_DIR="${ROOT_IMAGE_DIR:-/mnt/his_test/datasets/NeXTVideo}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/outputs/qwen35_9b_musa_bench_logs}"
RES_DIR="${RES_DIR:-${REPO_ROOT}/outputs/qwen35_9b_musa_bench}"
if [[ ! -d "${MODEL}" ]]; then
    echo "[bench] ERROR: MODEL directory does not exist: ${MODEL}" >&2
    exit 2
fi
if [[ ! -f "${DATA}" ]]; then
    echo "[bench] ERROR: DATA annotation file does not exist: ${DATA}" >&2
    echo "[bench] Set DATA=/path/to/NeXTVideo/train.jsonl before running." >&2
    exit 2
fi
if [[ ! -d "${ROOT_IMAGE_DIR}" ]]; then
    echo "[bench] ERROR: ROOT_IMAGE_DIR does not exist: ${ROOT_IMAGE_DIR}" >&2
    exit 2
fi
mkdir -p "${LOG_DIR}" "${RES_DIR}"

# Common env: offline + fragmentation guard + fixed 8-frame low-res video so
# the benchmark stays comparable across cases and fits device memory.
export WANDB_MODE=disabled
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True
export VIDEO_MAX_PIXELS="${VIDEO_MAX_PIXELS:-501760}"
export FPS_MAX_FRAMES="${FPS_MAX_FRAMES:-8}"
export FPS_MIN_FRAMES="${FPS_MIN_FRAMES:-8}"
export VIDEO_MAX_TOKEN_NUM="${VIDEO_MAX_TOKEN_NUM:-134}"
export FORCE_QWENVL_VIDEO_READER="${FORCE_QWENVL_VIDEO_READER:-torchcodec}"
export TORCHCODEC_NUM_THREADS="${TORCHCODEC_NUM_THREADS:-2}"

FRAMEWORK=swift
NNODES=1
GPUS=4
GC=true
SEQ=8192
BATCH=2
GACC=1
TUNER=full
FREEZE_LLM=false
DEF_ITERS=30
ATTN="${ATTN_IMPL:-sdpa}"
ZERO_STAGE="${ZERO_STAGE:-1}"
OPTIM="${OPTIM:-adamw_torch}"
SWIFT_PACKAGE_DIR="${SWIFT_PACKAGE_DIR:-$(python3 - <<'PY'
import pathlib
import swift
print(pathlib.Path(swift.__file__).resolve().parent)
PY
)}"
DATASET_NUM_PROC="${DATASET_NUM_PROC:-8}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-2}"
DATALOADER_PREFETCH_FACTOR="${DATALOADER_PREFETCH_FACTOR:-1}"

case "${CASE_ID}" in
  9b_1n1g)             GPUS=1; GC=true;  SEQ=8192 ;;
  9b_1n1g_gcfalse)     GPUS=1; GC=false; SEQ=8192 ;;
  9b_1n1g_16k)         GPUS=1; GC=true;  SEQ=16384 ;;
  9b_1n1g_gcfalse_16k) GPUS=1; GC=false; SEQ=16384 ;;
  9b_1n2g)             GPUS=2; GC=true;  SEQ=8192 ;;
  9b_1n2g_gcfalse)     GPUS=2; GC=false; SEQ=8192 ;;
  9b_1n2g_16k)         GPUS=2; GC=true;  SEQ=16384 ;;
  9b_1n2g_gcfalse_16k) GPUS=2; GC=false; SEQ=16384 ;;
  9b_1n4g)             GPUS=4; GC=true;  SEQ=8192 ;;
  9b_1n4g_gcfalse)     GPUS=4; GC=false; SEQ=8192 ;;
  9b_1n4g_16k)         GPUS=4; GC=true;  SEQ=16384 ;;
  9b_1n4g_gcfalse_16k) GPUS=4; GC=false; SEQ=16384 ;;
  9b_1n8g)             GPUS=8; GC=true;  SEQ=8192 ;;
  9b_1n8g_gcfalse)     GPUS=8; GC=false; SEQ=8192 ;;
  9b_1n8g_16k)         GPUS=8; GC=true;  SEQ=16384 ;;
  9b_1n8g_gcfalse_16k) GPUS=8; GC=false; SEQ=16384 ;;
  *)
    echo "[ERROR] Unknown case '${CASE_ID}'." >&2
    echo "Known cases: 9b_1n{1,2,4,8}g[_gcfalse][_16k]" >&2
    exit 2
    ;;
esac

[ -z "${TRAIN_ITERS}" ] && TRAIN_ITERS="${DEF_ITERS}"
[[ "${TRAIN_ITERS}" =~ ^[1-9][0-9]*$ ]] || { echo "[ERROR] train_iters must be a positive integer." >&2; exit 2; }

[[ "${MEASURE_STEPS}" =~ ^[1-9][0-9]*$ ]] &&
    (( MEASURE_STEPS >= 20 && MEASURE_STEPS < TRAIN_ITERS )) || {
    echo "[ERROR] Require 20 <= MEASURE_STEPS < TRAIN_ITERS" >&2; exit 2;
}

DATALOADER_ARGS=(--dataloader_num_workers "${DATALOADER_NUM_WORKERS}")
if (( DATALOADER_NUM_WORKERS > 0 )) && [[ -n "${DATALOADER_PREFETCH_FACTOR}" ]]; then
    DATALOADER_ARGS+=(--dataloader_prefetch_factor "${DATALOADER_PREFETCH_FACTOR}")
fi

case "${ZERO_STAGE}" in
  1) DEEPSPEED="${DEEPSPEED_1G:-${SWIFT_PACKAGE_DIR}/config/zero1.json}" ;;
  2) DEEPSPEED="${DEEPSPEED_2G:-${SWIFT_PACKAGE_DIR}/config/zero2.json}" ;;
  *) echo "[ERROR] ZERO_STAGE must be 1 or 2; got '${ZERO_STAGE}'." >&2; exit 2 ;;
esac
if (( GPUS == 1 )); then
    # One card: ZeRO-1 cannot shard the fp32 AdamW states (~105 GiB), so
    # default to ZeRO-2 + CPUAdam offload (AdamW semantics kept, CPU-bound).
    # Override with ZERO_STAGE=1 to reproduce the OOM.
    DEEPSPEED="${DEEPSPEED_1G:-${SWIFT_PACKAGE_DIR}/config/zero2_offload.json}"
    echo "[bench] 1-GPU case: using ${DEEPSPEED} (optimizer states offloaded to CPU)"
fi
case "${ATTN}" in
  flash_attn|flash_attention_2) ;;
  sdpa|eager) ;;
  *) echo "[ERROR] ATTN_IMPL must be sdpa, eager, flash_attn, or flash_attention_2; got '${ATTN}'." >&2; exit 2 ;;
esac

TS="$(date +%Y%m%d_%H%M%S)"
LOG="${LOG_DIR}/${CASE_ID}_${TS}.log"
OUT="${RES_DIR}/outputs/${CASE_ID}_${TS}"
GPU_LIST="$(seq 0 $((GPUS - 1)) | paste -sd, -)"
NPROC_PER_NODE="${GPUS}"
export MUSA_VISIBLE_DEVICES="${GPU_LIST}"
mkdir -p "${OUT}"
if (( PREPARE_DEFAULT_DATA )); then
    SOURCE_DATA="${DATA}"
    DATA="${OUT}/train.absolute.jsonl"
    python3 "${REPO_ROOT}/examples/ms_swift/prepare_dataset.py" \
        --source "${SOURCE_DATA}" --output "${DATA}" || exit $?
    DATA="$(realpath -e -- "${DATA}")"
fi
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
cd "${REPO_ROOT}"

# ------------------------- MUSA runtime -------------------------
export LD_LIBRARY_PATH="/usr/local/musa/lib:/usr/local/musa/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
if [[ -d "${REPO_ROOT}/.local_ffmpeg_libs" ]]; then
    export LD_LIBRARY_PATH="${REPO_ROOT}/.local_ffmpeg_libs:${REPO_ROOT}/.torchcodec_ffmpeg_av15/av.libs:${LD_LIBRARY_PATH}"
fi
export DS_ACCELERATOR=musa
export ACCELERATOR_BACKEND=musa
export MUSA_LAUNCH_BLOCKING=0
export MUSA_FAST_DEBUG=0
export TRAINING_MUSA_ADAPTOR_ENABLED=1
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=1
export FLA_TILELANG="${FLA_TILELANG:-0}"
export TRANSFORMERS_VERBOSITY=error
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export ROOT_IMAGE_DIR

echo "================ QWEN3.5-9B MUSA SINGLE-NODE BENCH ================"
echo "case=${CASE_ID} gpus=${GPUS} gc=${GC} seq=${SEQ} iters=${TRAIN_ITERS}"
echo "model=${MODEL} data=${DATA} attn=${ATTN} zero_stage=${ZERO_STAGE} deepspeed=${DEEPSPEED}"
echo "video_max_pixels=${VIDEO_MAX_PIXELS} fps_frames=${FPS_MIN_FRAMES}-${FPS_MAX_FRAMES}"
echo "optimizer=${OPTIM} adaptor_autoload=${TRAINING_MUSA_ADAPTOR_AUTOLOAD} codec_threads=${TORCHCODEC_NUM_THREADS} dataloader_workers=${DATALOADER_NUM_WORKERS} prefetch=${DATALOADER_PREFETCH_FACTOR}"
echo "output=${OUT} log=${LOG}"
echo "===================================================================="

NPROC_PER_NODE="${NPROC_PER_NODE}" swift sft \
    --model "${MODEL}" \
    --model_type qwen3_5 \
    --dataset "${DATA}" \
    --columns "${DATA_COLUMNS}" \
    --tuner_type full \
    --torch_dtype bfloat16 \
    --bf16 true \
    --attn_impl "${ATTN}" \
    --max_steps "${TRAIN_ITERS}" \
    --per_device_train_batch_size "${BATCH}" \
    --per_device_eval_batch_size "${BATCH}" \
    --gradient_accumulation_steps "${GACC}" \
    --gradient_checkpointing "${GC}" \
    --freeze_vit true \
    --max_length "${SEQ}" \
    --max_pixels "${VIDEO_MAX_PIXELS}" \
    --truncation_strategy delete \
    --padding_free false \
    --packing false \
    --lazy_tokenize true \
    --split_dataset_ratio 0 \
    --dataset_num_proc "${DATASET_NUM_PROC}" \
    "${DATALOADER_ARGS[@]}" \
    --load_from_cache_file false \
    --optim "${OPTIM}" \
    --learning_rate 1e-5 \
    --lr_scheduler_type cosine \
    --warmup_steps 0 \
    --weight_decay 0.1 \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --output_dir "${OUT}" \
    --logging_steps 1 \
    --logging_nan_inf_filter false \
    --save_steps 1000000 \
    --save_strategy no \
    --eval_strategy no \
    --report_to none \
    --check_model false \
    --add_version false \
    --deepspeed "${DEEPSPEED}" 2>&1 | tee -a "${LOG}"
code="${PIPESTATUS[0]}"
if [[ ${code} != 0 ]]; then
    echo "[bench] case ${CASE_ID} FAILED (exit=${code})" | tee -a "${LOG}"
    printf '%s\tFAILED\t\t\n' "${CASE_ID}" >> "${RES_DIR}/summary.tsv"
    exit ${code}
fi

# ------------------------- result parsing -------------------------
LOGGING="${OUT}/logging.jsonl"
if [[ ! -f "${LOGGING}" ]]; then
    echo "[bench] logging.jsonl not found: ${LOGGING}" >&2
    exit 1
fi
echo "================ BENCHMARK SUMMARY (node0) ================" | tee -a "${LOG}"
{
python3 - "${LOGGING}" "${CASE_ID}" "${RES_DIR}/summary.tsv" "${GPUS}" "${BATCH}" "${GACC}" "${TRAIN_ITERS}" "${MEASURE_STEPS}" <<'PY'
import json
import math
import sys

logging_path, case_id, summary_path, gpus, batch, gacc, run_steps, measure_steps = sys.argv[1:]
run_steps, measure_steps = int(run_steps), int(measure_steps)
if not 20 <= measure_steps < run_steps:
    raise ValueError("Require at least 20 measured steps and a warmup interval")
GPUS, BATCH, GACC = int(gpus), int(batch), int(gacc)
rows = [json.loads(l) for l in open(logging_path)]

bad_losses = [
    (row.get('global_step/max_steps'), row.get('loss'))
    for row in rows
    if 'loss' in row and not math.isfinite(float(row['loss']))
]
if bad_losses:
    print(f'[bench] ERROR: non-finite training loss: {bad_losses}', file=sys.stderr)
    raise SystemExit(3)

peak = max((r.get('memory(GiB)', 0) for r in rows if r.get('memory(GiB)') is not None), default=float('nan'))
train_row = next((row for row in reversed(rows) if row.get('train_runtime') is not None), {})
train_runtime = train_row.get('train_runtime')

def fmt(x):
    return f'{x:.4f}' if isinstance(x, (int, float)) else ''

# Swift add_train_message reports elapsed / completed_steps, not step latency.
# Recover cumulative timestamps and difference consecutive loss rows.
step_times = {}
for row in rows:
    if 'loss' not in row or 'train_speed(s/it)' not in row:
        continue
    step, total = map(int, row['global_step/max_steps'].split('/'))
    if total != run_steps or step in step_times:
        raise ValueError('Expected a fresh run with unique loss rows')
    step_times[step] = step * float(row['train_speed(s/it)'])
if set(step_times) != set(range(1, run_steps + 1)):
    raise ValueError('Missing steps: cannot report the requested window')
latencies = [step_times[i] - step_times[i - 1] for i in range(run_steps - measure_steps + 1, run_steps + 1)]
if not all(math.isfinite(t) and t > 0 for t in latencies):
    raise ValueError('Invalid recovered step latency')
samples_per_step = GPUS * BATCH * GACC
step_rates = [samples_per_step / t for t in latencies]
mean_step_rate = sum(step_rates) / measure_steps
window_rate = measure_steps * samples_per_step / sum(latencies)
print(f'[bench] window_samples_per_second={window_rate:.4f} '
      f'window_seconds={sum(latencies):.6f}')
with open(summary_path, 'a') as f:
    f.write('\t'.join([
        case_id,
        fmt(mean_step_rate),
        fmt(train_runtime) if train_runtime is not None else '',
        fmt(peak),
    ]) + '\n')
print(f'[bench] case={case_id} steps={run_steps} warmup_steps={run_steps - measure_steps} '
      f'steady_samples_per_second_mean={mean_step_rate:.4f} '
      f'measured_steps={len(step_rates)} train_runtime={train_runtime} peak_mem={peak:.2f} GiB')
print(f'[bench] summary={summary_path}')
PY
} 2>&1 | tee -a "${LOG}"
summary_status=("${PIPESTATUS[@]}")
summary_code="${summary_status[0]}"
summary_log_code="${summary_status[1]}"
if [[ "${summary_code}" != "0" ]]; then
    echo "[bench] summary parsing FAILED (exit=${summary_code})" | tee -a "${LOG}" >&2
    exit "${summary_code}"
fi
if [[ "${summary_log_code}" != "0" ]]; then
    echo "[bench] writing summary to node0 log FAILED (exit=${summary_log_code})" >&2
    exit "${summary_log_code}"
fi
echo "[bench] node0 log=${LOG}" | tee -a "${LOG}"
echo "===========================================================" | tee -a "${LOG}"
