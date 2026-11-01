#!/bin/bash
# Qwen3.5-122B-A10B Megatron LoRA SFT —— MUSA 平台副本(对应客户原件 06_qwen3.5_122b.sh)。
#
# 客户训练选项(并行策略、LoRA、batch/长度/学习率、MoE 开关、保存策略)全部保留,
# 只替换平台层:设备可见性、分配器环境变量、attention 后端、CUDA/NVIDIA 专用 workaround,
# 以及本机模型/数据/输出路径。与原件逐项差异见 06_qwen3.5_122b.musa-validation-*.md。
set -e
set -o pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# ---- training-musa-adaptor:在 Megatron/TE/PyTorch 导入边界注入 MUSA 兼容补丁 ----
ADAPTOR_DIR="${ADAPTOR_DIR:-$SCRIPT_DIR/../..}"
ADAPTOR_DIR="$(realpath -e -- "$ADAPTOR_DIR")"
export PYTHONPATH="$ADAPTOR_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=1
export TRAINING_MUSA_ADAPTOR_ENABLED=1
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=1

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
# 视频解码固定 CPU + torchcodec(与 9B/35B 副本一致,避免 MUSA 上的 reader 差异)
export FORCE_QWENVL_VIDEO_READER=torchcodec
export TORCHCODEC_NUM_THREADS="${TORCHCODEC_NUM_THREADS:-2}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-1}"
DATALOADER_PREFETCH_FACTOR="${DATALOADER_PREFETCH_FACTOR:-1}"

# ---- 视频/分辨率 caps(qwen_vl_utils 口径) ----
export MAX_PIXELS=501760
export VIDEO_MAX_TOKEN_NUM=134
export FPS=1
export FPS_MAX_FRAMES=64

# ---- 运行环境(MUSA) ----
export NCCL_CONNECT_TIMEOUT=180000
unset NCCL_DEBUG
# 原件设置 PYTORCH_CUDA_ALLOC_CONF,当前 MUSA 分配器只读 PYTORCH_MUSA_ALLOC_CONF
# (torch_musa/csrc/core/MUSAAllocatorConfig.h),CUDA 变量在本机不生效,故映射为 MUSA 变量。
export PYTORCH_MUSA_ALLOC_CONF="${PYTORCH_MUSA_ALLOC_CONF:-expandable_segments:True}"
# 原件为规避 cuDNN fused-attn 反向 bug 设了 NVTE_FUSED_ATTN=0,并清理 NVTE_FLASH/UNFUSED。
# 这些开关作用于 NVIDIA 后端,本机没有对应实现;Megatron 还会校验 NVTE_* 与
# --attention_backend 是否一致,冲突会直接 assert。故这里只做清理,不设置任何 NVTE_*。
unset NVTE_FUSED_ATTN NVTE_FLASH_ATTN NVTE_UNFUSED_ATTN NVTE_DEBUG NVTE_DEBUG_LEVEL NVTE_MAX_NUM_TENSORS
# 原件的 cuBLAS/cuBLASLt 探测(cublasLtGroupedMatrixLayoutInit_internal)和
# CUDA_LAUNCH_BLOCKING 调试开关都是 NVIDIA 专用,本机没有 cuBLAS,已整体删除。

# ==================== 多机分布式配置(DLC) ====================
# DLC 会自动注入 MASTER_ADDR / MASTER_PORT / WORLD_SIZE / RANK
# 其中 WORLD_SIZE = 节点数,RANK = 当前节点在集群中的编号
# 这里将其映射为 torchrun/megatron 期望的 NNODES / NODE_RANK
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export MASTER_PORT=${MASTER_PORT:-$(shuf -n 1 -i 20000-65000)}
export NNODES=${WORLD_SIZE:-1}
export NODE_RANK=${RANK:-0}
# 原件用 `nvidia-smi -L | wc -l` 自动探测卡数;本机没有 nvidia-smi,在 set -e + pipefail 下
# 该探测会以 127 直接退出、走不到兜底,故改为显式默认(本机 8 × MTT S5000)。
export NPROC_PER_NODE=${NPROC_PER_NODE:-8}
# MUSA 用 MUSA_VISIBLE_DEVICES 控制可见卡;默认按 8 卡拓扑给全量设备。
export MUSA_VISIBLE_DEVICES=${MUSA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export WORLD_SIZE=$((NNODES * NPROC_PER_NODE))

if [ -n "${MUSA_VISIBLE_DEVICES}" ]; then
    _n_visible=$(awk -F, '{print NF}' <<<"${MUSA_VISIBLE_DEVICES}")
    if [ "${_n_visible}" -ne "${NPROC_PER_NODE}" ]; then
        echo "!! MUSA_VISIBLE_DEVICES=${MUSA_VISIBLE_DEVICES} 有 ${_n_visible} 张卡,与 NPROC_PER_NODE=${NPROC_PER_NODE} 不一致" >&2
        exit 2
    fi
fi

# ==================== 并行策略 ====================
# 约束:TP * PP * CP * (DP) == WORLD_SIZE;EP 需能整除 (WORLD_SIZE / (TP*PP*CP))
TP=${TP:-1}          # tensor model parallel
ETP=${ETP:-1}        # expert tensor parallel
PP=${PP:-2}          # pipeline model parallel
EP=${EP:-4}          # expert model parallel (MoE)
CP=${CP:-1}          # context parallel

# 并行约束前置检查:客户默认 PP=2 + EP=4 需要 8 进程(DP=4)。改用更少卡时
# Megatron 深处的 assert 很难读,这里先给出可执行的提示。
_parallel_product=$((TP * PP * CP))
if [ "${_parallel_product}" -le 0 ] || [ $((WORLD_SIZE % _parallel_product)) -ne 0 ]; then
    echo "!! TP*PP*CP=${_parallel_product} 不能整除 WORLD_SIZE=${WORLD_SIZE}" >&2
    exit 2
fi
DP=$((WORLD_SIZE / _parallel_product))
if [ $((DP % EP)) -ne 0 ]; then
    echo "!! EP=${EP} 必须整除 DP=WORLD_SIZE/(TP*PP*CP)=${DP}" >&2
    echo "   例如 4 卡 + PP=2 时 DP=2,EP 只能取 1 或 2(EP=2 PP=2 同时设置)。" >&2
    exit 2
fi
export DP

# ==================== 训练超参 ====================
TRAIN_ITERS=${TRAIN_ITERS:-${MAX_STEPS:-30}}
LOAD_FROM_CACHE_FILE="${LOAD_FROM_CACHE_FILE:-false}"
GLOBAL_BATCH=${GLOBAL_BATCH:-64}
MICRO_BATCH=${MICRO_BATCH:-1}
SEQ_LEN=${SEQ_LEN:-8192}

# ==================== LoRA ====================
LORA_RANK=${LORA_RANK:-8}
LORA_ALPHA=${LORA_ALPHA:-32}
# LoRA 目标模块:ms-swift 加载后走 Megatron-Core 结构,attention 是融合的
# linear_qkv + linear_proj,要写运行时 module 名而不是磁盘上的 HF 权重名。
LORA_TARGETS=${LORA_TARGETS:-"linear_qkv linear_proj"}



# ---- 路径(本机;可用同名环境变量覆盖) ----
# 客户原件路径留档:
#   MODEL_PATH=/mnt/data/vsai-tk-det/songpeng.yan/Qwen/Qwen3.5-122B-A10B
#   TRAIN_DATA=/mnt/data/vsai-tk-det/songpeng.yan/Benchmark_Dataset/benchmark_dataset.jsonl
# 本机尚无 122B 权重,默认指向本机模型目录;不存在时下面的预检会直接给出提示。
BASH_FILENAME=$(basename "$0" .sh)
MODEL="${MODEL:-/mnt/his_test/sam.chen/models/Qwen3.5-122B-A10B}"
DATASET_ROOT="${DATASET_ROOT:-/mnt/his_test/datasets/NeXTVideo}"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/his_test/sam.chen/runs/customer-qwen35-122b-validation/output_${BASH_FILENAME}_$(date +%Y%m%d_%H%M%S)}"

if [[ ! -d "${MODEL}" ]]; then
    echo "!! 未找到 122B 模型目录:${MODEL}" >&2
    echo "   本机未放置 Qwen3.5-122B-A10B;请用 MODEL=/path/to/Qwen3.5-122B-A10B 指定。" >&2
    echo "   (冒烟验证可用 MODEL=/mnt/his_test/sam.chen/models/Qwen3.5-35B-A3B 跑通脚本链路)" >&2
    exit 2
fi
MODEL="$(realpath -e -- "${MODEL}")"

mkdir -p -- "${OUTPUT_DIR}"
OUTPUT_DIR="$(realpath -e -- "${OUTPUT_DIR}")"

# 本机数据:NeXTVideo 子集 -> ms-swift messages/videos JSONL。
# 客户 benchmark_dataset.jsonl 已是 ms-swift 格式,直接设 TRAIN_DATA=<该文件> 即可跳过转换。
if [[ -z "${TRAIN_DATA:-}" ]]; then
    TRAIN_DATA="$OUTPUT_DIR/train.jsonl"
    python3 "$ADAPTOR_DIR/examples/ms_swift/prepare_dataset.py" \
        --source "$DATASET_ROOT/train.jsonl" --output "$TRAIN_DATA" --check-video
fi
TRAIN_DATA="$(realpath -e -- "$TRAIN_DATA")"
VAL_DATA="${VAL_DATA:-$TRAIN_DATA}"
# 让框架导入与调用者当前目录解耦(ms-swift 示例目录)
cd -- "$ADAPTOR_DIR/examples/ms_swift"

echo "==================== Qwen3.5-122B-A10B Megatron LoRA (MUSA, 多机) ===================="
echo "Model:        ${MODEL}"
echo "Train:        ${TRAIN_DATA}"
echo "Output:       ${OUTPUT_DIR}"
echo "Master:       ${MASTER_ADDR}:${MASTER_PORT}"
echo "Nodes:        nnodes=${NNODES}  node_rank=${NODE_RANK}  nproc_per_node=${NPROC_PER_NODE}  devices=${MUSA_VISIBLE_DEVICES}"
echo "Parallel:     TP=${TP} PP=${PP} CP=${CP} EP=${EP} ETP=${ETP} | DP=${DP} | world=${WORLD_SIZE}"
echo "Batch:        global=${GLOBAL_BATCH} micro=${MICRO_BATCH} seq_len=${SEQ_LEN} iters=${TRAIN_ITERS}"
echo "LoRA:         rank=${LORA_RANK} alpha=${LORA_ALPHA} targets=${LORA_TARGETS}"
echo "caps:         MAX_PIXELS=${MAX_PIXELS} VIDEO_MAX_TOKEN_NUM=${VIDEO_MAX_TOKEN_NUM} FPS=${FPS} FPS_MAX_FRAMES=${FPS_MAX_FRAMES}"

# 落盘元信息(供后续解析),仅在 rank0 节点写入
if [ "${NODE_RANK}" = "0" ]; then
    cp "${SCRIPT_DIR}/${BASH_FILENAME}.sh" "${OUTPUT_DIR}/run.sh" 2>/dev/null || true
    cat > "${OUTPUT_DIR}/bench_meta.json" <<EOF
{
  "hw": "MUSA", "mode": "lora-megatron", "attention_backend": "unfused",
  "model": "${MODEL}",
  "nnodes": ${NNODES}, "nproc_per_node": ${NPROC_PER_NODE}, "devices": "${MUSA_VISIBLE_DEVICES}",
  "world": ${WORLD_SIZE}, "dp": ${DP}, "tp": ${TP}, "pp": ${PP}, "cp": ${CP}, "ep": ${EP}, "etp": ${ETP},
  "micro_batch": ${MICRO_BATCH}, "global_batch": ${GLOBAL_BATCH},
  "seq_len": ${SEQ_LEN}, "train_iters": ${TRAIN_ITERS},
  "lora_rank": ${LORA_RANK}, "lora_alpha": ${LORA_ALPHA}, "lora_targets": "${LORA_TARGETS}",
  "dataset": "${TRAIN_DATA}"
}
EOF
fi

# ---- 训练参数 ----
megatron_args="
    --model ${MODEL}
    --dataset ${TRAIN_DATA}
    --output_dir ${OUTPUT_DIR}
    --save_safetensors false
    --load_from_cache_file ${LOAD_FROM_CACHE_FILE}
    --tuner_type lora
    --lora_rank ${LORA_RANK}
    --lora_alpha ${LORA_ALPHA}
    --target_modules ${LORA_TARGETS}
    --torch_dtype bfloat16
    --tensor_model_parallel_size ${TP}
    --expert_tensor_parallel_size ${ETP}
    --pipeline_model_parallel_size ${PP}
    --expert_model_parallel_size ${EP}
    --recompute_granularity full
    --recompute_method uniform
    --recompute_num_layers 1
    --context_parallel_size ${CP}
    --sequence_parallel true
    --attention_backend unfused
    --add_non_thinking_prefix true
    --loss_scale ignore_empty_think
    --moe_permute_fusion true
    --moe_grouped_gemm true
    --moe_shared_expert_overlap false
    --moe_aux_loss_coeff 1e-6
    --micro_batch_size ${MICRO_BATCH}
    --global_batch_size ${GLOBAL_BATCH}
    --finetune true
    --cross_entropy_loss_fusion true
    --lr 6e-5
    --lr_warmup_fraction 0.05
    --min_lr 1e-6
    --save_strategy epoch
    --max_length ${SEQ_LEN}
    --train_iters ${TRAIN_ITERS}
    --no_save_optim true
    --no_save_rng true
    --dataset_num_proc 4
    --dataloader_num_workers ${DATALOADER_NUM_WORKERS}
    --dataloader_prefetch_factor ${DATALOADER_PREFETCH_FACTOR}
    --dataloader_persistent_workers true
    --dataloader_pin_memory true
    --model_author megatron-swift-qwen35-122b
    --model_name swift-robot
    --logging_steps 1
    --eval_iters 0
    --report_to tensorboard
"

# ---- 不加载预训练权重(随机初始化)----
# ms-swift 的 SFT 路径无条件调 bridge.load_weights(),没有 CLI 开关:这里用等价的 torchrun
# 起小入口把它换成空实现,并补 --perform_initialization true(否则参数是未初始化内存→NaN)。
# loss 会从 ln(vocab_size)≈12.4 起步,没有收敛含义;恢复加载权重就换回 `megatron sft`。
cat > "${OUTPUT_DIR}/_no_load_weights.py" <<'PY'
from swift.megatron import megatron_sft_main
from mcore_bridge.bridge.gpt_bridge import GPTBridge

GPTBridge.load_weights = lambda self, models, hf_dir, *a, **k: print(f'[no-weight-init] skip weights: {hf_dir}', flush=True)
if __name__ == '__main__':  # 必须守卫:dataloader 的 spawn worker 会重跑本文件
    megatron_sft_main()
PY
python3 -m torch.distributed.run --nproc_per_node "${NPROC_PER_NODE}" --master_port "${MASTER_PORT}" \
    --nnodes "${NNODES}" --node_rank "${NODE_RANK}" --master_addr "${MASTER_ADDR}" \
    "${OUTPUT_DIR}/_no_load_weights.py" ${megatron_args} --perform_initialization true "$@" \
    2>&1 | tee "${OUTPUT_DIR}/train.log.node${NODE_RANK}"

# ---- 训练后:落一份收敛指标摘要(仅 rank0 节点) ----
if [ "${NODE_RANK}" = "0" ]; then
    LOGGING=$(ls -t "${OUTPUT_DIR}"/*/logging.jsonl 2>/dev/null | head -1)
    if [ -n "${LOGGING}" ]; then
        echo ""
        echo "==================== 训练日志摘要 ===================="
        echo "logging: ${LOGGING}($(wc -l < "${LOGGING}") 条记录)"
        # 最后一行常常是 checkpoint 元信息,这里只取最后一条带 loss 的训练记录。
        python3 - "${LOGGING}" <<'PY'
import json
import sys

last = None
with open(sys.argv[1], encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if 'loss' in record:
            last = record
keys = ('iteration', 'loss', 'grad_norm', 'learning_rate',
        'load_balancing_loss', 'memory(GiB)', 'train_speed(s/it)')
print(json.dumps({k: last[k] for k in keys if k in last}, ensure_ascii=False) if last else '(没有 loss 记录)')
PY
        # 原件的 MFU 后处理用 H100 峰值 148 TFLOPS 调 mfu.py;MUSA 峰值不能照抄,
        # 且本目录没有 mfu.py。只有在显式给出峰值并放入 mfu.py 时才计算 MFU。
        if [ -n "${PEAK_TFLOPS:-}" ] && [ -f "${SCRIPT_DIR}/mfu.py" ]; then
            python3 "${SCRIPT_DIR}/mfu.py" \
                --logging "${LOGGING}" \
                --model "${MODEL}" \
                --peak-tflops "${PEAK_TFLOPS}" \
                --world-size ${WORLD_SIZE} \
                --warmup 3 \
                --gc
        else
            echo "[mfu] 跳过:需 PEAK_TFLOPS=<本机 bf16 峰值> 且 ${SCRIPT_DIR}/mfu.py 存在"
        fi
    else
        echo "!! 未找到 logging.jsonl,跳过指标摘要"
    fi
fi
