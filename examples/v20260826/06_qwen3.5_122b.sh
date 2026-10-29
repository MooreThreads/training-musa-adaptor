#!/bin/bash
set -x
set -e
set -o pipefail

# 记录脚本自身目录(必须在 cd 之前:BASH_SOURCE 可能是相对路径,cd 后就找不到了)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---- 视频/分辨率 caps(qwen_vl_utils 口径) + 运行环境 ----
export PYTORCH_ALLOC_CONF=expandable_segments:True
export NCCL_CONNECT_TIMEOUT=180000
export MAX_PIXELS=501760
export VIDEO_MAX_TOKEN_NUM=134
export FPS=1
export FPS_MAX_FRAMES=64
# 吞吐/MFU 基准:head_dim=256 在 cuDNN fused-attn 反向会出 NaN grad,这里关掉
# NaN 检查让它跑满,数值不影响计时/FLOPs(仅用于测速,非真实训练)
export SWIFT_CHECK_NAN_IN_GRAD=0
# --- 调试开关(默认关,排查时再打开)----
# export CUDA_LAUNCH_BLOCKING=1        # 让 CUDA 同步,traceback 定位到真炸点(慢)
# export NCCL_DEBUG=INFO               # NCCL 完整日志
unset NCCL_DEBUG
# export NCCL_DEBUG_SUBSYS=INIT,GRAPH,ENV
export TORCH_NCCL_BLOCKING_WAIT=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# TE 内建 NVTETensor 池上限(默认 ~20321,LoRA 贴到所有 MoE expert 时会爆)
# 若你的 TE 版本支持这个 env,能临时抬上限;不认则无副作用
export NVTE_MAX_NUM_TENSORS=200000
# 不要设 NVTE_FUSED_ATTN / NVTE_FLASH_ATTN / NVTE_UNFUSED_ATTN,
# Megatron 会校验其与 --attention-backend 一致,冲突会 assert 挂掉。
# 后端切换统一走下方 megatron_args 里的 --attention_backend。
unset NVTE_FUSED_ATTN NVTE_FLASH_ATTN NVTE_UNFUSED_ATTN
# TE 2.17 在 Hopper 上会主动禁用 FlashAttention、强制走 cuDNN fused-attn(性能偏好),
# 但 cuDNN 9.10.2 + TE 2.17 的 fused_attn 反向有 RESHAPE_MODE BAD_PARAM bug。
# 显式 NVTE_FUSED_ATTN=0 关闭 fused,配合 --attention_backend flash 走 flash-attn。
export NVTE_FUSED_ATTN=0
# 需要排查 TE 后端选择时打开(会输出每个后端为什么被禁用的原因)
# export NVTE_DEBUG=1
# export NVTE_DEBUG_LEVEL=2

# ---- cuBLAS 路径修复 ----
# TE 2.16(从源码编译的 transformer_engine_torch)依赖带 grouped-gemm 符号
# (cublasLtGroupedMatrixLayoutInit_internal)的 cublasLt(>=13.2);系统工具链
# /usr/local/cuda 自带的 13.1.0.3 没有该符号,会在 import 时报 undefined symbol。
# 这里把 pip nvidia-cublas(>=13.2)的 lib 目录前置到 LD_LIBRARY_PATH,让 torch/TE
# 都加载它。带探测:只有该目录存在才生效,其它机器(预编译 wheel 栈)无副作用。
_CUBLAS_DIR=$(python3 -c "import os,glob,nvidia; h=[g for b in nvidia.__path__ for g in glob.glob(os.path.join(b,'*','lib','libcublasLt.so.13'))]; print(os.path.dirname(h[0]) if h else '')" 2>/dev/null)
if [ -n "${_CUBLAS_DIR}" ] && [ -d "${_CUBLAS_DIR}" ]; then
    export LD_LIBRARY_PATH="${_CUBLAS_DIR}:${LD_LIBRARY_PATH:-}"
    echo "[env] prepend cuBLAS lib to LD_LIBRARY_PATH: ${_CUBLAS_DIR}"
fi

# ==================== 多机分布式配置(DLC) ====================
# DLC 会自动注入 MASTER_ADDR / MASTER_PORT / WORLD_SIZE / RANK
# 其中 WORLD_SIZE = 节点数,RANK = 当前节点在集群中的编号
# 这里将其映射为 torchrun/megatron 期望的 NNODES / NODE_RANK
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export MASTER_PORT=${MASTER_PORT:-$(shuf -n 1 -i 20000-65000)}
export NNODES=${WORLD_SIZE:-1}
export NODE_RANK=${RANK:-0}
# 自动检测本节点 GPU 数;检测不到时兜底为 8
if [ -z "${NPROC_PER_NODE:-}" ]; then
    NPROC_PER_NODE=$(nvidia-smi -L 2>/dev/null | wc -l)
    [ "${NPROC_PER_NODE}" -gt 0 ] 2>/dev/null || NPROC_PER_NODE=8
fi
export NPROC_PER_NODE
# 覆盖 WORLD_SIZE 为进程总数(NNODES * NPROC_PER_NODE),供下游脚本使用
export WORLD_SIZE=$((NNODES * NPROC_PER_NODE))

CP=${CP:-1}          # context parallel
# ==================== 并行策略 ====================
# 约束:TP * PP * CP * (DP) == WORLD_SIZE;EP 需能整除 (WORLD_SIZE / (TP*PP*CP))
TP=${TP:-1}          # tensor model parallel
ETP=${ETP:-1}        # expert tensor parallel
PP=${PP:-2}          # pipeline model parallel
EP=${EP:-4}          # expert model parallel (MoE)


# export TP=1
# export ETP=1
# export PP=2
# export EP=4


# ==================== 训练超参 ====================
TRAIN_ITERS=${TRAIN_ITERS:-${MAX_STEPS:-30}}
GLOBAL_BATCH=${GLOBAL_BATCH:-64}
MICRO_BATCH=${MICRO_BATCH:-1}
SEQ_LEN=${SEQ_LEN:-8192}

# ==================== LoRA ====================
LORA_RANK=${LORA_RANK:-8}
LORA_ALPHA=${LORA_ALPHA:-32}
# LoRA 目标模块:默认贴到所有 linear 会让 param tensor 数超过 TE 硬上限(~20321)。
# 注意:磁盘上 safetensors 是 HF 命名(q_proj/k_proj/...),但 ms-swift 加载后
# 走 Megatron-Core 结构,attention 用融合的 linear_qkv + linear_proj。
# LoRA target 要写运行时的 module 名,不是磁盘上的权重名。
LORA_TARGETS=${LORA_TARGETS:-"linear_qkv linear_proj"}

# ---- 路径(本机) ----
# SWIFT_DIR=/mnt/data/nas/h20test/mlops_training_platform/sft/ms-swift-4.2.0
# cd ${SWIFT_DIR}

# MODEL_PATH=/mnt/data/oss_2/Qwen/Qwen3.5-122B-A10B
# TRAIN_DATA=/mnt/data/cpfs/songpeng.yan/Benchmark_Dataset/benchmark_dataset.jsonl
# VAL_DATA=/mnt/data/cpfs/songpeng.yan/Benchmark_Dataset/benchmark_dataset.jsonl
# OUTPUT_DIR=/mnt/data/nas/h20test/mlops_training_platform/sft/benchmark_scripts/02_dense_sft/baseline_out/qwen3.5_122b_$(date +%Y%m%d_%H%M%S)
# mkdir -p ${OUTPUT_DIR}

BASH_FILENAME=$(basename "$0" .sh)
MODEL_PATH=/mnt/data/vsai-tk-det/songpeng.yan/Qwen/Qwen3.5-122B-A10B
VAL_DATA=/mnt/data/vsai-tk-det/songpeng.yan/Benchmark_Dataset/benchmark_dataset.jsonl
TRAIN_DATA=/mnt/data/vsai-tk-det/songpeng.yan/Benchmark_Dataset/benchmark_dataset.jsonl
OUTPUT_DIR=/mnt/workspace/my_efs_root/final_new_gpu_test/mlops_training_platform/sft/benchmark_output/output_${BASH_FILENAME}_$(date +%Y%m%d_%H%M%S)
mkdir -p ${OUTPUT_DIR}
# 仅在 rank0 节点拷贝启动脚本
[ "${NODE_RANK}" = "0" ] && cp "${SCRIPT_DIR}/${BASH_FILENAME}.sh" "${OUTPUT_DIR}/run.sh" 2>/dev/null || true

echo "==================== Qwen3.5-122B-A10B Megatron LoRA (多机) ===================="
echo "Model:        ${MODEL_PATH}"
echo "Train:        ${TRAIN_DATA}"
echo "Output:       ${OUTPUT_DIR}"
echo "Master:       ${MASTER_ADDR}:${MASTER_PORT}"
echo "Nodes:        nnodes=${NNODES}  node_rank=${NODE_RANK}  nproc_per_node=${NPROC_PER_NODE}"
echo "Parallel:     TP=${TP} PP=${PP} CP=${CP} EP=${EP} ETP=${ETP} | world=${WORLD_SIZE}"
echo "Batch:        global=${GLOBAL_BATCH} micro=${MICRO_BATCH} seq_len=${SEQ_LEN} iters=${TRAIN_ITERS}"
echo "LoRA:         rank=${LORA_RANK} alpha=${LORA_ALPHA}"
echo "caps:         MAX_PIXELS=${MAX_PIXELS} VIDEO_MAX_TOKEN_NUM=${VIDEO_MAX_TOKEN_NUM} FPS=${FPS} FPS_MAX_FRAMES=${FPS_MAX_FRAMES}"

# ---- 训练参数 ----
megatron_args="
    --model ${MODEL_PATH}
    --dataset ${TRAIN_DATA}
    --output_dir ${OUTPUT_DIR}
    --save_safetensors false
    --load_from_cache_file false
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
    --attention_backend flash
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
    --model_author megatron-swift-qwen35-122b
    --model_name swift-robot
    --logging_steps 1
    --eval_iters 0
    --report_to tensorboard
"

NPROC_PER_NODE=${NPROC_PER_NODE} \
NNODES=${NNODES} \
NODE_RANK=${NODE_RANK} \
MASTER_ADDR=${MASTER_ADDR} \
MASTER_PORT=${MASTER_PORT} \
megatron sft \
    ${megatron_args} 2>&1 | tee "${OUTPUT_DIR}/train.log.node${NODE_RANK}"

# ---- 训练后:用真实 token 数计算正确 MFU(仅 rank0 节点)----
if [ "${NODE_RANK}" = "0" ]; then
    BENCH_DIR="${SCRIPT_DIR}"
    LOGGING=$(ls -t ${OUTPUT_DIR}/*/logging.jsonl 2>/dev/null | head -1)
    if [ -n "${LOGGING}" ]; then
        echo ""
        echo "==================== 正确 MFU(真实长度,非 max_length) ===================="
        python3 "${BENCH_DIR}/mfu.py" \
            --logging "${LOGGING}" \
            --model "${MODEL_PATH}" \
            --peak-tflops 148 \
            --world-size ${WORLD_SIZE} \
            --warmup 3 \
            --gc
    else
        echo "!! 未找到 logging.jsonl,跳过 MFU 计算"
    fi
fi
