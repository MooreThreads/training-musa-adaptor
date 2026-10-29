#!/bin/bash
# =============================================================================
# Qwen3.5-9B 全参 SFT (LLM only) baseline —— 本机 PPU 单卡(world_size=1) 适配版
#   源自 qwen3.5_9b_baseline.sh，改动：
#     - 路径改本机；world_size=1 (单卡)
#     - 跳过 pip 安装(保持当前 transformers 5.5.4 + fla 0.5.0 环境，不降级)
#     - 视频后端 decord -> torchcodec(本机已装)
#     - 加 --gradient_checkpointing true(9B 全参单卡不开必 OOM)
#     - 数据集对齐到已改写的 benchmark_dataset.jsonl
#     - 加 --max_steps 做有界 OOM/吞吐检查(原脚本 10 epoch)
#   仍是 stock baseline：不挂 VLX 模板/插件，attn_impl sdpa，truncation_strategy delete
# =============================================================================
set -e

# ---- 视频/分辨率 caps(qwen_vl_utils 口径) + 运行环境 ----
environment_args=(
    "TORCH_GROUPED_MM_DISABLE=1"
    "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
    "NCCL_CONNECT_TIMEOUT=180000"
    "MAX_PIXELS=501760"
    "VIDEO_MAX_TOKEN_NUM=134"
    "FPS=1"
    "FPS_MAX_FRAMES=64"
    "FORCE_QWENVL_VIDEO_READER=torchcodec"
)
for env in "${environment_args[@]}"; do
    export ${env}
done

# ---- 分布式：单卡 world_size=1 ----
# 锁死单卡：否则 torch 看到 2 张 PPU、world_size=1 不匹配 → swift 用 device_map='auto'
# 把模型摊到两张卡 → accelerate 拒绝训练(ValueError) 且两卡都占显存。
export CUDA_VISIBLE_DEVICES=0
export PPU_VISIBLE_DEVICES=0
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=$(shuf -n 1 -i 20000-65000)
export NNODES=1
export NODE_RANK=0
export NPROC_PER_NODE=1
export WORLD_SIZE=1

# ---- 路径(本机) ----
# MODEL_PATH=/mnt/data/nas/peng/ckpt/Qwen3.5-9B
# TRAIN_DATA=/mnt/data/nas/peng/benchmark_data/benchmark_dataset.jsonl
# VAL_DATA=/mnt/data/nas/peng/benchmark_data/benchmark_dataset.jsonl
# OUTPUT_DIR=/mnt/data/nas/peng/baseline_out/qwen3.5_9b_$(date +%Y%m%d_%H%M%S)

# TRAIN_DATA=/mnt/workspace/Model/lmms-lab/NExTQA/OE/train-00000-of-00001.jsonl
# VAL_DATA=/mnt/workspace/Model/lmms-lab/NExTQA/OE/train-00000-of-00001.jsonl
# TRAIN_DATA=/mnt/workspace/Model/NeXTVideo/train.jsonl
# VAL_DATA=/mnt/workspace/Model/NeXTVideo/train.jsonl

BASH_FILENAME=$(basename "$0" .sh)
MODEL_PATH=/mnt/data/vsai-tk-det/songpeng.yan/Qwen/Qwen3.5-9B
VAL_DATA=/mnt/data/vsai-tk-det/songpeng.yan/Benchmark_Dataset/benchmark_dataset.jsonl
TRAIN_DATA=/mnt/data/vsai-tk-det/songpeng.yan/Benchmark_Dataset/benchmark_dataset.jsonl
OUTPUT_DIR=/mnt/workspace/my_efs_root/final_new_gpu_test/mlops_training_platform/sft/benchmark_output/output_${BASH_FILENAME}_$(date +%Y%m%d_%H%M%S)
mkdir -p ${OUTPUT_DIR}

# ---- 模型参数(全参训练 LLM；ViT/aligner 冻结) ----
model_args="
    --model ${MODEL_PATH}
    --torch_dtype bfloat16
    --tuner_type full
    --freeze_llm false
    --freeze_vit true
    --freeze_aligner true
    --attn_impl sdpa
"

# ---- 训练参数 ----
#   单卡：bsz = 1 × 1 × 2(ga) = 2
#   加 --gradient_checkpointing true 防 OOM；--max_steps 30 做有界检查(原 10 epoch)0.5
training_args="
    --max_steps ${MAX_STEPS:-1000}
    --per_device_train_batch_size 1
    --gradient_accumulation_steps 2
    --learning_rate 1e-5
    --warmup_ratio 0.05
    --max_length 16384
    --truncation_strategy delete
    --gradient_checkpointing true
    --logging_steps 1
    --logging_nan_inf_filter false
    --eval_strategy no
    --save_strategy no
    --report_to none
"

other_args="
    --dataset ${TRAIN_DATA}
    --dataset_num_proc 4
    --load_from_cache_file false
    --output_dir ${OUTPUT_DIR}
"

echo "==================== Qwen3.5-9B baseline (PPU, world_size=1) ===================="
echo "Model:      ${MODEL_PATH}"
echo "Train:      ${TRAIN_DATA}"
echo "Output dir: ${OUTPUT_DIR}"
echo "caps: MAX_PIXELS=${MAX_PIXELS} VIDEO_MAX_TOKEN_NUM=${VIDEO_MAX_TOKEN_NUM} FPS=${FPS} FPS_MAX_FRAMES=${FPS_MAX_FRAMES}"

NPROC_PER_NODE=${NPROC_PER_NODE} \
NNODES=${NNODES} \
NODE_RANK=${NODE_RANK} \
MASTER_ADDR=${MASTER_ADDR} \
MASTER_PORT=${MASTER_PORT} \
swift sft \
    ${model_args}    \
    ${training_args} \
    ${other_args} 2>&1 | tee ${OUTPUT_DIR}/train.${NODE_RANK}.log
