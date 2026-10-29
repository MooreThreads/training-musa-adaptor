#!/bin/bash
set -e
set -o pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_CONNECT_TIMEOUT=180000
unset NCCL_DEBUG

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
NPROC_PER_NODE=4
export NPROC_PER_NODE
# 覆盖 WORLD_SIZE 为进程总数(NNODES * NPROC_PER_NODE),供下游脚本使用
# export WORLD_SIZE=$((NNODES * NPROC_PER_NODE))
export WORLD_SIZE=$((NNODES * NPROC_PER_NODE))

# ==================== 并行策略 ====================
# 约束:TP * PP * CP * (DP) == WORLD_SIZE;EP 需能整除 (WORLD_SIZE / (TP*PP*CP))
TP=${TP:-1}          # tensor model parallel
PP=${PP:-1}          # pipeline model parallel
CP=${CP:-1}          # context parallel
EP=${EP:-4}          # expert model parallel (MoE)
ETP=${ETP:-1}        # expert tensor parallel

# ==================== 训练超参 ====================
TRAIN_ITERS=${TRAIN_ITERS:-100}
GLOBAL_BATCH=${GLOBAL_BATCH:-64}
MICRO_BATCH=${MICRO_BATCH:-1}
SEQ_LEN=${SEQ_LEN:-4096}

# 视频/分辨率 caps(与 35B benchmark 对齐)
export MAX_PIXELS=501760
export VIDEO_MAX_TOKEN_NUM=134
export FPS_MAX_FRAMES=64
export FPS=1

# --- TransformerEngine cublasLt fix (见 qwen3.5_397b_baseline_megatron.sh) ---
# torch 2.9+cu130 把 nvidia-cublas 钉在 13.0.0.19(缺 cublasLtGroupedMatrixLayoutInit_internal),
# 用 /opt 里的 cublas 13.5 强制预加载,保证 TE 能起来。
# export LD_PRELOAD=/opt/cublas-13.5/lib/libcublasLt.so.13:/opt/cublas-13.5/lib/libcublas.so.13${LD_PRELOAD:+:$LD_PRELOAD}


# MODEL=/mnt/data/oss_2/Qwen/Qwen3.5-30B-A3B
# TRAIN_DATA=/mnt/data/cpfs/songpeng.yan/Benchmark_Dataset/benchmark_dataset.jsonl
# VAL_DATA=/mnt/data/cpfs/songpeng.yan/Benchmark_Dataset/benchmark_dataset.jsonl
# OUTPUT_DIR=/mnt/data/nas/h20test/mlops_training_platform/sft/benchmark_scripts/02_dense_sft/baseline_out/qwen3.5_30b_$(date +%Y%m%d_%H%M%S)
# mkdir -p ${OUTPUT_DIR}


BASH_FILENAME=$(basename "$0" .sh)
# MODEL=/mnt/workspace/Model/Qwen/Qwen3.5-35B-A3B
# VAL_DATA=/mnt/workspace/Model/NeXTVideo/v0721.jsonl
# TRAIN_DATA=/mnt/workspace/Model/NeXTVideo/v0721.jsonl
MODEL=/mnt/data/vsai-tk-det/songpeng.yan/Qwen/Qwen3.5-35B-A3B
VAL_DATA=/mnt/data/vsai-tk-det/songpeng.yan/Benchmark_Dataset/benchmark_dataset.jsonl
TRAIN_DATA=/mnt/data/vsai-tk-det/songpeng.yan/Benchmark_Dataset/benchmark_dataset.jsonl
OUTPUT_DIR=/mnt/workspace/my_efs_root/final_new_gpu_test/mlops_training_platform/sft/benchmark_output/output_${BASH_FILENAME}_$(date +%Y%m%d_%H%M%S)
mkdir -p ${OUTPUT_DIR}

echo "==================== Qwen3.5-35B-A3B Megatron SFT (多机) ===================="
echo "Model:        ${MODEL}"
echo "Output:       ${OUTPUT_DIR}"
echo "Master:       ${MASTER_ADDR}:${MASTER_PORT}"
echo "Nodes:        nnodes=${NNODES}  node_rank=${NODE_RANK}  nproc_per_node=${NPROC_PER_NODE}"
echo "Parallel:     TP=${TP} PP=${PP} CP=${CP} EP=${EP} ETP=${ETP} | world=${WORLD_SIZE}"
echo "Batch:        global=${GLOBAL_BATCH} micro=${MICRO_BATCH} seq_len=${SEQ_LEN} iters=${TRAIN_ITERS}"

# 落盘元信息(供后续解析),仅在 rank0 节点写入
if [ "${NODE_RANK}" = "0" ]; then
cat > "${OUTPUT_DIR}/bench_meta.json" <<EOF
{
  "hw": "h100", "mode": "lora-megatron", "device_tflops": 1100,
  "model": "${MODEL}",
  "nnodes": ${NNODES}, "nproc_per_node": ${NPROC_PER_NODE},
  "world": ${WORLD_SIZE}, "tp": ${TP}, "pp": ${PP}, "cp": ${CP}, "ep": ${EP}, "etp": ${ETP},
  "micro_batch": ${MICRO_BATCH}, "global_batch": ${GLOBAL_BATCH},
  "seq_len": ${SEQ_LEN}, "train_iters": ${TRAIN_ITERS},
  "dataset": "${TRAIN_DATA}"
}
EOF
fi

megatron sft \
    --model "${MODEL}" \
    --dataset "${TRAIN_DATA}" \
    --output_dir "${OUTPUT_DIR}" \
    --load_from_cache_file false \
    --tuner_type full \
    --freeze_llm true \
    --freeze_vit false \
    --freeze_aligner true \
    --torch_dtype bfloat16 \
    --attention_backend unfused \
    --tensor_model_parallel_size ${TP} \
    --expert_tensor_parallel_size ${ETP} \
    --pipeline_model_parallel_size ${PP} \
    --expert_model_parallel_size ${EP} \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --context_parallel_size ${CP} \
    --sequence_parallel true \
    --add_non_thinking_prefix true \
    --loss_scale ignore_empty_think \
    --moe_permute_fusion true \
    --moe_grouped_gemm true \
    --moe_shared_expert_overlap false \
    --moe_aux_loss_coeff 1e-6 \
    --micro_batch_size ${MICRO_BATCH} \
    --global_batch_size ${GLOBAL_BATCH} \
    --finetune true \
    --cross_entropy_loss_fusion true \
    --lr 6e-5 \
    --lr_warmup_fraction 0.05 \
    --min_lr 1e-6 \
    --train_iters ${TRAIN_ITERS} \
    --max_length ${SEQ_LEN} \
    --packing true \
    --logging_steps 1 \
    --no_save_optim true \
    --no_save_rng true \
    --dataset_num_proc 4 2>&1 | tee "${OUTPUT_DIR}/train.log.node${NODE_RANK}"
