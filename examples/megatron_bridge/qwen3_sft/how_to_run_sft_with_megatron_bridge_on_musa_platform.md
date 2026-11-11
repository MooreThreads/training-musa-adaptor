# 在 MUSA 平台上使用 Megatron Bridge 进行 SFT (以 Qwen3-30B-A3B 为例)

[示例入口](README.md)

镜像已安装包含 Bridge v0.6.2 monkey patch 的新版 `training_musa_adaptor`。
以下命令在仓库之外的工作目录执行，模型、数据和输出均保存在工作目录或指定路径。

## 环境准备

1. 启动容器环境
   ```bash
   docker run -it -d --ipc host --net host --shm-size 100g --privileged -v /ipfs/:/ipfs -v /data:/data --name <container_name> <image> bash
   docker exec -it <container_name> bash
   export EXAMPLE_DIR=/path/to/training-musa-adaptor/examples/megatron_bridge/qwen3_sft
   export WORKSPACE_ROOT=/path/to/workspace
   mkdir -p "$WORKSPACE_ROOT"
   cd "$WORKSPACE_ROOT"
   ```

2. 准备原始 Megatron-Bridge v0.6.2 源码并安装
   ```bash
   git clone -b v0.6.2 https://github.com/NVIDIA-NeMo/Megatron-Bridge.git
   python3 -m pip install --no-deps --no-build-isolation -e ./Megatron-Bridge
   python3 -c 'from importlib.metadata import version; print("Bridge:", version("megatron-bridge")); print("adaptor:", version("training-musa-adaptor"))'
   ```

3. 若镜像仍缺少数据处理依赖，补齐后再下载和清洗数据：
   ```bash
   python3 -m pip install --no-cache-dir --no-deps -i https://mirrors.aliyun.com/pypi/simple/ \
       pyarrow==21.0.0 datasets==4.8.5 \
       multi-storage-client==1.1.0 webdataset==1.0.2 braceexpand==0.1.7 s3fs==2026.9.0 \
       defusedxml==0.7.1 xattr==1.3.0 pulp==3.3.2
   ```
   以上为当前环境的依赖补齐记录；已具备这些依赖的镜像可跳过此步。

4. 下载数据 allenai/tulu-3-sft-mixture ：
   ```bash
   modelscope download --dataset allenai/tulu-3-sft-mixture --local_dir data/tulu3-sft-mixture
   ```

5. 下载模型 Qwen3-30B-A3B ：
   ```bash
   modelscope download Qwen/Qwen3-30B-A3B --local_dir /ipfs/models/Qwen3-30B-A3B
   ```

6. 数据清洗：

   tulu-3 原始数据有三类问题行，会直接导致训练失败或无效监督，必须先清洗
   （脚本读原始数据，输出到独立目录）：

   - `<image>/<video>/<audio>` 占位符：让 Bridge 误判为多模态，整份数据走 VLM collator 后报
     `No VLM collate function is registered for processor type 'Qwen2Tokenizer'`；
   - 超 `seq_length` 截断后 assistant mask 无法构建（多轮对话截断丢轮），报
     `AssistantMaskBoundaryConfig did not match any loss-contributing spans`；
   - 截断后 0 个监督 token 的行（`--drop-all-masked` 时删除，可选）。

   ```bash
   # 完整清洗（多模态 + 截断失败 + 全掩码）
   NVTE_FRAMEWORK=musa PYTHONPATH=./Megatron-Bridge/src:/home/Megatron-LM \
   python3 "$EXAMPLE_DIR/clean_tulu3_dataset.py" \
       --src data/tulu3-sft-mixture --dst data/tulu3-sft-mixture-clean \
       --tokenizer /ipfs/models/Qwen3-30B-A3B --seq-length 4096 --workers 16 --drop-all-masked
   ```

## SFT 启动

### 1. 单机启动

```bash
cd "$WORKSPACE_ROOT"
bash "$EXAMPLE_DIR/run_sft_multinodes.sh"
```

脚本默认值：`NNODES=1`、`NPROC_PER_NODE=8`、`CONFIG_FILE=$EXAMPLE_DIR/conf/qwen3_30b_a3b_sft_adam.yaml`、
`DATA_PATH=data/tulu3-sft-mixture-clean`、`MODEL_PATH=/ipfs/models/Qwen3-30B-A3B`、
`OUTPUT_DIR=$WORKSPACE_ROOT/outputs/megatron_bridge_sft`。

脚本在 musa 分支设置以下环境变量：

| 环境变量 | 作用 |
|---|---|
| `NVTE_FRAMEWORK=musa` | TransformerEngine 走 MUSA 后端 |
| `TRAINING_MUSA_ADAPTOR_DISABLE=megatron.moe.permutation.unfused-musa` | 关闭 adaptor 里过期的 MoE permute 补丁，否则 MoE 前向报 `permute() got an unexpected keyword argument 'tokens_per_expert'`（见[历史问题记录](training_musa_adaptor_moe_permute_issue.md)） |
| `USE_DEEPEP_ACE=1` / `SYNC_DEEPEP_A2AV=1` | musa_titan 的 DeepEP ACE 通信路径 |

换配置：

```bash
CONFIG_FILE="$EXAMPLE_DIR/conf/qwen3_30b_a3b_sft_muon.yaml" \
OUTPUT_DIR=outputs/qwen3_muon_run1 bash "$EXAMPLE_DIR/run_sft_multinodes.sh"
```

首次运行选择尚无 checkpoint 的输出目录，避免自动加载默认目录中的 Adam checkpoint。

### 2. 多机启动

作业系统提供 `WORLD_SIZE` / `RANK` 时脚本自动作为 `NNODES` / `NODE_RANK`；否则显式指定。
多机必须提供 `MASTER_ADDR`，各节点共享模型/数据/输出目录：

```bash
# 每个节点执行（NODE_RANK 分别为 0,1,...）
NNODES=2 NODE_RANK=0 MASTER_ADDR=<ip> bash "$EXAMPLE_DIR/run_sft_multinodes.sh"
NNODES=2 NODE_RANK=1 MASTER_ADDR=<ip> bash "$EXAMPLE_DIR/run_sft_multinodes.sh"
```

### 3. 常用环境变量覆盖

| 变量 | 默认 | 说明 |
|---|---|---|
| `WORKSPACE_ROOT` | 当前工作目录 | Bridge、数据和输出的默认根目录；兼容原 `REPO_ROOT` 覆盖 |
| `MEGATRON_HOME` / `BRIDGE_HOME` | `/home/Megatron-LM` / `$WORKSPACE_ROOT/Megatron-Bridge` | 已匹配的 Core 与原始 Bridge v0.6.2 源码 |
| `DATA_PATH` | `$WORKSPACE_ROOT/data/tulu3-sft-mixture-clean` | 数据目录（须含 `data/train-*.parquet`） |
| `MODEL_PATH` / `INIT_CKPT` | `/ipfs/models/Qwen3-30B-A3B` | HF 模型目录或 Megatron ckpt |
| `CONFIG_FILE` | `$EXAMPLE_DIR/conf/qwen3_30b_a3b_sft_adam.yaml` | 训练配置 |
| `OUTPUT_DIR` | `$WORKSPACE_ROOT/outputs/megatron_bridge_sft` | 日志/TensorBoard/ckpt 根目录 |
| `CKPT_DIR` | `$OUTPUT_DIR/checkpoints` | checkpoint 目录 |
| `DRY_RUN` | 0 | 1 = 仅合并并打印配置，不执行训练 |
| `EXTRA_ARGS` | 无 | 空格分隔的配置覆盖，例如 `train.train_iters=10` |
| `NPROC_PER_NODE` / `NNODES` / `NODE_RANK` / `MASTER_ADDR` / `MASTER_PORT` | 8 / 1 / 0 / 127.0.0.1 / 29571 | 启动拓扑 |
| `RESUME_STEP` | 无 | 指定恢复 step，仅在 `CKPT_DIR` 存在 tracker 文件时生效 |

### 4. 断点续训

`CKPT_DIR` 里已有 `latest_checkpointed_iteration.txt` 时脚本自动追加
`checkpoint.load / load_optim / load_rng` 从最后一个 checkpoint 继续。

```bash
RESUME_STEP=10 CKPT_DIR=/path/to/checkpoints bash "$EXAMPLE_DIR/run_sft_multinodes.sh"
```

### 5. 输出

```
outputs/megatron_bridge_sft/
  logs/<时间戳>/run-node<rank>.log    # 每节点日志；同名文件已存在时拒绝覆盖并退出
  tf_logs/<时间戳>/                    # TensorBoard（仅全局 last rank 写）
  checkpoints/iter_XXXXXXX/            # torch_dist 原生 checkpoint
```
