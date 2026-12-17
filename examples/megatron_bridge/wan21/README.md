# Wan2.1-14B 训练示例

[项目首页](../../../README.md) · [兼容性](../../../docs/compatibility.md) · [逐 ID 台账](../../../docs/PATCH_LEDGER.md) · [500 步精度对齐与 SOP](ACCURACY.md)

本示例使用 `training-musa-adaptor` 与 Megatron-Bridge（`wan_14b_pretrain_config()` + `WanForwardStep(mode="pretrain")`）在单机 8 × MTT S5000 上运行随机初始化的 **Wan2.1-14B**（40 层、40 头、hidden size 5120、FFN 13824、cross-attention 5120）预训练。示例读取已预处理的视频 latent 与 T5 text embedding，同时支持官方 **TP2 / CP4 / SP** 与 **MFSDPv2（TP1 / CP4 / DP2）** 两种并行形态。

| 文件 | 职责 |
|---|---|
| [pretrain_wan21.py](pretrain_wan21.py) | 显式安装适配器，通过 Bridge 公开 API 构造模型、数据与 TP/CP/MFSDPv2 配置 |
| [run_wan21_14b_bridge.sh](run_wan21_14b_bridge.sh) | 预检数据与依赖，隔离 Core 构建，设置 MUSA/TE 运行环境并启动 8 个 worker |
| [ACCURACY.md](ACCURACY.md) | S5000 与 H20 的 500 步跨平台精度对齐（TP2/CP4 与 MFSDPv2）、配对数据与复现 SOP |
| [accuracy/align_mfsdp.py](accuracy/align_mfsdp.py) | MFSDPv2 确定性精度对齐单文件工具（语料准备、无权重传输对齐运行与误差核验） |

## 版本与最新实测

实测环境：单机 8 × MTT S5000（80 GiB/卡，驱动 `5.3.0-server`），Python `3.12.16`，`torch 2.13.0.post1` / `torch_musa 2.13.0.post1+ea6d1ac`，`megatron-core 0.20.1`，`megatron-bridge 0.7.1+e5e4889`，`transformer-engine 2.20.2+14b44a12`，`diffusers 0.43.0`，`megatron-energon 7.4.1`。

8 卡 OpenVid-1M 真实数据（GBS=2、MBS=1、BF16、full/uniform/1 重计算、`NUM_WORKERS=1`、`PACKING_BUFFER_SIZE=8`）10 步验收：

| 模式 | 并行拓扑（8 卡） | 步数 / 退出码 | 首步时间 | 第 6–10 步中位数 | GMI / 已分配峰值（GiB/卡） | 首步 → 第 10 步 loss | NaN / skipped |
|---|---|---:|---:|---:|---:|---|---:|
| 官方 TP / CP / SP | TP2 / PP1 / CP4 / DP1，SP 开 | 10 / 0 | 48.92 s | 28.54 s | 74.26 / 69.06 | 4.991806 → 5.482598 | 0 / 0 |
| MFSDPv2 | TP1 / PP1 / CP4 / DP2，SP 关 | 10 / 0 | 80.41 s | 15.94 s | 75.10 / 68.00 | 4.222921 → 6.181381 | 0 / 0 |

MFSDPv2 下实测 `40/40` 个 `WanLayerWithAdaLN` 在 `dp_cp=8` 上完成 `Shard(dim=0)` 全分片（模型权重、主梯度与优化器主权重均为 `Shard(dim=0)`）。

500 步跨平台精度对齐（8 × S5000 vs 8 × H20，共享随机初始权重与确定性输入重放，详见 [ACCURACY.md](ACCURACY.md)）：
- **TP2 / CP4 / SP**：lm loss MARE **`0.02045%`**、grad norm MARE **`0.11335%`**（H20 双轮重跑噪声底 `0.02263%` / `0.13588%`）
- **MFSDPv2（TP1 / CP4 / DP2）**：lm loss MARE **`0.02788%`**、grad norm MARE **`0.17741%`**（H20 双轮重跑噪声底 `0.02645%` / `0.15529%`）

## 前提

- 使用已预装 `megatron-core 0.20.1`、`megatron-bridge 0.7.1`、`transformer-engine 2.20.2` 与 `training-musa-adaptor` 的 MUSA 镜像。
- 8 张 MTT S5000 卡空闲（可通过 `mthreads-gmi` 确认）。
- 环境中已安装 **`diffusers`**（必需：Bridge 的 `WanModel` 直接导入 `diffusers.models.embeddings.Timesteps`，实测 `0.43.0`）与 **`megatron-energon`**（加载真实 Energon WebDataset 时必需，实测 `7.4.1`）。脚本不自动下载模型/数据，也不安装依赖；如镜像未预装，请先在当前虚拟环境中安装：

```bash
pip install diffusers megatron-energon
```

- 启动脚本与 Python 入口默认设置 `TORCHDYNAMO_DISABLE=1`，不启用 `torch.compile`。

## 数据下载与预处理（OpenVid-1M）

真实训练直接读取 Energon WebDataset 格式的预处理数据（每条样本含视频 latent `.pth`、文本 embedding `.pickle`、元信息 `.json`，以及 `.nv-meta/dataset.yaml` 索引）。以下完整步骤说明如何从网上下载原始数据与编码器权重，并处理成可直接训练的 `DATASET_PATH`（基于 Megatron-Bridge 官方 `examples/models/wan/prepare_dataset/` 工具链；预处理额外需要 `wget`、`unzip`、`pandas`、`webdataset`、`opencv-python-headless`、`ftfy`）。

### 1. 从网上下载 OpenVid-1M 视频分片与标注表

OpenVid-1M 托管在 Hugging Face [`nkp37/OpenVid-1M`](https://huggingface.co/datasets/nkp37/OpenVid-1M)，下载需先申请 Hugging Face Access Token（`HF_TOKEN`）；国内网络可将 `HF_ENDPOINT` 设为 `https://hf-mirror.com`：

```bash
export PROCESSED_DATA_PATH=/path/to/openvid_work
mkdir -p "$PROCESSED_DATA_PATH" && cd "$PROCESSED_DATA_PATH"

export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"  # 国内可改为 https://hf-mirror.com
export HF_TOKEN=<your_hf_token>

# 下载第 1 个视频分片压缩包与对应标注 CSV（可按需追加 part_2、part_3 等）
wget --header="Authorization: Bearer ${HF_TOKEN}" \
    "${HF_ENDPOINT}/datasets/nkp37/OpenVid-1M/resolve/main/OpenVidHD/OpenVidHD_part_1.zip"
wget --header="Authorization: Bearer ${HF_TOKEN}" \
    "${HF_ENDPOINT}/datasets/nkp37/OpenVid-1M/resolve/main/data/train/OpenVidHD.csv"
```

### 2. 下载数据编码所需的 Wan2.1 VAE 与文本编码器权重

本示例训练 DiT 主干时使用随机初始化、不加载预训练 DiT 权重，但预处理原始 `.mp4` 视频与文本时需要 Wan2.1 的 `AutoencoderKLWan`（VAE）与 `UMT5EncoderModel`（文本编码器），可从 Hugging Face 或 ModelScope 下载（`1.3B` 与 `14B` Diffusers 目录中的 VAE / UMT5 相同，下载任一即可）：

```bash
export WAN_ENCODER_MODEL=/path/to/Wan2.1-T2V-1.3B-Diffusers

# 方式 A：Hugging Face（国内可先 export HF_ENDPOINT=https://hf-mirror.com）
huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
    --local-dir "${WAN_ENCODER_MODEL}"

# 方式 B：ModelScope
# modelscope download --model Wan-AI/Wan2.1-T2V-1.3B-Diffusers --local_dir "${WAN_ENCODER_MODEL}"
```

### 3. 解压视频并生成配套 Caption JSON

解压下载的 `.zip`（下面以先解压前 200 条视频为例，可按需调整数量），再用 Bridge 提供的 `openvid1M_preprocess.py` 按 `OpenVidHD.csv` 为每条 `.mp4` 在同目录生成同名 `.json`（含 `video` 与 `caption` 字段；无匹配字幕的视频会自动移到 `videos_without_captions/`）：

```bash
cd "$PROCESSED_DATA_PATH"
unzip -Z1 OpenVidHD_part_1.zip | head -n 200 \
    | xargs -I {} unzip OpenVidHD_part_1.zip "{}" -d OpenVidHD_part_1

export MBRIDGE_PATH=/path/to/Megatron-Bridge
python "${MBRIDGE_PATH}/examples/models/wan/prepare_dataset/openvid1M_preprocess.py" \
    --csv_path "${PROCESSED_DATA_PATH}/OpenVidHD.csv" \
    --video_dir "${PROCESSED_DATA_PATH}/OpenVidHD_part_1"
```

### 4. 编码为视频 Latent / 文本 Embedding 并打包为 WebDataset `.tar`

使用 8 卡运行 `prepare_dataset_wan.py`，将 `.mp4` 与 `.json` 缩放裁剪至 `480 × 832`、分别经 Wan VAE 与 UMT5 编码后写入 WebDataset 分片（`shard-rank00-000000.tar` … `shard-rank07-000000.tar`）：

```bash
export DATASET_SRC="${PROCESSED_DATA_PATH}/OpenVidHD_part_1"
export DATASET_PATH="${PROCESSED_DATA_PATH}/prepared_dataset_wds"

python -m torch.distributed.run --standalone --nproc_per_node=8 \
    "${MBRIDGE_PATH}/examples/models/wan/prepare_dataset/prepare_dataset_wan.py" \
    --video_folder "${DATASET_SRC}" \
    --output_dir "${DATASET_PATH}" \
    --output_format energon \
    --model "${WAN_ENCODER_MODEL}" \
    --mode video \
    --height 480 \
    --width 832 \
    --resize_mode bilinear \
    --center-crop
```

> 注：如果在 MUSA 节点上运行上述编码脚本，可通过 `--device musa` 指定设备（并在脚本前启用 `training_musa_adaptor`），或先在具备 CUDA 的数据预处理机上生成 `.tar` 分片再拷贝到训练机。

### 5. 生成 Energon `.nv-meta/` 索引（训练必需）

`prepare_dataset_wan.py` 只会写出 `.tar` 分片，训练启动器要求数据目录下存在 `.nv-meta/dataset.yaml`（`CrudeWebdataset`）与分片索引，执行以下命令生成并确认目录完整：

```bash
energon prepare "${DATASET_PATH}" \
    --split-ratio 8,1,1 \
    --sample-type CrudeWebdataset \
    --non-interactive

# 确认产物完整（应包含 shard-rank*.tar、*.tar.idx 与 .nv-meta/dataset.yaml、split.yaml、index.sqlite）
ls -la "${DATASET_PATH}" "${DATASET_PATH}/.nv-meta"
```

完成后将 `${DATASET_PATH}` 传给下方启动器的 `DATASET_PATH` 即可开始真实数据训练。若暂不准备真实数据集，也可直接设置 `USE_MOCK=1` 使用内存合成数据进行 14B 全层快速冒烟验证。

## 运行

在仓库根目录设置路径与仓库外的输出目录（始终使用新的 `OUT`，不要覆盖已有 `train.log`）：

```bash
export ADAPTOR=/path/to/training-musa-adaptor
export DATASET_PATH=/path/to/prepared_dataset_wds
export OUT="/tmp/wan21_runs/run_$(date +%Y%m%d_%H%M%S)"
launcher="$ADAPTOR/examples/megatron_bridge/wan21/run_wan21_14b_bridge.sh"

mthreads-gmi

# 官方并行配置（TP2 / PP1 / CP4 / SP，真实数据）
TRAIN_ITERS=20 bash "$launcher"

# MFSDPv2 全分片配置（TP1 / PP1 / CP4 / DP2，真实数据）
MFSDP_V2=1 TRAIN_ITERS=20 bash "$launcher"
```

`worker35020` 示例：

```bash
export ADAPTOR=/home/training-musa-adaptor
export DATASET_PATH=/mnt/his_test/OpenVid-1M-sample/prepared_dataset_wds
export OUT="/data/wan21_runs/demo_$(date +%Y%m%d_%H%M%S)"
```

快速验证与参数覆盖示例：

```bash
# 合成数据快速冒烟（不读磁盘数据，仍保留完整 40 层 14B 模型；patchify 后为 1,024 token）
USE_MOCK=1 TRAIN_ITERS=3 NUM_WORKERS=0 SEQ_LENGTH=1024 bash "$launcher" \
    dataset.F_latents=1 dataset.H_latents=64 dataset.W_latents=64

# 尾部 Hydra 覆盖（Python 入口另支持 --help）
TRAIN_ITERS=5 bash "$launcher" rng.seed=1234 logger.log_interval=1
```

### 常用环境变量

| 变量 | 默认值 | 用途 |
|---|---|---|
| `PYTHON_BIN` | `/opt/venvs/py312/bin/python` | 运行 worker 的解释器 |
| `DATASET_PATH` | `/mnt/his_test/OpenVid-1M-sample/prepared_dataset_wds` | Energon WebDataset 路径（需含 `.nv-meta/dataset.yaml`） |
| `OUT` | `/tmp/wan21_14b_<TAG>` | 仓库外输出目录（含 `train.log`、`tb_logs/` 与隔离的 `core_build/`） |
| `MFSDP_V2` | `0` | 设为 `1` 启用 MFSDPv2（TP1/CP4/DP2，`unset CUDA_DEVICE_MAX_CONNECTIONS`） |
| `USE_MOCK` | `0` | 设为 `1` 启用内存合成数据（跳过 `DATASET_PATH` 检查） |
| `TRAIN_ITERS` | `20` | 训练步数 |
| `GLOBAL_BATCH_SIZE` / `MICRO_BATCH_SIZE` | `2` / `1` | 全局 batch / micro batch |
| `SEQ_LENGTH` / `PACKING_BUFFER_SIZE` / `NUM_WORKERS` | `40000` / `200` / `8` | 序列打包目标、buffer 与 DataLoader worker 数 |
| `SAVE_INTERVAL` | `0` | 为正数时开启 checkpoint 保存至 `$OUT/checkpoints` |
| `NPROC_PER_NODE` / `MUSA_VISIBLE_DEVICES` | `8` / `0,1,2,3,4,5,6,7` | 单机卡数与可见卡 |
| `MBRIDGE_PATH` / `MEGATRON_LM_PATH` | 空 | 可选：覆盖已安装 Bridge / Core 的源码 checkout 路径 |

### 默认训练配置对照

| 配置项 | 官方 TP / CP / SP（默认） | MFSDPv2（`MFSDP_V2=1`） |
|---|---|---|
| 并行拓扑（8 卡） | `TP=2 / PP=1 / CP=4 / DP=1`，`SP=True` | `TP=1 / PP=1 / CP=4 / DP=2`，`SP=False` |
| 精度与重计算 | BF16，`full / uniform / 1` | 同左 |
| Attention 与融合 | THD + FlashAttention，`apply_rope_fusion=True`，`bias_activation_fusion=False`，`gradient_accumulation_fusion=False` | 同左 |
| 优化器与学习率 | Bridge 分布式 Adam，峰值 LR `9e-5`，warmup 2,000 步，cosine 到 10,000 步 | MFSDPv2 Adam（关闭传统 distributed optimizer），同调度 |
| 分片与通信 | Bridge DDP，`CUDA_DEVICE_MAX_CONNECTIONS=1` | `use_megatron_fsdp=True`，`megatron_fsdp_version=2`，`optim_grads_params`，`nccl_ub=False`，`suggested_communication_unit_size=0`，`unset CUDA_DEVICE_MAX_CONNECTIONS` |
| TE 环境变量 | `NVTE_FLASH_ATTN=1`，`NVTE_FUSED_ATTN=0`，`NVTE_UNFUSED_ATTN=0`，`NVTE_BATCH_MHA_P2P_COMM=1` | 同左 |
| Checkpoint 格式 | 默认关闭；开启时 `torch_dist` | 默认关闭；开启时 `fsdp_dtensor` |

## 检查结果

输出目录中的 `train.log` 记录实际加载的 `megatron.bridge` / `megatron.core` 版本、adaptor patch 应用摘要、各步 `lm loss` / `grad norm` / `skipped iterations` / `nan iterations` 及单卡显存高水位：
- 先确认进程退出码为 `0`，且日志中 `number of skipped iterations` 与 `number of nan iterations` 均为 `0`。
- 检查 `[adaptor]` 审计输出确认 `megatron.bridge.wan.packed-offsets.te220`（MFSDPv2 另含 `megatron.fsdp.v2-context.musa`、`megatron.fsdp.premul-sum.device-prescale.core20`）为 `applied`。
- MFSDPv2 模式下，日志应打印 `MFSDPv2 WanLayerWithAdaLN units=40/40 dp_cp=8` 与全 `Shard(dim=0)` 布局。
- 本示例默认关闭 checkpoint 保存；保存与恢复功能尚未做端到端验收。

## 常见问题

| 现象 | 定位方向 |
|---|---|
| `ModuleNotFoundError: No module named 'diffusers'` 或 `'megatron.energon'` | 在当前虚拟环境中安装 `diffusers`（及加载真实数据所需的 `megatron-energon`） |
| `Missing Energon metadata under ...` | 检查 `DATASET_PATH` 下是否存在 `.nv-meta/dataset.yaml`，或改用 `USE_MOCK=1` 做合成数据验证 |
| 在 `/home` 启动时报 `torch_musa` 导入异常 | 请从 adaptor 根目录或直接执行启动脚本，避免同级 `torch_musa/` 源码目录遮蔽已安装包 |
| MFSDPv2 参数校验报错 | MFSDPv2 要求 `TP=PP=1`、`sequence_parallel=False`、BF16、`nccl_ub=False`、`gradient_accumulation_fusion=False`，且不得设置 `CUDA_DEVICE_MAX_CONNECTIONS=1`（使用 `MFSDP_V2=1` 启动会自动配置） |
| 自定义分辨率或 `CP=8` 时序列长度不整除 | `CP=4` 要求视频/文本 token 数按 8 对齐（480 × 832 每帧 1,560 token、文本 512 均整除）；`CP=8` 要求按 16 对齐 |
| `OUT` 位于仓库目录内或已有 `train.log` | 指定仓库之外的新目录作为 `OUT` |
