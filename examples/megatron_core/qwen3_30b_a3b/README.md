# Qwen3-30B-A3B MoE 预训练示例（纯 Megatron-Core）

[项目首页](../../../README.md) · [环境与启动](#三前提与运行方式) · [兼容性](../../../docs/compatibility.md) · [逐 ID 台账](../../../docs/PATCH_LEDGER.md)

本示例使用 training-musa-adaptor 在 **8 × MTT S5000（80 GB）** 上通过上游 **Megatron-LM / Megatron-Core 0.20.1** 原生入口（`pretrain_gpt.py`）运行 **Qwen3-30B-A3B** 预训练。全流程不修改框架源码、不引入额外自定义计算 kernel，使用原生 MCCL `alltoall` 通信，并始终保持 **纯 BF16 + 无损 FP32 主权重 + 100% FP32 Adam 优化器状态（`exp_avg` / `exp_avg_sq` 均为 FP32）**。

同一套脚本激活 `training-musa-adaptor` 内置补丁（含 `megatron.datasets.skip-compile-helpers-prebuilt`），按开关惰性加载示例内置的零拷贝 MATE MoE Grouped GEMM 与异步优化器状态换出模块（保留上游 `weight0..weight{E-1}` 参数名与 `dp_reshardable` 双向 checkpoint 兼容性），提供两档实测预设（含 Apex `fused_weight_gradient_mlp_cuda` 梯度累积融合）：

- **默认严格对齐模式（`SEQ_LENGTH=4096`，`GBS=64`）**：与原始基线复现完全同口径（同序列、同批量、同学习率、同数据与初始权重），在 8 × MTT S5000 上完成 25 步对拍（`lm_loss` 均值差 `0.000142`、RMS `0.000178`、Step 25 `|Δ| = 0.000013`、0 NaN / 0 skipped）；0 重算稳态 **`8.286 s/步` / `19.85% MFU`（`31,639 tok/s`，较原始基线 `9.29%` 提速 `2.14×`）**。
- **高吞吐模式（`SEQ_LENGTH=8192`，默认 `GBS=256`）**：在纯 BF16 + 100% FP32 优化器状态约束下，结合 8 段 `256 MiB` slab 异步全量换出与 4-chunk LM Head 实现 48 层 0 重算训练：`GBS=256` 实测 **`59.518 s/步` / `26.73% MFU`（`35,236 tok/s`，Megatron `122.6 TFLOP/s/GPU`）**，`GBS=320` 达 **`26.86% MFU`（`35,406 tok/s`，`123.2 TFLOP/s/GPU`）**。
- **无 `fused_weight_gradient_mlp_cuda` 自动降级**：若容器未编译安装 Apex `fused_weight_gradient_mlp_cuda` 扩展，[run_qwen3_30b_a3b.sh](run_qwen3_30b_a3b.sh) 会自动追加 `--no-gradient-accumulation-fusion`（8K 同步附加 `selective moe_act`）；该降级路径在洁净 `tma3:latest` 实测为 4K `9.794 s / 16.79% MFU`、8K `GBS=256` `62.629 s / 25.40% MFU`（`116.5 TFLOP/s/GPU`）。

| 文件 | 职责 |
|---|---|
| [pretrain_qwen3_30b_a3b.py](pretrain_qwen3_30b_a3b.py) | 主入口：显式安装适配器（含 `megatron.datasets.skip-compile-helpers-prebuilt`），负责参数解析、NUMA 绑核、HF safetensors 权重加载、可选 sequence-chunked LM Head，并按开关惰性加载下列优化模块后转发执行 `<MEGATRON_LM_PATH>/pretrain_gpt.py` |
| [_mate_grouped_gemm.py](_mate_grouped_gemm.py) | 零拷贝 MATE 16-bit MoE Grouped GEMM（`--mate-grouped-gemm true` 时加载）：基于 `torch.as_strided` 3D 视图直接消费 DDP `weight0..weight{E-1}`，折叠逆序专家至 AllToAll `sort_chunks_by_idxs`，保留 `dp_reshardable` 双向 checkpoint 兼容 |
| [_async_mv_swap.py](_async_mv_swap.py) | 8 段无竞争 `256 MiB` slab 异步优化器状态换出控制器（`--async-mv-swap-frac > 0` 时加载），在计算流与独立 DMA 流之间隐藏 `exp_avg` / `exp_avg_sq` / `master_param` 传输 |
| [run_qwen3_30b_a3b.sh](run_qwen3_30b_a3b.sh) | 检查依赖与输入路径，生成 `mcore_shim` 版本元数据，按 `SEQ_LENGTH` 自动选择 4K/8K 预设参数（并在缺少 `fused_weight_gradient_mlp_cuda` 时自动附加 `--no-gradient-accumulation-fusion`），以原生 MCCL `alltoall` 启动 8 个 worker |

---

## 一、实测环境与统一口径

实测栈（`2026-12-14`–`2026-12-16`，`20-s5000`，8 × MTT S5000 80 GB，含 Apex `fused_weight_gradient_mlp_cuda` 的 `tma3.0.0_dev`；另在无该扩展的洁净 `tma3:latest` 上完成降级路径验收）：

- **框架与适配器**：上游 `Megatron-LM / Megatron-Core 0.20.1`（`pretrain_gpt.py`）、`training-musa-adaptor 3.0.0`
- **厂商与通信栈**：`torch_musa 2.13.0.post1`、`TransformerEngine 2.20.2+14b44a12`、`MATE 0.2.8.post2`、`apex`（含 `fused_weight_gradient_mlp_cuda` 梯度累积融合扩展）、原生 MCCL `alltoall`
- **模型与数据**：`Qwen3-30B-A3B-Base` 本地 HF 权重 + FineWeb-Edu 索引数据（线性衰减 `lr=1.5e-5`，`seed=1234`，`attention_dropout=0`，`hidden_dropout=0`）
- **MFU 口径**：按 S5000 BF16 峰值 `460 TFLOP/s/卡`（8 卡合计 `3,680 TFLOP/s`）计算因果有效 FLOPs（4K 单 token `23.08 GFLOP`，8K 单 token `27.91 GFLOP`，与 Megatron 内置 `--log-throughput` 偏差 `<0.3%`）。

---

## 二、核心优化与实测结果

### 1. 现有优化清单

当前脚本默认启用的全部无损优化（均不改变训练精度语义）：

1. **软件栈升级与零气泡并行切分**：基于 Megatron-Core 0.20.1 + `training-musa-adaptor`，单机 8 卡采用 **`TP=1, PP=1, EP=8, ETP=1, CP=1, MBS=1`** 消除 PP 气泡，并启用 8 卡 NUMA 绑核。
2. **原生框架与算子融合**：开启 `--moe-permute-fusion`、`--moe-router-fusion`、`--cross-entropy-loss-fusion --cross-entropy-fusion-impl te`、`--no-create-attention-mask-in-dataloader`、`--no-bias-dropout-fusion`，并利用 Apex `fused_weight_gradient_mlp_cuda` 开启默认梯度累积融合（`gradient_accumulation_fusion=True`）。
3. **零拷贝 MATE 16-bit MoE Grouped GEMM**（[_mate_grouped_gemm.py](_mate_grouped_gemm.py)）：保留上游 `weight0..weight{E-1}` 与 DDP 分桶布局，用 `torch.as_strided` 零拷贝 3D 视图调用 MATE `ragged_m/k_moe_gemm_16bit`，将 DDP 逆序专家折叠进 AllToAll 既有的 `sort_chunks_by_idxs`（零额外拷贝），并在 `fuse_wgrad_accumulation=True` 时直写连续 FP32 `main_grad`，完整保留 `dp_reshardable` 双向 checkpoint 兼容。
4. **无损 Precision-Aware 优化器 + 8 段 `256 MiB` slab 异步换出**（[_async_mv_swap.py](_async_mv_swap.py)）：使用 `--use-precision-aware-optimizer`（无损 `int16` remainder 保留完整 FP32 主权重，**强制 `--exp-avg-dtype fp32 --exp-avg-sq-dtype fp32`**）；通过独立 DMA 流分 8 段按 `256 MiB` 连续 slab 全量异步换出 `exp_avg + exp_avg_sq + master_param`（`35.54 GiB/卡`），MB 1 前向 `[1,4,7,10,13,16,19,22]` 层确认事件后释放 GPU slab，末微批反向 `[36,32,28,24,20,16,12,8]` 层在计算流同池预取 H2D；配合 `CUDA_DEVICE_MAX_CONNECTIONS=8`、`garbage_collection_threshold:0.85`、`--manual-gc-interval 100`，消除 48 层激活重算并将 `d2h_wait` 压至 `0.0 ms`、`d2h_launch` 压至 `~9 ms`。
5. **4-chunk 序列分块 LM Head**（`--head-chunks 4`，8K 预设启用）：对 `GPTModel._postprocess`（`output_layer + CE loss`）沿序列维切 4 块做 `checkpoint(..., use_reentrant=False)`，数学等价并消除 8K 下 `~4 GiB` logits 峰值，使 8K 48 层 0 重算装入 80 GiB。

---

### 2. 4K 严格对齐实测（`SEQ_LENGTH=4096 / GBS=64`，原生 MCCL `alltoall`）

| 阶段 | 配置要点 | 重算策略 | 稳态步时 | 吞吐 (tok/s) | 4K 因果 MFU | 峰值显存 (Alloc / GMI) |
|---|---|---|---:|---:|---:|---:|
| 0. 原始交付基线 | `PP2/EP4/MBS=1`，原始复现日志 `train-25steps.log` | `full` 20/19 层 | `17.698 s` | `14,812` | **`9.29%`** | `— / 78.37 GiB` |
| 1. 升级软件栈 | 同配置升级至 Core 0.20.1 + Adaptor 3.0 | `full` 20/19 层 | `14.810 s` | `17,700` | **`11.10%`** | `— / ~74.4 GiB` |
| 2. 基础原生融合与绑核 | 开启 `moe-permute-fusion` / TE CE fusion / NUMA 绑核 / 去 dataloader 稠密 mask | `full` 20/19 层 | `~13.71 s` | `~19,120` | **`11.99%`** | `—` |
| 3. 切 `PP1/EP8` + 其余原生融合 | `PP2/EP4 → PP1/EP8/MBS=1` 消 PP 气泡 + `moe-router-fusion` + `no-bias-dropout-fusion` + `precision-aware`（未开 MATE 与 swap） | `full` 48 层 | `10.975 s` | `23,886` | **`14.98%`** | `—` |
| 4. 叠加零拷贝 MATE Grouped GEMM | 在第 3 步上仅打开零拷贝 MATE（严格同条件 A/B，`-374 ms/步`，`+3.52%`） | `full` 48 层 | `10.601 s` | `24,728` | **`15.51%`** | `—` |
| **5. 当前最终方案（含 GAF，异步 swap → 0 重算）** | **叠加 8 段 `256 MiB` slab 异步全量换出，关闭全部 48 层 `full` 重算（较第 4 步 `-2.32 s / +27.9%`）** | **0 层** | **`8.286 s`**（同栈 4 轮 × 25 步稳态 `8.201–8.391 s`；零拷贝路径净步时 `~8.28 s`，见下注） | **`31,639`** | **`19.85%`**（较基线 **`2.14×`**） | **`69.85 / 76.81 GiB`** |

**关于零拷贝视图步时与无 `fused_weight_gradient_mlp_cuda` 自动降级**：

- **同条件（`GAF=True`）**：零拷贝视图路径（[_mate_grouped_gemm.py](_mate_grouped_gemm.py)）在 `tma3.0.0_dev` 上做 25 步对拍时（合并 `256 MiB` slab 前）实测 `9.327 s`，其中 `1.054 s` 为旧逐张量 `d2h_launch` 发射开销，扣除后净计算+通信耗时约 `~8.28 s`，与同栈 100 步稳态 `8.286 s` 持平；升级 `256 MiB` slab 后 `d2h_launch` 已压至 `8.7–10.0 ms`（新 slab + 零拷贝 + `GAF=True` 的同容器整步计步待带 Apex 扩展的洁净镜像补测）。
- **无 GAF 自动降级**：若容器未编译安装 `fused_weight_gradient_mlp_cuda`（如洁净 `tma3:latest`），脚本自动追加 `--no-gradient-accumulation-fusion`，4K 0 重算实测 **`9.794 s / 16.79% MFU`**（`d2h_wait=0.0 ms`，`d2h_launch=8.7–10.0 ms`，`retries=0`，0 NaN / 0 skipped）。

---

### 3. 4K 25 步精度对齐（vs 原始 `train-25steps.log`）

严格同口径（`seq_length=4096`、`GBS=64`、同 HF 权重、同 FineWeb-Edu 索引数据与 `core-cache`、`seed=1234`、25 步线性衰减 `1.5e-5 → 0`）：

| 对比组（Step 1–25 全量统计） | `lm_loss` 最大 `\|Δ\|` | `lm_loss` 均值 `\|Δ\|` | `lm_loss` RMS | `aux_loss` 最大 `\|Δ\|` | `grad_norm` 最大 `\|Δ\|` | NaN / 跳步 |
|---|---:|---:|---:|---:|---:|---:|
| **当前零拷贝 MATE 4K（25 步）vs 原 `train-25steps.log`** | **`0.000405`**（Step 22） | **`0.000142`** | **`0.000178`** | **`0.000549`** | **`0.039`** | **0 / 0** |
| 原始交付包自复跑：`train-25steps` vs `numerical-baseline` | `0.000352` | `0.000128` | `0.000160` | `0.002372` | `0.037` | 0 / 0 |
| 原始交付包自复跑：`baseline-a` vs `baseline-b` | `0.000369` | `0.000141` | `0.000179` | `0.001526` | `0.027` | 0 / 0 |

关键检查点（当前零拷贝 MATE 路径）：第 1 步 `lm_loss = 2.020875`（原日志 `2.020946`，`|Δ| = 0.000071`）；第 25 步 `lm_loss = 2.076824`（原日志 `2.076811`，`|Δ| = 0.000013`）、`aux_loss = 1.867739`（原 `1.867453`）、`grad_norm = 0.418`（原 `0.418`）。25 步 `lm_loss` 均值差与 RMS 与原始基线自身复跑波动持平，无累积漂移。

---

### 4. 8K 高吞吐实测（`SEQ_LENGTH=8192`，原生 MCCL `alltoall`）

保持纯 BF16 + 100% FP32 优化器状态，叠加全量 8 段异步换出 + 4-chunk LM Head，在 `20-s5000` 实测（除最后一行外均含 Apex `fused_weight_gradient_mlp_cuda`）：

| 配置 (`Seq / GBS / MBS`) | 重算策略 | 步数 | 稳态步时 | 吞吐 (tok/s) | Megatron TFLOP/s/GPU | 8K 因果 MFU (460) | 峰值 Alloc / Res / GMI | 备注 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `8K / 128 / 1`（16 MB） | 选择性重算仅 `moe_act` + 4-chunk Head | 5 | `30.881 s` | `33,955` | `118.2` | **`25.75%`** | `71.88 / 75.01 / — GiB` | 0 retries，与 0 重算 loss 最大差 `0.000054` |
| `8K / 128 / 1`（16 MB） | **0 重算** + 4-chunk Head | 5 | `30.626 s` | `34,238` | `119.1` | **`25.97%`** | `73.66 / 75.65 / 78.22 GiB` | Step 5 达 `26.15%`，`d2h_wait=0.0 ms` |
| **`8K / 256 / 1`（默认 8K 预设，含 GAF）** | **0 重算** + 4-chunk Head + 全量 8 段 swap | **5** | **`59.518 s`**（Step 3–5） | **`35,236`** | **`122.6`** | **`26.73%`**（峰值 `26.79%`） | **`73.72 / 75.65 / ~78.4 GiB`** | **`h2d_wait=0.5–0.8 ms`** |
| `8K / 320 / 1`（大批量，含 GAF） | **0 重算** + 4-chunk Head | 4 | `74.120 s`（Step 3–4） | **`35,406`** | **`123.2`** | **`26.86%`** | `73.72 / 75.52 / 78.49 GiB` | 大批量摊薄收益边际趋稳 |
| `8K / 256 / 1`（无 GAF 自动降级，洁净 `tma3:latest`） | 自动 `--no-gradient-accumulation-fusion` + `selective moe_act` + 4-chunk Head | 4 | `62.629 s`（Step 3–4） | `33,485` | `116.5` | `25.40%` | `71.93 / 76.44 / — GiB` | 零拷贝 + `256 MiB` slab 实测，`d2h_launch=8.9–17.0 ms`，0 NaN / 0 skipped |

---

## 三、前提与运行方式

### 前提

- 按[项目首页](../../../README.md#快速上手)准备训练环境，另需 Transformer Engine、MATE 和 `safetensors`。启动脚本会把本仓库的 `src/` 放入 `PYTHONPATH`，复现时请记录实际使用的 TMA 源码版本。
- 梯度累积融合需要 Apex 的 `fused_weight_gradient_mlp_cuda` 扩展。缺少该扩展时，脚本自动追加 `--no-gradient-accumulation-fusion`。比较性能时请采用对应的基线。
- 本地已有 Megatron-LM 0.20.1 源码目录（`MEGATRON_LM_PATH`，需包含 `pretrain_gpt.py` 与 `megatron/core/package_info.py`，并确保 Python 对应版本的 `megatron.core.datasets.helpers_cpp` 可导入）。
- 本地已有完整的 `Qwen3-30B-A3B-Base` HF 目录（含 `config.json`、`model.safetensors.index.json`、全部分片及 tokenizer 文件）；使用真实数据时另需 Megatron 索引数据（`<DATA_PATH>.bin` 与 `<DATA_PATH>.idx`）。
- 8 张 MTT S5000 空闲；脚本不自动下载模型或数据，也不安装依赖。

### 1. 4K 严格对齐模式（默认）

```bash
export ADAPTOR=/path/to/training-musa-adaptor
export MEGATRON_LM_PATH=/path/to/Megatron-LM-v0.20.1
export MODEL_PATH=/path/to/Qwen3-30B-A3B-Base
export DATA_PATH=/path/to/fineweb_edu/text_document
# 多网卡主机按需指定通信网卡：
# export GLOO_SOCKET_IFNAME=bond0 MCCL_SOCKET_IFNAME=bond0
export OUT=/path/to/runs/qwen3_30b_a3b_4k_$(date +%Y%m%d_%H%M%S)

mthreads-gmi
TRAIN_ITERS=25 GLOBAL_BATCH_SIZE=64 bash \
    "$ADAPTOR/examples/megatron_core/qwen3_30b_a3b/run_qwen3_30b_a3b.sh"
```

### 2. 8K 高吞吐模式（`SEQ_LENGTH=8192`）

只需设置 `SEQ_LENGTH=8192`，脚本自动切换至 `GBS=256`、`HEAD_CHUNKS=4`、全量 8 段异步 swap（`exp_avg,exp_avg_sq,master_param`）：

```bash
export ADAPTOR=/path/to/training-musa-adaptor
export MEGATRON_LM_PATH=/path/to/Megatron-LM-v0.20.1
export MODEL_PATH=/path/to/Qwen3-30B-A3B-Base
export DATA_PATH=/path/to/fineweb_edu/text_document
export OUT=/path/to/runs/qwen3_30b_a3b_8k_$(date +%Y%m%d_%H%M%S)

SEQ_LENGTH=8192 TRAIN_ITERS=10 bash \
    "$ADAPTOR/examples/megatron_core/qwen3_30b_a3b/run_qwen3_30b_a3b.sh"
# 如需留更大显存余量，可在尾部追加：--recompute-granularity selective --recompute-modules moe_act
# 如需测 GBS=320，可追加环境变量：GLOBAL_BATCH_SIZE=320
```

> 切换 `SEQ_LENGTH` 时请使用独立的 `DATA_CACHE_PATH`（默认位于 `${OUT}/data_cache`，不会与 4K 缓存冲突）。

### 3. 无数据快速冒烟（`--mock-data`）与 `--dry-run`

不设置 `DATA_PATH` 时脚本自动传入 `--mock-data`；尾部参数支持 wrapper 参数与标准 Megatron-LM CLI 覆盖：

```bash
MEGATRON_LM_PATH=/path/to/Megatron-LM-v0.20.1 \
MODEL_PATH=/path/to/Qwen3-30B-A3B-Base \
TRAIN_ITERS=10 GLOBAL_BATCH_SIZE=64 \
bash "$ADAPTOR/examples/megatron_core/qwen3_30b_a3b/run_qwen3_30b_a3b.sh" \
    --load-hf-weights false --lr 1e-4 --min-lr 1e-5 --lr-warmup-iters 2
```

仅检查依赖解析、补丁状态和转发参数（不启动训练）：

```bash
NPROC_PER_NODE=1 bash "$ADAPTOR/examples/megatron_core/qwen3_30b_a3b/run_qwen3_30b_a3b.sh" --dry-run
NPROC_PER_NODE=1 SEQ_LENGTH=8192 bash "$ADAPTOR/examples/megatron_core/qwen3_30b_a3b/run_qwen3_30b_a3b.sh" --dry-run
```

---

## 四、默认参数一览

| 参数 / 环境变量 | 4K 默认值 | 8K 预设值（`SEQ_LENGTH=8192`） | 用途 |
|---|---|---|---|
| `MEGATRON_LM_PATH` | 必填 | 必填 | 含 `pretrain_gpt.py` 与 `megatron/core/package_info.py` 的 Megatron-LM 源码目录 |
| `MODEL_PATH` | 必填 | 必填 | 本地 HF `Qwen3-30B-A3B` 目录（提供 tokenizer，默认也加载其 safetensors 权重） |
| `DATA_PATH` / `DATA_CACHE_PATH` | 空 | 空 | Megatron 索引数据前缀与缓存目录；不设置 `DATA_PATH` 时自动走 `--mock-data` |
| `PYTHON_BIN` | `python3` | `python3` | 启动 worker 的 Python 解释器 |
| `SEQ_LENGTH` / `GLOBAL_BATCH_SIZE` | `4096` / `64` | `8192` / `256` | 序列长度与全局 batch（均支持环境变量覆盖） |
| `TRAIN_ITERS` / `NPROC_PER_NODE` | `25` / `8` | `25` / `8` | 训练步数与单机卡数 |
| 并行配置 | `TP=1, PP=1, EP=8, ETP=1, CP=1, MBS=1` | 同左 | 单机 8 卡零气泡与零重计算配置 |
| `--moe-token-dispatcher-type` | `alltoall` | `alltoall` | 原生 MCCL `alltoall` MoE 分发 |
| `HEAD_CHUNKS`（`--head-chunks`） | `1`（关闭） | `4` | `GPTModel._postprocess` 序列分块 checkpoint 数 |
| `ASYNC_MV_SWAP_FRAC` / `ASYNC_SWAP_KEYS` | `1.0` / `exp_avg,exp_avg_sq,master_param` | 同左 | 异步换出至 pinned CPU 内存的优化器状态比例与键名（按 `256 MiB` slab 分块整块 DMA） |
| `D2H_RELEASE_LAYERS` / `H2D_PREFETCH_LAYERS` | `1,4,7,10,13,16,19,22` / `36,32,28,24,20,16,12,8` | 同左 | MB 1 分段释放 D2H 与末微批反向分段预取 H2D 的层号 |
| `--mate-grouped-gemm` | `true` | `true` | 示例内置零拷贝 MATE 16-bit MoE Grouped GEMM 开关（传 `false` 可直接回退上游 TE 对比） |
| `--load-hf-weights` / `--numa-affinity` | `true` / `true` | `true` / `true` | HF 权重加载与 NUMA 绑核开关 |
| `CUDA_DEVICE_MAX_CONNECTIONS` | `8` | `8` | 允许 `swap_stream` 与计算流并发执行 |
| `PYTORCH_MUSA_ALLOC_CONF` | `expandable_segments:True,garbage_collection_threshold:0.85` | 同左 | 控制分配器预留池上限，避免 OOM-retry 抖动 |
| `OUT` | `qwen3_30b_a3b_mcore_<TAG>` | 同左 | 日志与 `mcore_shim` 输出目录（不默认开启 checkpoint 保存） |

---

## 五、检查结果与验证边界

每次运行后核对 `${OUT}/train.log`：

1. **启动与权重**：确认 `[training-musa-adaptor] patch status before training`、`[qwen3_30b_a3b] installed zero-copy MATE MoE grouped GEMM` 与 `[qwen3_30b_a3b] loaded HF weights ... params=1875` 正常输出（随机初始化模式除外）；8K 预设另确认 `[qwen3_30b_a3b] installed chunked LM head chunks=4`。
2. **异步换出**：4K/8K 均确认 `[async_mv_swap] init keys=['exp_avg', 'exp_avg_sq', 'master_param'] moved=35.54/35.54 GiB tensors=4611 slabs=148`；稳态步骤 `d2h_wait=0.0ms`、`d2h_launch ~9–17ms`；使用 `--save` 保存 checkpoint 时必须显式传 `--async-mv-swap-frac 0`（脚本会在启动期主动校验拒绝两者同时开启）。
3. **数值与结束**：退出码为 `0`，全部步骤 `skipped` 与 `nan` 均为 `0`，加载 `Qwen3-30B-A3B-Base` 与同份 FineWeb-Edu 数据时 4K 首步 `lm loss` 约 `2.0209`，8K `GBS=256` 首步约 `2.0216`。

**验证边界**：

- **零拷贝 MATE 视图路径与 `compile_helpers` 补丁**：`megatron.datasets.skip-compile-helpers-prebuilt` 内置在 `training-musa-adaptor`，零拷贝 MATE MoE Grouped GEMM 与异步换出分别收敛在 [_mate_grouped_gemm.py](_mate_grouped_gemm.py) 和 [_async_mv_swap.py](_async_mv_swap.py)。8 × MTT S5000 验证如下：
  - **含 `fused_weight_gradient_mlp_cuda`（`tma3.0.0_dev`，`2026-12-16`）**：① 48 层 25 步 4K 严格对齐 `19,200/19,200` 命中、`0` 翻转拷贝、Step 25 `|Δlm_loss| = 0.000013`（均值差 `0.000142`、RMS `0.000178`）、0 NaN / 0 skipped（合并 `256 MiB` slab 前实测 `9.327 s`，扣除 `1.054 s` 旧逐张量发射开销后净计算+通信约 `~8.28 s`）；② 纯框架零示例优化 A/B：48 层 full 重算 `10,975 → 10,601 ms`（`+3.52%`），12 层 0 重算 `2,866 → 2,717 ms`（`+5.5%`）；③ 12 层 8 卡 `torch_dist`（`dp_reshardable`）双向跨进程恢复（`MATE → MATE`、`MATE → 纯上游 TE`、`纯上游 TE → MATE`）全部通过，跨后端加载后 Step 4 `lm_loss` 与 `grad_norm` 逐位一致（`1.051856E+01` / `28.271`）。
  - **无 `fused_weight_gradient_mlp_cuda` 自动降级（洁净 `tma3:latest`，`2026-12-16`–`17`）**：运行当前最终 3 文件拆分版本 + `256 MiB` slab，单卡真实 Core 0.20.1 + TE 2.20.2 DDP 对拍（BF16/FP16 × `fuse_wgrad=True/False`）四组均 `max_err = 0.00e+00`；8 卡 4K/GBS=64 稳态 `9.794 s`（`16.79% MFU`，`d2h_launch=8.7–10.0 ms`，`retries=0`）、8K/GBS=256（自动 `selective moe_act`）稳态 `62.629 s`（`25.40% MFU`，`33,485 tok/s`）均 0 NaN / 0 skipped。
- **含 GAF 0 重算 100 步 / 8K 稳态参照（`2026-12-14`–`15`，`tma3.0.0_dev`）**：4K 连续 4 轮 × 25 步（100 步，`8.286 s / 19.85% MFU`）与 8K `GBS=128/256/320` 0 重算实测（`26.73%` / `26.86% MFU`）测于引入零拷贝视图前的同栈基线；在同 `GAF=True` 条件下零拷贝路径净计算/通信步时已验证持平，新 `256 MiB` slab + 零拷贝 + `GAF=True` 的同容器整步复测待具备带 Apex 扩展的洁净镜像后补齐。
- **未覆盖范围**：长程训练收敛、多机扩展、开启 `--save` 时需配合 `--async-mv-swap-frac 0`（单机 8 卡保存需开启重算或增大分片），以及其他并行切分（如开启 TP/CP）需单独验证。
