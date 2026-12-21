# Qwen3.5-VL 多模态异构并行运行 SOP

[项目首页](../../../README.md) · [多模态异构总览](../README.md) · [兼容性](../../../docs/compatibility.md) · [逐 ID 台账](../../../docs/PATCH_LEDGER.md)

本目录提供在 **8 × MTT S5000（80 GiB）** 上运行 **Qwen3.5-VL 多模态异构并行（WinPlan + ViT-in-PP-Bubble + Async Encoder Offload）** 的三个一键启动脚本，覆盖 Dense（**Qwen3.5-9B**、**Qwen3.5-27B**）与 MoE（**Qwen3.5-35B-A3B**），适配 **Megatron-Bridge 0.7.1 + Megatron-Core 0.20.1 + TMA 3.0.0**。

> **开箱即跑，无需提前抓 Trace**：规划器内置了基于 16 × MTT S5000（Qwen3.5-27B `PP=8`）实测标定的默认气泡容量与 ViT 耗时预测模型，且对其他 `PP` 自动线性外推。直接运行下方任意脚本即可跑通；如需针对新模型、新 `PP` 或新硬件进一步精细调优，可按末尾的 [抓 Trace、分析 Bubble 甘特图与精准标定](#抓-trace分析-bubble-甘特图与精准标定可选) 章节操作。

| 文件 | 职责 |
|---|---|
| [run_qwen35_9b.sh](run_qwen35_9b.sh) | Qwen3.5-9B（Dense）单机 8 卡启动脚本：`PP=4, DP=2, VDP=8, MBS=2, GBS=16` |
| [run_qwen35_27b.sh](run_qwen35_27b.sh) | Qwen3.5-27B（Dense）单机 8 卡启动脚本：`PP=8, DP=1, VDP=8, MBS=1, GBS=16`，开启 optimizer CPU offload `1.0` |
| [run_qwen35_35b_a3b.sh](run_qwen35_35b_a3b.sh) | Qwen3.5-35B-A3B（MoE）单机 8 卡启动脚本：`PP=4, DP=2, EP=2, ETP=1, VDP=8, MBS=2, GBS=16`，`alltoall` + optimizer CPU offload `1.0` |
| [_run_common.sh](_run_common.sh) | 上述三个脚本共用的底层启动脚本：环境检查、MUSA / MCCL / TMA 激活、DCVLM B20 打包参数与可选 `TRACE_ON=1` 接入 |
| [finetune_qwen35_vl.py](finetune_qwen35_vl.py) | Qwen3.5-VL 多模态异构训练主入口（由 `vit_bubble.entry` 编排调用） |

## 版本与最新实测

- 镜像与版本：worker35020 容器 `tma3.0.0_dev`（TMA 3.0.0 + Megatron-Bridge **0.7.1** + Megatron-Core **0.20.1** + `torch_musa` 2.13.0 + 原生 TileLang GDN / FlashAttention），对 Bridge / Core 源码零改动。
- 8 卡 MTT S5000、DCVLM 8K B20 打包数据集、`SEQ_LEN=8192`、`GBS=16`、BF16、`--allow-random-init`，三款模型均完成 3 步 `NoBubble` vs `Bubble + Offload` 对照验证：

| 模型 | 并行拓扑 / offload | 模式 | Step 2 / 3 步时 | 峰值显存 (`max-alloc`) | Step 1 → Step 3 LM Loss |
|---|---|---|---:|---:|---|
| Qwen3.5-9B | `PP4/DP2/VDP8`，opt 0.0 | NoBubble | `20.37s / 12.49s` | `53.50 GB` (Rank 3) | `13.27250 → 13.25757` |
| Qwen3.5-9B | `PP4/DP2/VDP8`，opt 0.0 | **Bubble + Offload** | **`11.46s / 11.21s`** (+11.4%) | **`39.19 GB`** (-14.31 GB) | `13.27128 → 13.25763` |
| Qwen3.5-27B | `PP8/DP1/VDP8`，opt 1.0 | NoBubble | `39.16s / 42.84s` | `64.76 GB` (Rank 7) | `13.49919 → 13.43948` |
| Qwen3.5-27B | `PP8/DP1/VDP8`，opt 1.0 | **Bubble + Offload** | **`36.13s / 37.68s`** (+13.7%) | **`49.91 GB`** (-14.85 GB) | `13.49450 → 13.44012` |
| Qwen3.5-35B-A3B | `PP4/DP2/EP2/VDP8`，opt 1.0 | NoBubble | `29.51s / 30.18s` | `65.50 GB` (Rank 3) | `12.83620 → 12.81499` |
| Qwen3.5-35B-A3B | `PP4/DP2/EP2/VDP8`，opt 1.0 | **Bubble + Offload** | **`28.92s / 26.01s`** (+16.1%) | **`52.30 GB`** (-13.20 GB) | `12.85104 → 12.81642` |

## 前提

- 使用已预装 Megatron-Bridge 0.7.1、Megatron-Core 0.20.1、TMA 3.0.0 及匹配的 `torch_musa` 的训练环境。
- 8 张 MTT S5000 卡空闲（执行前用 `mthreads-gmi` 确认无残留进程）。
- 本地已就绪对应的 HF 模型配置/Tokenizer/Processor 目录（`MODEL_PATH/config.json`）以及 DCVLM B20 打包数据集与索引文件（`DATASET_ROOT`、`DCVLM_CACHE`、`DCVLM_B20_GRID_MANIFEST`）。脚本不下载模型或数据，也不安装依赖。
- 从 TMA 仓库根目录运行以下命令，避免当前目录存在同名源码而遮蔽已安装的 `torch_musa`。
- `multi_modal_hetero` 与其他 TMA 3.0.0 补丁一样**默认开启**；脚本默认 `TORCHDYNAMO_DISABLE=1`、`TRAINING_MUSA_ADAPTOR_AUTOLOAD=1`、`VB_LEGACY_MUSA_OPS=0`（底层 GDN / RoPE / FlashAttention 完全由 TMA 3.0.0 原生接管）。

## 运行 Qwen3.5-9B

先设置自己的本机路径（换机器时修改路径变量即可；始终使用新的 `OUT`，避免覆盖已有结果）：

```bash
export ADAPTOR="$PWD"
export PYTHON_BIN="$(command -v python3)"
export OUT_ROOT=/path/to/runs
export MODEL_PATH=/path/to/Qwen3.5-9B
export DATASET_ROOT=/path/to/dcvlm
export DCVLM_CACHE=/path/to/metadata_b20_verified
export DCVLM_B20_GRID_MANIFEST=/path/to/pack_grids.jsonl.xz
export OUT="$OUT_ROOT/qwen35_9b_$(date +%Y%m%d_%H%M%S)"

mthreads-gmi
TRAIN_ITERS=3 bash "$ADAPTOR/examples/multi_modal_hetero/qwen35/run_qwen35_9b.sh"
```

完成上述路径导出（`DATASET_ROOT`、`DCVLM_CACHE`、`DCVLM_B20_GRID_MANIFEST` 必填，无硬编码默认值）后，如需跑 `NoBubble` 基线做横向对比，只需显式覆盖 `VB_MODE=off VB_OFFLOAD=0`：

```bash
OUT=${OUT_ROOT:-./runs}/qwen35_9b_nobubble_$(date +%Y%m%d_%H%M%S) \
  VB_MODE=off VB_OFFLOAD=0 TRAIN_ITERS=3 \
  bash examples/multi_modal_hetero/qwen35/run_qwen35_9b.sh
```

公共参数与默认值（三个脚本共用 `_run_common.sh`，各模型专属默认值见各小节）：

| 参数 / 环境变量 | 默认值 | 说明 |
|---|---|---|
| `ADAPTOR` | 脚本所在仓库根目录 | `training-musa-adaptor` 仓库路径 |
| `PYTHON_BIN` | `/opt/venvs/py312/bin/python`（回退 `python3`） | Python 解释器路径 |
| `MODEL_PATH` | 各脚本对应 `/ipfs/models/Qwen3.5-*`（可覆盖） | 须指向本地 HF 模型目录（含 `config.json`） |
| `DATASET_ROOT` | **必填（无默认值）** | 本地 DCVLM 数据根目录 |
| `DCVLM_CACHE` / `DCVLM_B20_GRID_MANIFEST` | **必填（无默认值）** | DCVLM B20 打包缓存目录与 `pack_grids.jsonl.xz` 网格清单 |
| `OUT` | 未设置时为 `${OUT_ROOT:-$PWD/runs}/${DEFAULT_RUN_PREFIX}_${TAG}` | 运行输出目录（含 `train.log`、`logs/`、`traces/`） |
| `VB_MODE` / `VB_OFFLOAD` | `own` / `1` | `own` 开启 ViT-in-PP-Bubble；`off` 切回 NoBubble 基线；`1` 开启异步 ViT CPU 卸载 |
| `SEQ_LEN` / `GBS` / `TRAIN_ITERS` | `8192` / `16` / `3` | 序列长度 / 全局批大小 / 步数 |
| `MBS` | 等于 `LANG_DP`（9B/35B 为 `2`，27B 为 `1`） | MIMO 中 `--micro-batch-size` 为全语言 DP 副本总和（每副本 1 条 8K packed 序列） |
| 精度 / 激活重计算 | BF16 / LLM full 1 层 + ViT full 9 层 | 可通过 `RECOMPUTE_NUM_LAYERS` / `VISION_RECOMPUTE_NUM_LAYERS` 覆盖 |
| `LR` / `MIN_LR` | `2e-5` / `2e-6` | 均支持环境变量或尾部 CLI 参数覆盖 |
| `TRACE_ON` / `TRACE_STEPS` | `0` / `3` | 设为 `TRACE_ON=1` 即抓取 Chrome Trace（默认抓第 3 步） |
| `CHECKPOINT_DIR` / `CHECKPOINT_INTERVAL` | 未设置 / `0` | 默认 `CHECKPOINT_INTERVAL=0` 不落盘（避免 27B/35B 在 `optimizer_offload_fraction=1.0` 下保存阶段 OOM）；需要落盘时显式设正整数（如 `CHECKPOINT_INTERVAL=500`） |

脚本尾部传入的额外 Python CLI 参数会自动透传给 `finetune_qwen35_vl.py`，例如：

```bash
OUT=${OUT_ROOT:-./runs}/qwen35_9b_custom \
  TRAIN_ITERS=10 \
  bash examples/multi_modal_hetero/qwen35/run_qwen35_9b.sh --lr 1e-5 --min-lr 1e-6
```

## 运行 Qwen3.5-27B

使用 `run_qwen35_27b.sh`，已预设 `PP=8, DP=1, VDP=8, MBS=1, GBS=16` 以及 `--optimizer-cpu-offload --optimizer-offload-fraction 1.0`：

```bash
OUT=${OUT_ROOT:-./runs}/qwen35_27b_$(date +%Y%m%d_%H%M%S) \
  MODEL_PATH=/path/to/models/Qwen3.5-27B \
  TRAIN_ITERS=3 \
  bash examples/multi_modal_hetero/qwen35/run_qwen35_27b.sh
```

`NoBubble` 对照基线：

```bash
OUT=${OUT_ROOT:-./runs}/qwen35_27b_nobubble_$(date +%Y%m%d_%H%M%S) \
  MODEL_PATH=/path/to/models/Qwen3.5-27B \
  VB_MODE=off VB_OFFLOAD=0 TRAIN_ITERS=3 \
  bash examples/multi_modal_hetero/qwen35/run_qwen35_27b.sh
```

> 单机 8 卡跑 27B 时必须保持 `OPTIMIZER_OFFLOAD_FRACTION=1.0`（脚本默认值），否则 8K 序列下优化器状态与激活叠加可能逼近 80 GiB 水位。

## 运行 Qwen3.5-35B-A3B MoE

使用 `run_qwen35_35b_a3b.sh`，已预设 `PP=4, DP=2, EP=2, ETP=1, VDP=8, MBS=2, GBS=16`、optimizer CPU offload `1.0`，以及经验证的 MoE 分发覆盖项（`moe_token_dispatcher_type=alltoall`、`moe_router_fusion=False`、`moe_shared_expert_overlap=False`）：

```bash
OUT=${OUT_ROOT:-./runs}/qwen35_35b_a3b_$(date +%Y%m%d_%H%M%S) \
  MODEL_PATH=/path/to/models/Qwen3.5-35B-A3B \
  TRAIN_ITERS=3 \
  bash examples/multi_modal_hetero/qwen35/run_qwen35_35b_a3b.sh
```

`NoBubble` 对照基线：

```bash
OUT=${OUT_ROOT:-./runs}/qwen35_35b_a3b_nobubble_$(date +%Y%m%d_%H%M%S) \
  MODEL_PATH=/path/to/models/Qwen3.5-35B-A3B \
  VB_MODE=off VB_OFFLOAD=0 TRAIN_ITERS=3 \
  bash examples/multi_modal_hetero/qwen35/run_qwen35_35b_a3b.sh
```

## 后台运行与检查

以下示例以 Qwen3.5-9B 为例；运行 27B 或 35B-A3B 时替换为对应的脚本名与 `MODEL_PATH`：

```bash
export ADAPTOR="$(pwd)"
export MODEL_PATH=/path/to/models/Qwen3.5-9B
export OUT="${OUT_ROOT:-./runs}/qwen35_9b_bg_$(date +%Y%m%d_%H%M%S)"
export TRAIN_ITERS=10
mkdir -p "$OUT"
nohup bash -c '
    bash "$ADAPTOR/examples/multi_modal_hetero/qwen35/run_qwen35_9b.sh"
    rc=$?
    printf "%s\n" "$rc" > "$OUT/train.exit_code"
    exit "$rc"
' > "$OUT/launcher.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$OUT/launcher.pid"
tail -20 "$OUT/launcher.log"
```

每次启动后按以下 6 项核对：

1. **首步耗时（TileLang 缓存）**：冷缓存时 Step 1 包含 TileLang GDN 算子编译，9B / 35B-A3B 约 160–210 s、27B 约 325 s，期间日志会暂时静默；监控停滞超时应设在 600 s 以上，并以 `iteration` 编号推进为准。
2. **首步与稳态 Loss**：随机初始化（`--allow-random-init`）下首步 LM Loss 应落在 9B `~13.27`、27B `~13.50`、35B-A3B `~12.85`，随后稳定下降。逐步对齐需固定初始权重和输入，单独核对 `Bubble + Offload` 与 `NoBubble` 的 loss 误差是否满足 `< 1e-3`。按上表日志，9B、27B、35B 的首步绝对差分别为 `0.00122`、`0.00469`、`0.01484`，这些短跑不能证明满足该标准。
3. **有效算力日志**：Rank 0 每步结束后应打印 `[vb_tflops]` JSON（含 `step_s`、`tokens_per_s_per_gpu`、`eff_tflops_per_gpu`、`vision_patches`）。
4. **显存水位**：开启 `Bubble + Offload` 后，最重 stage 的 `mem-max-allocated-gigabytes` 应显著低于 NoBubble 基线（9B ~39.2 GB、27B ~49.9 GB、35B-A3B ~52.3 GB，距离 80 GiB 有充足余量）。
5. **稳态步时**（`SEQ=8192, GBS=16`）：参考 Step 2–3 稳态值——9B `~11.2 s`、27B `~36.1–37.7 s`、35B-A3B `~26.0–28.9 s`。
6. **正常结束**：`train.exit_code` 为 `0`，`train.log` 末尾出现 `MegatronMIMO pretraining completed`，`skipped iterations: 0`、`nan iterations: 0`，`grad norm` 有限。

## 抓 Trace、分析 Bubble 甘特图与精准标定（可选）

再次提醒：**上面的三个脚本默认已带标定好的规划器参数，直接跑即可，不需要先抓 Trace**。当你需要**可视化验证 ViT 藏进 PP 气泡的效果**，或者**迁移到新模型 / 新 `PP` / 新序列长度 / 新硬件需要重新标定规划器容量与耗时斜率**时，按以下 3 步闭环操作：

### 第 1 步：单步抓 Trace（`TRACE_ON=1 TRACE_STEPS=3`）

> **经验提示**：建议每次只抓 **1 个稳态步**（如 `TRAIN_ITERS=3 TRACE_STEPS=3`，已设为脚本默认值）。在 MUSA / Kineto 下单步约 28 万 CPU op + 5 万设备 kernel（每卡 ~75–150 MB），可避免一次抓多步触发 MUPTI 缓冲区上限而丢失 device kernel 时间戳。

```bash
cd /path/to/training-musa-adaptor

# A) 抓 Bubble + Offload 单步 Trace
OUT=${OUT_ROOT:-./runs}/qwen35_9b_bubble_trace \
  TRAIN_ITERS=3 TRACE_ON=1 TRACE_STEPS=3 \
  bash examples/multi_modal_hetero/qwen35/run_qwen35_9b.sh

# B)（可选）抓 NoBubble 基线单步 Trace，用于左右对比甘特图和量取最纯净的 LLM 气泡宽度
OUT=${OUT_ROOT:-./runs}/qwen35_9b_nobubble_trace \
  VB_MODE=off VB_OFFLOAD=0 TRAIN_ITERS=3 TRACE_ON=1 TRACE_STEPS=3 \
  bash examples/multi_modal_hetero/qwen35/run_qwen35_9b.sh
```

运行结束后，8 张卡会在 `${OUT}/traces/` 下导出 `<RUN_NAME>_rank<r>.pt.trace.json`（Chrome Trace，可直接用 Perfetto 打开）和 `meta_rank<r>.jsonl`。

### 第 2 步：解析 Trace、画甘特图并自动输出标定建议

`plot_pp_gantt.py` 会自动识别 `PP` 级数与总卡数，并行调用 `parse_bd_trace.py` 解析全部 rank，打印每个 stage 的真实气泡宽度（`pre` / `aw0` / `ob`）、ViT 前反向气泡隐藏率以及**可直接复制的 `VB_V2_*` 标定环境变量**：

```bash
cd /path/to/training-musa-adaptor

# 单臂分析 Bubble + Offload
PYTHONPATH=src:examples/multi_modal_hetero "$PYTHON_BIN" \
  -m vit_bubble.scripts.plot_pp_gantt \
  --trace-run ${OUT_ROOT:-./runs}/qwen35_9b_bubble_trace \
  --arm-label "Bubble + Offload" \
  --step 3

# 与 NoBubble 左右对比 + 从纯 LLM 窗口生成最精准的标定参数
PYTHONPATH=src:examples/multi_modal_hetero "$PYTHON_BIN" \
  -m vit_bubble.scripts.plot_pp_gantt \
  --trace-run ${OUT_ROOT:-./runs}/qwen35_9b_bubble_trace \
  --baseline-trace-run ${OUT_ROOT:-./runs}/qwen35_9b_nobubble_trace \
  --arm-label "Bubble + Offload" \
  --baseline-label "NoBubble (WinPlan)" \
  --step 3
```

产物输出在 `${OUT}/figures/`：
- `gantt_overview_step3.png`：Full Step / Head（Warmup）/ Tail（Cooldown + P3）三视角逐 stage 甘特图；
- `compare_{full,head,tail}_step3.png`：NoBubble vs Bubble + Offload 左右对齐对比甘特图；
- `bubble_summary_step3.json`：结构化逐 stage 气泡宽度、ViT 隐藏率与标定建议。

### 第 3 步：看图并按需回填标定参数

- **看 Head 图**：青绿色 `ViT F at A hook` 块应落在早 stage 的 `aw0` 空白气泡中，不把 `LLM B` 往右推；
- **看 Tail 图**：蓝紫色 `ViT B/D hook` 块应落在晚 stage 的 `owner_b` 气泡中并在 `t = 0` 前收完；若某个 stage 尾部轻微溢出或相邻 stage 大量留空，直接把脚本输出的推荐环境变量粘贴到启动命令前即可（以下为 8 卡 Qwen3.5-9B `PP=4` 实测自动算出的示例值）：

```bash
VB_V2_PRE_CAP_MS=0,0,187,278 \
VB_V2_AW0_CAP_MS=1464,1031,597,0 \
VB_V2_BWD_CAP_MS=0,503,994,1483 \
VB_V2_LATE_BWD_CAP_MS=503 \
VB_V2_FWD_MS_PER_KPATCH=10.31 \
VB_V2_BWD_MS_PER_KPATCH=32.34 \
OUT=${OUT_ROOT:-./runs}/qwen35_9b_calibrated \
  bash examples/multi_modal_hetero/qwen35/run_qwen35_9b.sh
```

## 已知边界与验证范围

- 三个启动脚本默认带 `--allow-random-init`（按本地 HF 配置构造模型结构并由 Megatron 随机初始化权重），用于快速验证异构调度、显存水位、步时与 Loss 下降；加载真实 HF 预训练权重微调、长程收敛以及 checkpoint 保存/续训需按业务需求另行配置与验收（8 卡冷重启续训等价性已由 `tests/multi_modal_hetero/test_mimo_colocated_pp_bubble_resume.py` 验证通过）。
- `CP > 1` 场景下当前容器版 MT-TE / muDNN 存在原生 `Ternary::Run INVALID_PARAMETER` 限制（与是否开启 `multi_modal_hetero` 无关），单机脚本均默认 `cp=1`。
