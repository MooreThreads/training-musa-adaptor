# ViT-in-PP-Bubble：多模态流水线气泡计算重叠（Megatron-MIMO）

本目录提供面向多模态大模型训练（**Qwen3.8-27B Dense** 与 **Qwen3.5-35B-A3B MoE**）的 **ViT-in-Bubble 在线气泡调度系统**、**跨 MB 视觉负载均衡**、**Schedule-Aware Offload v2** 以及 **MTT S5000 MUSA 算子优化**，帮助团队成员快速理解原理并一键复现实验。

---

## 1. 背景与核心思路

在深流水线并行（Deep PP，如 `PP=8`）叠加真实多图混合打包数据（如 **DCVLM 8K**）的多模态训练中，朴素把 ViT 放在 Stage 0 会遇到两类核心瓶颈：

1. **1F1B 流水线气泡的“首尾镜像错位”**：主力前向气泡（首反向窗）集中在浅层 Stage 0，主力反向气泡（排空尾窗）集中在深层 Stage $P-1$。若强行要求同一微批的 ViT 前反向落在同一张卡上，首尾两块互补空档无法同时吃满。
2. **每步视觉负载剧烈波动**：即便 8K LLM 序列填包率达到 99.5%，单包视觉 patch 数仍在 `4.5K–30.4K`（近 6.7 倍）之间剧烈波动，静态写死的排程极易在大图步溢流、小图步留空。

**ViT-in-Bubble** 通过四项协同技术解决上述瓶颈：

- **离线标定 + 在线纯 CPU 动态排期（`planner/decoupled_winplan.py`）**：
  - **训练开始前（离线标定一次）**：按模型/切层标定各 Stage 四类气泡预算、各路径 ViT 单位墙钟速率（`ms/kpatch`）以及两层显存护栏；换模型或切层时只需调整环境变量，调度代码零改动。
  - **训练中每一步（在线纯 CPU 计算，`< 0.5 ms/步`，零跨卡控制通信）**：同副本各卡读取完全一致的主机侧图片尺寸（`grid_thw`），独立算出逐 bit 一致的 `StepSchedule` IR，并在发车前于 CPU 端静态校验计算 exact-once 守恒、因果依赖与 P2P 1-to-1 配对防死锁。
- **零额外算量的前反向跨卡解耦（`schedule/engine.py`）**：
  - 由于默认 ViT 训练本身开启重算（总算量 $2F+1B$），解耦时浅层卡在气泡中只跑 `torch.no_grad()` 前向（$1F$，无需保存激活），把视觉 embedding 传给 LLM；深层卡收到梯度后利用排空阶段腾出的大块空闲显存，从原始像素本地重建前向并完成反向（$1F+1B$），**总计算量仍为 $2F+1B$ 分毫不增**，同时释放出完整的跨卡排期自由度；当同卡同时具备合适的前、反向窗口时，仍优先同卡留图复用以省去一次前向。
- **四类窗口填充 + 跨 MB 视觉负载均衡（`planner/winplan.py`）**：
  - 按顺序填充**冷却短窗**（单微批按图片边界 min-max 切 1–4 块）、**排空尾窗**（精确 0/1 背包，填充率约 99%）、**首反向窗**与**首前向窗**；超出气泡容量的前反向平滑回流至 Phase 1/3，由**跨 MB 视觉负载均衡**按图片/帧粒度均摊至全卡。
- **Schedule-Aware Offload v2 与 MUSA S5000 算子优化（`musa_ops/`）**：
  - `BubbleVitOffload` 在 LLM 1F1B 期间将 ViT 激活、权重与梯度卸载至主机内存，并在每张卡首个 ViT 反向窗口到达前按调度表精准预取回显存；
  - 配合两层显存护栏（排期阶段拦截超大微批；执行阶段按 patch 量分 `≤29K` 免重算 / `29K–36K` 局部重算 / `>36K` 全均匀重算三档自适应降级）；
  - 集成 Direct TE Varlen FlashAttention、ViT Head-Dim `72→80` 对齐、线性 PatchEmbed、逐 Stage 选择性 LLM 重算（`VB_V2_STAGE_RC_INDICES`）、FP16 优化器状态、高水位显存缓存释放与每步精确有效算力统计（`metrics/tflops.py`）。

---

## 2. 实测性能与精度汇总（16× MTT S5000，DCVLM 8K B20）

### 2.1 Qwen3.8-27B（`PP=8 × DP=2`，8 网卡正式对照）

| GBS | Plain 步时 / 有效算力 | ViT-in-Bubble 步时 / 有效算力 | 吞吐提升 | 峰值 Allocated 显存（Plain vs ViT-in-Bubble） |
| ---: | :---: | :---: | :---: | :---: |
| **64** | `34.065 s` / `157.94 TF` | **`29.640 s` / `181.60 TF`** | **+14.93%** | `78.71 GB` vs **`75.57 GB`**（`-3.14 GB`） |
| **128** | `62.298 s` / `172.76 TF` | **`54.710 s` / `196.72 TF`** | **+13.87%** | `78.72 GB` vs **`75.55 GB`**（`-3.17 GB`） |
| **256** | `118.312 s` / `181.89 TF` | **`105.871 s` / `203.26 TF`** | **+11.75%** | `78.75 GB` vs **`75.25 GB`**（`-3.50 GB`） |

- **500 步精度对齐（GBS 64，32,000 packs）**：第 1–2 步训练 Loss 与 Plain **逐 bit 完全一致**；全程 500 步 Loss 平均绝对相对误差（MARE）仅 **`0.1262%`**（中位数 `0.0807%`），**零 skip、零 NaN**。
- **Qwen3.5-35B-A3B MoE（`PP=2 × DP=8 × EP=8`，DeepEP SM60，GBS 128）**：支持开箱即用，峰值 Allocated 显存较 Plain 降低 **6.0 GB**（`79.59 → 73.57 GB`）。

### 2.2 本次发布版代码 4×50 步全量实机验证（20+26 双机，对称 7 RoCE 网卡）

在合入清理后的主仓代码上连续跑满 **4 组 × 50 步（共 200 步，0 skip / 0 NaN / 0 OOM）**：

| Preset | 稳态步时（中位 / 剔首次分桶 JIT 均值） | 有效算力 (`eff TFLOP/s/GPU`) | 峰值 Allocated 显存 | 首步 Loss（与历史逐 bit 对齐） |
| --- | :---: | :---: | :---: | :---: |
| `qwen35-35b-dcvlm` (GBS 128) | `22.032 s` / `22.048 s` | `82.92 TF` | `77.18 GB` | `1.868403` |
| `qwen38-27b-dcvlm-gbs64` | `29.809 s` / `29.838 s` | `180.35 TF` | `75.52 GB` | `1.926837` |
| `qwen38-27b-dcvlm-gbs128` | `55.176 s` / `55.314 s` | `194.59 TF` | `75.55 GB` | `1.955727` |
| `qwen38-27b-dcvlm-gbs256` | `107.259 s` / `107.408 s` | `200.40 TF` | `75.71 GB` | `1.936204` |

---

## 3. 目录结构

```text
vit_bubble/
├── entry.py                    # 统一训练入口（算子补丁 + 气泡调度引擎 + TFLOPS 计时循环）
├── config.py                   # 强类型配置（EngineConfig / MusaOpsConfig）
├── event_logging.py            # 结构化事件日志
├── planner/
│   ├── decoupled_winplan.py    # 在线纯 CPU 前反向解耦 + 0/1 背包气泡调度器
│   └── winplan.py              # 跨 MB 视觉负载均衡 & 图片边界 min-max 切块
├── schedule/
│   ├── ir.py                   # StepSchedule IR 与 CPU 静态合法性校验
│   ├── engine.py               # BubbleScheduleEngine 执行引擎与自适应重算护栏
│   ├── transport.py            # ReplicaTransport 跨卡 P2P、ChunkLedger、StepTimer
│   └── data_pipeline.py        # 异步图像预取与非 packed 数据窗口 collate
├── data/
│   ├── b20_training.py         # DCVLM 8K B20 打包数据流与 packed GDN 绑定
│   ├── cached_loader.py        # CachedPackedDataset 与在线图像解码
│   └── packed_runtime.py       # Packed THD 序列与 GDN 运行时封装
├── musa_ops/
│   ├── vit_offload.py          # Schedule-Aware Offload v2（BubbleVitOffload）
│   ├── patches.py              # MUSA ViT/LLM/优化器算子优化补丁
│   ├── fp16scale_batch.py      # 批量 FP16 梯度缩放
│   └── packed_warmup.py        # Rank-0 串行预热 TileLang packed GDN 缓存
├── metrics/
│   └── tflops.py               # Qwen3.8-27B & Qwen3.5-35B-A3B 精确有效算力统计
├── scripts/
│   ├── prepare_run.py          # 冻结 run_spec.json 配置生成器（5 个标准 preset）
│   ├── run_node.sh             # 多机 MTT S5000 启动脚本
│   ├── entry_trace.py          # 可选 torch profiler Trace 抓取包装器（--trace-step）
│   └── plot_pp_gantt.py        # 基于 Trace 生成流水线甘特图
└── tests/
    └── test_vit_bubble.py      # 纯 CPU 单元测试套件
```

---

## 4. 如何复现实验

### 4.1 前置环境与三仓依赖

- **运行环境**：已安装 `training-musa-adaptor`（自动激活 `multi_modal_hetero` 套件）、未修改的 `Megatron-Core 0.20.x` 与 `Megatron-Bridge 0.7.x`。
- **模型与数据路径**（通过 `prepare_run.py` 参数或环境变量传入）：
  - `--hf-model` / `--processor-path` / `--pretrained-checkpoint`：本地模型与 MIMO checkpoint 路径；
  - `--dataset-path` / `--dcvlm-cache`：本地 DCVLM 8K 数据集与 B20 打包索引缓存路径。

### 4.2 第一步：运行纯 CPU 单元测试

在 `training-musa-adaptor` 仓库根目录执行：

```bash
python3 -m pytest -v tests/multi_modal_hetero/test_vit_bubble.py
```

### 4.3 第二步：生成实验配置（`run_spec.json`）

`scripts/prepare_run.py` 内置 5 个开箱即用的标准 preset：

| Preset | 模型与并行配置 | GBS | 默认步数 | 说明 |
| --- | --- | ---: | ---: | --- |
| `qwen38-27b-dcvlm-gbs64` | Qwen3.8-27B（`PP8 × DP2`） | 64 | 32 | 在线 ViT-in-Bubble + 跨 MB 均衡 + Offload v2 |
| `qwen38-27b-dcvlm-gbs128` | Qwen3.8-27B（`PP8 × DP2`） | 128 | 16 | 27B 主性能基准 preset |
| `qwen38-27b-dcvlm-gbs256` | Qwen3.8-27B（`PP8 × DP2`） | 256 | 8 | 已内置 `VB_V2_P3_WIN_MAX_PATCHES=16000` Stage 0 护栏 |
| `qwen38-27b-dcvlm-nobubble` | Qwen3.8-27B（`PP8 × DP2`） | 128 | 16 | 无气泡 + 跨 MB 均衡对照组（全部气泡预算置 0） |
| `qwen35-35b-dcvlm` | Qwen3.5-35B-A3B（`PP2 × DP8 × EP8`） | 128 | 12 | DeepEP SM60 + `pp_node` rankmap |

以 **Qwen3.8-27B GBS 128**（假设 Node 0 IP 为 `10.20.35.20`）为例：

```bash
PYTHONPATH=src:examples/multi_modal_hetero python3 -m vit_bubble.scripts.prepare_run \
  --preset qwen38-27b-dcvlm-gbs128 \
  --output ./runs/repro_27b_gbs128 \
  --hf-model "${HF_MODEL}" \
  --processor-path "${HF_PROC}" \
  --pretrained-checkpoint "${PRETRAINED_CKPT}" \
  --dataset-path "${DATASET_ROOT}" \
  --dcvlm-cache "${DCVLM_CACHE}" \
  --master-addr 10.20.35.20 \
  --master-port 36920 \
  --iters 16
```

- 快速冒烟验证可改传 `--iters 5`；
- 若需抓取某一步的 torch profiler Trace，可附加 `--trace-step 16`。

### 4.4 第三步：双机拉起训练

在 Node 0 和 Node 1 容器中分别执行（通过 `VB_TRAIN_SCRIPT` 指定训练入口脚本路径，若在仓库根目录运行则自动定位 `examples/multi_modal_hetero/qwen35/finetune_qwen35_vl.py`）：

```bash
# Node 0（主节点）
bash examples/multi_modal_hetero/vit_bubble/scripts/run_node.sh ./runs/repro_27b_gbs128/run_spec.json 0

# Node 1
bash examples/multi_modal_hetero/vit_bubble/scripts/run_node.sh ./runs/repro_27b_gbs128/run_spec.json 1
```

> **网卡对称提示**：`run_node.sh` 默认 `MCCL_IB_HCA=^=mlx5_0,mlx5_1,mlx5_bond_0`。如果某台机器存在物理 `DOWN` 的计算 RoCE 网卡（例如某节点 `ens8np0` 掉线），请在启动前通过 `MCCL_IB_HCA` 在双机对称屏蔽同一轨道网卡，确保两端有效 HCA 数量一致、MCCL 建环正常。

### 4.5 第四步：查看性能、精度、显存与甘特图

- **逐 step 步时与有效算力（TFLOP/s/GPU）**：
  ```bash
  grep "vb_tflops" ./runs/repro_27b_gbs128/train.node0.log
  ```
- **训练 Loss、Grad Norm 与稳定性（由最后 PP Stage 所在节点打印）**：
  ```bash
  grep "lm loss" ./runs/repro_27b_gbs128/train.node1.log
  ```
- **逐卡显存峰值（Allocated / Reserved）**：
  查看 `<output>/memory/mem_rank*.jsonl`（记录 `step_start / after_enc / llm_start / llm_end / bwd_end` 五个阶段）。
- **绘制流水线甘特图（启用 `--trace-step` 后）**：
  ```bash
  PYTHONPATH=src:examples/multi_modal_hetero python3 -m vit_bubble.scripts.plot_pp_gantt --help
  ```

---

## 5. 适配新模型与新切层的关键标定参数

迁移至其他多模态模型或不同 PP 切分时，只需通过环境变量覆写以下标定参数，无需改动调度核心代码：

- **四类气泡预算（ms）**：`VB_V2_PRE_CAP_MS`、`VB_V2_AW0_CAP_MS`、`VB_V2_BWD_CAP_MS`、`VB_V2_LATE_BWD_CAP_MS`、`VB_V2_CD_CAP_MS`
- **ViT 单位墙钟速率（ms/kpatch）**：`VB_V2_FWD_MS_PER_KPATCH`、`VB_V2_COUPLED_BWD_MS_PER_KPATCH`、`VB_V2_BWD_MS_PER_KPATCH`、`VB_V2_CD_MS_PER_KPATCH`
- **两层显存护栏与重算配置**：
  - `VB_V2_DECOUPLED_NORC_MAX_PATCHES`（默认 `29000`）：解耦反向免重算阈值（`≤29K` 免重算、`29K–36K` 局部重算 `block 9`、`>36K` 全均匀重算 `uniform 9`）。
  - `VB_V2_P3_WIN_MAX_PATCHES`（GBS 64/128 默认 `24000`，GBS 256 默认 `16000`）：Phase 3 尾部切块 patch 上限。
  - `VB_V2_STAGE_RC_INDICES`（如 `5:1,2,3,5`）：按 Stage 精确指定重算层号（跳过 FullAttn 层，兼顾吞吐与显存安全）。
  - `VB_V2_CACHE_WATERMARK_GB`（默认 `76.0`）：仅当 Reserved 显存越过水位线时触发 `empty_cache()`。
