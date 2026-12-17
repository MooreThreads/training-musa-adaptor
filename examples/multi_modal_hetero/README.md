# 多模态异构并行（WinPlan + ViT-in-PP-Bubble + Offload）

[项目首页](../../README.md) · [兼容性](../../docs/compatibility.md) · [Qwen3.5-VL 运行 SOP](qwen35/README.md)

**多模态异构**是一套面向多模态大模型（MLLM）训练的异构并行调度方案。它的核心思路是：**把视觉编码器（ViT）与语言模型（LLM）的并行策略彻底解耦**——让 LLM 沿用最适合自己的深流水线 / 专家并行（如 `PP8`、`PP4+EP2`），让 ViT 扩展到全卡做数据并行，再进一步将 ViT 计算藏入 LLM 的流水线气泡中，兼顾高吞吐与显存余量。

> **快速上手**：如需直接在 8 × MTT S5000 上运行 Qwen3.5-VL（9B / 27B / 35B-A3B），直接查阅 [Qwen3.5-VL 运行 SOP](qwen35/README.md)（内置标定好的默认调度参数，开箱即跑）。

---

## 1. 动机：传统 5D 并行的三大痛点

在传统 **5D 并行**（如 Megatron-Bridge 默认的 5D 耦合并行策略）中，ViT 固定挂在 LLM 的 **PP Stage 0** 上并强行沿用 LLM 的并行布局。在深 PP / 大 EP 训练场景下，这会普遍引发三个瓶颈：

1. **ViT 算力被困在 Stage 0**：LLM 采用深流水线（如 `PP8`）时，ViT 只能跑在 `1/PP` 的卡上，其余 `PP-1` 个 stage 无法分担视觉计算，Stage 0 成为整条流水线的绝对瓶颈。
2. **动态视觉负载引发 Straggler 与显存抖动**：真实图文/文档数据中，各样本的 vision token 数量方差极大；数据层 Packing 无法同时对齐“总序列长”和“视觉占比”两个正交维度，重样本所在的 micro-batch 会拖慢整条 1F1B 流水线并导致 Stage 0 显存骤升。
3. **破坏纯文本预训练布局**：为给 Stage 0 上的 ViT 腾出算力与显存，被迫对 LLM 做极端非均匀切层（如 27B `PP8` 下 Stage 0 只放 1 层 LLM），无法直接复用纯文本阶段已调优的并行策略。

![传统 5D 并行与三段式多模态异构对比](assets/plain_vs_mimo_3phase.png)

---

## 2. 核心原理：四层递进设计

1. **三段式多模态异构**（`Phase 1 ViT 前向 → Phase 2 LLM 1F1B → Phase 3 ViT 反向`）
   将 ViT 从 1F1B 中拆出，扩展到全部 GPU 做纯数据并行，LLM 恢复均衡切层。但基础三段式会把 ViT 变成两段不与 LLM 重叠的全局同步阶段，且 Phase 2 需跨微批保留激活。
2. **WinPlan（GBS 级窗口负载均衡）**
   按窗口先只读图像尺寸 `grid_thw`（Lazy Decode），在 CPU 侧用确定性 `partition_minmax` 将所有图像连续均分给各卡，每张卡仅解码并编码自己的分片，经单向 `gather` / `scatter` 与 Stage 0 交换，消除跨样本负载不均。
3. **ViT-in-PP-Bubble（气泡藏算）**
   三段式多模态异构的 1F1B 流水线在启动与收尾阶段留有四类天然且不对称的结构性气泡（`pre`、`aw0`、`cd_hook`、`owner_b`）：

   ![三段式多模态异构中的四类结构性气泡](assets/pp_bubbles_before.png)

   **动态气泡调度器（`DecoupledWinPlanPlanner`）** 每步读取真实 `grid_thw`，基于标定好的窗口容量与 ViT 耗时预测（内置默认参数开箱可用，也支持抓 Trace 精调）动态排程：早 stage 的 `aw0` 大气泡塞入 ViT `no_grad` 前向，晚 stage 的 `cd_hook` / `owner_b` 大气泡塞入 ViT 反向（支持前反向跨 stage 解耦执行），将 ViT 计算藏进气泡，大幅压缩 Phase 1 / Phase 3 关键路径：

   ![开启 ViT-in-PP-Bubble 气泡调度后的实测 PP 甘特图](assets/pp_bubbles_hybrid_gantt.png)

4. **Async Encoder Offload**
   在 LLM 主阶段（Phase 2）将 ViT 的参数、梯度缓冲与激活异步卸载到 Host 内存，在 Cooldown 反向到来前按提前量异步预取回显存，抵消多微批驻留带来的峰值显存压力。

---

## 3. 实测效果与适用边界

以下实测均在 **MTT S5000** 集群（单机 8 卡 / 双机 16 卡，400G RoCE）上以 **Megatron-Bridge**（传统 5D 并行）为对照完成。

### 3.1 DCVLM 8K 端到端性能与逐级消融（Qwen3.8-27B，16 卡，PP8 × DP2）

![27B DCVLM 8K 有效算力与 GBS128 四档递进步时](assets/perf_27b_dcvlm.png)

- **GBS128 四档递进拆解**（第 5–16 步均值）：
  - `Megatron-Bridge`：**62.30 s/步**（`172.8 TFLOP/s/GPU`）
  - `三段式异构`：59.94 s/步（`-2.36 s`，`179.6 TFLOP/s/GPU`）
  - `+ WinPlan`：57.58 s/步（`-2.36 s`，`186.9 TFLOP/s/GPU`）
  - `+ Bubble`：**54.71 s/步**（`-2.87 s`，**`196.7 TFLOP/s/GPU`**，相对 Megatron-Bridge **吞吐 +13.87%**）
- **三档 GBS 吞吐提升（vs Megatron-Bridge）**：GBS 64 / 128 / 256 分别提升 **+14.93% / +13.87% / +11.75%**，GBS256 有效算力达 **203.26 TFLOP/s/GPU**（Megatron-Bridge 为 181.89）。

### 3.2 多模型、多数据分布对照与适用边界

| 数据集与特点 | 模型与配置 | Megatron-Bridge 步时 | 多模态异构步时 | 步时减少 |
|---|---|---:|---:|---:|
| **olmOCR**（不均文档，视觉占比 ~57%，CV ≈ 0.29） | 9B（8 卡，PP2/DP4，GBS64） | 21.13 s | **18.28 s** | **-13.5%** |
| **olmOCR**（同上） | 27B（16 卡，PP8/DP2，GBS128） | 73.85 s | **53.32 s** | **-27.8%** |
| **olmOCR**（同上） | 35B-A3B（16 卡，PP2/DP8/EP8，GBS128） | 25.93 s | **22.64 s** | **-12.7%** |
| **MVBench**（48 帧完全均匀视频，CV = 0） | 9B / 27B / 35B-A3B（16 卡，GBS128） | 19.51 / 57.36 / 22.82 s | **18.83 / 56.38 / 21.77 s** | **-1.7% ~ -4.6%** |

> **适用边界**：**PP 越深、视觉占比越高、样本间视觉负载越不均（CV 越高），多模态异构收益越大**。在受控 CV 消融中（CV 从 `0` 升至 `0.75`），27B Megatron-Bridge 步时恶化 **+48.3%**，而多模态异构仅波动 **+0.1%**；在浅 PP 且完全均匀的数据上收益较小，此时需要配合 ViT-in-PP-Bubble 进一步压掉三段式固定同步开销。

### 3.3 500 步精度对齐

在 Qwen3.8-27B / DCVLM 8K / GBS64 下，Megatron-Bridge 与多模态异构（含 WinPlan + ViT-in-PP-Bubble）从完全一致的 Step-0 权重与数据顺序出发跑满 **500 步（32,000 个 pack）**：**0 skip、0 NaN**，逐步 loss 平均绝对相对误差 **0.1262%**（中位误差 **0.0807%**），全程步时下降 13.50%（吞吐 **+15.60%**）。

![Qwen3.8-27B 500 步 Loss 对齐曲线](assets/loss500_alignment.png)

---

## 4. 如何使用

| 入口 | 用途 |
|---|---|
| [qwen35/README.md](qwen35/README.md) | **Qwen3.5-VL 运行 SOP**：含 9B / 27B / 35B-A3B 三个单机 8 卡一键脚本、后台检查项与可选抓 Trace 标定流程 |
| [run_colocated_bubble_benchmark.py](run_colocated_bubble_benchmark.py) | 零下载、纯合成的 5 模式对比与续训等价校验脚本 |
| [variable_vlm_mock.py](variable_vlm_mock.py) | 变分辨率合成多模态数据生成器（供上述基准脚本使用） |

- **启用方式**：安装 `training-musa-adaptor` 后与普通补丁一样**默认开启**（`import megatron.bridge` 时自动生效），无需额外开关。

- **零下载 8 卡快速验通**：

```bash
cd /path/to/training-musa-adaptor
PYTHONPATH=$PWD/src \
  /opt/venvs/py312/bin/python -m torch.distributed.run --standalone --nproc_per_node=8 \
  examples/multi_modal_hetero/run_colocated_bubble_benchmark.py \
  --pp 4 --dp 2 --steps 3 --num-microbatches 8
```
