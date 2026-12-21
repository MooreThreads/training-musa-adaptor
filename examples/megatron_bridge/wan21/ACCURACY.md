# Wan2.1-14B 的 S5000 与 H20 训练精度对齐

[返回 Wan2.1 示例](README.md) · [MFSDPv2 精度对齐复现 SOP](#mfsdpv2-精度对齐复现-sop) · [下载 TP2/CP4 逐步数据](accuracy/random_init_500.csv) · [下载 MFSDPv2 逐步数据](accuracy/mfsdp_v2_500.csv)

2026 年 12 月 10–11 日与 12 月 17 日，S5000 和 H20 各用单机 8 卡在 **TP2 / CP4 / SP** 与 **MFSDPv2（TP1 / CP4 / DP2）** 两种并行形态下训练 Wan2.1-T2V-14B。
两端加载同一份随机初始权重，按相同顺序重放输入，连续更新 500 步。以各自 H20 第一轮为参考，S5000 的平均绝对相对误差分别为：
- **TP2 / CP4 / SP**：**loss 0.02045%，grad norm 0.11335%**（H20 重跑噪声底 `0.02263%` / `0.13588%`）
- **MFSDPv2（TP1 / CP4 / DP2）**：**loss 0.02788%，grad norm 0.17741%**（H20 重跑噪声底 `0.02645%` / `0.15529%`）

两种并行形态下，S5000 与 H20 的差异均与 H20 同机重跑噪声底处于同一量级。

## 随机初始化组（TP2 / CP4 / SP）

H20 A、H20 B 是从同一份初始权重独立启动的两轮训练。S5000 只跑了一轮，表中前两行共用这轮结果。
三轮均完成 500 步，退出码为 0，逐步 loss 与 grad norm 均有限，无跳步、无 NaN。

| 待比较运行 | 参考运行 | loss MARE | grad norm MARE | loss P95 | grad norm P95 |
|---|---|---:|---:|---:|---:|
| **S5000** | **H20 A** | **0.02045%** | **0.11335%** | 0.07049% | 0.44608% |
| S5000 | H20 B | 0.02347% | 0.15048% | 0.08492% | 0.66677% |
| H20 B | H20 A | 0.02263% | 0.13588% | 0.08005% | 0.61397% |

对同一步的标量 `x` 和参考值 `r` 计算 `100 × abs(x - r) / abs(r)`。MARE 是这 500 个百分数的算术平均，
P95 是第 95 百分位数。包含第 1 步和全部预热步，参考值均非零。loss 取 Bridge 的
`lm loss`（flow matching），grad norm 取裁剪前的全局梯度范数，日志保留三位小数。

![Wan2.1-14B TP2/CP4 500 步跨平台精度对齐曲线与每 50 步平均绝对相对误差。](accuracy/random_init_500.jpg)

以 H20 A 为参考，S5000 在第 1–100 步的 loss / grad norm MARE 为 0.00166% / 0.00729%，
第 401–500 步为 0.04250% / 0.30997%。两项最大相对误差都出现在第 486 步，分别为
0.21202% 和 1.17022%。下表给出可直接核对的日志值。

| 步数 | H20 A loss | S5000 loss | H20 A grad norm | S5000 grad norm |
|---:|---:|---:|---:|---:|
| 1 | 6.505520 | 6.505656 | 20.301 | 20.302 |
| 486 | 2.137502 | 2.132970 | 11.109 | 10.979 |
| 500 | 1.194126 | 1.194739 | 6.866 | 6.866 |

## MFSDPv2 随机初始化组（TP1 / CP4 / DP2）

2026 年 12 月 17 日，在 8 × H20-3e 与 8 × MTT S5000 上对 MFSDPv2（`TP=1 / PP=1 / CP=4 / DP=2 / SP=False`，
`use_megatron_fsdp=True`，`megatron_fsdp_version=2`，`optim_grads_params`，`nccl_ub=False`，
`suggested_communication_unit_size=0`，`40/40` 个 `WanLayerWithAdaLN` 在 `dp_cp=8` 上做 `Shard(dim=0)` 全分片）
执行同等口径的 500 步跨平台精度对齐。两端均使用 `AttnBackend.flash`（`NVTE_FLASH_ATTN=1 NVTE_FUSED_ATTN=0 NVTE_UNFUSED_ATTN=0 NVTE_BATCH_MHA_P2P_COMM=1`）与相同训练超参（GBS 2，MBS 1，BF16，full/uniform/1 重计算，目标学习率 `9e-5`，预热 2,000 步）。

| 待比较运行 | 参考运行 | loss MARE | grad norm MARE | loss P95 | grad norm P95 |
|---|---|---:|---:|---:|---:|
| **S5000** | **H20 A** | **0.02788%** | **0.17741%** | 0.11771% | 0.89161% |
| S5000 | H20 B | 0.03602% | 0.23728% | 0.16505% | 1.29232% |
| H20 B | H20 A | 0.02645% | 0.15529% | 0.10685% | 0.73255% |

![Wan2.1-14B MFSDPv2 500 步跨平台精度对齐曲线与每 50 步平均绝对相对误差。](accuracy/mfsdp_v2_500.png)

- **分段与极值**：以 H20 A 为参考，S5000 在第 1–100 步的 loss / grad norm MARE 为 `0.00164% / 0.00715%`（H20 重跑为 `0.00150% / 0.00528%`），
  第 401–500 步为 `0.07442% / 0.58411%`（H20 重跑为 `0.07549% / 0.52701%`）。
  全程 500 步平均 loss 分别为 S5000 `2.4597` / H20 A `2.4598`（最大绝对差 `0.0066`，Pearson `r = 0.9999996`），
  平均 grad norm 分别为 `10.146` / `10.152`（最大绝对差 `0.239`，Pearson `r = 0.9999628`）；
  loss 最大相对误差出现在第 444 步（`0.35502%`），grad norm 最大相对误差出现在第 498 步（`2.39852%`）。
- **逐字节可比性校验**：在 MFSDPv2 分片前由 rank 0 在 CPU 按参数名以固定 `PCG64` 种子（`SEED=20261217`）
  按 `WanModel` 原生分布（40 层主干 `0.02` / `0.02/√80` / `1/√5120`，外围 `nn.Linear`/`nn.Conv3d` 为 `Uniform(-1/√fan_in, +1/√fan_in)`）
  生成并广播 855 个张量（14.29B 参数）。两端核验 **8/8 rank 逐字节一致**：
  - 分片前全量参数 `prewrap_hash`：`dc79d19eb19b857e4be4a86ec47da4e30b2a17fa5050a922f0db2318931010f1`
  - MFSDPv2 8 路分片后 `hash.0`（rank 0：`0a4b6db3931b49c0...`）
  - 第 1 步完整前向、反向、ReduceScatter 与 MFSDPv2 Adam 更新后的分片参数 `hash.1`（rank 0：`f103b02ef259240f...`）
  - 按 `pair_index = 2 × step + dp_rank` 重放的全部 500 步 × 8 rank 输入流 `inputs.rank*.jsonl`（DP0 ranks 0–3：`0542a56d...`；DP1 ranks 4–7：`d629d701...`）
- **S5000 同机 10 步重跑补充核验**：在 S5000 上独立重跑两轮 10 步 MFSDPv2，S5000 B 对 S5000 A 的 loss MARE 为 `0.000244%`、
  grad norm MARE 为 `0.000000%`（全部 10 步三位小数一致）、第 1 步参数哈希 `8/8` 一致、第 10 步抽样权重相对 L2 为 `0.00000102%`，
  与同窗口 H20 双轮噪声底（loss `0.000139%` / grad norm `0%`）处于同一量级。
- **步时与显存**：S5000 稳态约 `4.56 s/步`（峰值已分配 `35.85 GiB/卡`），H20 稳态约 `5.25 s/步`（峰值已分配 `36.08 GiB/卡`）。

| 步数 | H20 A loss | H20 B loss | S5000 loss | H20 A grad norm | H20 B grad norm | S5000 grad norm |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6.533156 | 6.533156 | 6.533118 | 11.046 | 11.046 | 11.046 |
| 100 | 2.260617 | 2.260801 | 2.260707 | 9.400 | 9.403 | 9.401 |
| 250 | 3.309037 | 3.309734 | 3.309083 | 19.607 | 19.610 | 19.608 |
| 444 | 1.329782 | 1.332134 | 1.325061 | 7.215 | 7.276 | 7.103 |
| 500 | 1.950151 | 1.951968 | 1.950281 | 6.343 | 6.310 | 6.293 |

## 如何保证两端可比

| 项目 | 实验设置 |
|---|---|
| 初始权重 | TP2/CP4 组在 H20 上以模型种子 `1234` 初始化并保存两个 TP 分片供三轮加载；MFSDPv2 组在 CPU 上按参数名以固定 `PCG64` 种子生成并核验 8/8 分片前后哈希。各轮均使用全新优化器状态。 |
| 训练配置 | 40 层，BF16，THD，`full / uniform / 1` 重计算，GBS 2，MBS 1。TP2 组为 TP2 / PP1 / CP4 / DP1 / SP 开；MFSDPv2 组为 TP1 / PP1 / CP4 / DP2 / SP 关。 |
| 优化器 | 梯度裁剪阈值 1.0，目标学习率 `9e-5`，预热 2,000 步，第 500 步调度后为 `2.25e-5`。TP2 组用 Bridge 分布式 Adam，MFSDPv2 组用 MFSDPv2 Adam。 |
| 视频与文本 | 循环使用 `FastVideo/openvid-wantrack-processed-v2`（版本 `bc20cf3f498a`）的 128 条样本。取中央连续 4 个 latent 帧，按 Wan VAE 逐通道归一化。形状 `[16, 4, 90, 160]`，空间 patch 为 2 × 2，每条 14,400 个视频 token，T5 文本补齐至 512。 |
| 随机输入 | microbatch 编号 `i` 从 0 开始（DP2 时 `i = 2 × step + dp_rank`）。CPU 上用 NumPy PCG64 生成 FP32 noise，用 PyTorch CPU 调用原配方采样 sigma 和 timestep。 |

TP2/CP4 组传输后校验两个初始分片的 SHA256，首次更新前 8 个对应 rank 参数哈希全匹配，1,000 个 microbatch 记录流 SHA256 均为
`3c21e25e5e85b87d8bf42c4132b5c4cb0ececed2df9ceb2936c084e3a84d0685`。MFSDPv2 组校验见上节。

两组实验均用独立对齐入口加载/生成共享权重并重放输入，沿用 Bridge 的 `WanForwardStep` 和训练循环。
MFSDPv2 组的无权重传输复现工具 [accuracy/align_mfsdp.py](accuracy/align_mfsdp.py) 与分步操作见下方 [MFSDPv2 精度对齐复现 SOP](#mfsdpv2-精度对齐复现-sop)。
[示例启动器](run_wan21_14b_bridge.sh) 默认使用本地 OpenVid-1M 的变长打包数据并在本机初始化，
仅设置 `TRAIN_ITERS=500` 不会重放上述固定样本与噪声序列。

## 预训练权重对照

以下各组加载 `Wan-AI/Wan2.1-T2V-14B-Diffusers` 的预训练 DiT 权重，均统计 500 步（TP2 / CP4 / SP）。
跨平台比较以相应的 H20 运行为参考，同机比较以各组 H20 第一轮为参考。

| 比较 | noise 生成方式 | 目标学习率 | loss MARE | grad norm MARE |
|---|---|---:|---:|---:|
| S5000 对 H20 | CPU 重放 | `9e-5` | 1.07989% | 27.64682% |
| H20 重跑 | CPU 重放 | `9e-5` | 1.10748% | 25.65841% |
| H20 重跑 | CPU 重放 | `9e-6` | 0.25115% | 43.79736% |
| S5000 对 H20 | 设备端 `torch.randn`，对齐网格 | `9e-5` | 1.06047% | 25.55775% |

- **学习率影响复现误差。** H20 两组第一轮的平均 loss 分别为 0.42895 和 0.42841。学习率降到 1/10 后，
  loss MARE 降低，但 grad norm MARE 升高。低学习率仅在 H20 上复测。
- **分母大小只能解释部分差异。** 原学习率下，H20 两轮逐步 loss 的平均绝对差从预训练组的 0.005593
  降至随机初始化组的 0.000464。随机初始化组的平均 loss 较大，绝对差也更小。
- **设备端 noise 单独比较。** 仅在 S5000 设置 `TORCH_ARCH_MP_COUNT=78` 和
  `TORCH_ARCH_MAXTHREADS_PER_MP=2048`，按 microbatch 重设设备生成器种子。两端 1,000 份
  FP32 noise 的整体相对 L2 误差为 `3.13e-7`，仍有浮点差异。这组使用了与 CPU 重放不同的噪声序列。

另做了 H20 确定性短测。固定输入重复执行默认 FusedAttention 反向时，观察到 self-attention 的
查询梯度 dQ 存在微小差异。设置 `NVTE_ALLOW_NONDETERMINISTIC_ALGO=0` 后，self-attention
切换到 FlashAttention。两轮各 100 步的 loss、grad norm 逐步相同，终态参数哈希也一致。
该开关改变了计算路径，短测无法将 500 步的全部误差归因于某个算子。

这次 H20 重跑提供了同一配置下的波动参照。单个种子、500 步预热窗口不足以判断长期收敛或制定通用验收阈值。

## 复核数据

在本示例目录使用 Python 3 标准库即可从 [TP2/CP4 配对表](accuracy/random_init_500.csv) 与
[MFSDPv2 配对表](accuracy/mfsdp_v2_500.csv) 重算主表的 MARE。每行对应一次优化器更新，`lr_logged` 是调度后的学习率。

```python
import csv
from statistics import mean


def check(csv_path):
    with open(csv_path, encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(r["step"]) for r in rows] == list(range(1, 501))

    def mare(run, ref, metric):
        x = [float(r[f"{run}_{metric}"]) for r in rows]
        y = [float(r[f"{ref}_{metric}"]) for r in rows]
        return 100 * mean(abs(a - b) / abs(b) for a, b in zip(x, y))

    print(f"=== {csv_path} ===")
    for run, ref in [("s5000", "h20_a"), ("s5000", "h20_b"), ("h20_b", "h20_a")]:
        print(run, ref, *(f"{mare(run, ref, m):.5f}%" for m in ("loss", "grad_norm")))


check("accuracy/random_init_500.csv")
check("accuracy/mfsdp_v2_500.csv")
```

### 实验环境与原始记录

| 组件 | NVIDIA H20-3e | MTT S5000 |
|---|---|---|
| PyTorch | `2.14.0a0+b2c75dd062.nv26.09` | `2.13.0.post1`，torch_musa `2.13.0.post1+ea6d1ac` |
| Megatron-Core / Bridge | `0.20.1`（`46c799abd`）/ `0.7.1`（`88617a367`） | `0.20.1`（参考源码 `f7aa73b`）/ `0.7.1+e5e4889` |
| Transformer Engine / attention | `2.21.0+7457e47d`（TP2 组 `auto`，MFSDPv2 组 FlashAttention） | `2.20.2+14b44a12`，FlashAttention，adaptor `3.0.0`（基线 `3fa0598`） |

以下路径用于在原实验机上查证。每轮目录内有 `train.log`、`exit.code`、`hash.0.rank*` 和 `inputs.rank*.jsonl`。

| 机器及实验根目录 | TP2/CP4 随机初始化组 | MFSDPv2 随机初始化组 | 预训练组 |
|---|---|---|---|
| H20，`mccx201` 的 `/mnt/nfs/jingyuan/` | `wan21_align_500_20261210/initlr201_1211/{scratch_a,scratch_b}` | `wan21_mfsdp_align_20261217/{h20_v2_a_500,h20_v2_b_500}` | `wan21_align_500_20261210/{fit01,repeat_h20_02}` |
| S5000，`worker35020` 的 `/data/` | `wan21_align_500_20261210/init201_s5000_1211/run500` | `wan21_mfsdp_align_20261217/{s5000_v2_a_500,s5000_v2_10,s5000_v2_10_b}` | `wan21_align_500_20261210/fit03` |

设备端 noise 对照在两端各自的 `wan21_align_500_20261210/native1211/native500/`，H20 确定性短测在 `why1211/det100a` 和 `why1211/det100b`。

## MFSDPv2 精度对齐复现 SOP

通过单文件工具 [accuracy/align_mfsdp.py](accuracy/align_mfsdp.py)（含语料下载、确定性运行与误差核验），**无需传输 28 GB 初始权重**，日常版本回归也**无需 H20** 即可直接对照本目录固化的 [mfsdp_v2_500.csv](accuracy/mfsdp_v2_500.csv) 完成对齐。

### 1. 准备 128 条公开对齐样本（一次性，需 `pyarrow` 与 ~5 GB 空间）

```bash
export ADAPTOR=/path/to/training-musa-adaptor
export ALIGN_WORK=/path/to/wan21_align  # 仓库外的可写目录

python3 "${ADAPTOR}/examples/megatron_bridge/wan21/accuracy/align_mfsdp.py" \
    --prepare "${ALIGN_WORK}"
```

脚本自动下载并校验 `FastVideo/openvid-wantrack-processed-v2@bc20cf3f498a` 的 4 个 Parquet，提取 128 条样本并校验 `corpus/manifest.json` SHA256 为 `cd9d51ac38591a45017160828fa7fc649100147a3b5173863d0c83a30af00c14`（已有 Parquet 可追加 `--skip-download`）。

### 2. 在 S5000（8 卡 MUSA）运行对齐

复用主启动器（自动隔离 `core_build`、设置 MFSDPv2 与 FlashAttention 环境变量），建议先跑 10 步冒烟（~2 min），再跑 500 步完整对齐（~40 min）：

```bash
mthreads-gmi  # 确认 8 卡空闲
export PYTHON_BIN="$(command -v python3)"
launcher="${ADAPTOR}/examples/megatron_bridge/wan21/run_wan21_14b_bridge.sh"

# 10 步快速核验
ALIGN_CORPUS="${ALIGN_WORK}/corpus" TRAIN_ITERS=10 \
    OUT="$ALIGN_WORK/s5000_10_$(date +%Y%m%d_%H%M%S)" bash "$launcher"

# 500 步完整对齐
S5000_OUT="$ALIGN_WORK/s5000_500_$(date +%Y%m%d_%H%M%S)"
ALIGN_CORPUS="${ALIGN_WORK}/corpus" TRAIN_ITERS=500 \
    OUT="$S5000_OUT" bash "$launcher"
```

### 3. （可选）在 H20（8 卡 CUDA）重建双轮基准

仅当升级大版本框架或修改并行/超参需重测 H20 噪声底时执行（以不同 `H20_OUT` 跑两轮 A/B）：

```bash
H20_OUT="$ALIGN_WORK/h20_500_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$H20_OUT"
docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "${ADAPTOR}/examples/megatron_bridge/wan21/accuracy/align_mfsdp.py:/workspace/align_mfsdp.py:ro" \
    -v "${ALIGN_WORK}:/workspace/align_work:ro" \
    -v "${H20_OUT}:/workspace/out" \
    -e TORCHDYNAMO_DISABLE=1 -e NVTE_FLASH_ATTN=1 -e NVTE_FUSED_ATTN=0 \
    -e NVTE_UNFUSED_ATTN=0 -e NVTE_BATCH_MHA_P2P_COMM=1 \
    nvcr.io/nvidia/nemo:26.10.01 \
    bash -lc 'set -o pipefail; unset CUDA_DEVICE_MAX_CONNECTIONS; python -m torch.distributed.run --standalone --nproc_per_node=8 \
        /workspace/align_mfsdp.py --device cuda --corpus /workspace/align_work/corpus \
        --output-path /workspace/out --train-iters 500 2>&1 | tee /workspace/out/train.log'
```

### 4. 自动校验哈希与计算误差

```bash
# 模式 A：对照仓库内的 H20 基准 CSV。只跑了 10 步时，将 S5000_OUT 设为对应的 10 步目录
python3 "${ADAPTOR}/examples/megatron_bridge/wan21/accuracy/align_mfsdp.py" \
    --compare "$S5000_OUT"

# 模式 B：双机实测目录交叉对比（S5000 vs H20 A）
python3 "${ADAPTOR}/examples/megatron_bridge/wan21/accuracy/align_mfsdp.py" \
    --compare /path/to/s5000_500 --ref-run /path/to/h20_a_500
```

验收要点：
- `prewrap_hash`（`dc79d19eb19b857e...`）、`hash.0`（rank 0 `0a4b6db3931b49c0...`）与 `inputs.rank*.jsonl` 全部 `[PASS]`，且日志 0 skipped / 0 NaN；
- 10 步核验：loss MARE `< 0.005%`、grad norm MARE `< 0.02%`、`hash.1` 匹配（实测基准 `0.00056% / 0.00175%`）；
- 500 步完整对齐：loss 与 grad norm MARE 与 H20 同机噪声底（`0.02645% / 0.15529%`）处于同一量级（实测基准 `0.02788% / 0.17741%`）。
