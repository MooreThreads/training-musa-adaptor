# Wan2.1-14B 的 S5000 与 H20 训练精度对齐

[返回 Wan2.1 示例](README.md) · [下载随机初始化组的逐步数据](accuracy/random_init_500.csv)

2026 年 12 月 10–11 日，S5000 和 H20 各用单机 8 卡训练 Wan2.1-T2V-14B。
两端加载同一份随机初始权重，按相同顺序重放输入，连续更新 500 步。以 H20 第一轮为参考，
S5000 的平均绝对相对误差为 **loss 0.02045%，grad norm 0.11335%**。
两项都与这次 H20 重跑的差异处于同一量级。

## 随机初始化组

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

## 如何保证两端可比

| 项目 | 实验设置 |
|---|---|
| 初始权重 | 在 H20 上以模型种子 `1234` 初始化一次，保存两个 TP 分片。三轮都加载这两个文件，使用全新的优化器状态。 |
| 训练配置 | 40 层，BF16，THD，TP2 / PP1 / CP4 / DP1，开启 SP，按 `full / uniform / 1` 重计算。GBS 2，MBS 1，每步两个 microbatch。 |
| 优化器 | 分布式 Adam，梯度裁剪阈值 1.0。目标学习率 `9e-5`，预热 2,000 步。三轮学习率逐步相同，第 500 步调度后为 `2.25e-5`。 |
| 视频与文本 | 循环使用 `FastVideo/openvid-wantrack-processed-v2`（版本 `bc20cf3f498a`）的 128 条样本。取中央连续 4 个 latent 帧，按 Wan VAE 逐通道归一化。形状 `[16, 4, 90, 160]`，空间 patch 为 2 × 2，每条 14,400 个视频 token，T5 文本补齐至 512。 |
| 随机输入 | microbatch 编号 `i` 从 0 开始。CPU 上用 NumPy PCG64 与种子 `20261210 + 2*i` 生成 FP32 noise，用 PyTorch CPU 与种子 `20261210 + 2*i + 1` 调用原配方采样 sigma 和 timestep。 |

传输后校验两个文件的 SHA256。首次更新前，按参数名排序，对名称、形状和全部参数字节计算哈希，
三轮的 8 个对应 rank 均匹配。每个 rank 另记录 1,000 个 microbatch 的样本序号、视频与文本摘要、
noise 摘要、sigma 和 timestep。所有记录流的 SHA256 均为
`3c21e25e5e85b87d8bf42c4132b5c4cb0ececed2df9ceb2936c084e3a84d0685`。

本组用独立实验入口加载权重、重放输入，沿用 Bridge 的 `WanForwardStep` 和训练循环。
[示例启动器](run_wan21_14b_bridge.sh) 默认使用本地 OpenVid-1M 的变长打包数据并在本机初始化。
仅设置 `TRAIN_ITERS=500` 无法复现上述输入。此次跨平台结果仅覆盖 TP2/CP4/SP，未测 MFSDPv2 的跨平台精度。

## 预训练权重对照

以下各组加载 `Wan-AI/Wan2.1-T2V-14B-Diffusers` 的预训练 DiT 权重，均统计 500 步。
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

这次 H20 重跑提供了同一配置下的波动参照。单个种子、一次 S5000 训练和 500 步预热窗口，
无法估计 S5000 自身的重复性，也不足以判断长期收敛或制定通用验收阈值。

## 复核数据

在本示例目录使用 Python 3 标准库即可从 [500 步配对表](accuracy/random_init_500.csv) 重算主表的 MARE。
每行对应一次优化器更新，`lr_logged` 是调度后的学习率。

```python
import csv
from statistics import mean

with open("accuracy/random_init_500.csv", encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream))
assert [int(r["step"]) for r in rows] == list(range(1, 501))


def mare(run, ref, metric):
    x = [float(r[f"{run}_{metric}"]) for r in rows]
    y = [float(r[f"{ref}_{metric}"]) for r in rows]
    return 100 * mean(abs(a - b) / abs(b) for a, b in zip(x, y))


for run, ref in [("s5000", "h20_a"), ("s5000", "h20_b"), ("h20_b", "h20_a")]:
    print(run, ref, *(f"{mare(run, ref, m):.5f}%" for m in ("loss", "grad_norm")))
```

### 实验环境与原始记录

| 组件 | NVIDIA H20-3e | MTT S5000 |
|---|---|---|
| PyTorch | `2.14.0a0+b2c75dd062.nv26.09` | `2.13.0.post1`，torch_musa `2.13.0.post1+ea6d1ac` |
| Megatron-Core / Bridge | `0.20.1`（`46c799abd`）/ `0.7.1`（`88617a367`） | `0.20.1`（参考源码 `f7aa73b`）/ `0.7.1+e5e4889` |
| Transformer Engine / attention | `2.21.0+7457e47d`，auto | `2.20.2+14b44a12`，FlashAttention，adaptor `3.0.0`（基线 `3fa0598`） |

以下路径用于在原实验机上查证。每轮目录内有 `train.log`、`exit.code`、`hash.0.rank*` 和 `inputs.rank*.jsonl`。

| 机器及实验根目录 | 随机初始化组 | 预训练组 |
|---|---|---|
| H20，`mccx201` 的 `/mnt/nfs/jingyuan/wan21_align_500_20261210/` | `initlr201_1211/scratch_a`、`initlr201_1211/scratch_b`，初始文件在 `initlr1211/init/` | `fit01`、`repeat_h20_02`，低学习率为 `initlr201_1211/low_lr_a` 和 `initlr201_1211/low_lr_b` |
| S5000，`worker35020` 的 `/data/wan21_align_500_20261210/` | `init201_s5000_1211/run500`，初始文件在 `init201_s5000_1211/init/` | `fit03` |

设备端 noise 对照在两端各自的 `native1211/native500/`，H20 确定性短测在 `why1211/det100a` 和 `why1211/det100b`。

以下是随机初始化组的启动记录。命令依赖原实验容器内的脚本、样本缓存和权重，已有输出目录不能复用。
复核随机初始化组的统计值只需本目录的 CSV。

```text
H20    /align/initlr201_1211/
       WAN_ARM=scratch_a bash launch.sh initlr201_1211/scratch_a 500
       WAN_ARM=scratch_b bash launch.sh initlr201_1211/scratch_b 500

S5000  /data/wan21_align_500_20261210/init201_s5000_1211/
       bash launch.sh init201_s5000_1211/run500 500
```
