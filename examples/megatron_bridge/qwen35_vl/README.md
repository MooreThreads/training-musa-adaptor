# Qwen3.5 系列训练示例

[项目首页](../../../README.md) · [兼容性](../../../docs/compatibility.md) · [RC5 环境 SOP](../../../docs/archive/MEGATRON_BRIDGE_RC5_QWEN_EXAMPLE_2026-10-19.md) · [10-21 补充](../../../docs/archive/RC5_QWEN_PRETRAIN_AND_UT_2026-10-21.md) · [旧环境记录](../../../docs/archive/MEGATRON_BRIDGE_QWEN35_EXAMPLE_2026-10-16.md)

使用 Megatron-Core `core_v0.19.0`、Megatron-Bridge `0.4.2` 和 training-musa-adaptor，
在 8 × MTT S5000 上运行 LLaVA-Pretrain 多模态训练。
本目录提供专用入口，默认 **Qwen3.5-4B、TP=2、PP=1、DP=4、BF16**；
AutoBridge 从本地 HF 配置识别模型结构。Qwen3.8-27B 和 Qwen3.5-35B-A3B 的配置见下文。

| 文件 | 职责 |
|---|---|
| [pretrain_qwen35_vl.py](pretrain_qwen35_vl.py) | 显式安装适配器，通过 Bridge 公开 API 构造模型、数据和训练配置 |
| [run_qwen35_vl_bridge.sh](run_qwen35_vl_bridge.sh) | 设置源码与运行环境，生成 Core 版本元数据，启动 8 个 worker |

## 前提

- 8 张卡空闲，具备匹配的 torch / torch_musa、torchada 和 Transformer Engine。
- RC5 原生 Torch / torch_musa `2.9.0.post1`、TE `2.13.0+213a232e`。需要按上述 RC5 SOP
  补齐 HF / Bridge 依赖，并使用不早于 `52b9588` 的适配器；仅补包还不够。其中两项直接决定 Qwen3.5 的数值：
  - `transformer_engine.rmsnorm.zero-centered-gamma`（`027a30e`）：厂商 TE 2.13 的 RMSNorm 会丢弃
    zero-centered gamma，缺少它时所有 norm 按 γ 而非 1+γ 缩放，加载权重的首步 loss 约 11–12，随机初始化时 logits 恒为 0；
  - mate 0.2.4 承接等宽 D=256 attention（`b1eb83e`）：FA2/MUSA shim 的 D=256 反向静默算错梯度，不能走原生路径。
- 历史验证栈为 torch / torch_musa `2.7.1.post1`、torchada `0.1.97`、
  Transformer Engine `2.0.0+b260a55d`、Transformers `5.16.1`。
- MATE 系列 `0.2.4`、tilelang-musa `0.1.12+musa.2`、
  apache-tvm-ffi `0.1.11.post1+musa.1`。RC5 原生提供此组合，检查导入与执行后保留；
  旧环境的 TVM FFI 强制重装步骤仅用于修复当时的不匹配。
- GDN 需要 `fla-core==0.5.2` 和 `flash-linear-attention==0.5.2`。
  使用适配器 GDN TileLang 路径时，还需要可导入的 `torch_kernels` GDN 源码。
- 准备完整本地 HF 权重、tokenizer / processor、LLaVA JSON 和解压后的图片，
  以及对应版本的 Bridge / Core 源码。脚本不下载模型、数据或安装依赖。

依赖安装均使用 `--no-deps`。安装、源码下载、输入校验和预热流程见
[RC5 环境 SOP](../../../docs/archive/MEGATRON_BRIDGE_RC5_QWEN_EXAMPLE_2026-10-19.md)；旧栈见
[10-16 环境记录](../../../docs/archive/MEGATRON_BRIDGE_QWEN35_EXAMPLE_2026-10-16.md)。
10-16 记录的第 6 节是 FLA 预热；torch-kernels TileLang 的首次调用仍可能需要额外 JIT。
`torch_musa 2.7.1` 与 RC5 `2.9.0.post1` 的 `torch.compile/Inductor` 均不在验证范围，
专用 bash 和 Python 入口均默认 `TORCHDYNAMO_DISABLE=1`，保留 eager Triton / TileLang JIT。

## 运行 Qwen3.5-4B

下面的代码块明确设置模型路径，并使用本集群已有的源码和数据：

```bash
export ADAPTOR=/ipfs/jingyuan/megatron_bridge_training_suite/training-musa-adaptor
export WORKDIR=/ipfs/jingyuan/megatron_bridge_training_suit
export MBRIDGE_PATH="$WORKDIR/Megatron-Bridge-0.4.2"
export MEGATRON_LM_PATH="$WORKDIR/Megatron-LM-core_v0.19.0"
export MODEL_PATH=/ipfs/models/Qwen3.5-4B
export DATASET_ROOT=/mnt/his_test/datasets/LLaVA-Pretrain
export OUT="$WORKDIR/runs/qwen35_4b_$(date +%Y%m%d_%H%M%S)"

# 可选的 GDN TileLang 源码：须含 torch_kernels/attention/gated_delta_net.py，否则 bash 直接退出；
# 不使用时 unset TORCH_KERNELS_PATH。原 /ipfs/jingyuan/torch_kernels 已不存在，下面是 RC5 验证所用 checkout。
export TORCH_KERNELS_PATH="$WORKDIR/runs/new_base_rc5_20261019_63cd24a2/code/torch_kernels"

mthreads-gmi
TRAIN_ITERS=5 GLOBAL_BATCH_SIZE=64 bash \
    "$ADAPTOR/examples/megatron_bridge/qwen35_vl/run_qwen35_vl_bridge.sh"
```

bash 会直接执行本目录的 `pretrain_qwen35_vl.py`。不需要再覆盖 TP / PP。
`MODEL_PATH` 即使未设置，bash 和 Python 也都默认 `/ipfs/models/Qwen3.5-4B`；
显式设置可切换模型，Python 的 `--model-path` 也可覆盖默认值。
`MBRIDGE_PATH`、`MEGATRON_LM_PATH`、`DATASET_ROOT` 为必填路径。
`WORKDIR` 中的 `training_suit` 与适配器路径中的 `training_suite` 是两个不同目录。
换机器时修改路径变量即可。始终使用新的 `OUT`，不要覆盖已有结果。

| 参数 / 配置 | 默认值 |
|---|---|
| `MODEL_PATH` | `/ipfs/models/Qwen3.5-4B` |
| worker / TP / PP / DP / CP | 8 / 2 / 1 / 4 / 1 |
| `TRAIN_ITERS` / `GLOBAL_BATCH_SIZE` / micro batch | 20 / 64 / 2 |
| 序列长度 / seed | 2048 / 1234 |
| 精度 / FP8 | BF16 / 关闭 |
| 训练范围 / MTP | LLM、视觉与投影均训练 / 保留模型的 1 层 MTP |
| 重计算 | full / uniform / 1 层 |
| 优化器 | precision-aware Adam，主参数 / 梯度 / 状态 FP32，CPU offload 0.4 |
| 学习率 | 最大与最小均为 1e-6；默认 warmup 10 步，短 run 由 Bridge 裁剪 |
| `PYTHON_BIN` | PATH 中的 `python3` |
| `TORCHDYNAMO_DISABLE` | `1` |
| `TORCH_KERNELS_PATH` | 空；非空时检查并加入 GDN 源码路径 |
| `OUT` | 当前目录下 `qwen35_vl_bridge_<TAG>`，`TAG` 默认当前时间戳 |
| checkpoint | bash 最后强制 `checkpoint.save=null`，不保存 |

尾部 Python 参数和 Hydra `key=value` 覆盖均保留，例如：

```bash
MODEL_PATH=/ipfs/models/Qwen3.5-4B TRAIN_ITERS=1000 bash \
    "$ADAPTOR/examples/megatron_bridge/qwen35_vl/run_qwen35_vl_bridge.sh" \
    train.global_batch_size=64
```

直接运行 Python 时还需准备 Bridge / Core shim / 适配器的 `PYTHONPATH` 和相应版本元数据，
并提供 `--train-data-path`、`--image-folder`、`--output-path`；通常使用 bash 完成这些设置。
Python 直接运行保留 `--save-interval`、`--save-optim` 等配置能力，
不等于 bash 的禁止保存策略，也不代表 checkpoint 恢复已经验证。

## Qwen3.8-27B

先完成上面的源码、数据路径和软件环境设置，再用以下明确的模型与并行配置：

```bash
MODEL_PATH=/mnt/his_test/models/Qwen3.8-27B \
OUT="$WORKDIR/runs/qwen38_27b_$(date +%Y%m%d_%H%M%S)" \
TRAIN_ITERS=1000 GLOBAL_BATCH_SIZE=64 bash \
    "$ADAPTOR/examples/megatron_bridge/qwen35_vl/run_qwen35_vl_bridge.sh" \
    --tp 1 --pp 8 --first-pp-layers 4 --last-pp-layers 6 \
    --optimizer-offload-fraction 0.6
```

RC5 使用 offload=0.6，历史旧栈的 1000 步压测使用 0.4；RC5 的 0.4 在第 2 步 MTP FP32 logits 分配 OOM。
RC5 本轮只验收 5 步，长 run 可按需要调整 `TRAIN_ITERS`。

对应 TP=1 / PP=8 / DP=1。当前 Bridge / Core 不处理该权重配置中的
`output_gate_type=swish`，此模型的结果仅作为运行稳定性记录，不能视为完整模型语义或 HF 数值对齐验证。

## Qwen3.5-35B-A3B MoE

使用相同数据，明确切换模型、专家并行和卸载比例：

```bash
MODEL_PATH=/mnt/his_test/models/Qwen3.5-35B-A3B \
OUT="$WORKDIR/runs/qwen35_35b_a3b_$(date +%Y%m%d_%H%M%S)" \
TRAIN_ITERS=1000 GLOBAL_BATCH_SIZE=64 bash \
    "$ADAPTOR/examples/megatron_bridge/qwen35_vl/run_qwen35_vl_bridge.sh" \
    --tp 1 --pp 1 --optimizer-offload-fraction 0.6 \
    model.expert_model_parallel_size=8 model.expert_tensor_parallel_size=1
```

对应 TP=1 / PP=1 / EP=8 / ETP=1 / DP=8。历史试跑在 offload=0.4 时，
第 2 步 MTP 的 FP32 logits / cross entropy 分配发生 OOM，因此沿用通过压测的 offload=0.6。
仅更换 `MODEL_PATH` 不会自动选择大模型所需的并行与显存配置。

## 从头预训练（随机初始化）

默认会在 DDP 包装前加载 `MODEL_PATH` 中的 HF 权重，相当于在已有权重上继续训练。
追加 `--load-hf-weights false` 时，只按 HF 配置构造同样的结构，权重由 Megatron 随机初始化
（Bridge `to_megatron_provider(load_weights=False)`）；输出目录中已有 checkpoint 时仍会续训，
从头预训练请使用新的 `OUT`。默认学习率沿用 SFT 设置（`1e-6`），从头预训练通常需要通过
`--lr` / `--min-lr` 显式设置。在上文任一模型的命令末尾追加即可，例如 27B：

```bash
MODEL_PATH=/mnt/his_test/models/Qwen3.8-27B \
OUT="$WORKDIR/runs/qwen38_27b_scratch_$(date +%Y%m%d_%H%M%S)" \
TRAIN_ITERS=100 GLOBAL_BATCH_SIZE=64 bash \
    "$ADAPTOR/examples/megatron_bridge/qwen35_vl/run_qwen35_vl_bridge.sh" \
    --tp 1 --pp 8 --first-pp-layers 4 --last-pp-layers 6 \
    --optimizer-offload-fraction 0.6 \
    --load-hf-weights false --lr 1e-4 --min-lr 1e-5 --lr-warmup-iters 10
```

随机初始化时首步 LM loss 约为 ln(V) + σ²/2，σ ≈ √hidden × `init_method_std` 是初始 logit 标准差。
2026-10-21 RC5 实测（lr 1e-4、min 1e-5、warmup 10、GBS 64、100 步，ln V = 12.42）：

| 模型 | 首步 | ln V + σ²/2 | 第 100 步 | NaN / skipped |
|---|---:|---:|---:|---|
| Qwen3.5-4B | 13.05 | ≈ 12.93 | 7.24 | 0 / 0 |
| Qwen3.8-27B | 13.49 | ≈ 13.4 | 7.47 | 0 / 0 |
| Qwen3.5-35B-A3B | 12.77 | ≈ 12.83 | 7.35 | 0 / 0 |

warmup 结束前后 loss 可能短暂上冲（27B 第 20 步 15.7），随后下降。加载 HF 权重时 4B 首步为 4.28。首步 loss **恰好等于** ln V（12.422）且 grad norm 约 0.1，说明 logits 恒为 0：
先确认训练日志的 patch 状态中 `transformer_engine.rmsnorm.zero-centered-gamma` 已 applied
（厂商 TE 2.13 的 RMSNorm 会丢弃 zero-centered gamma，Qwen3.5 系列的所有 norm 因此输出 0）。

## 后台运行与检查

以下示例明确针对默认 4B。运行 27B 或 MoE 时，保留上文对应的完整模型和覆盖参数。

```bash
export MODEL_PATH=/ipfs/models/Qwen3.5-4B
export OUT="$WORKDIR/runs/qwen35_4b_bg_$(date +%Y%m%d_%H%M%S)"
export TRAIN_ITERS=1000 GLOBAL_BATCH_SIZE=64
mkdir -p "$OUT"
nohup bash -c '
    bash "$ADAPTOR/examples/megatron_bridge/qwen35_vl/run_qwen35_vl_bridge.sh"
    rc=$?
    printf "%s\n" "$rc" > "$OUT/train.exit_code"
    exit "$rc"
' > "$OUT/launcher.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$OUT/launcher.pid"
tail -20 "$OUT/launcher.log"
```

检查 `train.exit_code`、`train.log` 中的实际 step、LM/MTP loss、grad norm，
以及 NaN / skipped 计数。退出码文件未出现代表尚未完成，不能当成退出 0。

RC5 上每次启动先核对三项，再看后续步：

1. `train.log` 的 patch 状态中 `transformer_engine.rmsnorm.zero-centered-gamma` 为 applied；
2. 首步 loss 合理：加载 HF 权重时 4B 约 4.3，而不是 11–12；随机初始化约 ln V + σ²/2，**不能恰好等于 12.422**；
3. 冷 TileLang 缓存下首步需要 5–8 分钟（4B 约 320 s，27B 约 470 s，35B-A3B 约 350 s），
   看门程序的停滞阈值要比这更长，并以 iteration 编号是否推进判断，而不是只找 Traceback。
入口显式调用 `tma.install()`；bash 关闭旧引擎自动加载，生成 Core shim 并设置 MUSA / MCCL / TE 参数。
Core tag `core_v0.19.0` 源码自报版本 `0.19.1`。

适配器的 GDN 成功分发日志包含
`chunked gated delta rule dispatched to torch-kernels tilelang`；
安装 MATE / TileLang、补丁被注册或仅 import 成功都不等于实际命中该路径。
新 TileLang 缓存的首次 JIT 可能耗时数分钟；可用 `TILELANG_CACHE_DIR` 指定持久缓存目录。

## RC5 新镜像验收

2026-10-19，在 Torch / torch_musa 2.9.0.post1、TE 2.13.0+213a232e 上，
本目录原始入口完成 4B、27B、35B-A3B 各 5 步 / 320 样本，退出码均为 0，NaN / 跳步均为 0。
**2026-10-21 更正**：这轮运行时 RMSNorm 缺陷尚未修复（首步 LM loss 11.2–11.8），只证明能执行，数值不可用。
修复后的复核（4B 加载权重首步 4.28）与三个模型 100 步从头预训练见
[10-21 记录](../../../docs/archive/RC5_QWEN_PRETRAIN_AND_UT_2026-10-21.md)。以下为 10-19 原记录：
4B offload=0.4；27B 和 MoE offload=0.6，GDN TileLang、MTP、full recompute 和 wgrad fusion 保留。
需使用包含 RC5 dense D=256 attention 兼容修复的适配器；自 `b1eb83e` 起 D=256 由 mate 0.2.4 承接，此前为 TE unfused。
[RC5 SOP](../../../docs/archive/MEGATRON_BRIDGE_RC5_QWEN_EXAMPLE_2026-10-19.md)
列出完整依赖差异、失败原因、原始日志和验证范围。此轮不等于在新栈重跑了 1000 步。

## 已完成的历史 1000 步压测

2026-10-17 至 10-18，在同一 LLaVA-Pretrain 数据集、上述软件栈和 8 卡上，
三个模型均连续完成 1–1000 步，各消费 64000 个样本，退出码均为 0。
每个模型都记录了 8 个进程的 GDN TileLang 分发；所有步骤 loss / 梯度有限，NaN 和跳步均为 0。

| 模型 | 历史并行配置 | offload | 第 6–1000 步平均步时 | 最终 LM loss |
|---|---|---|---|---|
| Qwen3.5-4B | TP2 / PP1 / DP4 | 0.4 | 5.7198 秒 | 4.443985 |
| Qwen3.8-27B | TP1 / PP8 / DP1 | 0.4 | 27.5173 秒 | 5.230320 |
| Qwen3.5-35B-A3B | TP1 / PP1 / EP8 / ETP1 / DP8 | 0.6 | 20.0606 秒 | 4.059000 |

完整日志、命令、环境版本、指纹和 `summary.json` 位于本集群实验目录：
`/ipfs/jingyuan/megatron_bridge_training_suit/runs/stress_gdn_tilelang_1000_20261017_083227`。
历史压测使用固定源码副本和 Qwen3-VL 原入口；本目录专用入口于 2026-10-19 新增，
保留相同的公开训练 API 和配置方式。历史结果不代表新入口重新跑过 1000 步。

这些结果验证了指定配置的运行稳定性，不构成不同模型间的性能对比，
也不证明 HF 数值等价、收敛、checkpoint / optimizer / RNG 恢复或任意 Qwen3.5 尺寸和并行方式可用。
