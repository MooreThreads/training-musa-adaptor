# Qwen3.5 系列训练示例

[项目首页](../../../README.md) · [兼容性](../../../docs/compatibility.md) · [0.6.2 环境 SOP](../../../docs/archive/MEGATRON_BRIDGE_QWEN_SOP_2026-11-03.md) · [0.6.2 验证](../../../docs/archive/MEGATRON_BRIDGE_0.6.2_ADAPTATION_2026-11-03.md)

本示例同时支持 **Megatron-Bridge 0.4.2 和 0.6.2**，配合 Megatron-Core `core_v0.19.0` 与 training-musa-adaptor，
在 8 × MTT S5000 上运行 LLaVA-Pretrain 多模态训练。
本目录提供专用入口，默认 **Qwen3.5-4B、TP=2、PP=1、DP=4、BF16**；
AutoBridge 从本地 HF 配置识别模型结构。Qwen3.8-27B 和 Qwen3.5-35B-A3B 的配置见下文。

| 文件 | 职责 |
|---|---|
| [pretrain_qwen35_vl.py](pretrain_qwen35_vl.py) | 显式安装适配器，通过 Bridge 公开 API 构造模型、数据和训练配置 |
| [run_qwen35_vl_bridge.sh](run_qwen35_vl_bridge.sh) | 设置运行环境，检查已安装的 Bridge / Core，启动 8 个 worker |

## 版本与最新实测

- Bridge **0.4.2**：[安装与历史验收 SOP](../../../docs/archive/MEGATRON_BRIDGE_QWEN_SOP_2026-10-26.md)。
- Bridge **0.6.2**：[安装、依赖预检和 2026-11-04 实测 SOP](../../../docs/archive/MEGATRON_BRIDGE_QWEN_SOP_2026-11-03.md)。
- 版本分别适配；不要将 0.6.2 的安装段覆盖到 0.4.2。0.6.2 普通训练按 SOP 手动卸载 `nvidia-modelopt`，并固定 NumPy 1.26.1、FLA/fla-core 0.5.2。

worker35012 的 Bridge 0.6.2，8 卡、GBS64、micro batch2、seq2048、加载 HF 权重，均完成 20 步：

| 模型 | 并行 / optimizer offload | 首步时间 | 11–20 步中位数 | 首步 → 第 20 步 lm loss |
|---|---|---:|---:|---|
| Qwen3.5-4B | TP2/PP1/DP4，0.4 | 35.603 s | 5.933 s | 3.058109 → 2.041883 |
| Qwen3.5-35B-A3B | TP1/PP1/EP8/ETP1，1.0 | 50.582 s | 17.512 s | 3.567537 → 2.139151 |

原始日志目录和统计口径见 0.6.2 SOP 第 6 节。27B 沿用明确标注的旧节点记录，本次没有复测；以下随机初始化实验也是独立历史结果。

## 前提

- 按上方对应版本的 SOP 安装 Bridge / Core 与依赖并通过预检；0.6.2 的完整环境步骤见其 SOP 第 1–4 节。适配器需包含所用 MATE / flash-attn 构建的适配。
- 8 张卡空闲。
- 本地有完整的 HF 权重、tokenizer / processor、LLaVA JSON 和解压后的图片。脚本不下载模型、数据，也不安装依赖；
  从 ModelScope 下载的步骤见 [环境 SOP 第 4 节](../../../docs/archive/MEGATRON_BRIDGE_QWEN_SOP_2026-11-03.md)。

bash 和 Python 入口默认 `TORCHDYNAMO_DISABLE=1`，使用 eager 加 Triton / TileLang JIT，不启用 `torch.compile`。

## 运行 Qwen3.5-4B

先把下面的路径换成自己的绝对路径：

```bash
export ADAPTOR=/path/to/training-musa-adaptor
export WORKDIR=/path/to/bridge-work
export MODEL_PATH=/path/to/Qwen3.5-4B
export DATASET_ROOT=/path/to/LLaVA-Pretrain
export OUT="$WORKDIR/runs/qwen35_4b_$(date +%Y%m%d_%H%M%S)"

# 可选：GDN 改走 torch_musa_op_extension 的 TileLang 实现（不设置时走 fla 的 Triton 实现）。
# 设置时目录须含 torch_musa_op_extension/attention/gated_delta_net.py，否则 bash 直接退出。
# export TORCH_MUSA_OP_EXTENSION_PATH=/path/to/torch_musa_op_extension

mthreads-gmi
TRAIN_ITERS=5 GLOBAL_BATCH_SIZE=64 bash \
    "$ADAPTOR/examples/megatron_bridge/qwen35_vl/run_qwen35_vl_bridge.sh"
```

worker35020 示例（`WORKDIR` 中的 `training_suit` 与 `ADAPTOR` 中的 `training_suite` 是两个不同目录）：

```bash
export ADAPTOR=/home/training-musa-adaptor
export WORKDIR=/home/training-musa-adaptor
export MODEL_PATH=/ipfs/models/Qwen3.5-4B
export DATASET_ROOT=/mnt/his_test/datasets/LLaVA-Pretrain
# export TORCH_MUSA_OP_EXTENSION_PATH=/ipfs/jingyuan/megatron_bridge_training_suite/torch_musa_op_extension
```

bash 会直接执行本目录的 `pretrain_qwen35_vl.py`。不需要再覆盖 TP / PP。
未设置 `MODEL_PATH` 时，bash 和 Python 默认使用 worker35020 的 `/ipfs/models/Qwen3.5-4B`，其他机器须显式设置；
Python 的 `--model-path` 也可覆盖默认值。
`DATASET_ROOT` 为必填路径。Bridge / Core 默认使用已安装的包；`MBRIDGE_PATH` / `MEGATRON_LM_PATH`
可选，设置后用该源码 checkout 覆盖（开发或上游单测时使用）。
换机器时修改路径变量即可。始终使用新的 `OUT`，不要覆盖已有结果。

| 参数 / 配置 | 默认值 |
|---|---|
| `MODEL_PATH` | `/ipfs/models/Qwen3.5-4B`（worker35020 路径） |
| worker / TP / PP / DP / CP | 8 / 2 / 1 / 4 / 1 |
| `TRAIN_ITERS` / `GLOBAL_BATCH_SIZE` / micro batch | 20 / 64 / 2 |
| 序列长度 / seed | 2048 / 1234 |
| 精度 / FP8 | BF16 / 关闭 |
| 训练范围 / MTP | LLM、视觉与投影均训练 / 保留模型的 1 层 MTP |
| 重计算 | full / uniform / 1 层 |
| 优化器 | precision-aware Adam，主参数 / 梯度 / 状态 FP32，CPU offload 0.4 |
| 学习率 | 最大与最小均为 1e-6；默认 warmup 10 步，短 run 由 Bridge 裁剪 |
| `PYTHON_BIN` | PATH 中的 `python3` |
| `MBRIDGE_PATH` / `MEGATRON_LM_PATH` | 空，使用已安装的 Bridge / Core；非空时用源码 checkout 覆盖 |
| `TORCHDYNAMO_DISABLE` | `1` |
| `TORCH_MUSA_OP_EXTENSION_PATH` | 空，GDN 走 fla Triton；非空时检查并加入 torch_musa_op_extension 源码路径，GDN 走 TileLang |
| `TILELANG_CACHE_DIR` | TileLang 默认缓存；设为持久目录可避免每次冷编译 |
| `OUT` | 当前目录下 `qwen35_vl_bridge_<TAG>`，`TAG` 默认当前时间戳 |
| checkpoint | bash 最后强制 `checkpoint.save=null`，不保存 |

尾部 Python 参数和 Hydra `key=value` 覆盖均保留，例如：

```bash
MODEL_PATH=/path/to/Qwen3.5-4B TRAIN_ITERS=1000 bash \
    "$ADAPTOR/examples/megatron_bridge/qwen35_vl/run_qwen35_vl_bridge.sh" \
    train.global_batch_size=64
```

直接运行 Python 时使用已安装的 Bridge / Core 与适配器；改用源码时需自行设置 `PYTHONPATH` 和 Core 版本元数据
（参考 bash 脚本）。还需提供 `--train-data-path`、`--image-folder`、`--output-path`，通常使用 bash 完成这些设置。
Python 直接运行保留 `--save-interval`、`--save-optim` 等配置能力，
不等于 bash 的禁止保存策略，也不代表 checkpoint 恢复已经验证。

## Qwen3.8-27B

先完成上面的路径和软件环境设置，再用以下明确的模型与并行配置（worker35020 上的模型为 `/mnt/his_test/models/Qwen3.8-27B`）：

```bash
MODEL_PATH=/path/to/Qwen3.8-27B \
OUT="$WORKDIR/runs/qwen38_27b_$(date +%Y%m%d_%H%M%S)" \
TRAIN_ITERS=1000 GLOBAL_BATCH_SIZE=64 bash \
    "$ADAPTOR/examples/megatron_bridge/qwen35_vl/run_qwen35_vl_bridge.sh" \
    --tp 1 --pp 8 --first-pp-layers 4 --last-pp-layers 6 \
    --optimizer-offload-fraction 0.6
```

对应 TP=1 / PP=8 / DP=1。offload 必须用 0.6，0.4 会在第 2 步 MTP 的 FP32 logits 分配时 OOM。
当前 Bridge / Core 不处理该权重配置中的 `output_gate_type=swish`，
此模型的结果仅说明配置能运行，不能视为完整模型语义或 HF 数值对齐验证。

## Qwen3.5-35B-A3B MoE

使用相同数据，明确切换模型、专家并行和卸载比例（worker35020 上的模型为 `/mnt/his_test/models/Qwen3.5-35B-A3B`）：

```bash
MODEL_PATH=/path/to/Qwen3.5-35B-A3B \
OUT="$WORKDIR/runs/qwen35_35b_a3b_$(date +%Y%m%d_%H%M%S)" \
TRAIN_ITERS=1000 GLOBAL_BATCH_SIZE=64 bash \
    "$ADAPTOR/examples/megatron_bridge/qwen35_vl/run_qwen35_vl_bridge.sh" \
    --tp 1 --pp 1 --optimizer-offload-fraction 1.0 \
    model.expert_model_parallel_size=8 model.expert_tensor_parallel_size=1
```

对应 TP=1 / PP=1 / EP=8 / ETP=1 / DP=8。offload 用 1.0：0.6 时第 2 步 reserved 达 78.0 GB，几乎没有余量，
已在其他机器上 OOM；1.0 时为 69.3 GB，loss 不变，步时慢约 9%。
仅更换 `MODEL_PATH` 不会自动选择大模型所需的并行与显存配置。

## 从头预训练（随机初始化）

默认会在 DDP 包装前加载 `MODEL_PATH` 中的 HF 权重，相当于在已有权重上继续训练。
追加 `--load-hf-weights false` 时，只按 HF 配置构造同样的结构，权重由 Megatron 随机初始化
（Bridge `to_megatron_provider(load_weights=False)`）；输出目录中已有 checkpoint 时仍会续训，
从头预训练请使用新的 `OUT`。默认学习率沿用 SFT 设置（`1e-6`），从头预训练通常需要通过
`--lr` / `--min-lr` 显式设置。在上文任一模型的命令末尾追加即可，例如 27B：

```bash
MODEL_PATH=/path/to/Qwen3.8-27B \
OUT="$WORKDIR/runs/qwen38_27b_scratch_$(date +%Y%m%d_%H%M%S)" \
TRAIN_ITERS=100 GLOBAL_BATCH_SIZE=64 bash \
    "$ADAPTOR/examples/megatron_bridge/qwen35_vl/run_qwen35_vl_bridge.sh" \
    --tp 1 --pp 8 --first-pp-layers 4 --last-pp-layers 6 \
    --optimizer-offload-fraction 0.6 \
    --load-hf-weights false --lr 1e-4 --min-lr 1e-5 --lr-warmup-iters 10
```

随机初始化时首步 LM loss 约为 ln(V) + σ²/2，σ ≈ √hidden × `init_method_std` 是初始 logit 标准差。
上面的设置（lr 1e-4、min 1e-5、warmup 10、GBS 64、100 步，ln V = 12.42）下的参考值：

| 模型 | 首步 | ln V + σ²/2 | 第 100 步 |
|---|---:|---:|---:|
| Qwen3.5-4B | 13.05 | ≈ 12.93 | 7.24 |
| Qwen3.8-27B | 13.49 | ≈ 13.4 | 7.47 |
| Qwen3.5-35B-A3B | 12.77 | ≈ 12.83 | 7.35 |

warmup 结束前后 loss 可能短暂上冲（27B 第 20 步约 15.7），随后下降。

## 后台运行与检查

以下示例明确针对默认 4B。运行 27B 或 MoE 时，保留上文对应的完整模型和覆盖参数。

```bash
export MODEL_PATH=/path/to/Qwen3.5-4B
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

每次启动按下面几项核对：

1. **首步耗时**：TileLang 缓存为空时首步可能需要数分钟；本次 0.6.2 日志中 4B 为 35.603 s、35B-A3B 为 50.582 s，缓存状态不能仅由首步耗时确定，
   期间日志不更新。看门程序的停滞阈值要比这更长，并以 iteration 编号是否推进判断，而不是只找 Traceback。
2. **首步 loss**：本次 0.6.2 加载 HF 权重时 4B 为 3.058109、35B-A3B 为 3.567537；随机初始化见上表。加载权重时首步在 11–12，
   或随机初始化时恰好等于 12.422（ln V）且 grad norm 约 0.1，说明适配器缺少 TE 2.13 zero-centered RMSNorm 修复。
3. **GDN 路径**：设置了 `TORCH_MUSA_OP_EXTENSION_PATH` 时，日志中应出现
   `chunked gated delta rule dispatched to torch-musa-op-extension tilelang`；只装了 TileLang 或 import 成功，不代表实际走了这条路径。
   未设置时出现 `torch-musa-op-extension is unavailable ... keeps running on flash-linear-attention's kernels`，是预期提示。
4. **稳态步时**（GBS 64）：本次 0.6.2 的第 11–20 步中位数为 4B 5.933 s、35B-A3B 17.512 s（offload 1.0）；27B 见 SOP 中独立保留的历史记录。
5. **结束**：`train.exit_code` 为 0，`train.log` 中 LM / MTP loss、grad norm 有限，NaN / skipped 为 0。
   退出码文件由看门脚本生成；直接运行入口时可能没有该文件，应结合进程状态和日志结束标记判断，不能仅凭缺文件判定仍在运行或退出 0。

入口显式调用 `tma.install()`；bash 检查已安装的 Bridge / Core（设置 `MEGATRON_LM_PATH` 时生成 Core shim），并设置 MUSA / MCCL / TE 参数。
Core tag `core_v0.19.0` 源码自报版本 `0.19.1`。

几步或 100 步的运行只说明指定配置能执行、loss 正常下降；
HF 数值等价、收敛、checkpoint / optimizer / RNG 恢复以及其他尺寸和并行方式需要另行验证。
