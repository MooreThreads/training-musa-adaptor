# Megatron-Bridge 0.6.2 + Megatron-Core 0.19 Qwen 多模态训练 SOP

[文档导航](../README.md) · [Qwen3-VL 入口](../../examples/megatron_bridge/qwen3_vl/README.md) · [Qwen3.5 入口](../../examples/megatron_bridge/qwen35_vl/README.md) · [适配验证记录](MEGATRON_BRIDGE_0.6.2_ADAPTATION_2026-11-03.md)

本文是基于 worker35020、8 × MTT S5000 80 GB 的实测版 SOP。目标栈是 Megatron-Bridge 0.6.2 + Megatron-Core 0.19.1（源码 tag `core_v0.19.0`），不是旧的 Bridge 0.4.2 安装流程。四个模型均使用同一份 LLaVA-Pretrain 数据、GBS=64、BF16 和 HF 权重，先做 20 步运行性验收，再决定是否长训。

## 1. 核对基础栈和设备

先确认 8 张卡空闲、没有残留 torchrun、输出目录使用新的 run id：

```bash
mthreads-gmi
pgrep -af 'torch.distributed.run|pretrain_qwen|run_qwen.*bridge' || true
```

使用实际训练解释器核对版本：

```bash
export PYTHON_BIN=/ipfs/jingyuan/b062/venv/bin/python
$PYTHON_BIN - <<'PY'
import importlib.metadata as md, sys
for name in ('megatron-bridge','megatron-core','transformers','torch','torch_musa',
             'transformer-engine','megatron-energon','flash-linear-attention'):
    try: print(name, md.version(name))
    except Exception: print(name, 'MISSING')
print('python', sys.version.split()[0])
PY
```

worker35020 实测版本：Python 3.12.13、torch/torch_musa 2.9.0.post1、Bridge 0.6.2、Core 0.19.1、transformers 5.16.1、TE 2.13.0+4d33acc2、MATE 0.2.8、flash-linear-attention 0.5.2、TileLang-MUSA 0.1.12+musa.4。不要从 PyPI 重装镜像自带的厂商包。

## 2. 设置仓库、权重、数据和输出路径

```bash
export ADAPTOR=/home/training-musa-adaptor
export WORKDIR=/ipfs/jingyuan/megatron_bridge_training_suit
export DATASET_ROOT=/mnt/his_test/datasets/LLaVA-Pretrain
export QWEN35_4B=/ipfs/models/Qwen3.5-4B
export QWEN35_35B=/mnt/his_test/models/Qwen3.5-35B-A3B
export QWEN38_27B=/mnt/his_test/models/Qwen3.8-27B
export QWEN3VL_32B=/mnt/his_test/models/Qwen3-VL-32B-Instruct
export RUN_ROOT="$WORKDIR/runs/bridge062_sop_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_ROOT"
```

实际权重和配置应满足：

| 模型 | 路径 | `config.model_type` | 约占用 |
|---|---|---|---:|
| Qwen3.5-4B | `$QWEN35_4B` | `qwen3_5` | 8.8G |
| Qwen3.5-35B-A3B | `$QWEN35_35B` | `qwen3_5_moe` | 67G |
| 27B 候选 | `$QWEN38_27B` | `qwen3_5` | 52G |
| Qwen3-VL-32B | `$QWEN3VL_32B` | `qwen3_vl` | 63G |

`Qwen3.8-27B` 是 cluster 上实际存在的 27B 目录；虽然目录名是 Qwen3.8，配置的 `model_type` 是 `qwen3_5`。它含 `output_gate_type=swish`，本 SOP 只把它作为运行性验证，不把结果当作完整模型语义或 HF 数值对齐证明。

数据目录必须包含 `blip_laion_cc_sbu_558k.json` 和解压后的图片：

```bash
$PYTHON_BIN - <<'PY'
import json, os
from pathlib import Path
from transformers import AutoConfig
paths = {
    'QWEN35_4B': os.environ['QWEN35_4B'],
    'QWEN35_35B': os.environ['QWEN35_35B'],
    'QWEN38_27B': os.environ['QWEN38_27B'],
    'QWEN3VL_32B': os.environ['QWEN3VL_32B'],
}
for key, path in paths.items():
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    print(key, cfg.model_type)
data = Path(os.environ['DATASET_ROOT'])
rows = json.loads((data / 'blip_laion_cc_sbu_558k.json').read_text())
assert len(rows) == 558128
assert (data / rows[0]['image']).is_file()
print('dataset rows', len(rows), 'data OK')
PY
```

## 3. 运行环境变量

```bash
export TILELANG_CACHE_DIR="$WORKDIR/tilelang_cache"
export TORCHDYNAMO_DISABLE=1
unset TORCH_DEVICE_BACKEND_AUTOLOAD
export MEGATRON_MUSA_PATCH=0 MEGATRON_MUSA_PATCH_AUTOLOAD=0
export TRAINING_MUSA_ADAPTOR_ENABLED=1 PYTHONDONTWRITEBYTECODE=1
export MEGATRON_BRIDGE_LOGGING_LEVEL=20
export MUSA_EXECUTION_TIMEOUT=3200000 MUSA_BLOCK_SCHEDULE_MODE=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=8 RAYON_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false MAX_JOBS=2
export TRAIN_ITERS=20 GLOBAL_BATCH_SIZE=64
```

默认不要设置 `TORCH_MUSA_OP_EXTENSION_PATH`。本次实测中 Qwen3.5 GDN 的实际路径是 **FLA 的 GDN → Triton**：日志会出现 `torch-musa-op-extension is unavailable`、`keeps running on flash-linear-attention's kernels` 和 `falling back to Triton`。只安装 TileLang 不会让 GDN 自动切换到 torch_musa_op_extension。

如果有经过验证的 torch_musa_op_extension checkout，才显式设置该变量，并且必须在日志中看到 `dispatched to torch-musa-op-extension tilelang`，才能声称实际使用了该路径。Qwen3-VL-32B 不走 Qwen3.5 的 GDN 路径。

## 4. 四个模型的 20 步验收命令

四个模型必须串行运行，前一个退出且 GPU 释放后再启动下一个。每次使用新的 `OUT`，不能覆盖旧结果。

```bash
S="$ADAPTOR/examples/megatron_bridge"

# Qwen3.5-4B：TP2 / PP1 / DP4，optimizer offload 0.4
MODEL_PATH="$QWEN35_4B" OUT="$RUN_ROOT/qwen35_4b" \
  PYTHON_BIN="$PYTHON_BIN" bash "$S/qwen35_vl/run_qwen35_vl_bridge.sh"

# Qwen3.5-35B-A3B：TP1 / PP1 / EP8 / ETP1，optimizer offload 1.0
MODEL_PATH="$QWEN35_35B" OUT="$RUN_ROOT/qwen35_35b_a3b" \
  PYTHON_BIN="$PYTHON_BIN" bash "$S/qwen35_vl/run_qwen35_vl_bridge.sh" \
  --tp 1 --pp 1 --optimizer-offload-fraction 1.0 \
  model.expert_model_parallel_size=8 model.expert_tensor_parallel_size=1

# 27B 实际目录 Qwen3.8-27B：TP1 / PP8，首层 4、末层 6，optimizer offload 0.6
MODEL_PATH="$QWEN38_27B" OUT="$RUN_ROOT/qwen38_27b" \
  PYTHON_BIN="$PYTHON_BIN" bash "$S/qwen35_vl/run_qwen35_vl_bridge.sh" \
  --tp 1 --pp 8 --first-pp-layers 4 --last-pp-layers 6 \
  --optimizer-offload-fraction 0.6

# Qwen3-VL-32B：TP1 / PP8，首层 4、末层 6
MODEL_PATH="$QWEN3VL_32B" OUT="$RUN_ROOT/qwen3_vl_32b" \
  PYTHON_BIN="$PYTHON_BIN" bash "$S/qwen3_vl/run_qwen3_vl_bridge.sh"
```

0.6.2 的 `DirectHFSFTDatasetConfig` 会把 LLaVA 标注转换成当前 `OUT` 下的 conversation JSONL；GBS=64、20 步时预期为 1280 行。HuggingFace JSON loader 会给 text content 补 `image=None` 等 schema 空字段，适配器已在 collate 前清理这些 null 字段；不要删除该补丁。

35B-A3B 使用 offload 1.0。旧记录中 offload 0.6 在第 2 步 reserved 接近 78 GB，1.0 的实测峰值约 69.3 GB。27B 使用 offload 0.6；改变并行或 offload 后必须重新做独立验收。

## 5. 2026-11-03 实测基线

下表均来自 Bridge 0.6.2 / Core 0.19.1、同一数据和 GBS=64 的 20 步 HF 权重运行。稳态统计排除了首步冷启动，使用 step 2–20；首步包含模型构建、数据加载和 TileLang/Triton kernel cache。

| 模型 | 首步 | 稳态中位数 | 稳态范围 | lm loss 首步 → 第 20 步 | 峰值显存 |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-4B，TP2/PP1 | 209.4 s | 5.560 s/步 | 5.517–5.981 s | 3.058108 → 2.035636 | 约 23.8 GiB/卡 |
| Qwen3.5-35B-A3B，EP8/ETP1 | 298.0 s | 17.109 s/步 | 16.735–20.109 s | 3.567535 → 2.137818 | 约 69.3 GiB/卡 |
| Qwen3.8-27B，PP8 | 487.5 s | 33.389 s/步 | 31.708–35.603 s | 4.025290 → 2.113969 | 约 36.6 GiB/卡 |
| Qwen3-VL-32B，PP8 | 110.6 s | 22.459 s/步 | 21.659–24.017 s | 5.667618 → 3.362208 | 约 62.4 GiB/卡 |

这些数字是运行性基线，不是长期吞吐或收敛承诺。新旧 Bridge 版本的逐步差异需要同机、同缓存、同环境的 paired A/B；不能直接用不同日期的 0.4.2 记录归因于 Bridge 版本。

## 6. 验收、停滞和失败分类

每个 run 必须同时满足：

1. launcher 退出码为 0；
2. `train.log` 有 `iteration 20/20`，消费 1280 samples；
3. 转换后的 conversation JSONL 为 1280 行；
4. skipped iterations 和 nan iterations 都为 0；
5. lm loss、MTP loss（MoE/27B）和 grad norm 为有限值；
6. 没有 OOM、worker traceback 或重复通信失败；
7. 首步无日志时先按冷编译等待，并用 iteration 编号是否推进判断停滞，不要仅凭日志 mtime 判死。

首步参考等待时间：4B 约 210 s、35B 约 300 s、27B 约 490 s、VL-32B 约 110 s。超过这些时间仍需结合 GPU 利用率、进程状态和 kernel 编译日志判断，不能直接杀掉任务。

20 步运行只证明指定模型、数据、并行和 runtime 能执行；它不证明长期收敛、HF 数值等价、checkpoint/optimizer/RNG 恢复或其他并行规模。

本轮实测输出保存在 `/ipfs/jingyuan/megatron_bridge_training_suit/runs/bridge062_sop_20261103/`。旧 0.4.2 SOP 保留为历史记录，不要把旧版安装命令与本版本环境混用。

## 7. 可选依赖：nvidia-modelopt

`nvidia-modelopt` 不是普通 Qwen SFT/预训练运行的必需依赖。training-musa-adaptor 对 Bridge 0.4.2 和 0.6.2 的普通训练导入路径做了局部 lazy import；未安装时，普通训练仍可启动。只有启用 ModelOpt 量化、蒸馏，或恢复带 ModelOpt 状态的 checkpoint 时，才需要安装与当前 Bridge/Core 匹配的 `nvidia-modelopt[torch]`，否则会在实际功能调用处明确报缺依赖。

在干净的 Bridge source checkout 中，先把 base dependency 移到 `modelopt` extra，再安装 Bridge：

```bash
PYTHONPATH=$ADAPTOR/src $PYTHON_BIN $ADAPTOR/scripts/optionalize_bridge_modelopt.py --in-place \
  /path/to/Megatron-Bridge/pyproject.toml
$PYTHON_BIN -m pip install --no-build-isolation /path/to/Megatron-Bridge
```

0.4.2 和 0.6.2 的 source checkout 都适用；脚本会保留原来的版本约束和 NVIDIA uv source。只有确实需要 ModelOpt 时才执行：

```bash
$PYTHON_BIN -m pip install 'nvidia-modelopt[torch]'
```

不要通过在 `sys.modules` 中放置假的 `modelopt` 包来绕过依赖检查；这会把可选功能误报为可用并破坏 checkpoint/量化错误边界。
