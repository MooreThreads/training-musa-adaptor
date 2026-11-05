# Bridge 0.4.2 / RC5 更新版镜像：Qwen3-VL / Qwen3.5 SOP

[文档导航](../README.md) · [Qwen3-VL 入口](../../examples/megatron_bridge/qwen3_vl/README.md) · [Qwen3.5 专用入口](../../examples/megatron_bridge/qwen35_vl/README.md)

本文固定使用 **Megatron-Bridge 0.4.2**，保留当时的安装命令与实测结果。Bridge 0.6.2 的安装、NumPy/FLA 版本固定、普通训练手动卸载 ModelOpt 和最新结果见 [0.6.2 SOP](MEGATRON_BRIDGE_QWEN_SOP_2026-11-03.md)，不要混用两版安装段。

从未改动的 RC5 更新版镜像（Python 3.12，8 × MTT S5000 80 GB）开始，按顺序执行下面的命令，
最后依次拉起 Qwen3.5-4B、Qwen3-VL-32B、Qwen3.5-35B-A3B 的训练。路径由使用者填写，注释中是 worker35020 的示例。

## 1. 进入容器，核对基础栈

确认 `mthreads-gmi` 中 8 张卡显存为 0、没有残留进程，然后核对镜像自带的厂商构建：

```bash
python3 -c "import sys, torch, torchada, transformer_engine, mate, flash_attn, tilelang; print(sys.version.split()[0], torch.__version__, torchada.__version__, transformer_engine.__version__, mate.__version__, flash_attn.__version__, tilelang.__version__)"
```

| Python | torch / torch_musa | torchada | Transformer Engine | MATE | flash-attn | tilelang-musa | Triton | MUSA SDK |
|---|---|---|---|---|---|---|---|---|
| 3.12.13 | 2.9.0.post1 | 0.1.103 | 2.13.0+4d33acc2 | 0.2.8 | 2.8.3.post2 | 0.1.12+musa.4 | 3.2.0 | 4.3.8 |

这些包全部保留，不要从 PyPI 重装。

## 2. 补齐依赖

```bash
export ADAPTOR=/path/to/training-musa-adaptor   # 示例：/ipfs/jingyuan/megatron_bridge_training_suite/training-musa-adaptor
export WORKDIR=/path/to/bridge-work             # TileLang 缓存与训练输出；示例：/ipfs/jingyuan/megatron_bridge_training_suit
[ -d "$ADAPTOR" ] || git clone https://sh-code.mthreads.com/ai/training-musa-adaptor.git "$ADAPTOR"

INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
# 注册镜像自带的 Megatron-Core（/home/Megatron-LM）
python3 -m pip show megatron-core >/dev/null 2>&1 \
  || python3 -m pip install --no-deps --no-build-isolation -e /home/Megatron-LM
# 冻结已有包，只放开 HF 三件套、PyYAML、wcmatch，由 pip 补齐其余缺失依赖
TMA_CONSTRAINTS="$(mktemp /tmp/tma-existing-packages.XXXXXX.txt)"
python3 -m pip list --format=freeze \
  | grep -viE '^(transformers|tokenizers|huggingface[-_]hub|pyyaml|wcmatch)==' > "$TMA_CONSTRAINTS"
python3 -m pip install --index-url "$INDEX" -c "$TMA_CONSTRAINTS" \
    'transformers==5.16.1'  'megatron-energon==6.0.1'
# Bridge 的包声明要求 CUDA 版 TE 等，只能不带依赖安装
python3 -m pip install --no-deps --index-url "$INDEX" 'megatron-bridge==0.4.2'
python3 -m pip install --no-build-isolation --index-url "$INDEX" -c "$TMA_CONSTRAINTS" -e "$ADAPTOR"

# 本 SOP 是普通 Qwen 训练，不使用 ModelOpt 蒸馏/量化或其 checkpoint 状态。
# 删除安装命令中的 ModelOpt 不会移除镜像里已有的包，必须显式卸载。
"$PYTHON_BIN" -m pip uninstall -y nvidia-modelopt
```

安装末尾 pip 打印的 `miles 0.1.0 requires ...` 冲突，以及 `pip check` 中 megatron-bridge 未满足的
CUDA 包 / `transformers<=5.3.0` 声明，都属预期，不影响训练。

## 3. 准备环境变量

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
```

## 4. 准备权重和数据，做单进程预检

```bash
export QWEN35_4B=/path/to/Qwen3.5-4B                 # 示例：/ipfs/models/Qwen3.5-4B
export QWEN3VL_32B=/path/to/Qwen3-VL-32B-Instruct    # 示例：/mnt/his_test/models/Qwen3-VL-32B-Instruct
export QWEN35_35B=/path/to/Qwen3.5-35B-A3B           # 示例：/mnt/his_test/models/Qwen3.5-35B-A3B
export DATASET_ROOT=/path/to/LLaVA-Pretrain          # 示例：/mnt/his_test/datasets/LLaVA-Pretrain
```

已有模型和解压好的数据时跳过下载。数据来自 [ModelScope LLaVA-Pretrain](https://modelscope.cn/datasets/AI-ModelScope/LLaVA-Pretrain)，
`images.zip` 约 27.4 GB，需同时预留压缩包和解压后的空间：

```bash
modelscope download Qwen/Qwen3.5-4B --local-dir "$QWEN35_4B"
modelscope download Qwen/Qwen3-VL-32B-Instruct --local-dir "$QWEN3VL_32B"
modelscope download Qwen/Qwen3.5-35B-A3B --local-dir "$QWEN35_35B"
modelscope download --repo-type dataset AI-ModelScope/LLaVA-Pretrain \
  blip_laion_cc_sbu_558k.json images.zip --local-dir "$DATASET_ROOT"
python3 -m zipfile -e "$DATASET_ROOT/images.zip" "$DATASET_ROOT"
```

预检：

```bash
python3 - <<'PYPROBE'
import training_musa_adaptor as tma
tma.install()
import json, os
from pathlib import Path
import torch, megatron.bridge, megatron.core, megatron.energon, fla.ops.gated_delta_rule
from transformers import AutoConfig
assert torch.musa.is_available() and torch.musa.device_count() == 8
for key in ("QWEN35_4B", "QWEN3VL_32B", "QWEN35_35B"):
    print(key, AutoConfig.from_pretrained(os.environ[key], local_files_only=True).model_type)
data = Path(os.environ["DATASET_ROOT"])
sample = json.loads((data / "blip_laion_cc_sbu_558k.json").read_text())[0]
assert (data / sample["image"]).is_file(), data / sample["image"]
print("data OK")
PYPROBE
```

预期输出 `qwen3_5`、`qwen3_vl`、`qwen3_5_moe`，最后一行为 `data OK`。

## 5. 拉起训练

三个模型在同一台机器上依次运行，前一个结束后再启动下一个。下面每段在前台运行，结束时打印退出码：

```bash
export TRAIN_ITERS=20 GLOBAL_BATCH_SIZE=64
S="$ADAPTOR/examples/megatron_bridge"

# Qwen3.5-4B：TP2 / DP4
export MODEL_PATH="$QWEN35_4B" OUT="$WORKDIR/runs/qwen35_4b_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
bash "$S/qwen35_vl/run_qwen35_vl_bridge.sh" 2>&1 | tee "$OUT/launcher.log"; echo "exit=${PIPESTATUS[0]}"

# Qwen3-VL-32B：TP1 / PP8
export MODEL_PATH="$QWEN3VL_32B" OUT="$WORKDIR/runs/qwen3vl_32b_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
bash "$S/qwen3_vl/run_qwen3_vl_bridge.sh" 2>&1 | tee "$OUT/launcher.log"; echo "exit=${PIPESTATUS[0]}"

# Qwen3.5-35B-A3B：EP8 / ETP1，优化器全部 offload 到 CPU
export MODEL_PATH="$QWEN35_35B" OUT="$WORKDIR/runs/qwen35_35b_a3b_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
bash "$S/qwen35_vl/run_qwen35_vl_bridge.sh" --tp 1 --pp 1 --optimizer-offload-fraction 1.0 \
    model.expert_model_parallel_size=8 model.expert_tensor_parallel_size=1 \
    2>&1 | tee "$OUT/launcher.log"; echo "exit=${PIPESTATUS[0]}"
```

35B-A3B 必须用 offload 1.0：0.6 时第 2 步显存 reserved 达 78 GB，已在其他机器上 OOM；1.0 为 69 GB，步时慢约 9%。
正式训练把 `TRAIN_ITERS` 改成需要的步数；脚本不保存 checkpoint。

## 6. 核对结果

首步包含 TileLang / Triton 冷编译，约 1–5 分钟，期间日志不更新，看 iteration 编号是否推进判断是否卡住。
每个模型退出码为 0、NaN / skipped 为 0，loss 和步时与下表接近（2026-10-27 按本文执行，20 步、GBS 64、加载 HF 权重）：

| 模型及并行配置 | 首步 lm loss | 第 20 步 lm loss | 稳态步时 |
|---|---:|---:|---:|
| Qwen3.5-4B，TP2 / DP4 | 4.287473 | 2.926472 | 5.80 秒/步 |
| Qwen3-VL-32B，TP1 / PP8 | 6.058073 | 3.614514 | 25.94 秒/步 |
| Qwen3.5-35B-A3B，TP1 / PP1 / EP8 / ETP1 | 5.042787 | 3.093540 | 17.50 秒/步 |

MoE 前向在 MUSA 上不是逐位确定的，35B-A3B 每次运行的 loss 略有差异（两次实测首步 5.050 / 5.043）。
Qwen3.5 首步 loss 在 11–12 说明适配器版本不对（缺少 TE 2.13 zero-centered RMSNorm 修复）。

日志中以下内容可以忽略：muDNN 不支持 DOUBLE 的提示、适配器报告中 `deepspeed.zero.grad-norm.fp32` 为 failed、
`Failed to import from vllm._C`、diffusers 的 `flash_attn is installed but failed to import`、
fla 的 `Current Triton version 3.2.0 is below the recommended 3.3.0`、
`torch-musa-op-extension is unavailable ... keeps running on flash-linear-attention's kernels`。

同日更早的验证日志（35B-A3B 含 offload 0.6 / 1.0 对比）在 `/ipfs/jingyuan/megatron_bridge_training_suit/runs/sop_3models_20261027/`。
