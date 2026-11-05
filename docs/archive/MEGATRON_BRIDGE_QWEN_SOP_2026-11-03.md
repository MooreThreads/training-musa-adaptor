# Megatron-Bridge 0.6.2 Qwen 训练 SOP

[项目首页](../../README.md) · [Qwen3-VL 示例](../../examples/megatron_bridge/qwen3_vl/README.md) · [Qwen3.5 示例](../../examples/megatron_bridge/qwen35_vl/README.md) · [Bridge 0.4.2 SOP](MEGATRON_BRIDGE_QWEN_SOP_2026-10-26.md)

本文固定使用 **Megatron-Bridge 0.6.2 + Megatron-Core 0.19**。adaptor 同时支持 Bridge **0.4.2 和 0.6.2**；0.4.2 使用上面的独立 SOP，不混用安装命令。

2026-11-04 根据 worker35012 新跑的 Qwen3.5-4B、Qwen3.5-35B-A3B、Qwen3-VL-32B 三份完整日志更新实测数据，并补齐环境安装、预检、权重和数据准备。原 2026-11-03 worker35020 的 27B 记录单独保留，不算作本次复测。此次文档更新只读取现有日志，没有重新运行训练。

## 1. 设置路径并确认训练容器

所有安装、预检和训练均在同一个训练容器、使用同一 Python。宿主机的 `mccxadmin` shell 不等于训练容器；如果 `python3 -m pip` 提示没有 pip，先确认是否进入了正确容器。

```bash
export WORKDIR=/home/bridge-work
export ADAPTOR=/home/training-musa-adaptor
export PYTHON_BIN=python3
export DATASET_ROOT=/mnt/his_test/datasets/LLaVA-Pretrain
export MODEL4B=/ipfs/models/Qwen3.5-4B
export MODEL35B=/mnt/his_test/models/Qwen3.5-35B-A3B
export MODEL32B=/mnt/his_test/models/Qwen3-VL-32B-Instruct
export MODEL27B=/mnt/his_test/models/Qwen3.8-27B
export RUN_ROOT="$WORKDIR/runs/bridge062_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$WORKDIR" "$RUN_ROOT"
[ -d "$ADAPTOR" ] || git clone https://sh-code.mthreads.com/ai/training-musa-adaptor.git "$ADAPTOR"

command -v "$PYTHON_BIN"
"$PYTHON_BIN" -m pip --version
mthreads-gmi
pgrep -af 'torch.distributed.run|pretrain_qwen|run_qwen.*bridge' || true
```

确认 8 张卡空闲后再启动；不要终止其他人的任务。adaptor checkout 必须包含 0.6.2 适配和 ModelOpt optional 修复，单看发行版号 `2.2.0` 不能确认这些补丁是否存在，需记录 `git -C "$ADAPTOR" rev-parse HEAD`。

## 2. 补齐依赖并安装 Bridge 0.6.2

基础镜像提供 MUSA 的 Torch / torch_musa、Triton、TE、MATE、flash-attn 和 `/home/Megatron-LM`。以下是该镜像上的依赖补齐步骤，不是从空 Python 环境构建完整 MUSA 栈的命令。

2026-11-04 worker35012 的训练日志记录 Bridge `0.6.2`、Core `0.19.1`；当前包元数据为 Core `0.19.1+5be962670`。文档更新时核对到的包版本：

| 包 | 版本 |
|---|---|
| torch / torch_musa | 2.9.0.post1 / 2.9.0.post1 |
| transformer_engine / mate | 2.13.0+b2c1dd5c / 0.2.8 |
| flash-attn / triton / tilelang-musa | 2.8.3.post2 / 3.2.0 / 0.1.12+musa.4 |
| NumPy | **1.26.1** |
| transformers / megatron-energon | 5.16.1 / 6.0.1 |
| flash-linear-attention / fla-core | **0.5.2 / 0.5.2** |
| qwen-vl-utils | **0.0.14** |
| omegaconf / hydra-core | **2.3.1 / 1.3.8** |
| nvidia-modelopt | **未安装，普通训练路径手动卸载** |

本节点使用清华镜像时曾得到 `from versions: none`；下面默认使用实际成功安装的官方 PyPI。该错误也可能涉及镜像访问或代理，不能仅凭它断言目标版本不存在。

```bash
# 子 shell 中遇到失败立即停止，避免前面失败、后面仍继续安装。
(
set -euo pipefail
INDEX=https://pypi.org/simple

# 注册镜像自带 Core；已有包时仍需在第 3 节核对版本和源码位置。
"$PYTHON_BIN" -m pip show megatron-core >/dev/null 2>&1 || \
  "$PYTHON_BIN" -m pip install --no-deps --no-build-isolation -e /home/Megatron-LM

# 冻结镜像已有包，放开本次明确要安装/调整的包，以及 HF 配套依赖。
# 特别排除 FLA 和 fla-core，否则镜像里的 0.6.0 会与下方 0.5.2 冲突。
TMA_CONSTRAINTS="$(mktemp /tmp/tma-existing-packages.XXXXXX.txt)"
trap 'rm -f "$TMA_CONSTRAINTS"' EXIT
"$PYTHON_BIN" -m pip list --format=freeze \
  | grep -viE '^(transformers|tokenizers|huggingface[-_]hub|pyyaml|wcmatch|numpy|megatron[-_]energon|flash[-_]linear[-_]attention|fla[-_]core|qwen[-_]vl[-_]utils|omegaconf|hydra[-_]core|training[-_]musa[-_]adaptor)==' \
  > "$TMA_CONSTRAINTS"

"$PYTHON_BIN" -m pip install --index-url "$INDEX" -c "$TMA_CONSTRAINTS" \
  'transformers==5.16.1' \
  'megatron-energon==6.0.1'

# 保留镜像的 MUSA Core/TE 等基础栈，不让 Bridge 解析 CUDA 生态依赖。
"$PYTHON_BIN" -m pip install --no-deps --index-url "$INDEX" 'megatron-bridge==0.6.2'
"$PYTHON_BIN" -m pip install --no-build-isolation --index-url "$INDEX" \
  -c "$TMA_CONSTRAINTS" -e "$ADAPTOR"

# 本 SOP 是普通 Qwen 训练，不使用 ModelOpt 蒸馏/量化或其 checkpoint 状态。
# 删除安装命令中的 ModelOpt 不会移除镜像里已有的包，必须显式卸载。
"$PYTHON_BIN" -m pip uninstall -y nvidia-modelopt
)
```

该实测栈使用 Transformers 5.16.1，超过 Bridge wheel 声明的 `<=5.12.1`；这是此 MUSA/adaptor 组合的已测配置，不代表完整上游依赖解析无冲突。不要为了消除声明冲突而无约束升级 Torch、Triton、TE 或安装全部 Bridge extras。

`nvidia-modelopt` 卸载仅适用于本文的普通训练流程。如果需要蒸馏、量化或恢复带 ModelOpt 状态的 checkpoint，应另行准备兼容且依赖完整的 ModelOpt 环境，不能按本文缺包路径执行这些功能。

## 3. 环境变量与预检

```bash
export OMP_NUM_THREADS=4
export TORCH_DEVICE_BACKEND_AUTOLOAD=1 TORCHDYNAMO_DISABLE=1
export MUSA_DEVICE_MAX_CONNECTIONS=1 CUDA_DEVICE_MAX_CONNECTIONS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TRAINING_MUSA_ADAPTOR_ENABLED=1 PYTHONDONTWRITEBYTECODE=1
export NCCL_DEBUG=ERROR MCCL_DEBUG=ERROR
export NCCL_TIMEOUT=1800 MCCL_TIMEOUT=1800
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export TORCH_CUDA_ARCH_LIST='8.0;9.0'
export PYTHONPATH="$ADAPTOR/src${PYTHONPATH:+:$PYTHONPATH}"
# 使用镜像中注册的 Core 和 pip 安装的 Bridge 时，避免残留源码路径覆盖它们。
unset MBRIDGE_PATH MEGATRON_LM_PATH

"$PYTHON_BIN" - <<'PY'
import sys
from importlib import metadata
print('Python:', sys.executable)
for name in ('torch', 'torch-musa', 'numpy', 'transformer-engine', 'triton',
             'mate', 'flash-attn', 'megatron-core', 'megatron-bridge',
             'transformers', 'megatron-energon', 'flash-linear-attention',
             'fla-core', 'qwen-vl-utils', 'omegaconf', 'hydra-core',
             'training-musa-adaptor'):
    print(name, metadata.version(name))
try:
    print('nvidia-modelopt:', metadata.version('nvidia-modelopt'))
    raise SystemExit('普通训练 SOP 要求先卸载 nvidia-modelopt')
except metadata.PackageNotFoundError:
    print('nvidia-modelopt: absent (expected)')

import numpy as np
import torch
print('NumPy path:', np.__file__)
print('Torch -> NumPy:', torch.tensor([1.0], device='cpu').numpy())
print('NumPy -> Torch:', torch.from_numpy(np.array([1.0], dtype=np.float32)))
import training_musa_adaptor as tma
tma.install()
import megatron.core as core
from megatron.bridge import AutoBridge
import megatron.bridge as bridge
from omegaconf import OmegaConf
import hydra
from qwen_vl_utils import process_vision_info
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
print('Core:', core.__version__, core.__file__)
print('Bridge:', bridge.__version__, bridge.__file__)
print('AutoBridge / OmegaConf / Hydra / qwen_vl_utils / FLA imports: OK')
print('MUSA:', torch.musa.is_available(), 'count:', torch.musa.device_count())
PY
```

预检必须核对 Core 是 0.19 系列的已适配构建、Bridge 是 0.6.2、FLA 两个包都是 0.5.2。若必须使用源码 checkout，再显式设置 `MBRIDGE_PATH` / `MEGATRON_LM_PATH` 并检查实际导入位置，不要混用旧版 Bridge 源码。

已确认的环境问题：

- 当前 Torch 构建使用 NumPy 1.x ABI；NumPy 2.5.4 会使 `tensor.numpy()` 失败，进而在 `all_gather_object()` 报 `Numpy is not available`。本 SOP 固定 1.26.1。
- `flash-linear-attention` 和 `fla-core` 必须一起固定为 0.5.2。该节点的 0.6.0 GDN 反向 tile=128 曾触发 Triton-MUSA SliceLayout 断言；本文沿用已跑通的 0.5.2，不依赖隔离实验中的 0.6.0 tile 补丁。
- 安装 Bridge 时使用 `--no-deps`，不会自动补 `omegaconf`、`hydra-core`、`qwen-vl-utils`；第 2 节已显式安装。
- Qwen3.5 的日志记录 `torch-musa-op-extension` 不可用，GDN 保留 FLA 算子；不能据此认为使用了 extension 的 TileLang GDN。Triton 版本建议和 TileLang 检查提示应与真正的 traceback/abort 区分。

## 4. 权重、数据准备与完整性确认

本次直接使用第 1 节的 cluster 现有目录，**不要重新下载已有权重和数据**。目录缺失时才参考以下准备方式，并将下载目标调整到实际有空间的位置。

```bash
# 可选：仅在相应本地目录不存在时下载。
modelscope download --model Qwen/Qwen3.5-4B --local_dir "$MODEL4B"
modelscope download --model Qwen/Qwen3.5-35B-A3B --local_dir "$MODEL35B"
modelscope download --model Qwen/Qwen3-VL-32B-Instruct --local_dir "$MODEL32B"
modelscope download --dataset AI-ModelScope/LLaVA-Pretrain --local_dir "$DATASET_ROOT"
```

数据目录需要 `blip_laion_cc_sbu_558k.json` 和标注引用的图片。若只有 `images.zip`，确认磁盘空间充足再解压；脚本会把 conversation 图片路径解析为绝对路径。当前 run 的转换结果指向 `/mnt/his_test/datasets/LLaVA-Pretrain/...jpg`，沿用现有目录结构即可。

检查模型配置、processor/tokenizer、权重分片完整性和一条样本图片：

```bash
"$PYTHON_BIN" - <<'PY'
import json, os
from pathlib import Path
from PIL import Image
from transformers import AutoProcessor
for key in ('MODEL4B', 'MODEL35B', 'MODEL32B'):
    root = Path(os.environ[key])
    config = json.loads((root / 'config.json').read_text())
    index = json.loads((root / 'model.safetensors.index.json').read_text())
    shards = set(index['weight_map'].values())
    missing = [name for name in shards if not (root / name).is_file()]
    assert not missing, (root, missing)
    processor = AutoProcessor.from_pretrained(root, trust_remote_code=True, local_files_only=True)
    print(key, config.get('model_type'), 'shards=', len(shards), type(processor).__name__)
root = Path(os.environ['DATASET_ROOT'])
data = json.loads((root / 'blip_laion_cc_sbu_558k.json').read_text())
sample = next(item for item in data if item.get('image'))
image = next((p for p in (root / sample['image'], root / 'images' / sample['image']) if p.is_file()), None)
assert image is not None, sample['image']
with Image.open(image) as im:
    im.verify()
print('dataset samples=', len(data), 'checked image=', image)
PY
```

模型 27B 的 cluster 目录实际叫 `Qwen3.8-27B`；不要在文档中改写为不存在的 `Qwen3.5-27B`。本次没有复测它。

## 5. 三个模型的 20 步验收命令

在第 1–4 节完成后，顺序运行，使用独立输出目录；8 卡设备必须空闲。以下配置对应本次日志：BF16、GBS=64、micro batch=2、seq_length=2048、attention_backend=flash。micro batch 和 seq_length 来自配置打印，不是每条样本的真实 token 长度。

```bash
S="$ADAPTOR/examples/megatron_bridge"

# Qwen3.5-4B：TP2 / PP1 / DP4，optimizer offload=0.4
MODEL_PATH="$MODEL4B" OUT="$RUN_ROOT/qwen35_4b" TRAIN_ITERS=20 GLOBAL_BATCH_SIZE=64 \
  PYTHON_BIN="$PYTHON_BIN" bash "$S/qwen35_vl/run_qwen35_vl_bridge.sh"

# Qwen3.5-35B-A3B：TP1 / PP1 / EP8 / ETP1，optimizer offload=1.0
MODEL_PATH="$MODEL35B" OUT="$RUN_ROOT/qwen35_35b_a3b" TRAIN_ITERS=20 GLOBAL_BATCH_SIZE=64 \
  PYTHON_BIN="$PYTHON_BIN" bash "$S/qwen35_vl/run_qwen35_vl_bridge.sh" \
  --tp 1 --pp 1 --ep 8 --etp 1 --optimizer-offload-fraction 1.0

# Qwen3-VL-32B：TP1 / PP8，first4 / last6，optimizer offload=0.6
MODEL_PATH="$MODEL32B" OUT="$RUN_ROOT/qwen3vl_32b" TRAIN_ITERS=20 GLOBAL_BATCH_SIZE=64 \
  PYTHON_BIN="$PYTHON_BIN" bash "$S/qwen3_vl/run_qwen3_vl_bridge.sh"
```

使用的脚本 revision 若改变默认值，应先核对配置打印是否仍为 micro batch=2、seq_length=2048，再比较步时。不要把不同配置的日志直接当作版本性能对照。

## 6. 2026-11-04 worker35012 三模型实测

步时统计来自日志中的 `elapsed time per iteration (ms)`；稳态沿用旧表口径，取 **第 11–20 步中位数**，不包含首步。loss 均为 `lm loss`，不混入 Qwen3.5 的 `mtp_1 loss`。

| 模型 | 首步时间 | 稳态中位数（11–20） | 稳态范围（11–20） | 首步 lm loss | 第 20 步 lm loss |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-4B | 35.603 s | **5.933 s** | 5.880–6.024 s | 3.058109 | 2.041883 |
| Qwen3.5-35B-A3B | 50.582 s | **17.512 s** | 17.381–17.806 s | 3.567537 | 2.139151 |
| Qwen3-VL-32B | 128.267 s | **25.579 s** | 25.265–26.003 s | 6.047277 | 3.649220 |

三份日志均有 20 条完整迭代记录，每一步 skipped=0、NaN=0，且有 `[after training is done]`；未发现 Python traceback。目录中没有单独持久化的退出码文件，因此这里只报告日志正常结束，不伪造进程退出码记录。

原始日志（每个目录同时含 `train.log` 和 `launcher.log`）：

```text
/home/bridge-work/runs/qwen35_4b_20261104_214508/train.log
/home/bridge-work/runs/qwen35_35b_a3b_20261104_220625/train.log
/home/bridge-work/runs/qwen3vl_32b_20261104_215451/train.log
```

首步包含首次执行和可能的编译/缓存影响；不同日期、节点、镜像构建或缓存状态的首步和稳态差异，不能单独归因于 Bridge 版本。

### 历史 27B 与旧节点记录

2026-11-03 worker35020 的 Qwen3.8-27B：TP1/PP8、first4/last6、optimizer offload=0.6，完成 20 步；首步 487.5 s，11–20 步中位数 33.389 s，lm loss `4.025290 -> 2.113969`。这不是本次 worker35012 的结果。

```bash
# 仅作为历史 27B 配置参考；本次未运行。
MODEL_PATH="$MODEL27B" OUT="$RUN_ROOT/qwen38_27b" TRAIN_ITERS=20 GLOBAL_BATCH_SIZE=64 \
  PYTHON_BIN="$PYTHON_BIN" bash "$S/qwen35_vl/run_qwen35_vl_bridge.sh" \
  --tp 1 --pp 8 --num-layers-in-first-pipeline-stage 4 \
  --num-layers-in-last-pipeline-stage 6 --optimizer-offload-fraction 0.6
```

2026-11-03 其他旧节点基线保留供追溯：4B 稳态 5.560 s、lm loss `3.058108 -> 2.035636`；35B-A3B 稳态 17.109 s、`3.567535 -> 2.137818`；VL-32B 稳态 22.459 s、`5.667618 -> 3.362208`。原输出根目录 `/ipfs/jingyuan/megatron_bridge_training_suit/runs/bridge062_sop_20261103/`。

## 7. 验收与常见失败

```bash
# 把路径换成待检查 run；先确认对应进程是否已退出。
LOG="$RUN_ROOT/qwen35_4b/train.log"
grep 'iteration ' "$LOG" | tail -25
grep -nE 'Traceback|OutOfMemoryError|out of memory|Assertion.*failed|SIGABRT' "$LOG" || true
grep '\[after training is done\]' "$LOG"
```

- 首步编译可能明显较慢；根据日志是否推进、进程和设备状态判断，不把暂时无 step 输出直接当成 hang。
- `Numpy is not available`：先执行第 3 节 CPU NumPy/Torch 双向转换预检；该节点已确认 NumPy 2.x ABI 不兼容。
- `No module named omegaconf` / `qwen_vl_utils is required`：检查第 2 节是否完整安装，且使用的是同一训练 Python。
- `constraint flash-linear-attention==0.6.0`：重新生成约束文件，按第 2 节排除两个 FLA 包，再一起安装 0.5.2。
- ModelOpt 导入时报 `pulp` 等缺失：普通训练按本文手动卸载 `nvidia-modelopt`；需要 ModelOpt 功能时应补齐完整兼容栈，不能用缺包路径恢复其状态。
- `fetch_image(None)`：确认 adaptor 包含 Bridge 0.6.2 的 JSON null-media 清理补丁。
- `RuntimeError: 0 active drivers`：检查 MUSA Triton 驱动发现及 TE 初始化日志；若启动确实卡在 TE Triton 初始化，可参考旧 SOP 对 `NVTE_USE_CAST_TRANSPOSE_TRITON=0` 的诊断说明，不默认全局关闭。
- 这些 run 使用 `attention_backend=flash`，不作为 local/unfused attention 或 VERL 左填充路径的验证证据。
