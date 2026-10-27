# RC5 更新版镜像（2026-10-26）：用 training-musa-adaptor 拉起 Qwen3-VL / Qwen3.5

[文档导航](../README.md) · [Qwen3-VL 入口](../../examples/megatron_bridge/qwen3_vl/README.md) · [Qwen3.5 专用入口](../../examples/megatron_bridge/qwen35_vl/README.md)

适用 RC5 更新版镜像（`v2.2.0-rc5-py312-20261026`，2026-10-26 起），8 × MTT S5000（80 GB）。
路径均由使用者填写；文中 worker35020 的路径只作示例。
本文替代 RC5 旧版镜像（`v2.2.0-rc5-20261016`）的 [SOP](MEGATRON_BRIDGE_RC5_QWEN_EXAMPLE_2026-10-19.md)，旧版镜像不再支持。
与 RC5 旧版相比：不再换装 flash-attention，依赖改为冻结已有包后由 pip 解析补齐，
Core / Bridge 改为 pip 安装、不再另备源码归档，基础栈版本与参考步时更新。
逐项依据见 [MATE 0.2.8 / FA post2 核查](MATE028_FA_POST2_RECHECK_2026-10-26.md) 与本文末尾的验证记录。

1. 进入容器，核对基础栈
2. 补齐依赖
3. 准备环境变量
4. 准备权重和数据，做单进程预检
5. 拉起训练
6. 启动后核对

需要跑上游 Core / Bridge 单测时见[第 7 节](#7-上游单测可选)。

## 1. 进入容器，核对基础栈

同一台机器的多个容器可能共用 8 张卡，每次启动前确认
`mthreads-gmi` 显示 8 张卡显存为 0、没有残留进程。

镜像自带下列厂商构建，**全部保留**，不要从普通 PyPI 重装 Torch / TE / Triton / TVM FFI / flash-attn：

| 组件 | 版本 |
|---|---|
| Python | 3.12.13（`/usr/bin/python3`） |
| MUSA SDK | 4.3.8（`/usr/local/musa/version.json`） |
| torch / torch_musa | 2.9.0.post1 |
| torchada | 0.1.102 |
| Transformer Engine | 2.13.0+4d33acc2 |
| flash-attn | 2.8.3.post2（MUSA 厂商构建） |
| MATE / flash-attn-3 | 0.2.8 / 0.2.8+musa |
| tilelang-musa / apache-tvm-ffi | 0.1.12+musa.4 / 0.1.11.post1+musa.1 |
| Triton / z3-solver | 3.2.0 / 4.15.4.0 |

```bash
python3 -c "import torch, torch_musa, transformer_engine, mate, flash_attn; print(torch.__version__, transformer_engine.__version__, mate.__version__, flash_attn.__version__)"
```

镜像自带的 flash-attn 2.8.3.post2 已包含 RC5 旧版 SOP 要求源码安装的 `kuae-release-2.8.3-post1`
（`c9a2e2c`）的全部内容，并额外修复了 TE 的 `(-1, 0)` 因果窗口路由，**不需要再换装**。

适配器须包含 2026-10-26 的 MATE 0.2.8 / flash-attn 2.8.3.post2 适配（提交
`fix(flash-attn): target flash-attn 2.8.3.post2 and MATE 0.2.8` 及其前后几个提交）。
更早的适配器在本镜像上会丢掉 D=256 attention 修复。

## 2. 补齐依赖

镜像缺少 Bridge / Qwen3.5 需要的部分包，自带的 Transformers 4.57.0 也无法识别 Qwen3.5（`qwen3_5`）。
先注册镜像自带的 Megatron-Core，再冻结已有包的版本，只列出顶层依赖，让 pip 按依赖关系补齐其余缺失的包，
最后用 pip 安装 Megatron-Bridge 和本仓库。

**先填写两个绝对路径**：`ADAPTOR` 是本仓库的 checkout，`WORKDIR` 存放 TileLang 缓存、日志和训练输出：

```bash
export ADAPTOR=/path/to/training-musa-adaptor
export WORKDIR=/path/to/bridge-work
```

worker35020 示例（`WORKDIR` 中的 `training_suit` 与 `ADAPTOR` 中的 `training_suite` 是两个不同目录）：

```bash
export ADAPTOR=/ipfs/jingyuan/megatron_bridge_training_suite/training-musa-adaptor
export WORKDIR=/ipfs/jingyuan/megatron_bridge_training_suit
```

然后安装：

```bash
export PYTHON_BIN=python3
INDEX=https://pypi.tuna.tsinghua.edu.cn/simple

# 与 ms-swift 一致：注册镜像自带的 Megatron-Core 源码；已安装 Core 时跳过
"$PYTHON_BIN" -m pip show megatron-core >/dev/null 2>&1 \
  || "$PYTHON_BIN" -m pip install --no-deps --no-build-isolation -e /home/Megatron-LM

TMA_CONSTRAINTS="$(mktemp /tmp/tma-existing-packages.XXXXXX.txt)"
"$PYTHON_BIN" -m pip list --format=freeze \
  | grep -viE '^(transformers|tokenizers|huggingface[-_]hub|pyyaml|wcmatch)==' > "$TMA_CONSTRAINTS"
"$PYTHON_BIN" -m pip install --index-url "$INDEX" -c "$TMA_CONSTRAINTS" \
    'transformers==5.16.1' 'nvidia-modelopt==0.42.0' 'megatron-energon==6.0.1' \
    'flash-linear-attention==0.5.2' 'fla-core==0.5.2'
# Bridge 的包声明要求 CUDA 版 TE / mamba-ssm 等和 transformers<=5.3.0，只能不带依赖安装
"$PYTHON_BIN" -m pip install --no-deps --index-url "$INDEX" 'megatron-bridge==0.4.2'
"$PYTHON_BIN" -m pip install --no-build-isolation --index-url "$INDEX" -c "$TMA_CONSTRAINTS" -e "$ADAPTOR"
```

使用 [pip constraints](https://pip.pypa.io/en/stable/user_guide/#constraints-files) 保留已有版本；
不使用 `-U`、`--force-reinstall`、`--ignore-installed`。冻结清单只放开五个包：

- transformers / tokenizers / huggingface-hub：明确更新为 5.16.1 / 0.23.3 / 1.33.0；
- PyYAML 6.0.1 → 6.0.3、wcmatch 11.2 → 10.2.1：energon 依赖的 multi-storage-client 声明
  `pyyaml>=6.0.3`、`wcmatch<11`。镜像中依赖 wcmatch 的只有 e2b（接受 `>=10.1,<12`）。

其余已有包（包括 Torch、TE、MATE、FlashAttention、TileLang、setuptools）版本不变。
nvidia-modelopt 用 0.42.0：0.44.0 要求 `setuptools>=80`，而镜像为 79.0.1（vLLM 要求 `<80`）；
0.42.0 满足 Bridge 0.4.2 的 `>=0.42.0a0`。

- **Megatron-Core**：镜像只有 `/home/Megatron-LM` 源码（`5be962670`，即 `core_v0.19.0`，自报 `0.19.1+5be962670`），
  没有安装记录。与 [ms-swift 快速开始](../../examples/ms_swift/README.md#1-准备运行环境) 一样以 `--no-deps -e` 注册；
  它声明的依赖只有 torch / numpy / packaging，镜像已有。其他机器换成对应的 Core 源码路径。
- **Megatron-Bridge**：PyPI 的 `megatron-bridge==0.4.2` 与 `v0.4.2`（`c810129`）源码的 Python 代码一致。
  它的包声明要求 `transformers<=5.3.0` 以及 `transformer-engine[pytorch,core_cu13]`、`mamba-ssm`、`causal-conv1d`、
  `nvidia-resiliency-ext` 等 CUDA 包，与本栈冲突，因此只有这一个包用 `--no-deps`；
  训练实际需要的依赖由上一条命令补齐。`pip check` 会列出 megatron-bridge 这些未满足的声明，属预期。

本镜像实测补装 19 个包（另有 Core、Bridge 与本仓库）：上面列出的 4 个，以及由 pip 解析的
multi-storage-client、webdataset、braceexpand、xattr、pulp、nvidia-ml-py、s3fs、botocore 等。
其中 s3fs / aiobotocore 是 energon 声明的依赖，本流程不使用 S3，但保留完整依赖关系。
安装末尾 pip 打印的 `miles 0.1.0 requires ...`，以及 `pip check` 中镜像原有的 miles / vLLM / grpc 项，
与本流程无关。

## 3. 准备环境变量

| 源码 | 版本 | 路径 |
|---|---|---|
| training-musa-adaptor | 见第 1 节的版本要求 | `$ADAPTOR` |
| torch_musa_op_extension（可选，见下文） | `bbc7be6` | 自行填写，见下文 |

Core / Bridge 已在第 2 节安装，启动脚本直接使用已安装的包；只有开发或跑上游单测时才设置
`MBRIDGE_PATH` / `MEGATRON_LM_PATH`，用源码 checkout 覆盖它们。

```bash
export TILELANG_CACHE_DIR="$WORKDIR/tilelang_cache"   # 持久缓存，避免每次冷编译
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

训练使用 eager 加 Triton / TileLang JIT，不启用 `torch.compile`。
TileLang 缓存按版本分目录，换到 musa.4 后第一次运行会重新编译。

### 可选：Qwen3.5 的 GDN 改走 TileLang（torch_musa_op_extension）

默认不需要 torch_musa_op_extension：Qwen3.5 的 GDN（gated delta rule）走 flash-linear-attention 的 Triton 实现。
需要 TileLang 实现时，再把 torch_musa_op_extension 源码路径加入环境：

```bash
export TORCH_MUSA_OP_EXTENSION_PATH=/path/to/torch_musa_op_extension
# worker35020 示例：/ipfs/jingyuan/megatron_bridge_training_suite/torch_musa_op_extension
```

设置后适配器会把支持的 GDN 调用转给 torch_musa_op_extension 的 TileLang 实现，不支持的形状仍回到 fla。
`bbc7be6` 在镜像自带的 tilelang-musa 0.1.12+musa.4 上可用。两条路径 loss 一致；TileLang 更快：

| 模型（GBS 64） | 稳态步时 TileLang | 稳态步时 fla |
|---|---:|---:|
| Qwen3.5-4B | 5.1 s | 5.8 s（+13%） |

Qwen3.8-27B、Qwen3.5-35B-A3B 未在本镜像上复测；RC5 旧版上 TileLang 分别快 15% 和 6%。
Qwen3-VL 没有 GDN 层，不受这个选项影响。

## 4. 准备权重和数据，做单进程预检

**先填写模型和数据的绝对路径**；切换模型时修改 `MODEL_PATH`：

```bash
export MODEL_PATH=/path/to/Qwen3.5-4B
export DATASET_ROOT=/path/to/LLaVA-Pretrain
```

worker35020 上已有的模型与数据（示例）：

| 模型 | MODEL_PATH |
|---|---|
| Qwen3-VL-32B-Instruct | `/mnt/his_test/models/Qwen3-VL-32B-Instruct` |
| Qwen3.5-4B | `/ipfs/models/Qwen3.5-4B` |
| Qwen3.8-27B | `/mnt/his_test/models/Qwen3.8-27B` |
| Qwen3.5-35B-A3B | `/mnt/his_test/models/Qwen3.5-35B-A3B` |

```bash
export DATASET_ROOT=/mnt/his_test/datasets/LLaVA-Pretrain
```

**模型。** 目录需要完整的配置、tokenizer / processor、权重索引及其引用的全部分片。
可从团队模型库复制，或从 ModelScope 下载，例如 [Qwen3.5-4B](https://modelscope.cn/models/Qwen/Qwen3.5-4B)：

```bash
modelscope download Qwen/Qwen3.5-4B --local-dir "$MODEL_PATH"
```

其他模型换成 `Qwen/Qwen3-VL-32B-Instruct`、`Qwen/Qwen3.8-27B` 或 `Qwen/Qwen3.5-35B-A3B`。

**数据：下载 LLaVA-Pretrain。** [ModelScope 上的 LLaVA-Pretrain](https://modelscope.cn/datasets/AI-ModelScope/LLaVA-Pretrain)
提供标注 `blip_laion_cc_sbu_558k.json`（约 180 MB，558128 条）和约 **27.4 GB** 的 `images.zip`，
需同时预留压缩包和解压后的空间。已有解压好的数据可跳过下面两步。

```bash
modelscope download --repo-type dataset AI-ModelScope/LLaVA-Pretrain \
  blip_laion_cc_sbu_558k.json images.zip --local-dir "$DATASET_ROOT"
python3 -m zipfile -e "$DATASET_ROOT/images.zip" "$DATASET_ROOT"
```

压缩包内直接是 `00000/` 等子目录，解压到 `DATASET_ROOT` 后，标注中的图片路径（如 `00453/004539375.jpg`）
从该目录解析；确认解压完整后可删除 `images.zip`。

单进程预检（检查依赖来源和当前的 `MODEL_PATH` / `DATASET_ROOT`）：

```bash
PYTHONPATH="${TORCH_MUSA_OP_EXTENSION_PATH:-}" "$PYTHON_BIN" - <<'PYPROBE'
import training_musa_adaptor as tma
tma.install()
import importlib
import json
import os
from pathlib import Path
import torch
from transformers import AutoConfig, AutoProcessor
for name in ("megatron.bridge", "megatron.core", "transformer_engine.pytorch", "tvm_ffi",
             "tilelang", "mate", "flash_attn", "modelopt.torch.quantization", "qwen_vl_utils",
             "megatron.energon", "fla.ops.gated_delta_rule"):
    print(name, importlib.import_module(name).__file__)
assert torch.musa.is_available() and torch.musa.device_count() == 8
model = os.environ["MODEL_PATH"]
print(AutoConfig.from_pretrained(model, local_files_only=True).model_type)
print(type(AutoProcessor.from_pretrained(model, local_files_only=True)).__name__)
data = Path(os.environ["DATASET_ROOT"])
sample = json.loads((data / "blip_laion_cc_sbu_558k.json").read_text())[0]
assert (data / sample["image"]).is_file(), data / sample["image"]
print("data OK", data)
PYPROBE
```

预期 Qwen3-VL 输出 `qwen3_vl`、Qwen3.5 系列输出 `qwen3_5`，processor 均为 `Qwen3VLProcessor`，最后一行为 `data OK`。

设置了 `TORCH_MUSA_OP_EXTENSION_PATH` 时，再运行 GDN 冒烟测试，退出码为 0 且输出含 `SSM_PASS all` 后再启动训练
（该测试检查 TileLang 路径，不使用 torch_musa_op_extension 时跳过）：

```bash
nohup bash -c 'python3 -u "$ADAPTOR/tests/gdn_smoke.py"; echo "rc=$?"' \
    > "$WORKDIR/gdn_smoke.log" 2>&1 < /dev/null &
```

## 5. 拉起训练

每个模型使用新的 `OUT`，同一台机器上串行运行，前一个退出、显存释放后再启动下一个。以 Qwen3.5-4B 为例（`MODEL_PATH`、`DATASET_ROOT` 已在第 4 节设置）：

```bash
export OUT="$WORKDIR/runs/qwen35_4b_$(date +%Y%m%d_%H%M%S)"
export TRAIN_ITERS=20 GLOBAL_BATCH_SIZE=64
mkdir -p "$OUT"
nohup bash -c '
    bash "$ADAPTOR/examples/megatron_bridge/qwen35_vl/run_qwen35_vl_bridge.sh"
    rc=$?
    printf "%s\n" "$rc" > "$OUT/train.exit_code"
    exit "$rc"
' > "$OUT/launcher.log" 2>&1 < /dev/null &
tail -f "$OUT/launcher.log"
```

其他模型换 `MODEL_PATH` 和脚本，追加下表的参数（脚本路径相对 `$ADAPTOR/examples/megatron_bridge/`）：

| 模型 | 脚本与追加参数 | 并行 |
|---|---|---|
| Qwen3-VL-32B | `qwen3_vl/run_qwen3_vl_bridge.sh` | TP1 / PP8 |
| Qwen3.5-4B | `qwen35_vl/run_qwen35_vl_bridge.sh` | TP2 / PP1 / DP4 |
| Qwen3.8-27B | `qwen35_vl/run_qwen35_vl_bridge.sh --tp 1 --pp 8 --first-pp-layers 4 --last-pp-layers 6 --optimizer-offload-fraction 0.6` | TP1 / PP8 |
| Qwen3.5-35B-A3B | `qwen35_vl/run_qwen35_vl_bridge.sh --tp 1 --pp 1 --optimizer-offload-fraction 0.6 model.expert_model_parallel_size=8 model.expert_tensor_parallel_size=1` | EP8 / ETP1 |

27B 必须用 offload 0.6，0.4 会在第 2 步 OOM（RC5 旧版结论，本镜像未复测）。
默认在已有 HF 权重上继续训练；从头预训练（随机初始化）时追加
`--load-hf-weights false --lr 1e-4 --min-lr 1e-5 --lr-warmup-iters 10`，且必须使用新的 `OUT`。
其余参数与默认值见 [Qwen3.5 入口](../../examples/megatron_bridge/qwen35_vl/README.md) 和
[Qwen3-VL 入口](../../examples/megatron_bridge/qwen3_vl/README.md)。脚本不保存 checkpoint。

## 6. 启动后核对

1. **首步耗时**：TileLang 缓存为空时首步明显更慢，期间日志不更新（本镜像实测 Qwen3.5-4B 约 4–5 分钟，
   Qwen3-VL-32B 约 77 s）；判断是否卡住时，看 iteration 编号是否推进。
2. **首步 loss**：

   | 模型 | 加载 HF 权重 | 从头预训练 |
   |---|---:|---:|
   | Qwen3-VL-32B | 约 6 | 约 13.1 |
   | Qwen3.5-4B | 约 4.3 | 约 13.0 |
   | Qwen3.8-27B | — | 约 13.5 |
   | Qwen3.5-35B-A3B | — | 约 12.8 |

   Qwen3.5 系列加载权重时如果首步在 11–12，或者从头预训练时恰好是 12.422（= ln 248320），
   说明适配器版本不对（缺少 TE 2.13 zero-centered RMSNorm 修复）。从头预训练一栏为 RC5 旧版实测值。
3. **稳态步时**（GBS 64）：32B 约 26 s，4B 约 5.8 s（fla）/ 5.1 s（TileLang）；
   27B 约 29 s、35B-A3B 约 15.5 s 为 RC5 旧版值，本镜像未复测。
4. **GDN 路径**（Qwen3.5）：设置了 `TORCH_MUSA_OP_EXTENSION_PATH` 时，日志中应出现
   `chunked gated delta rule dispatched to torch-musa-op-extension tilelang`；未设置时出现
   `torch-musa-op-extension is unavailable ... keeps running on flash-linear-attention's kernels`，这是预期的提示，不是错误。
5. **结束**：`$OUT/train.exit_code` 为 0，`train.log` 中 loss、grad norm 有限，NaN / skipped 为 0。
   没有出现退出码文件说明还没结束，不能当成成功。

日志中以下文字可以忽略：

- 启动时 FP64 top-k 探针打印 muDNN 不支持 DOUBLE；
- 适配器报告里 `deepspeed.zero.grad-norm.fp32` 为 failed（本流程不使用 DeepSpeed）；
- `Failed to import from vllm._C`；
- diffusers 0.37 的 `flash_attn is installed but failed to import: cannot import name '_wrapped_flash_attn_backward'`
  （diffusers 自行回退到 PyTorch attention，训练不使用它）；
- fla 的 `Current Triton version 3.2.0 is below the recommended 3.3.0`。

其他 traceback 或非零退出码要按实际错误处理。

## 7. 上游单测（可选）

先按 [RC5 旧版单测环境](RC5_UT_INTERFACE_REPAIRS_2026-10-20.md#环境和独立导入) 用 `pip install --no-deps -e`
安装 Core / Bridge 并补齐测试依赖，再按 [UT sweep 标准流程](../../scripts/ut_sweep/README.md#完整一轮的标准流程) 运行。
已知不稳定的文件见[这里](../../scripts/ut_sweep/README.md#已知的不稳定文件)。该流程尚未在本镜像上重跑。

## 验证记录

**2026-10-27，pip 安装 Core / Bridge + constraints 补依赖。** 在 worker35020 未改动的 RC5 更新版基础环境
（`pip list` 与 10-26 安装前快照一致）中，用 `python3 -m venv --system-site-packages` 叠加层原样执行第 2 节命令，
基础环境保持干净；其后按第 3–6 节运行，未设置 `MBRIDGE_PATH` / `MEGATRON_LM_PATH`，每个模型 20 步、GBS 64、加载 HF 权重：

| 模型 | 退出码 | 首步 loss | 第 20 步 loss | 稳态步时（11–20 步） | NaN / skipped |
|---|---|---:|---:|---:|---|
| Qwen3.5-4B（fla） | 0 | 4.287 | 2.918 | 5.38–6.03 s（均值 5.65 s） | 0 / 0 |
| Qwen3-VL-32B | 0 | 6.058 | 3.611 | 24.8–26.4 s | 0 / 0 |

- 启动脚本打印 Bridge 0.4.2 来自安装位置、Core `0.19.1+5be962670` 来自 `/home/Megatron-LM`；
  首步 loss 与同日源码方式的运行逐位相同。
- 安装后对比基础环境：已有包只有 HF 三件套、PyYAML、wcmatch 变化，没有删除；新增 19 个依赖与 Core、Bridge、本仓库。
  `pip check` 新增的只有 megatron-bridge 未满足的声明（CUDA 包、`transformers<=5.3.0`、`hydra-core<=1.3.2`）
  和 miles 对 transformers 版本提示的变化。
- 另以 `MBRIDGE_PATH` / `MEGATRON_LM_PATH` 指向 `$WORKDIR` 下的源码跑 Qwen3.5-4B 2 步，退出码 0，
  脚本改用源码与 Core shim，首步 loss 相同。
- 原始日志在 `/ipfs/jingyuan/megatron_bridge_training_suit/runs/sop_bridge_pip_20261027/`；
  同日 Core / Bridge 仍用源码方式的 constraints 运行（4B 2.924 / 32B 3.591）在 `runs/sop_constraints_20261027/`。

**2026-10-26，`--no-deps` 显式清单（已被第 2 节替代）。**

| 模型 | 退出码 | 首步 loss | 稳态步时 | NaN / skipped |
|---|---|---:|---:|---|
| Qwen3.5-4B（fla） | 0 | 4.287 | 5.76 s | 0 / 0 |
| Qwen3.5-4B（TileLang GDN） | 0 | 4.286 | 5.12 s | 0 / 0 |
| Qwen3-VL-32B | 0 | 6.06 | 25.4–26.4 s | 0 / 0 |

两个 4B 运行第 20 步 LM loss 为 2.9293 / 2.9309。原始日志在
`/ipfs/jingyuan/megatron_bridge_training_suit/runs/sop_newimage_20261026/` 与 `runs/newimage_*`。

## 限制

- 本镜像只验证了 Qwen3.5-4B 与 Qwen3-VL-32B 的 eager 训练；27B、35B-A3B 与从头预训练沿用 RC5 旧版结论。
- `torch.compile`、FP8、checkpoint 恢复不在范围内。
- `nvidia-resiliency-ext` 未安装，入口只用 annotation stub，不要开启 inprocess_restart。
- Qwen3.8-27B 的 `output_gate_type=swish` 尚未被 Bridge / Core 处理，结果只说明配置能运行。
- MATE 0.2.8 的 MUBIN 预编译内核下载路径有误（404），本流程不经过该路径；直接调用 MATE `auto`
  的其他代码需按 [核查记录](MATE028_FA_POST2_RECHECK_2026-10-26.md) 设置离线目录。
