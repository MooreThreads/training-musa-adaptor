# RC5 基础镜像：用 training-musa-adaptor 拉起 Qwen3-VL / Qwen3.5

[文档导航](../README.md) · [Qwen3-VL 入口](../../examples/megatron_bridge/qwen3_vl/README.md) · [Qwen3.5 专用入口](../../examples/megatron_bridge/qwen35_vl/README.md)

> **2026-10-26 起本文对应的 RC5 旧版镜像（`v2.2.0-rc5-20261016`）不再受支持。** 本 SOP 依赖的 `flash-attn.varlen-causal-window.musa` 与
> `mate.tilelang.*` 已从本包删除，按本文在 RC5 旧版镜像上训练 Qwen3.5 会在 D=256 attention 处失败。
> 本文保留为历史记录，见 [新镜像 MATE/FA 核查](MATE028_FA_POST2_RECHECK_2026-10-26.md)；
> RC5 更新版的拉起步骤见 [2026-10-26 SOP](MEGATRON_BRIDGE_QWEN_SOP_2026-10-26.md)。

适用镜像 `sh-harbor.mthreads.com/mcctest/training-suite:v2.2.0-rc5-20261016`，8 × MTT S5000（80 GB）。
本文从未改动的镜像开始，到拉起 Qwen3-VL-32B、Qwen3.5-4B、Qwen3.8-27B、Qwen3.5-35B-A3B 的训练为止：

1. 进入容器，核对基础栈
2. 补齐依赖
3. 换装 flash-attention
4. 准备源码与环境变量
5. 检查输入，做单进程预检
6. 拉起训练
7. 启动后核对

需要跑上游 Core / Bridge 单测时见[第 8 节](#8-上游单测可选)。

## 1. 进入容器，核对基础栈

本集群的 RC5 容器在 tmux session **2**。同一台机器的多个容器共用 8 张卡，每次启动前确认
`mthreads-gmi` 显示 8 张卡显存为 0、没有残留进程。

镜像自带下列厂商构建，**全部保留**，不要从普通 PyPI 重装 Torch / TE / Triton / TVM FFI：

| 组件 | RC5 版本 |
|---|---|
| Python | 3.10.12（`/usr/bin/python3`） |
| MUSA SDK / mcc | 4.3.8 / 5.1.0（`/usr/local/musa/version.json`） |
| torch / torch_musa | 2.9.0.post1 |
| torchada | 0.1.97 |
| Transformer Engine | 2.13.0+213a232e |
| MATE / flash-attn-3 | 0.2.4 / 0.2.4+musa |
| tilelang-musa / apache-tvm-ffi | 0.1.12+musa.2 / 0.1.11.post1+musa.1 |
| Triton / z3-solver | 3.2.0 / 4.15.4.0 |

```bash
python3 -c "import torch, torch_musa, transformer_engine, mate; print(torch.__version__, transformer_engine.__version__)"
```

## 2. 补齐依赖

镜像缺少 Bridge / Qwen3.5 需要的部分包，自带的 Transformers 4.57.0 也无法识别 Qwen3.5（`qwen3_5`）。
下面的命令只安装缺失的包，已有的保持不动；全部使用 `--no-deps`，因此显式列出了间接依赖。

```bash
export ADAPTOR=/ipfs/jingyuan/megatron_bridge_training_suite/training-musa-adaptor
export WORKDIR=/ipfs/jingyuan/megatron_bridge_training_suit
export PYTHON_BIN=python3
INDEX=https://pypi.tuna.tsinghua.edu.cn/simple

"$PYTHON_BIN" -m pip list --format=freeze > "$WORKDIR/pip_before_$(date +%Y%m%d_%H%M%S).txt"
"$PYTHON_BIN" - "$INDEX" <<'PYINSTALL'
import importlib.metadata as md
import subprocess
import sys
pins = """
nvidia-modelopt==0.44.0 pulp==3.3.2 prettytable==3.18.0
qwen-vl-utils==0.0.14 megatron-energon==6.0.1 multi-storage-client==1.1.0
diffusers==0.40.0 webdataset==1.0.2 braceexpand==0.1.7 s3fs==2026.9.0
bracex==3.0.1 wcmatch==11.0.1 defusedxml==0.7.1 xattr==1.3.0
pynvml==13.0.1 nvidia-ml-py==13.610.43 av==17.1.0 aiobotocore==3.9.2
botocore==1.43.106 aioitertools==0.13.0 jmespath==1.1.0
z3-solver==4.15.4.0 fla-core==0.5.2 flash-linear-attention==0.5.2
""".split()
missing = []
for pin in pins:
    name = pin.split("==", 1)[0]
    try:
        print("KEEP", name, md.version(name))
    except md.PackageNotFoundError:
        missing.append(pin)
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps",
                    "--no-cache-dir", "--index-url", sys.argv[1], *missing], check=True)
PYINSTALL
"$PYTHON_BIN" -m pip install --no-deps --no-cache-dir --index-url "$INDEX" \
    transformers==5.16.1 tokenizers==0.23.3 huggingface-hub==1.33.0
"$PYTHON_BIN" -m pip install --no-deps --no-build-isolation -e "$ADAPTOR"
```

装完后 `pip check` 仍然非零，这是已知情况：镜像原有 grpcio / vLLM / vllm-musa 冲突，
补装的 multi-storage-client、aiobotocore、nvidia-modelopt、s3fs 也有版本声明不匹配。
它们不影响本文的训练流程，但本流程没有测试 S3 / 云存储和量化导出。

## 3. 换装 flash-attention

使用 `https://sh-code.mthreads.com/ai/flash-attention.git` 分支 `kuae-release-2.8.3-post1`（`c9a2e2c`）
源码安装的 egg（经 `easy-install.pth` 加载）。镜像自带的同版本号 `flash_attn` wheel 会遮蔽它，需要先卸载：

```bash
pip uninstall -y flash_attn
python3 -c "import flash_attn; print(flash_attn.__file__)"   # 应指向 ...-py3.10-linux-x86_64.egg/
```

源码构建命令待补。

## 4. 准备源码与环境变量

| 源码 | 版本 | 本集群路径 |
|---|---|---|
| training-musa-adaptor | 当前 `master` | `$ADAPTOR` |
| Megatron-LM | `core_v0.19.0`（`5be9626`，源码自报 0.19.1） | `$WORKDIR/Megatron-LM-core_v0.19.0` |
| Megatron-Bridge | `v0.4.2`（`c810129`） | `$WORKDIR/Megatron-Bridge-0.4.2` |
| torch_musa_op_extension（可选，见下文） | `bbc7be6` | `/ipfs/jingyuan/megatron_bridge_training_suite/torch_musa_op_extension` |

换机器时，Core / Bridge 从 GitHub 下载对应 tag 的官方源码归档并记录 SHA256；已有目录先核对来源，不要覆盖。注意 `WORKDIR` 中的 `training_suit`
与适配器路径中的 `training_suite` 是两个不同目录。

```bash
export MBRIDGE_PATH="$WORKDIR/Megatron-Bridge-0.4.2"
export MEGATRON_LM_PATH="$WORKDIR/Megatron-LM-core_v0.19.0"
export DATASET_ROOT=/mnt/his_test/datasets/LLaVA-Pretrain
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

### 可选：Qwen3.5 的 GDN 改走 TileLang（torch_musa_op_extension）

默认不需要 torch_musa_op_extension：Qwen3.5 的 GDN（gated delta rule）走 flash-linear-attention 的 Triton 实现。
需要 TileLang 实现时，再把 torch_musa_op_extension 源码路径加入环境：

```bash
export TORCH_MUSA_OP_EXTENSION_PATH="/ipfs/jingyuan/megatron_bridge_training_suite/torch_musa_op_extension"
```

设置后适配器会把支持的 GDN 调用转给 torch_musa_op_extension 的 TileLang 实现，不支持的形状仍回到 fla。
该路径要求镜像自带的 tilelang-musa 0.1.12，不能降到 0.1.8。
两条路径都能完成训练，loss 一致；TileLang 更快，但缓存为空时首步编译更久：

| 模型（GBS 64） | 稳态步时 TileLang | 稳态步时 fla |
|---|---:|---:|
| Qwen3.5-4B | 5.8 s | 6.2 s（+8%） |
| Qwen3.8-27B | 32.0 s | 36.6 s（+15%） |
| Qwen3.5-35B-A3B | 15.6 s | 16.6 s（+6%） |

Qwen3-VL 没有 GDN 层，不受这个选项影响。

## 5. 检查输入，做单进程预检

| 模型 | MODEL_PATH |
|---|---|
| Qwen3-VL-32B-Instruct | `/mnt/his_test/models/Qwen3-VL-32B-Instruct` |
| Qwen3.5-4B | `/ipfs/models/Qwen3.5-4B` |
| Qwen3.8-27B | `/mnt/his_test/models/Qwen3.8-27B` |
| Qwen3.5-35B-A3B | `/mnt/his_test/models/Qwen3.5-35B-A3B` |

模型目录需要完整的配置、tokenizer / processor、权重索引及其引用的全部分片；
`DATASET_ROOT` 下需要 `blip_laion_cc_sbu_558k.json` 和解压后的图片，图片相对路径从该目录解析。

bash 训练入口会自动生成 Core 版本元数据。单进程预检需要自己准备（`MCORE_SHIM` 须为新目录）：

```bash
export MCORE_SHIM="$WORKDIR/mcore_shim_$(date +%Y%m%d_%H%M%S)"
"$PYTHON_BIN" - <<'PYSHIM'
import os
import runpy
from pathlib import Path
p = Path(os.environ["MCORE_SHIM"])
p.mkdir()
core = Path(os.environ["MEGATRON_LM_PATH"])
info = runpy.run_path(str(core / "megatron/core/package_info.py"))
v = ".".join(str(info[k]) for k in ("MAJOR", "MINOR", "PATCH")) + info["PRE_RELEASE"]
(p / "megatron").symlink_to(core / "megatron", target_is_directory=True)
d = p / f"megatron_core-{v}.dist-info"
d.mkdir()
(d / "METADATA").write_text(f"Metadata-Version: 2.1\nName: megatron-core\nVersion: {v}\n")
PYSHIM
export PYTHONPATH="$MBRIDGE_PATH/src:$MCORE_SHIM:$ADAPTOR/src${TORCH_MUSA_OP_EXTENSION_PATH:+:$TORCH_MUSA_OP_EXTENSION_PATH}"
"$PYTHON_BIN" - <<'PYPROBE'
import training_musa_adaptor as tma
tma.install()
import importlib
import torch
from transformers import AutoConfig, AutoProcessor
for name in ("transformer_engine.pytorch", "tvm_ffi", "tilelang", "mate", "flash_attn",
             "modelopt.torch.quantization", "qwen_vl_utils", "megatron.energon",
             "fla.ops.gated_delta_rule"):
    print(name, importlib.import_module(name).__file__)
assert torch.musa.is_available() and torch.musa.device_count() == 8
for model in ("/mnt/his_test/models/Qwen3-VL-32B-Instruct", "/ipfs/models/Qwen3.5-4B"):
    print(AutoConfig.from_pretrained(model, local_files_only=True).model_type)
    print(type(AutoProcessor.from_pretrained(model, local_files_only=True)).__name__)
PYPROBE
```

设置了 `TORCH_MUSA_OP_EXTENSION_PATH` 时，再在后台运行 GDN 冒烟测试，退出码为 0 且输出含 `SSM_PASS all` 后再启动训练
（该测试检查 TileLang 路径，不使用 torch_musa_op_extension 时跳过）：

```bash
nohup bash -c 'python3 -u "$ADAPTOR/tests/gdn_smoke.py"; echo "rc=$?"' \
    > "$WORKDIR/gdn_smoke.log" 2>&1 < /dev/null &
```

## 6. 拉起训练

每个模型使用新的 `OUT`，同一台机器上串行运行，前一个退出、显存释放后再启动下一个。以 Qwen3.5-4B 为例：

```bash
export MODEL_PATH=/ipfs/models/Qwen3.5-4B
export OUT="$WORKDIR/runs/rc5_qwen35_4b_$(date +%Y%m%d_%H%M%S)"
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

27B 必须用 offload 0.6，0.4 会在第 2 步 OOM。
默认在已有 HF 权重上继续训练；从头预训练（随机初始化）时追加
`--load-hf-weights false --lr 1e-4 --min-lr 1e-5 --lr-warmup-iters 10`，且必须使用新的 `OUT`。
其余参数与默认值见 [Qwen3.5 入口](../../examples/megatron_bridge/qwen35_vl/README.md) 和
[Qwen3-VL 入口](../../examples/megatron_bridge/qwen3_vl/README.md)。脚本不保存 checkpoint。

## 7. 启动后核对

1. **首步耗时**：TileLang 缓存为空时，首步要 5–8 分钟，期间日志不更新；判断是否卡住时，看 iteration 编号是否推进。
2. **首步 loss**：

   | 模型 | 加载 HF 权重 | 从头预训练 |
   |---|---:|---:|
   | Qwen3-VL-32B | 约 6 | 约 13.1 |
   | Qwen3.5-4B | 约 4.3 | 约 13.0 |
   | Qwen3.8-27B | — | 约 13.5 |
   | Qwen3.5-35B-A3B | — | 约 12.8 |

   Qwen3.5 系列加载权重时如果首步在 11–12，或者从头预训练时恰好是 12.422（= ln 248320），
   说明用的不是当前 `master` 的适配器。
3. **稳态步时**（GBS 64）：32B 约 26 s，4B 约 6 s，27B 约 29 s，35B-A3B 约 15.5 s。
4. **GDN 路径**（Qwen3.5）：设置了 `TORCH_MUSA_OP_EXTENSION_PATH` 时，日志中应出现
   `chunked gated delta rule dispatched to torch-musa-op-extension tilelang`；未设置时出现
   `torch-musa-op-extension is unavailable ... keeps running on flash-linear-attention's kernels`，这是预期的提示，不是错误。
5. **结束**：`$OUT/train.exit_code` 为 0，`train.log` 中 loss、grad norm 有限，NaN / skipped 为 0。
   没有出现退出码文件说明还没结束，不能当成成功。

日志中有两类报错文字可以忽略：启动时 FP64 top-k 探针打印 muDNN 不支持 DOUBLE；
适配器报告里 `deepspeed.zero.grad-norm.fp32` 为 failed（本流程不使用 DeepSpeed）。
其他 traceback 或非零退出码要按实际错误处理。

## 8. 上游单测（可选）

先按 [RC5 旧版单测环境](RC5_UT_INTERFACE_REPAIRS_2026-10-20.md#环境和独立导入) 用 `pip install --no-deps -e`
安装 Core / Bridge 并补齐测试依赖，再按 [UT sweep 标准流程](../../scripts/ut_sweep/README.md#完整一轮的标准流程) 运行。
已知不稳定的文件见[这里](../../scripts/ut_sweep/README.md#已知的不稳定文件)。

## 限制

- 只验证了上述四个模型和并行配置的 eager 训练；`torch.compile`、FP8、checkpoint 恢复不在范围内。
- `nvidia-resiliency-ext` 未安装，入口只用 annotation stub，不要开启 inprocess_restart。
- Qwen3.8-27B 的 `output_gate_type=swish` 尚未被 Bridge / Core 处理，结果只说明配置能运行。

验证经过、依赖差异与原始证据见 [10-19 环境验证记录](RC5_ENV_VALIDATION_2026-10-19.md)
和 [10-21 记录](RC5_QWEN_PRETRAIN_AND_UT_2026-10-21.md)。
