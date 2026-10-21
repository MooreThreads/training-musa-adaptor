# RC5 新基础镜像：Qwen3-VL / Qwen3.5 环境验证记录（2026-10-19）

> 操作步骤请看 [RC5 拉起 SOP](MEGATRON_BRIDGE_RC5_QWEN_EXAMPLE_2026-10-19.md)。本文保留 10-19 现场验证的依赖差异、修复经过、结果与证据，以及 10-20 / 10-21 的补充；其中的适配器版本与结论以记录当时为准。

[文档导航](../README.md) · [Qwen3-VL 入口](../../examples/megatron_bridge/qwen3_vl/README.md) · [Qwen3.5 专用入口](../../examples/megatron_bridge/qwen35_vl/README.md)

2026-10-19，在 worker35020 的新容器 `megatron-brideg-test-rc5-test` 验证。
镜像标签为 `sh-harbor.mthreads.com/mcctest/training-suite:v2.2.0-rc5-20261016`；
标签来自现场容器清单，未记录不可变 image digest。
新镜像通过 tmux session **2** 操作，session **0** 的旧环境用于对照；不要操作 session 1。
两个容器共用同一台机器的 8 × MTT S5000（80 GB），必须串行占卡。

本记录补充 [09-29 Qwen3-VL SOP](MEGATRON_BRIDGE_EXAMPLE_2026-09-29.md)、
[10-16 Qwen3.5 SOP](MEGATRON_BRIDGE_QWEN35_EXAMPLE_2026-10-16.md) 与
[09-30 上游 UT SOP](UPSTREAM_SWEEP_2026-09-30.md)。旧镜像的安装命令不能原样套到 RC5。

## 0. 从 RC5 基础镜像到拉起：完整顺序

从未改动的 RC5 镜像开始，按下列顺序执行；每步的命令与核对标准在链接处，本表只给顺序与当前要点。

| # | 步骤 | 要点 | 详见 |
|---|---|---|---|
| 0 | 进入容器、确认占卡 | 新镜像在 tmux session 2；与旧容器共用 8 卡，每轮前 `mthreads-gmi` 确认 8 卡显存为 0、无残留进程 | 本文开头 |
| 1 | 核对基础栈 | 记录 Python、MUSA SDK、torch / torch_musa、TE、MATE 等版本，保留厂商构建 | [§1](#1-先核对基础栈) |
| 2 | 补齐依赖 | 安装前留快照；缺失包按历史 pin `--no-deps` 补装，transformers / tokenizers / huggingface-hub 更新；接受已列出的声明冲突 | [§2 安装命令](#安装前后留证与安装命令)、[冲突范围](#依赖声明冲突的范围) |
| 3 | 换装 flash-attention | 2026-10-20 起使用 `https://sh-code.mthreads.com/ai/flash-attention.git` 分支 `kuae-release-2.8.3-post1`（`c9a2e2c`）源码安装的 egg（经 `easy-install.pth` 加载）；镜像自带的同版本号 `flash_attn` wheel 会遮蔽它，需 `pip uninstall -y flash_attn` 移除，再确认 `python3 -c "import flash_attn; print(flash_attn.__file__)"` 指向 `...-py3.10-linux-x86_64.egg/`。构建命令待补 | — |
| 4 | 准备源码 | Core `core_v0.19.0`、Bridge `v0.4.2` 用官方归档下载并校验 SHA256；适配器不早于 `52b9588`；`TORCH_KERNELS_PATH` 指向 §3 的固定副本 | [10-16 下载方法](MEGATRON_BRIDGE_QWEN35_EXAMPLE_2026-10-16.md#3-准备三份源码)、[§3 版本与路径](#3-固定源码与路径)、[适配器版本要求](../../examples/megatron_bridge/qwen35_vl/README.md#前提) |
| 5 | 输入与单进程检查 | 校验模型 / 数据，新进程导入检查，FLA / GDN 单进程预热 | [§4](#4-输入与单进程检查)、[10-16 预热](MEGATRON_BRIDGE_QWEN35_EXAMPLE_2026-10-16.md#6-新进程导入检查与单进程预热) |
| 6 | 拉起训练 | Qwen3-VL-32B；Qwen3.5-4B、Qwen3.8-27B、Qwen3.5-35B-A3B 的并行与 offload；从头预训练加 `--load-hf-weights false` 和显式 lr | [Qwen3-VL](../../examples/megatron_bridge/qwen3_vl/README.md#运行)、[Qwen3.5-4B](../../examples/megatron_bridge/qwen35_vl/README.md#运行-qwen35-4b)、[27B](../../examples/megatron_bridge/qwen35_vl/README.md#qwen38-27b)、[35B-A3B](../../examples/megatron_bridge/qwen35_vl/README.md#qwen35-35b-a3b-moe)、[从头预训练](../../examples/megatron_bridge/qwen35_vl/README.md#从头预训练随机初始化)、[§5](#5-使用现有入口拉起) |
| 7 | 启动后核对 | `transformer_engine.rmsnorm.zero-centered-gamma` 为 applied；首步 loss 合理（加载权重时 4B 约 4.3，随机初始化不能恰为 12.422）；冷缓存首步 5–8 分钟 | [Qwen3.5 检查](../../examples/megatron_bridge/qwen35_vl/README.md#后台运行与检查)、[Qwen3-VL 检查](../../examples/megatron_bridge/qwen3_vl/README.md#检查结果)、[§9](#9-2026-10-21-补充) |
| 8 | 上游 UT 环境（需要跑 UT 时） | Core / Bridge `pip install --no-deps -e`，pytest-mock / pytest-timeout，kernels 依赖 | [10-20 UT 记录](RC5_UT_INTERFACE_REPAIRS_2026-10-20.md#环境和独立导入) |
| 9 | 上游 UT sweep | 冻结适配器快照、pilot、Bridge 与 Core 全量、源码哈希核对；判读已知不稳定文件与无报错挂死 | [标准流程](../../scripts/ut_sweep/README.md#完整一轮的标准流程)、[不稳定文件](../../scripts/ut_sweep/README.md#已知的不稳定文件)、[挂死定位](../../scripts/ut_sweep/README.md#定位无报错的挂死) |

## 1. 先核对基础栈

流程：记录镜像与依赖 → 只补缺项及必要 HF 更新 → 固定源码 → 校验输入 →
新进程导入 / GDN smoke → 使用仓库现有 bash 启动 8 卡 → 核对实际步数与退出码。

| 组件 | 旧容器实测 | RC5 原生提供 | 本轮动作 |
|---|---|---|---|
| Python / glibc | 3.10.12 / 2.35 | 3.10.12 / 2.35 | 保留 |
| MUSA SDK / Toolkit | 本次未复核 | **4.3.8** | 保留；以 SDK 的 `version.json` 为准 |
| mcc 编译器 | 本次未复核 | **5.1.0** | 保留；与 SDK 总版本分别记录 |
| torch / torch_musa | 2.7.1.post1 | **2.9.0.post1** | 保留厂商构建 |
| torchada | 0.1.97 | 0.1.97 | 保留，不按旧 UT SOP 降到 0.1.86 |
| Transformer Engine | 2.0.0+b260a55d | **2.13.0+213a232e** | 保留厂商构建 |
| MATE | 0.2.4 | 0.2.4 | 保留 |
| flash-attn（FA2 兼容包） | 2.6.3 | 2.8.3.post1 | 保留，使用下述适配器修复 |
| flash-attn-3 / deep-gemm / flash-kda / sageattention | 0.2.4+musa | 0.2.4+musa | 保留 |
| tilelang-musa | 0.1.12+musa.2 | 0.1.12+musa.2 | 保留 |
| apache-tvm-ffi | 0.1.11.post1+musa.1 | 0.1.11.post1+musa.1 | 保留，勿重复执行历史强制重装 |
| Triton / Z3 | 3.2.0 / 4.15.4.0 | 3.2.0 / 4.15.4.0 | 保留 |
| Transformers | 5.16.1 | **4.57.0** | 更新到 5.16.1 |
| tokenizers / huggingface-hub | 0.23.3 / 1.33.0 | **0.22.2 / 0.36.2** | 更新到 0.23.3 / 1.33.0 |
| 驱动 / mthreads-gmi | 5.2.0-server / 2.4.2 | 同宿主驱动 | 保留 |

2026-10-20 补核对：Python 为 `/usr/bin/python3` 的 **3.10.12**；
`/usr/local/musa` 指向 `/usr/local/musa-4.3.8`，SDK/Toolkit 版本来自
`/usr/local/musa/version.json` 的 `musa_toolkits.version`，mcc **5.1.0** 同时由该文件和
`mcc --version` 确认。两者不是同一个版本字段。

RC5 原版 Transformers 能读取 Qwen3-VL，但读取本地 Qwen3.5-4B 报
`unrecognized architecture qwen3_5`。本轮沿用旧 Qwen3.5 实跑的 HF 三包版本；
这是实际模型识别需要的更新。其余已有版本即使与旧环境不同也保持不动。
没有从普通 PyPI 安装 Torch / TE / Triton；没有重装已经匹配的 TVM FFI。

RC5 中 torchvision / torchaudio 的发行版本仍为 0.22.1 / 2.7.1 系列，
本轮实际导入成功，四个模型的 AutoProcessor 均成功构造；这不代表所有视觉 / 音频算子经过测试。

## 2. 逐项核对历史依赖

对照旧 Qwen3.5 SOP 第 4.2 节的 **23 项**，RC5 已有 6 项，缺 17 项：

| 包 | 历史 pin | RC5 原始状态 | 本轮动作 |
|---|---|---|---|
| nvidia-modelopt | 0.44.0 | 缺失 | 补装历史 pin |
| pulp | 3.3.2 | 缺失 | 补装历史 pin |
| prettytable | 3.18.0 | 缺失 | 补装历史 pin |
| qwen-vl-utils | 0.0.14 | 0.0.14 | 保留镜像版本 |
| megatron-energon | 6.0.1 | 缺失 | 补装历史 pin |
| multi-storage-client | 1.1.0 | 缺失 | 补装历史 pin |
| diffusers | 0.40.0 | 0.37.0 | 保留镜像版本 |
| webdataset | 1.0.2 | 缺失 | 补装历史 pin |
| braceexpand | 0.1.7 | 缺失 | 补装历史 pin |
| s3fs | 2026.9.0 | 缺失 | 补装历史 pin |
| bracex | 3.0.1 | 3.1 | 保留镜像版本 |
| wcmatch | 11.0.1 | 11.1 | 保留镜像版本 |
| defusedxml | 0.7.1 | 缺失 | 补装历史 pin |
| xattr | 1.3.0 | 缺失 | 补装历史 pin |
| pynvml | 13.0.1 | 缺失 | 补装历史 pin |
| nvidia-ml-py | 13.610.43 | 缺失 | 补装历史 pin |
| av | 17.1.0 | 17.1.0 | 保留镜像版本 |
| aiobotocore | 3.9.2 | 缺失 | 补装历史 pin |
| botocore | 1.43.106 | 缺失 | 补装历史 pin |
| aioitertools | 0.13.0 | 缺失 | 补装历史 pin |
| z3-solver | 4.15.4.0 | 4.15.4.0 | 保留镜像版本 |
| fla-core | 0.5.2 | 缺失 | 补装历史 pin |
| flash-linear-attention | 0.5.2 | 缺失 | 补装历史 pin |

还缺间接依赖 `jmespath==1.1.0`；另以 editable 安装适配器。
最终新增 **19** 个发行包、更新 **3** 个 HF 包、删除 **0** 个包。
Megatron-Core / Bridge 从固定源码导入，不额外 pip 安装；Core 通过真实源码版本生成 dist-info。
`torch_kernels` 使用固定源码路径，不构建与本任务无关的 AOT 扩展。

### 安装前后留证与安装命令

以下针对上述原版 RC5，使用实际训练解释器。输出审计目录必须是新的。
先保留 `pip check` 原输出；它原本就非零，不能把已有冲突算成本轮引入。

```bash
export ADAPTOR=/ipfs/jingyuan/megatron_bridge_training_suite/training-musa-adaptor
export WORKDIR=/ipfs/jingyuan/megatron_bridge_training_suit
export PYTHON_BIN=python3
export ENV_AUDIT="$WORKDIR/dependencies/rc5_qwen_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$WORKDIR/dependencies"
mkdir "$ENV_AUDIT"
"$PYTHON_BIN" -m pip list --format=freeze > "$ENV_AUDIT/before.txt"
if "$PYTHON_BIN" -m pip check > "$ENV_AUDIT/pip_check_before.txt" 2>&1; then
    check_rc=0
else
    check_rc=$?
fi
printf '%s\n' "$check_rc" > "$ENV_AUDIT/pip_check_before.exit_code"

# 只补确实缺失的项，保留已有版本。--no-deps 下需显式列出间接依赖。
"$PYTHON_BIN" - <<'PYINSTALL'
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
                    "--no-cache-dir", "--index-url",
                    "https://pypi.tuna.tsinghua.edu.cn/simple", *missing], check=True)
PYINSTALL
# 本轮明确需要的三包更新；其他镜像先核对模型识别与版本，再决定是否使用此 profile。
"$PYTHON_BIN" -m pip install --no-deps --no-cache-dir \
    --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
    transformers==5.16.1 tokenizers==0.23.3 huggingface-hub==1.33.0
"$PYTHON_BIN" -m pip install --no-deps --no-build-isolation -e "$ADAPTOR"
"$PYTHON_BIN" -m pip list --format=freeze > "$ENV_AUDIT/after.txt"
if "$PYTHON_BIN" -m pip check > "$ENV_AUDIT/pip_check_after.txt" 2>&1; then
    check_rc=0
else
    check_rc=$?
fi
printf '%s\n' "$check_rc" > "$ENV_AUDIT/pip_check_after.exit_code"
diff -u "$ENV_AUDIT/before.txt" "$ENV_AUDIT/after.txt" || true
```

现场先用 `pip download --no-deps --only-binary=:all:` 下载全部 wheel，
记录每个 wheel 的 SHA256，校验后用 `pip install --no-deps --no-index --report ...` 安装。
准确 wheel、摘要与 before/after JSON 位于第 7 节证据目录。

### 依赖声明冲突的范围

RC5 原始 `pip check` 已有 7 条 grpcio / vLLM / vllm-musa 冲突，保留未修复。
本轮按历史 pin 补包还产生 7 条声明不匹配：

| 请求方 | 声明 | 保留的 RC5 版本 |
|---|---|---|
| multi-storage-client | filelock >=3.20.3,<4 | 4.1.0 |
| multi-storage-client | pyyaml >=6.0.3,<7 | 6.0.1 |
| multi-storage-client | wcmatch >=10,<11 | 11.1 |
| multi-storage-client | tzdata >=2024.2,<2026 | 2026.5 |
| aiobotocore | aiohttp >=3.14,<4 | 3.13.3 |
| nvidia-modelopt | setuptools >=80 | 79.0.1 |
| s3fs | fsspec >=2026.9,<2026.9.1 | 2024.6.1 |

这些是实际存在的元数据冲突，不能写成 `pip check` 通过。
相关模块导入成功；本轮只验收本地模型 / LLaVA 文件路径，未测试 S3、云存储和量化导出。
Bridge 0.4.2 的项目声明另要求 Python 3.12 及 Transformers <=5.3；本轮继续采用历史
Python 3.10 + HF 5.16 的源码运行方式，不能宣称满足上游完整 resolver 约束。

### RC5 还需要 attention 兼容修复

补齐依赖不等于旧适配器源码能直接使用。原始 `9f89748` 在 RC5 的 Qwen3.5-4B 首个训练 step
反向出现 NaN，Core 的梯度检查按原样报错；尚无完整 step 日志，报错的 `iteration 2` 是 rerun
状态机的内部编号，不能解释为已经完成一次参数更新。

现场保留了 GDN→FLA、关闭 full recompute、关闭 wgrad fusion 的独立诊断，三者都仍会失败。
autograd anomaly 捕获 `FlashAttnFuncBackward` 第 2 个返回值（dK）为 NaN。
独立 RMSNorm / LayerNormLinear 的 TP1、TP2 回放未复现，不能把它们认定为根因。

实际路径是镜像的 **FA2 MUSA shim**。TE 2.13 的打包源码明确关闭 FA3；
安装 `flash_attn_3` 或设置 `NVTE_FLASH_ATTN=1` 都不代表训练命中 FA3。
旧 attention 工厂只识别 TE 2.0 的硬编码 flash 标记，因此在 RC5 主动跳过了能力分发。
重新接回能力分发后，还需要适配 TE 2.13 unfused backend 新增的首个 `_alibi_cache` 参数。
较宽的分发原型虽完成 5 步，但 VL 的梯度范数相对原生路径变化明显；没有 A/A 噪声统计，
不能认定为数值等价。最终版据此收窄至上述 dense D=256，保留其他正常原生路径并重新验收。

本轮修复只涉及这两个兼容点：

- [Megatron attention 工厂](../../src/training_musa_adaptor/patches/megatron/attention.py)
  增加 **TE >=2.13,<2.14 + 三个精确 FA2/MUSA 源码标记**的识别。
  在默认 auto 策略下，仅处理普通 4D Tensor、Q/K/V 均为 D=256 的 dense 调用；
  其他维度、mixed head dim、THD 和 tensor subclass 保留镜像的原生 selector。显式 force 策略保留原契约。
  Core forward 的签名和版本范围保持不变，旧 TE 2.0 的识别方式保留。
- [TE unfused 调用](../../src/training_musa_adaptor/ops/attention.py)
  在已核对的 TE 2.13 上传入其原有共享 `_alibi_cache`，旧 TE 2.0 仍使用原来的 Q/K/V 三个位置参数。
  原始异常继续传播，不在失败后自动换 kernel。

因此本轮 Qwen3.5 的 D=256 attention 使用能力分发选出的 **TE unfused reference**，
GDN 继续使用 torch-kernels TileLang；没有通过关闭 NaN 检查、MTP、重计算或 wgrad fusion 来过关。
MATE 0.2.4 已有且保留，本轮没有扩大其原有 attention 支持窗口，也没有改厂商包文件。

单进程补充验证了 causal、B2 / QH8 / KVH2、D128/256、S240/256/272 的 TE reference 路径：
前向及 Q/K/V 梯度均有限，和 FP32 数学参考的相对 L2 误差均小于 0.005，
检查阈值预设为 0.02。小随机输入的原生 FA2 探针也可通过；
本记录只确认真实 Qwen3.5 路径发生 NaN，不宣称所有 D=256 输入都会失败，底层 muDNN 根因未确定。

受影响的 TE / FA2 三个源文件与各自 wheel RECORD 的 SHA256 一致；本轮只在适配器中修复，
没有修改已安装的厂商源文件。具体摘要见证据目录 `new/vendor_source_record_audit.json`。

必须使用包含 `_te213_musa_flash_shim` 和 `_te_unfused_alibi_cache` 的当前适配器源码；
仅 checkout 原始 `9f89748` 不包含此修复。原型、失败尝试和正式原脚本验收分别保留，不能混算。

## 3. 固定源码与路径

沿用旧 SOP 的固定官方归档下载与 SHA256 校验方法；已有目录先核对来源，勿覆盖。

| 源码 | 本轮 revision |
|---|---|
| training-musa-adaptor | 基于 `9f897484ef5ae8753377a8446faaa7e46c3b522c`，加本轮 attention 修复；见下文 |
| Megatron-LM core_v0.19.0（自报 0.19.1） | `5be9626709af2722333bf54797c954c09edeada3` |
| Megatron-Bridge v0.4.2 | `c810129341a84e58f4cbed3093f70668a088c028` |
| torch_kernels（TileLang GDN） | `c624c0f41d717249f0a22d5748846e1690526264` |

正式验收使用 `fix_code/training-musa-adaptor` 的独立 worktree，Git base 为上表版本。
本轮尚未 commit / push；运行时代码的 patch SHA256 为
`4cf668aacdd102429e0f2265a345f50f9c90fa37fbfa0bedb37e5f0cc0797e47`，
完整 diff 保存在证据目录 `audit/attention_fix_v3.patch`，4738 个源文件的运行前指纹另存并在每轮后核对。

本轮为适配器、torch_kernels 建立 detached worktree，上游归档创建独立副本，
放在审计目录 `code/` 下。训练使用这些固定副本，不修改旧容器正在使用的源码。
Core / Bridge 的原目录为无 `.git` 的官方归档，保留来源 commit，不能伪造 Git revision。

日常复用本集群源码时，先核对上述版本，再设置：

```bash
export MBRIDGE_PATH="$WORKDIR/Megatron-Bridge-0.4.2"
export MEGATRON_LM_PATH="$WORKDIR/Megatron-LM-core_v0.19.0"
# 2026-10-21 更正：原 /ipfs/jingyuan/torch_kernels 已不存在，改用本轮固定副本
export TORCH_KERNELS_PATH=/ipfs/jingyuan/megatron_bridge_training_suit/runs/new_base_rc5_20261019_63cd24a2/code/torch_kernels
export DATASET_ROOT=/mnt/his_test/datasets/LLaVA-Pretrain
export TORCHDYNAMO_DISABLE=1
unset TORCH_DEVICE_BACKEND_AUTOLOAD
export MEGATRON_MUSA_PATCH=0 MEGATRON_MUSA_PATCH_AUTOLOAD=0
export TRAINING_MUSA_ADAPTOR_ENABLED=1 PYTHONDONTWRITEBYTECODE=1
export TILELANG_CACHE_DIR="$ENV_AUDIT/tilelang_cache"
export MEGATRON_BRIDGE_LOGGING_LEVEL=20
export MUSA_EXECUTION_TIMEOUT=3200000 MUSA_BLOCK_SCHEDULE_MODE=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=8 RAYON_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false MAX_JOBS=2
```

本轮使用 eager 与 Triton / TileLang JIT。新 Torch 2.9 的 Dynamo / Inductor 能力需要独立验收，
这里不启用 `torch.compile`，也不把旧 Torch 2.7 的限制直接推广为 2.9 的结论。

## 4. 输入与单进程检查

复用已有模型、数据，不重新下载：

| 模型 | MODEL_PATH | safetensors 分片数 |
|---|---|---|
| Qwen3-VL-32B-Instruct | `/mnt/his_test/models/Qwen3-VL-32B-Instruct` | 14 |
| Qwen3.5-4B | `/ipfs/models/Qwen3.5-4B` | 2 |
| Qwen3.8-27B（配置类型 qwen3_5） | `/mnt/his_test/models/Qwen3.8-27B` | 18 |
| Qwen3.5-35B-A3B MoE | `/mnt/his_test/models/Qwen3.5-35B-A3B` | 14 |

按旧 Qwen3.5 SOP 第 5 节对每个模型检查索引引用的全部分片、header 与文件末端长度，
核对权重 key 与索引映射。标注有 558128 条；本轮只对前 320 条图片逐张 Pillow verify，
覆盖 5 步 × GBS64 的顺序读取范围，未做全部图片扫描或权重内容全文件哈希。
四个 AutoConfig、AutoProcessor 和 Bridge provider 构造均通过；构造不分配完整模型，不能代替训练。

GDN smoke 前先设置源码路径与 Core metadata。bash 训练入口会自动做这一步，
单进程验证需要显式准备（`MCORE_SHIM` 须为本轮新目录）：

```bash
export MCORE_SHIM="$ENV_AUDIT/mcore_shim"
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
export PYTHONPATH="$MBRIDGE_PATH/src:$MCORE_SHIM:$ADAPTOR/src:$TORCH_KERNELS_PATH"
"$PYTHON_BIN" - <<'PYPROBE'
import training_musa_adaptor as tma
tma.install()
import importlib
import torch
from transformers import AutoConfig, AutoProcessor
for name in ("transformer_engine.pytorch", "tvm_ffi", "tilelang", "mate", "flash_attn_3",
             "deep_gemm", "flash_kda", "sageattention", "modelopt.torch.quantization",
             "qwen_vl_utils", "megatron.energon", "fla.ops.gated_delta_rule"):
    print(name, importlib.import_module(name).__file__)
assert torch.musa.is_available() and torch.musa.device_count() == 8
for model in ("/mnt/his_test/models/Qwen3-VL-32B-Instruct", "/ipfs/models/Qwen3.5-4B"):
    print(AutoConfig.from_pretrained(model, local_files_only=True).model_type)
    print(type(AutoProcessor.from_pretrained(model, local_files_only=True)).__name__)
PYPROBE
```

确认设备空闲后，在后台执行仓库原有的 `tests/gdn_smoke.py`，记录 log / PID / exit code；
它覆盖实际 TileLang 分发、FLA / FP32 reference 前向、梯度与回退，不放宽数值阈值。
跳过的 mcore-bridge 独立项目绑定不算通过；本任务使用的是 Megatron-Bridge。

```bash
mthreads-gmi
nohup bash -c '
    python3 -u "$ADAPTOR/tests/gdn_smoke.py"
    rc=$?
    printf "%s\n" "$rc" > "$ENV_AUDIT/gdn_smoke.exit_code"
    exit "$rc"
' > "$ENV_AUDIT/gdn_smoke.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$ENV_AUDIT/gdn_smoke.pid"
```

等待退出码 0 且 `SSM_PASS all` 后再启动训练。本轮另运行单进程的
B=2 / S=2048 / D=128 / H=16、48、32 GDN 前后向预热，和 conv1d+SiLU 前后向有限性检查，
脚本保存在证据目录 `audit/warm_gdn.py`。MoE 多 rank 启动前还用
`audit/warm_gdn_ragged.py` 单进程补齐 H32 / S240、272 的变长前后向；
避免 8 个 worker 同时编译相同的新 specialization。真实批次仍会触发其他 JIT，不能保证首步无编译。
FLA 的“无 nvcc，回退 Triton”导入提示只描述 FLA 自身；适配器的 torch-kernels GDN 是否命中，
应以实际分发日志和 smoke 数值 / 梯度结果判断。
冷缓存会有数分钟 JIT，日志暂时不更新应结合进程 / 编译子进程判断。

## 5. 使用现有入口拉起

确认所有目标卡空闲。为每个模型使用新的 `OUT`，同机串行运行；
后台 wrapper 只记录命令和退出码，训练 Python / bash 使用仓库原文件。

```bash
export MODEL_PATH=/ipfs/models/Qwen3.5-4B
export OUT="$WORKDIR/runs/rc5_qwen35_4b_$(date +%Y%m%d_%H%M%S)"
export TRAIN_ITERS=5 GLOBAL_BATCH_SIZE=64
mkdir -p "$WORKDIR/runs"
mkdir "$OUT"
nohup bash -c '
    bash "$ADAPTOR/examples/megatron_bridge/qwen35_vl/run_qwen35_vl_bridge.sh"
    rc=$?
    printf "%s\n" "$rc" > "$OUT/train.exit_code"
    exit "$rc"
' > "$OUT/launcher.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$OUT/launcher.pid"
tail -20 "$OUT/launcher.log"
```

另三个模型在完成前一任务退出 / 显存释放后，分别使用以下入口与参数；
每次先设置对应 `MODEL_PATH`、新 `OUT` 和 `TRAIN_ITERS=5 GLOBAL_BATCH_SIZE=64`，
后台方式与上例相同：

| 模型 | MODEL_PATH | bash 与尾部参数 |
|---|---|---|
| Qwen3-VL-32B | `/mnt/his_test/models/Qwen3-VL-32B-Instruct` | `qwen3_vl/run_qwen3_vl_bridge.sh`（默认 TP1/PP8，首 4 末 6 层） |
| Qwen3.8-27B | `/mnt/his_test/models/Qwen3.8-27B` | `qwen35_vl/run_qwen35_vl_bridge.sh --tp 1 --pp 8 --first-pp-layers 4 --last-pp-layers 6 --optimizer-offload-fraction 0.6` |
| Qwen3.5-35B-A3B | `/mnt/his_test/models/Qwen3.5-35B-A3B` | `qwen35_vl/run_qwen35_vl_bridge.sh --tp 1 --pp 1 --optimizer-offload-fraction 0.6 model.expert_model_parallel_size=8 model.expert_tensor_parallel_size=1` |

表中 bash 路径均相对 `$ADAPTOR/examples/megatron_bridge/`。
4B 默认 TP2 / PP1 / DP4；MoE 为 EP8 / ETP1。其余训练配置沿用对应示例：
BF16、micro batch 2、seq length 2048、seed1234、full/uniform/1 重算、precision-aware Adam。
Qwen3.5 系列保留 MTP1。checkpoint.save 最后强制 null，未验收 checkpoint 恢复。

RC5 的 27B 在历史 offload=0.4 配置下完成第 1 步，第 2 步最后一个 PP stage 的
MTP cross entropy 将 logits 转 FP32 时申请 3.79 GiB，只剩 2.13 GiB，发生 OOM。
因此本轮把 **27B 改为 offload=0.6**，保留 MTP 与其他配置；旧 Torch 2.7 压测的 0.4 仅作历史记录。
主机启动前有约 1.6 TiB 可用内存，增加 CPU offload 具备资源余量。

## 6. 本轮结果

最终限定 dense D=256 的版本使用仓库原始 bash / Python 入口，4 个模型均完成 **5 步 / 320 样本**，
退出码均为 **0**，每一步 LM / MTP loss 与 grad norm 均有限，NaN / skipped 均为 **0**。
Qwen3.5 三个模型各记录 8 个 worker 的 GDN TileLang 实际分发；VL 模型没有 GDN 层。

| 模型 | 并行配置 | offload | 步数 / 退出码 | 最后 LM loss | 最后 MTP loss |
|---|---|---|---|---|---|
| Qwen3-VL-32B-Instruct | TP1 / PP8 / DP1 | 0.4 | 5 / 0 | 5.933440 | — |
| Qwen3.5-4B | TP2 / PP1 / DP4 | 0.4 | 5 / 0 | 11.771840 | 12.295670 |
| Qwen3.8-27B | TP1 / PP8 / DP1 | 0.6 | 5 / 0 | 11.236370 | 14.324630 |
| Qwen3.5-35B-A3B | TP1 / PP1 / DP8 / EP8 | 0.6 | 5 / 0 | 11.422410 | 12.711840 |

以上 loss 仅用于追溯本轮输入与栈，不是跨模型、跨版本的数值对齐门槛。

> **2026-10-21 更正**：上表 Qwen3.5 三个模型是在厂商 TE 2.13 RMSNorm 丢弃 zero-centered gamma 的缺陷下运行的（加载 HF 权重首步 LM loss 11.2–11.8，接近 ln V = 12.42）。这些结果只证明配置能执行，数值不可用；适配器 `027a30e` 修复后 4B 首步为 4.28。见第 9 节。Qwen3-VL-32B 不受影响。
Qwen3.8-27B 的 swish output-gate 语义限制仍存在，结果仅证明当前 Bridge/Core 配置能够执行。

- Bridge 的 5 个相关测试文件：**190 passed**，不是全量 Bridge / Core sweep。
- attention 修复的两个回归文件：旧 Torch 2.7 / TE 2.0 与新 Torch 2.9 / TE 2.13 各 **118 passed**。
- GDN 原有硬件 smoke 完整通过，阈值未改：前向对 FP32 reference 的相对 L2 约 0.00329；
  五项输入梯度对 FLA 为 0.00321–0.00548；短序列、特殊参数与禁用开关回退均通过。
  独立 mcore-bridge 项目绑定为 skip，不计作通过。
- H16 / H48 / H32 完整形状预热、H32 变长预热，以及 conv1d+SiLU 前后向有限性均通过。
- TE reference attention 的 6 个 causal GQA 形状对 FP32 数学参考，前向 / QKV 梯度相对 L2 均小于 0.005，预设门槛为 0.02。
- 两个修改源码文件的 mypy、修改文件的 Ruff / Black、文档链接与代码块语法检查均通过。

每轮前后核对的 **4738** 个源码指纹全部一致。
安装后的 **396** 个发行包版本没有继续变化，旧容器的包版本差异为空。
训练后确认进程退出、8 卡显存释放；原始设备快照见 `logs/final_gmi.txt`。
所有测试均限制为 4 个 CPU；8 卡训练使用原启动器的线程配置，未把 CI 的 4 核限制施加到训练。

较宽分发原型、NaN / OOM 失败与最终限定版本分别保留，最终表格仅取 `*_dense256_5steps`。
历史 1000 步结果仍属于旧栈，本轮未重新完成 1000 步、HF 数值等价、收敛、FP8、compile 或 checkpoint 恢复验收。

## 7. 证据与边界

本轮原始产物：
`/ipfs/jingyuan/megatron_bridge_training_suit/runs/new_base_rc5_20261019_63cd24a2`。
其中 `old/`、`new/` 保留环境与安装前后快照，`audit/` 保留 source revision、输入校验、
安装计划与 SHA256，`runs/` 保留每次命令 / log / PID / exit code。
`*_dense256_5steps` 是最终收窄后的原入口验收；
`*_verified_5steps` 是较宽分发原型的 4 模型 5 步验收记录，保留用于追溯，不作为最终表格的来源。`*_fixed_5steps` 保留前一版尝试（4B 通过，27B offload=0.4 OOM）。
最初两版之间仅补充了局部 tuple 类型注解以通过 mypy，函数字节码未改变；最终版另增加上述 D=256 范围限定。
带 `diag` / `probe` 的目录是定位或原型实验，
失败日志原样保留。预热后首次队列因 GPU 利用率统计残留 1% 而在启动前停止，
后续空闲检查在无进程、显存为 0 的前提下等待统计最多 60 秒归零，未跳过设备占用检查。

这是指定模型和并行配置的 eager 运行验证，不能推广为完整数值对齐、收敛、任意并行规模、
FP8、compile、checkpoint / optimizer / RNG 恢复，也不等于完成 Core / Bridge 全量 UT sweep。
`/opt/data` 是 Core 单测数据，`pytest-mock` / `pytest-timeout` 是测试依赖，本轮未为训练安装。
适配器报告中的 1 个 `failed` 是 `deepspeed.zero.grad-norm.fp32`：
镜像的 DeepSpeed 0.19 源码不存在 `get_norm_dtype`，属于实际符号漂移。
本轮使用 Megatron 优化器，没有执行 DeepSpeed ZeRO；保留该失败记录，未通过禁用补丁隐藏它。
不能据本轮 Qwen 训练结果宣称 DeepSpeed 已兼容。
启动时的 FP64 top-k 探针会打印 muDNN 不支持 DOUBLE，随后适配器保留 reference 路径；
不能仅因日志含 `Error` 字符串就判训练失败，也不能忽略真实 traceback / 非零退出。

`nvidia-resiliency-ext` 仍未安装；入口仅使用 annotation stub，inprocess_restart 必须关闭。
Qwen3.8-27B 的 `output_gate_type=swish` 仍未被 Bridge/Core 处理，其运行结果仅作为执行稳定性记录。


## 8. 2026-10-20 UT 补充

上述训练记录中的 Core shim / `PYTHONPATH` 不等于独立进程已经安装 Core / Bridge。
本轮在 tmux2 用相同已核验源码做 `pip install --no-deps -e`，并补齐 `kernels0.16.2`
自身缺失的依赖；无 `PYTHONPATH` 的 `import megatron.core` / `import megatron.bridge`
均成功。准确命令、发行包增量、门控更正和设备测试边界见
[RC5 UT 接口修复](RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。

新的 UT 还暴露了独立问题：默认 global graph capture 下原生 allocator 分配失败，
以及 MATE0.2.4 的 TileLang 反向源码与当前 tilelang-musa0.1.12+musa.2 不匹配。
这两项不推翻上面特定训练配置的历史结果，也不能由它们推导所有 graph / MATE 算子可用。
本轮没有全局切换 relaxed capture，也没有修改厂商安装源码或添加新的非 FP8 skip。


## 9. 2026-10-21 补充

同一 RC5 容器与源码上，本轮完成上游 UT v2 全量复测、四个模型 100 步从头预训练，并修复两处影响
Qwen3.5 训练的问题。详细数据、命令与证据见
[10-21 记录](RC5_QWEN_PRETRAIN_AND_UT_2026-10-21.md)，摘要：

- **RMSNorm**：`tex.rmsnorm_fwd/_bwd` 静默丢弃 `zero_centered_gamma`，Qwen3.5 系列所有 norm 按 γ 而非 1+γ
  缩放，随机初始化时 logits 恒为 0。`transformer_engine.rmsnorm.zero-centered-gamma`（`027a30e`）修复；
  Qwen3.5 训练必须使用包含它的适配器，并在 `train.log` 的 patch 状态中确认其为 applied。
- **D=256 attention**：FA2/MUSA shim 的 dense D=256 反向静默算错梯度，原适配器因此把 D=256 交给 TE unfused；
  mate 0.2.4 前反向正确，`b1eb83e` 起改由 mate 承接。4B 端到端 A/B 的 loss 差在噪声内、步时相同。
- **从头预训练**：Qwen3-VL-32B、Qwen3.5-4B、Qwen3.8-27B、Qwen3.5-35B-A3B 首步 loss 均与 ln V + σ²/2 吻合，
  100 步降到 7.2–7.9，NaN / skipped 为 0。
- **路径**：第 3 节的 `TORCH_KERNELS_PATH` 已更正。
