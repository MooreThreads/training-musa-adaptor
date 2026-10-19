> 新基础镜像 `v2.2.0-rc5-20261016` 请先读 [RC5 依赖核对与训练 SOP](MEGATRON_BRIDGE_RC5_QWEN_EXAMPLE_2026-10-19.md)。
> 下文版本与结果保留为历史记录；RC5 已有的 torchada / MATE / TileLang / TVM FFI 不按旧清单降级或重复重装。

> 2026-10-16 的环境与操作记录。当前入口见 [Qwen3.5-4B 示例](../../examples/megatron_bridge/qwen35_vl/README.md)；本文记录特定软件栈，不作为完整数值正确性或发布支持承诺。

# Qwen3.5-4B + Megatron-Bridge 0.4.2 环境与拉起 SOP

使用 training-musa-adaptor、Megatron-Core core_v0.19.0 和 Megatron-Bridge 0.4.2，
在 MUSA 上拉起 Qwen3.5-4B，数据复用之前 Qwen3-VL-32B 使用的 LLaVA-Pretrain。
沿用 [Qwen3-VL SOP](MEGATRON_BRIDGE_EXAMPLE_2026-09-29.md) 的流程。历史实跑复用 Qwen3-VL 原入口，当前专用入口见第 7 节。

## 0. 流程与验收范围

```text
核对基础栈 → 设置路径 → 准备源码 → 配套依赖（含重装 TVM）
→ 校验现有数据和权重 → 单进程导入与 GDN 预热 → 8 卡 5 步 → 核对退出与收尾
```

本轮链路验收：启动器退出码为 0，完成 5 步 / 320 样本，LM/MTP loss 与 grad norm 有限，
NaN / skipped iteration 均为 0，结束后训练进程退出、显存释放。
**LM loss 实测约 22–23，尚未与 HF 对齐；链路可执行不等于数值正确或收敛。**
下文 loss 和耗时用于追溯本轮，不是后续运行必须逐值相等的门槛。

## 1. 前置条件与本轮版本

目标为 worker35020 的 `jingms-swioft` 容器，root，8 × MTT S5000（每卡 80 GB）。
镜像标签未单独记录，不能直接沿用旧 SOP 的镜像标签；以实际版本和构建为准。
先用 `mthreads-gmi` 确认所有目标卡空闲，确认模型、数据与输出目录可见且空间足够。

| 软件 / 设备 | 本轮实际版本 |
|---|---|
| Python / 解释器 | 3.10.12 / `/usr/bin/python3` |
| torch / torch_musa | 2.7.1.post1 |
| torchada | 0.1.97 |
| Transformer Engine | 2.0.0+b260a55d |
| Transformers / tokenizers | 5.16.1 / 0.23.3 |
| huggingface-hub / Triton | 1.33.0 / 3.2.0 |
| MATE | 0.2.4 |
| flash-attn-3 / deep-gemm / flash-kda / sageattention | 0.2.4+musa |
| tilelang-musa | 0.1.12+musa.2 |
| apache-tvm-ffi | 0.1.11.post1+musa.1 |
| fla-core / flash-linear-attention | 0.5.2 / 0.5.2 |
| z3-solver | 4.15.4.0 |
| 驱动 / mthreads-gmi | 5.2.0-server / 2.4.2 |

本 SOP 从已有、匹配的 MUSA 基础镜像开始。不要用普通 PyPI 的 Torch、Triton 或 TE 替换厂商栈。
除第 4 节明确指定的 MATE 配套组件外，已有依赖版本保持不变，只补装确实缺失的包。
所有安装命令均带 `--no-deps`，不让 pip 自动升级依赖。

## 2. 设置路径与运行身份

下面是本轮的真实路径；换机器时集中修改这里：

```bash
export ADAPTOR=/ipfs/jingyuan/megatron_bridge_training_suite/training-musa-adaptor
export WORKDIR=/ipfs/jingyuan/megatron_bridge_training_suit
export MBRIDGE_PATH="$WORKDIR/Megatron-Bridge-0.4.2"
export MEGATRON_LM_PATH="$WORKDIR/Megatron-LM-core_v0.19.0"
export MODEL_PATH=/ipfs/models/Qwen3.5-4B
export DATASET_ROOT=/mnt/his_test/datasets/LLaVA-Pretrain
export PYTHON_BIN=python3
export RUN_ID="qwen35_4b_llava_$(date +%Y%m%d_%H%M%S)"
export OUT="$WORKDIR/runs/$RUN_ID"
export ENV_AUDIT="$WORKDIR/dependencies/$RUN_ID"
mkdir -p "$ENV_AUDIT"

# 后续新 Python 进程只使用本适配器，保留旧引擎关闭。
export MEGATRON_MUSA_PATCH=0 MEGATRON_MUSA_PATCH_AUTOLOAD=0
export TRAINING_MUSA_ADAPTOR_ENABLED=1 PYTHONDONTWRITEBYTECODE=1
"$PYTHON_BIN" --version
"$PYTHON_BIN" -m pip freeze > "$ENV_AUDIT/before.txt"
```

`training_suite`（适配器目录）与 `training_suit`（本轮新下载的上游源码、输出目录）确实不同。
每次运行使用新的 `RUN_ID` / `OUT`，不要向旧训练目录续写日志。
通过 tmux 操作时，只使用当前已确认的目标 pane；执行期间不要另开 SSH 命令连接。

## 3. 准备三份源码

本轮适配器复用 `$ADAPTOR`，运行基线 commit 为 `c3860229753cf38e505d1194310c06bb3cf1196c`。
记录 `git status --short` 和 revision，保留用户已有修改，不 reset / clean。
若新机器尚未检出适配器，可按仓库访问权限取得代码；本轮没有重新克隆适配器。

```bash
git -C "$ADAPTOR" status --short
git -C "$ADAPTOR" rev-parse HEAD
```

上游固定到以下源码：

| 目录 | tag / commit |
|---|---|
| `$MEGATRON_LM_PATH` | core_v0.19.0 / `5be9626709af2722333bf54797c954c09edeada3` |
| `$MBRIDGE_PATH` | v0.4.2 / `c810129341a84e58f4cbed3093f70668a088c028` |

本轮 GitHub clone 超时，使用官方 codeload 的固定 commit 归档。**已有这些目录时跳过下载，先核对来源**。
仅在目标目录不存在时执行以下代码，不覆盖已有 checkout：

```bash
fetch_source() {
    repo="$1"; rev="$2"; target="$3"; digest="$4"
    if [ -e "$target" ]; then
        echo "已有目录，请核对后复用：$target" >&2
        return 1
    fi
    curl -fL --retry 3 "https://codeload.github.com/$repo/tar.gz/$rev" \
        -o "$target.tar.gz" || return
    printf '%s  %s\n' "$digest" "$target.tar.gz" | sha256sum -c - || return
    mkdir -p "$target" || return
    tar -xzf "$target.tar.gz" --strip-components=1 -C "$target" || return
    printf '%s\n' "$rev" > "$target/SOURCE_REVISION"
}
fetch_source NVIDIA/Megatron-LM 5be9626709af2722333bf54797c954c09edeada3 \
    "$MEGATRON_LM_PATH" a59c038780d2ada8fe5b4fb1efb28a89ba16b3dee4f310363f6e92f9044810e3
fetch_source NVIDIA-NeMo/Megatron-Bridge c810129341a84e58f4cbed3093f70668a088c028 \
    "$MBRIDGE_PATH" feada2f316f85ba6a3ce0965a97d8722b809316fc9816f61e7487f498ea3bca7
```

归档解压目录没有 `.git`，用 `SOURCE_REVISION` / 下载摘要追溯，不伪造 Git 信息。
本轮两份归档的全部 tracked 文件分别与干净 checkout 对照一致（Core 2966、Bridge 1299 个文件）。
Core 的 `package_info.py` 自报 `0.19.1`，这是该 tag 的实际版本。
两份上游源码不用 `pip install`，也不初始化 Bridge 的 Megatron submodule；启动脚本生成 Core shim 并设置源码路径。

## 4. 安装配套依赖

### 4.1 MATE / TileLang / TVM FFI

按配套版本安装，TVM FFI 放在最后**强制重装**；`--no-deps` 下 extra 不会自动安装 TileLang，所以显式列出：

```bash
export MUSA_PIP_INDEX=https://dl.mthreads.com/repo/api/pypi/pypi/simple
"$PYTHON_BIN" -m pip install --no-cache-dir --no-deps \
    'mate[tilelang]==0.2.4' flash_attn_3==0.2.4 deep-gemm==0.2.4 \
    flash_kda==0.2.4 sageattention==0.2.4 \
    tilelang_musa==0.1.12+musa.2 --index-url "$MUSA_PIP_INDEX"
"$PYTHON_BIN" -m pip install --no-cache-dir --no-deps --force-reinstall \
    apache_tvm_ffi==0.1.11.post1+musa.1 --index-url "$MUSA_PIP_INDEX"
```

厂商源上四个兼容包的实际发行版本带 `+musa` 后缀；MATE 本体为 `0.2.4`。
不要把 TileLang 换成未验证的新后缀，或只重装 MATE 而保留不匹配的 TVM FFI。

### 4.2 只补齐缺失的 Bridge / GDN 依赖

以下清单来自本轮环境补装结果，包含已知的间接依赖；脚本保留已有包的版本，
只对缺失项执行 `pip install --no-deps`。torchada / torch_musa / TE 应已由基础栈提供。
GDN 的 `HAVE_FLA` 检查需要 FLA；MATE 的 flash-kda 兼容包不代替它。

```bash
"$PYTHON_BIN" - <<'PY'
import importlib.metadata as md
import subprocess
import sys

pins = """
nvidia-modelopt==0.44.0 pulp==3.3.2 prettytable==3.18.0
qwen-vl-utils==0.0.14 megatron-energon==6.0.1 multi-storage-client==1.1.0
diffusers==0.40.0 webdataset==1.0.2 braceexpand==0.1.7
s3fs==2026.9.0 bracex==3.0.1 wcmatch==11.0.1 defusedxml==0.7.1 xattr==1.3.0
pynvml==13.0.1 nvidia-ml-py==13.610.43 av==17.1.0
aiobotocore==3.9.2 botocore==1.43.106 aioitertools==0.13.0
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
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-deps", "--no-cache-dir",
         "--index-url", "https://pypi.tuna.tsinghua.edu.cn/simple", *missing],
        check=True,
    )
PY
"$PYTHON_BIN" -m pip install --no-deps --no-build-isolation -e "$ADAPTOR"
"$PYTHON_BIN" -m pip freeze > "$ENV_AUDIT/after.txt"
diff -u "$ENV_AUDIT/before.txt" "$ENV_AUDIT/after.txt" || true
```

安装后审阅版本变化；本轮已有包只变更了第 4.1 节指定的六个组件，另新增 TileLang、Z3 和 FLA。
依赖声明冲突不通过自动升级 Torch 等组件消除；导入损坏或 ABI 错误需要保留原异常排查。
本例不需要 Megatron 单测的 `/opt/data`，也不需要安装 pytest 插件。

## 5. 校验现有数据和模型

本轮复用已有目录，没有重新下载模型或图片。数据标注共 558128 条，图片路径相对 `DATASET_ROOT`。
模型架构应为 `Qwen3_5ForConditionalGeneration`，2 个分片合计 9,319,828,096 字节。
下面检查首批 320 个样本的图片，以及每个分片的 safetensors 头和文件长度；这不代替完整内容校验：

```bash
"$PYTHON_BIN" - <<'PY'
import json
import os
import struct
from pathlib import Path

data = Path(os.environ["DATASET_ROOT"])
samples = json.loads((data / "blip_laion_cc_sbu_558k.json").read_text())
assert len(samples) == 558128, len(samples)
for sample in samples[:320]:
    assert (data / sample["image"]).is_file(), sample["image"]
model = Path(os.environ["MODEL_PATH"])
config = json.loads((model / "config.json").read_text())
assert config["architectures"] == ["Qwen3_5ForConditionalGeneration"]
index = json.loads((model / "model.safetensors.index.json").read_text())
shards = sorted(set(index["weight_map"].values()))
assert len(shards) == 2, shards
for name in shards:
    path = model / name
    with path.open("rb") as f:
        length = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(length))
    end = max(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")
    assert path.stat().st_size == 8 + length + end, name
    print("SHARD_OK", name, path.stat().st_size)
for name in ["tokenizer.json", "tokenizer_config.json", "preprocessor_config.json"]:
    assert (model / name).is_file(), name
print("INPUTS_OK", len(samples), "samples", len(shards), "shards")
PY
```

数据语义沿用 Bridge 的 PreloadedVLMConversationProvider 与 collate，assistant token 参与 loss。
模型结构由 AutoBridge 读取：32 层，24 个 GDN 层与 8 个普通注意力层，MTP=1，共享词嵌入。
不要拿 Qwen3-VL-32B 的 pipeline 层数分配作为 4B 模型的配置。

## 6. 新进程导入检查与单进程预热

```bash
"$PYTHON_BIN" - <<'PY'
import importlib
import importlib.metadata as md
import training_musa_adaptor as tma

tma.install()
for name in ["mate", "tilelang-musa", "apache-tvm-ffi", "fla-core", "torch", "torch_musa"]:
    print(name, md.version(name))
for name in ["torchada", "tvm_ffi", "tilelang", "mate", "flash_attn_3", "deep_gemm",
             "flash_kda", "sageattention", "modelopt.torch.quantization",
             "qwen_vl_utils", "megatron.energon", "fla.ops.gated_delta_rule"]:
    importlib.import_module(name)
    print("IMPORT_OK", name)
PY
```

MATE 配套导入成功后，单进程跑本轮 TP=2 的 GDN / 卷积前后向，验证有限性并填充部分编译缓存。
先完成预热再启动训练；真实批次形状仍可能触发额外编译，预热不是首步耗时的上界。

```bash
cat > "$ENV_AUDIT/warm_gdn.py" <<'PY'
import training_musa_adaptor as tma

tma.install()
import torch
from fla.modules.convolution import causal_conv1d
from fla.modules.l2norm import l2norm
from fla.ops.gated_delta_rule import chunk_gated_delta_rule

B, S, H, D = 2, 2048, 16, 128
torch.manual_seed(1234)
def rand(*shape):
    return torch.randn(*shape, device="musa", dtype=torch.bfloat16)
q = l2norm(rand(B, S, H, D)).detach().requires_grad_(True)
k = l2norm(rand(B, S, H, D)).detach().requires_grad_(True)
v = rand(B, S, H, D).requires_grad_(True)
g = (-torch.rand(B, S, H, device="musa", dtype=torch.float32)).requires_grad_(True)
beta = torch.rand(B, S, H, device="musa", dtype=torch.bfloat16).requires_grad_(True)
print("GDN_FORWARD_START", flush=True)
out, _ = chunk_gated_delta_rule(q, k, v, g=g, beta=beta,
    use_qk_l2norm_in_kernel=False, output_final_state=False)
assert torch.isfinite(out).all()
print("GDN_BACKWARD_START", flush=True)
out.float().square().mean().backward()
torch.musa.synchronize()
assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in [q, k, v, g, beta])
print("GDN_FORWARD_BACKWARD_FINITE", flush=True)
x = rand(B, S, 4096).requires_grad_(True)
w = rand(4096, 4).requires_grad_(True)
y, _ = causal_conv1d(x=x, weight=w, activation="silu", output_final_state=False)
y.float().square().mean().backward()
torch.musa.synchronize()
assert torch.isfinite(y).all() and torch.isfinite(x.grad).all() and torch.isfinite(w.grad).all()
print("CAUSAL_CONV_FORWARD_BACKWARD_FINITE", flush=True)
PY
MUSA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 "$PYTHON_BIN" -u "$ENV_AUDIT/warm_gdn.py" \
    > "$ENV_AUDIT/warm_gdn.log" 2>&1
printf 'warmup_exit=%s\n' "$?"
tail -8 "$ENV_AUDIT/warm_gdn.log"
```

必须确认退出码 0 且两个 `*_FORWARD_BACKWARD_FINITE` 标记齐全。
若自动化操作 tmux，将预热放后台并记录退出码，不在 pane 中循环等待。
本轮另外完成了 TileLang 向量加法的 MUSA JIT / 执行检查，精确匹配 PyTorch；原始脚本在第 9 节证据目录。
这里的 GDN 预热验证 FLA 路径，不代表对所有 MATE 算子进行了测试。

## 7. 拉起 8 卡、5 步训练

2026-10-19 新增了 Qwen3.5 专用
[run_qwen35_vl_bridge.sh](../../examples/megatron_bridge/qwen35_vl/run_qwen35_vl_bridge.sh)
和 [pretrain_qwen35_vl.py](../../examples/megatron_bridge/qwen35_vl/pretrain_qwen35_vl.py)，
默认 Qwen3.5-4B、TP=2 / PP=1。本节命令更新为该入口；环境准备和历史验证记录保留。
10-16 的 5 步及 10-17 至 10-18 的 1000 步实跑使用的是 Qwen3-VL 原入口，
历史训练结果不等于对新入口重新执行了同一轮验收。

```bash
mthreads-gmi
export MODEL_PATH=/ipfs/models/Qwen3.5-4B
export TRAIN_ITERS=5 GLOBAL_BATCH_SIZE=64
unset TORCH_DEVICE_BACKEND_AUTOLOAD
# OUT 必须是本次的新目录；先确认没有同名任务或日志。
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

`nohup` 的这一层只保存退出码，实际训练执行 Qwen3.5 专用脚本。
`MODEL_PATH` 在启动代码块中显式设置，专用脚本自身也默认使用该 4B 路径。
脚本默认 `TORCHDYNAMO_DISABLE=1`，与当前 torch_musa 2.7.1 的 eager 验证范围一致。
完整配置为 TP=2 / PP=1 / DP=4 / CP=1，BF16，micro batch=2 / global batch=64，
序列长度 2048，seed=1234，LLM / 视觉 / 投影均训练，MTP=1，full/uniform/1 重计算。
precision-aware Adam，主参数、梯度和状态 FP32，CPU optimizer offload=0.4。
学习率最大与最小均为 1e-6；5 步 smoke 中，默认的 10 步 warmup 会由 Bridge 自动裁剪并告警。

专用脚本生成 `mcore_shim/`，将 Bridge `src/`、Core shim、适配器 `src/` 放到 `PYTHONPATH`，
设置 MUSA / MCCL / TE 参数，显式启用适配器并关闭旧引擎。
`--standalone` 为本次单节点 rendezvous 分配端口；仍要避免多个训练同时占用同一组卡。
**脚本最后强制 `checkpoint.save=null`，本 SOP 不保存 checkpoint，也不验收恢复。**

## 8. 验收与常见问题

```bash
cat "$OUT/train.exit_code"        # 文件未出现表示尚未完成，不能当作退出 0
grep -E 'Megatron-Core .* from' "$OUT/launcher.log"
grep -E 'patch status|iteration +[0-9]+/' "$OUT/train.log"
tail -15 "$OUT/train.log"
mthreads-gmi
```

确认日志中的 TP=2 / PP=1、模型加载为 Qwen35VLBridge、5 个 step 和 320 consumed samples，
LM/MTP loss 与 grad norm 有限，NaN / skipped 计数为 0；结合退出码与首条异常判断结果。
训练前后核对源码 revision / 关键文件摘要，并确认本 run 的 worker 全部退出、显存释放。
`Megatron-Core ... from ...` 是外层输出，不能只在 `train.log` 查找。

| 现象 | 定位方向 |
|---|---|
| TVM FFI / TileLang 导入或 ABI 错误 | 核对第 4.1 节精确版本，在新 Python 进程检查；TVM FFI 必须实际执行强制重装 |
| `FLA is not installed` | 核对同一解释器的 fla-core / flash-linear-attention，并直接导入子模块查看内部依赖错误 |
| `torch-kernels is unavailable` | 本轮未安装该可选包，GDN 保留上游 FLA；不能把 MATE / TileLang 已安装写成 GDN 已走 TileLang |
| Python 3.10 / Triton 3.2 低于 FLA 推荐版本的告警 | 保留匹配的厂商栈，先验证实际前后向；本轮通过，不表示任意 FLA 路径均支持 |
| 首步数分钟没有 step 行 | 查编译子进程、各 rank 调用栈、设备活动；区分 JIT 与停滞，不能只 grep Traceback |
| 没有 TP=2 / PP=1 | 检查是否遗漏尾部 `--tp 2 --pp 1`；仅改 MODEL_PATH 会继承旧模型的并行设置 |
| 只有 loss 有限、没有 NaN | 仍不能确认正确性；需要固定输入的 HF/Megatron 对齐与后续收敛验证 |
| LM loss 约 22–23 | 上游按全 DP 的 loss/token 之比报告，不能直接除以 DP=4；该日志值的合理性尚未通过独立对齐确认 |
| 补丁 failed / 导入告警 | 保留 ID 与原始异常，按实际调用链分类；不能沿用旧 SOP 的失败数量作为通过预算 |

本例入口还保留旧 Qwen3-VL 示例的两个兼容处理：缺失 nvidia-resiliency-ext 时仅提供
inprocess 的注解占位（禁止启用 inprocess restart），以及为 Core 0.19 的
`get_batch_on_this_cp_rank` 补上 `is_hybrid_cp=False` 默认值。不要据此宣称故障重启已支持。

## 9. 本轮实测与证据

2026-10-16，源码与关键文件在运行中未修改。结束时 `git status --short` 为空，8 卡均释放。

| step | LM loss | MTP loss | grad norm | 日志步时（秒） |
|---|---|---|---|---|
| 1 | 22.576440 | 9.986994 | 1599.327 | 250.6901 |
| 2 | 22.236410 | 9.829847 | 1574.225 | 6.6344 |
| 3 | 22.117340 | 9.988486 | 1592.661 | 6.6756 |
| 4 | 23.014740 | 10.336150 | 1641.498 | 6.6677 |
| 5 | 21.971930 | 10.171310 | 1610.189 | 6.5249 |

退出码 0，5 步均无 NaN / skipped iteration。第 2–5 步算术平均 6.62565 秒，
首步含训练形状的额外编译和自动调优；四步窗口不是性能基准，没有进行 A/A 或 A/B。
没有保存 checkpoint，没有验证恢复、收敛或 HF/Megatron 数值等价。

| 步骤 | 本轮验证状态 |
|---|---|
| Core / Bridge 源码获取 | 官方固定 commit 归档实跑、摘要校验，并与干净 checkout 全部 tracked 文件对照 |
| MATE / TileLang 配套安装 | 实跑，全部带 --no-deps；TVM FFI 强制重装，下载 artifact 的 SHA-256 已核对 |
| 导入 / TileLang 最小 JIT | 导入全部成功，向量加法在 MUSA 编译执行并精确匹配 PyTorch |
| 模型 / 数据下载 | 未重新下载；复用本地文件，校验 2 片权重头和长度、标注数及首 320 条图片 |
| GDN / 卷积单进程预热 | 实跑，前后向有限，退出码 0 |
| 原脚本 8 卡训练 | TP=2 / PP=1 / DP=4，5 步退出码 0，MTP=1 |
| 数值对齐 / 收敛 / 恢复 | 未验证，不计为通过 |

集群原始证据（不随仓库分发）：

- 源码来源：`/ipfs/jingyuan/megatron_bridge_training_suit/source_manifest.json`。
- 依赖：`/ipfs/jingyuan/megatron_bridge_training_suit/dependencies/mate024_20261016_185522/`，
  包含 `install_vendor.py`、安装 report、版本 diff、`validate_stack.py`、`validation.log`。
- 训练：`/ipfs/jingyuan/megatron_bridge_training_suit/runs/qwen35_4b_llava_20261016_185900/`，
  包含 `launch.json`、`manifest.json`、`fingerprints.json`、`warm_fla.py` / 日志 / 退出码、
  `train.log`、`launcher.log`、`train.exit_code`、首步调用栈与 `summary.json`。
