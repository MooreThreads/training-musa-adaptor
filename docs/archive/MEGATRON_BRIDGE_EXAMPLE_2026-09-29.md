> 新基础镜像 `v2.2.0-rc5-20261016` 请先读 [RC5 依赖核对与训练 SOP](MEGATRON_BRIDGE_RC5_QWEN_EXAMPLE_2026-10-19.md)。
> 下文版本与结果保留为历史记录；RC5 已有的 torchada / MATE / TileLang / TVM FFI 不按旧清单降级或重复重装。

> 历史环境与操作记录。当前使用方法见原目录的 README；本文不作为发布支持承诺。

# Qwen3-VL-32B + Megatron-Bridge 0.4.2 拉起 SOP

在摩尔线程 MUSA 镜像里，用 training-musa-adaptor 作为补丁系统，通过 Megatron-Bridge 0.4.2
拉起 Qwen3-VL-32B 在 LLaVA-Pretrain 上的训练。从取代码、取数据和权重，到跑通并验收。

本目录：

| 文件 | 作用 |
|---|---|
| `run_qwen3_vl_bridge.sh` | 启动脚本：设置路径与运行时环境，拉起 8 卡训练 |
| `pretrain_qwen3_vl.py` | 训练入口：显式启用 training-musa-adaptor，用 Bridge 公开接口构造配置 |

## 0. 流程与验收标准

```
设环境变量 → 取三份代码 → 取数据 → 取权重 → 拉起 → 验收
```

以下为旧栈 5 步实测；loss / 耗时用于历史追溯，不能作为新镜像逐值相等的验收门槛。
新运行应检查真实退出码、完整步数、有限 loss / 梯度及 NaN / skipped 计数，按原异常判断失败：

- 退出码为 0，`train.log` 里没有 `Error`；
- 第 1 步 loss `6.059510`，第 2 步 `5.868074`（权重、数据、seed 相同，前两步稳定复现；
  之后受 bf16 非确定性影响会有小波动）；
- 第 3 步起步时约 22–24 s，第 1 步约 94 s（含权重加载与预热）；
- 日志里有 `Megatron-Core 0.19.1 from ...` 和
  `[training-musa-adaptor] patch status before training: {...}` 两行。

## 1. 前置条件

| 项目 | 要求 |
|---|---|
| 硬件 | 8 × MTT S5000（80 GB），8 张卡均空闲（`mthreads-gmi` 查看） |
| 镜像 | `training-suite:v2.1.7` |
| 运行身份 | root。容器里没有普通用户的 passwd 项时，非 root 会在 `getpwuid` 处报 `KeyError` |
| 网络 | 能访问 `sh-code.mthreads.com`、`github.com`、`hf-mirror.com`、`modelscope.cn`；`huggingface.co` 不通，不要用 |
| 账号 | sh-code 账号，以及带读权限的 token |
| 磁盘 | 权重约 63 GB；数据集 `images.zip` 约 27 GB，解压后约 81 GB；代码不到 0.2 GB。合计约 170 GB，解压后可删 zip 省 27 GB。先 `df -h` 确认 |

镜像内需要具备以下软件（在 worker35020 上实测的版本）：

| 软件 | 版本 |
|---|---|
| Python | 3.10 |
| torch / torch_musa | 2.7.1.post1 |
| torchada | 0.1.86 |
| MT-TE（transformer_engine） | 2.0.0 |
| mate | 0.2.3 |
| transformers | 4.57.0+musa |
| megatron-energon | 6.0.1 |
| 工具 | git、aria2c、huggingface_hub 的 `hf` 命令 |

注意：镜像里**没有 `unzip`**，本 SOP 用 `python3 -m zipfile` 解压。

## 2. 设置路径变量

后面所有命令都用这几个变量，换机器只改这里：

```bash
export WORKDIR=/path/to/workdir                 # 一个空间足够的目录
export CODE=$WORKDIR/code DATA=$WORKDIR/data MODELS=$WORKDIR/models
export HF_ENDPOINT=https://hf-mirror.com        # huggingface.co 不通，走镜像站
mkdir -p "$CODE" "$DATA" "$MODELS"
```

## 3. 取代码

三份代码都固定到具体版本，取完核对提交号。

### 3.1 training-musa-adaptor

```bash
git clone https://sh-code.mthreads.com/ai/training-musa-adaptor.git $CODE/training-musa-adaptor
# 提示输入用户名和密码时，密码填 token
ls $CODE/training-musa-adaptor/examples/megatron_bridge/qwen3_vl/
# 应看到：README.md  pretrain_qwen3_vl.py  run_qwen3_vl_bridge.sh
```

### 3.2 Megatron-LM core_v0.19.0

```bash
git clone --depth 1 --branch core_v0.19.0 https://github.com/NVIDIA/Megatron-LM.git \
    $CODE/Megatron-LM-core_v0.19.0
git -C $CODE/Megatron-LM-core_v0.19.0 rev-parse HEAD
# 应为 5be9626709af2722333bf54797c954c09edeada3
grep -E '^(MAJOR|MINOR|PATCH)' $CODE/Megatron-LM-core_v0.19.0/megatron/core/package_info.py
# 应为 0 / 19 / 1：core_v0.19.0 这个 tag 自己报告的版本就是 0.19.1，属正常
```

实测耗时约 2 分 40 秒（GitHub 较慢，失败可重试）。不需要编译或安装。

### 3.3 Megatron-Bridge v0.4.2

```bash
git clone --depth 1 --branch v0.4.2 https://github.com/NVIDIA-NeMo/Megatron-Bridge.git \
    $CODE/Megatron-Bridge-0.4.2
git -C $CODE/Megatron-Bridge-0.4.2 rev-parse HEAD
# 应为 c810129341a84e58f4cbed3093f70668a088c028
```

不要初始化 submodule：其中的 `3rdparty/Megatron-LM` 留空即可，训练用的是上一步的 Megatron。不需要编译或安装。

## 4. 取数据：LLaVA-Pretrain

```bash
mkdir -p $DATA/LLaVA-Pretrain && cd $DATA/LLaVA-Pretrain

# 4.1 标注文件（180 MB）
hf download liuhaotian/LLaVA-Pretrain blip_laion_cc_sbu_558k.json \
    --repo-type dataset --local-dir .

# 4.2 图片（27 GB，直链下载，支持断点续传）
aria2c -x 8 -s 8 -c --file-allocation=none -o images.zip \
    https://hf-mirror.com/datasets/liuhaotian/LLaVA-Pretrain/resolve/main/images.zip

# 4.3 解压到同一目录，得到 00000/ 00001/ ... 等子目录
python3 -m zipfile -e images.zip .
rm images.zip                                   # 可选，省 27 GB
```

标注里图片路径是相对路径（如 `00453/004539375.jpg`），所以图片必须解压到 JSON 所在目录。校验：

```bash
python3 - <<'PY'
import json, os
root = os.path.join(os.environ["DATA"], "LLaVA-Pretrain")
data = json.load(open(os.path.join(root, "blip_laion_cc_sbu_558k.json")))
assert len(data) == 558128, len(data)
assert os.path.exists(os.path.join(root, data[0]["image"])), data[0]["image"]
print("OK", len(data), "samples")
PY
```

## 5. 取权重：Qwen3-VL-32B-Instruct

权重共 26 个文件、约 63 GB。hf-mirror 对**小文件**接口限流（返回 `429 Too Many Requests`，
`hf download` 会直接失败，退避重试也不见好转），但大分片走 CDN 不受影响。所以分两个来源：

```bash
M=$MODELS/Qwen3-VL-32B-Instruct && mkdir -p $M && cd $M

# 5.1 小文件（12 个）：走 ModelScope
MS=https://www.modelscope.cn/models/Qwen/Qwen3-VL-32B-Instruct/resolve/master
for f in README.md chat_template.json config.json configuration.json generation_config.json \
         merges.txt model.safetensors.index.json preprocessor_config.json tokenizer.json \
         tokenizer_config.json video_preprocessor_config.json vocab.json; do
    curl -fsSL -o $f $MS/$f
done

# 5.2 权重分片（14 个，各约 4.5–5 GB）：走 hf-mirror 直链，aria2c 多线程
HF=https://hf-mirror.com/Qwen/Qwen3-VL-32B-Instruct/resolve/main
for i in $(seq -w 1 14); do
    f=model-000$i-of-00014.safetensors
    aria2c -x 8 -s 8 -c --file-allocation=none -d $M -o $f $HF/$f
done
```

实测 hf-mirror 直链约 170 MB/s。ModelScope 下大分片慢得多，不要用它拉分片。

校验（分片齐全，且大小与索引一致，差值是 safetensors 文件头）：

```bash
python3 - <<'PY'
import json, os
d = os.path.join(os.environ["MODELS"], "Qwen3-VL-32B-Instruct")
idx = json.load(open(f"{d}/model.safetensors.index.json"))
shards = sorted(set(idx["weight_map"].values()))
total = sum(os.path.getsize(f"{d}/{s}") for s in shards)
diff = total - idx["metadata"]["total_size"]
print(len(shards), "shards,", total, "bytes, diff to index:", diff)
assert len(shards) == 14 and 0 <= diff < (1 << 20), "incomplete download"
print("OK")
PY
```

## 6. 拉起

当前脚本要求显式设置下面四个路径变量，缺失时在启动前报错；直接设置变量即可。
脚本已无 `PATH_TO_...` / `FILL YOUR PATH` 占位段。

```bash
export MBRIDGE_PATH=$CODE/Megatron-Bridge-0.4.2
export MEGATRON_LM_PATH=$CODE/Megatron-LM-core_v0.19.0
export MODEL_PATH=$MODELS/Qwen3-VL-32B-Instruct
export DATASET_ROOT=$DATA/LLaVA-Pretrain

mthreads-gmi                                    # 确认 8 张卡空闲
cd $WORKDIR                                     # 不要在代码仓库目录里运行，输出默认写到当前目录
TRAIN_ITERS=5 bash $CODE/training-musa-adaptor/examples/megatron_bridge/qwen3_vl/run_qwen3_vl_bridge.sh
```

输出在当前目录的 `qwen3_vl_bridge_<时间戳>/`（`train.log`、`tb_logs/`、`mcore_shim/`）。

可调参数（环境变量）：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `TRAIN_ITERS` | 20 | 训练步数 |
| `GLOBAL_BATCH_SIZE` | 64 | 全局 batch |
| `OUT` | `./qwen3_vl_bridge_<TAG>` | 输出目录 |
| `TAG` | 时间戳 | 输出目录后缀 |
| `MUSA_VISIBLE_DEVICES` | 0–7 | 可见的卡 |

脚本末尾的 `key=value` 参数会作为 Hydra 覆盖传给 Bridge，例如
`... run_qwen3_vl_bridge.sh train.global_batch_size=32`。

长时间训练请用 `nohup ... &` 放后台，不要占着终端。

## 7. 验收

```bash
L=$(ls -d $WORKDIR/qwen3_vl_bridge_*/ | tail -1)train.log
grep -E 'Megatron-Core .* from|patch status' $L
grep -E 'iteration +[0-9]+/' $L | grep -oE 'iteration +[0-9]+/ +[0-9]+|elapsed time per iteration \(ms\): [0-9.]+|lm loss: [0-9.E+-]+'
```

对照第 0 节的标准。补丁状态一行，在 worker35020 上的实测值是
`{'applied': 72, 'skipped': 22, 'pending': 6, 'failed': 1}`。其中的 1 个 `failed`
是 `deepspeed.zero.grad-norm.fp32`：镜像里 vendor DeepSpeed 没有 `get_norm_dtype`，该补丁找不到目标。
它与本训练无关，不影响结果，其余数字可能随版本略有变化。

## 8. 常见问题

| 现象 | 原因与处理 |
|---|---|
| hf-mirror 返回 `429` | 小文件接口限流。权重的小文件改走 ModelScope（第 5.1 节）；大文件走 CDN 不受影响 |
| `unzip: command not found` | 镜像没有 `unzip`，用 `python3 -m zipfile -e` |
| `KeyError: getpwuid(): uid not found` | 用了没有 passwd 项的非 root 用户，改用 root |
| `PATH_TO_... is not a local folder`、`Repository Not Found` | 第 6 节的四个路径变量（`MBRIDGE_PATH`、`MEGATRON_LM_PATH`、`MODEL_PATH`、`DATASET_ROOT`）没设，脚本用了占位符。设置后重跑 |
| 启动后立即退出 | 先看 `train.log` 里第一条 `Traceback` 和最后的 `Error` 行；注意 torchrun 的失败汇总在文件末尾，不一定含 `[rankN]: ...Error` 字样 |
| 代码仓库里多出未跟踪的输出目录 | 在仓库目录里运行了脚本，输出默认写到当前目录。改在 `$WORKDIR` 下运行或设 `OUT=` |
| `vllm._C` 缺失、`flash_attn ... failed to import` 告警 | 镜像里的已知告警，不影响训练 |

## 9. 本 SOP 各步骤的验证状态

在 worker35020 上验证（2026-09-29）。标 ⚠️ 的步骤没有完整实跑，按实际情况参考。

| 步骤 | 状态 |
|---|---|
| 3.2 克隆 Megatron-LM | ✅ 实跑，提交号与版本号一致，约 2 分 43 秒 |
| 3.3 克隆 Megatron-Bridge | ✅ 实跑，提交号一致，约 7 秒 |
| 4.1 下载标注文件 | ✅ 实跑，约 50 秒，与现有文件逐字节一致 |
| 4.2–4.3 下载并解压 images.zip | ⚠️ 只核对了地址与大小（27,356,108,382 字节），未下完；解压后的目录结构与现有机器一致 |
| 5.1 小文件（ModelScope） | ✅ 实跑，12 个文件与现有权重逐字节一致 |
| 5.2 分片（hf-mirror） | ⚠️ 只实测首个分片，25 秒下了 4.3 GB，未下完 14 个 |
| 5 校验脚本 | ✅ 在现有完整权重上通过（14 个分片，差值 132,744 字节） |
| 6–7 拉起并验收 | ✅ 见下方验收记录 |

### 验收记录

用第 3 节刚克隆的两份源码（Megatron-LM `5be96267`、Megatron-Bridge `c8101293`），权重和数据用
该机器上已有的副本（第 4、5 节的大文件没有全部重新下载），按第 6 节拉起 5 步：

| 步 | 步时 (ms) | lm loss |
|---|---:|---:|
| 1 | 94404 | 6.059510 |
| 2 | 23459 | 5.868074 |
| 3 | 23797 | 6.008136 |
| 4 | 22571 | 6.196844 |
| 5 | 22117 | 5.937750 |

启动日志：`Megatron-Core 0.19.1 from ...`；补丁状态
`{'applied': 72, 'skipped': 22, 'pending': 6, 'failed': 1}`；日志中无 `Traceback`，训练正常结束。
