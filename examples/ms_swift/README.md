# ms-swift 视频 SFT、文本 CPT / DPO 快速开始

本目录提供 **4 个模型 × 3 个任务，共 12 个训练脚本**。以下命令均在
`training-musa-adaptor` 仓库根目录、同一个 Bash 会话中执行。

## 1. 准备运行环境

使用已配好 MUSA 驱动和厂商训练栈的镜像：Python 3.10、Torch/Torch-MUSA 2.9.0.post1，
以及厂商 DeepSpeed、Megatron-Core、TransformerEngine、MATE / FlashAttention、Triton。
默认训练使用单机 8 卡；Megatron 脚本还需要足够的主机内存用于 optimizer CPU offload。
下列命令补齐 Python 依赖，不负责安装驱动或替换厂商训练栈。

**安装 ms-swift：锁定所有已有包的版本，只允许补装缺失依赖。**

```bash
TMA_CONSTRAINTS="$(mktemp /tmp/tma-existing-packages.XXXXXX.txt)"
python3 -m pip list --format=freeze > "$TMA_CONSTRAINTS"
python3 -m pip install -c "$TMA_CONSTRAINTS" \
  'ms-swift[megatron]==4.5.3' 'mcore-bridge==1.6.5' \
  'transformers==5.16.1' 'qwen-vl-utils==0.0.14'

# Qwen3.5 / 3.8 的 GDN 依赖；不要添加 CUDA extras
python3 -m pip install -c "$TMA_CONSTRAINTS" 'flash-linear-attention==0.5.2' 'fla-core==0.5.2'

# 安装本仓库，使训练进程可以自动加载 MUSA patches
python3 -m pip install --no-build-isolation -c "$TMA_CONSTRAINTS" -e .
```

使用 [pip constraints](https://pip.pypa.io/en/stable/user_guide/#constraints-files) 保留已有版本；
不使用 `-U`、`--force-reinstall` 或 `--ignore-installed`。
如果已有包与上述版本冲突，pip 会停止；应核对镜像与依赖要求，不移除保护来覆盖厂商包。
例如当前环境的 `peft==0.21.2` 不满足 ms-swift 4.5.3 的 `peft<0.21` 声明，
这套命令会报冲突而不会降级；需先确认可兼容的镜像或 ms-swift 版本。
仅用 `--no-deps` 安装 ms-swift 会漏装缺失依赖，不适合这里的首次准备。

**视频依赖：CPU TorchCodec 0.8.1 + FFmpeg 共享库。** Debian/Ubuntu 中执行：

```bash
# root 执行；普通用户加 sudo。已有可用 FFmpeg 可跳过。
apt-get update
apt-get install -y --no-install-recommends ffmpeg
python3 -m pip install --no-deps --only-binary=:all: \
  --index-url https://pypi.org/simple 'torchcodec==0.8.1'
```

此命令仅安装/切换 TorchCodec，不改动厂商 Torch；与上面的 ms-swift 安装保护分开执行。
[官方兼容表](https://github.com/meta-pytorch/torchcodec/blob/v0.8.1/README.md#installing-torchcodec)
对应 Torch 2.9。固定 0.8.1 是为了让本例视频 reader 默认在 CPU 解码；只有静态 `ffmpeg`
可执行文件不够，还需 libavcodec 等共享库。如果出现 `video_fps` 错误，先检查它之前的
TorchCodec 解码异常，尤其是 `Unsupported device: musa`，并确认使用上述 CPU 版本。

## 2. 选择训练脚本

| 模型 | 视频全参数 SFT | 文本继续预训练（CPT） | 文本偏好优化（DPO） | 后端 |
|---|---|---|---|---|
| Qwen3.5-9B | [run_qwen3_5_9b_full_sft.sh](run_qwen3_5_9b_full_sft.sh) | [run_qwen3_5_9b_continued_pretrain.sh](run_qwen3_5_9b_continued_pretrain.sh) | [run_qwen3_5_9b_dpo.sh](run_qwen3_5_9b_dpo.sh) | Trainer + ZeRO-3 |
| Qwen3-VL-32B-Instruct | [run_qwen3_vl_32b_full_sft.sh](run_qwen3_vl_32b_full_sft.sh) | [run_qwen3_vl_32b_continued_pretrain.sh](run_qwen3_vl_32b_continued_pretrain.sh) | [run_qwen3_vl_32b_dpo.sh](run_qwen3_vl_32b_dpo.sh) | Megatron |
| Qwen3.5-35B-A3B | [run_qwen3_5_35b_full_sft.sh](run_qwen3_5_35b_full_sft.sh) | [run_qwen3_5_35b_continued_pretrain.sh](run_qwen3_5_35b_continued_pretrain.sh) | [run_qwen3_5_35b_dpo.sh](run_qwen3_5_35b_dpo.sh) | Megatron |
| Qwen3.8-27B | [run_qwen3_8_27b_full_sft.sh](run_qwen3_8_27b_full_sft.sh) | [run_qwen3_8_27b_continued_pretrain.sh](run_qwen3_8_27b_continued_pretrain.sh) | [run_qwen3_8_27b_dpo.sh](run_qwen3_8_27b_dpo.sh) | Megatron |

默认 BF16、8 卡；Megatron 默认 TP=1 / PP=8，使用 `mcore-bridge`。
Qwen3.8-27B 的脚本已设置 `model_type=qwen3_5` 和 `template=qwen3_8`，无需手动修改。
SFT 使用视频问答，CPT 使用 WikiText-2，DPO 使用 UltraFeedback 的真实 chosen/rejected 对，
并额外加载 reference model。CPT/DPO 默认取 256 条，可用 `DATA_LIMIT` 调整。

## 3. 准备权重和数据

**先填写三个绝对路径**；切换模型或任务时，修改模型目录并使用新的输出目录：

```bash
export MODEL_DIR=/data/models/Qwen3.5-9B
export DATASET_ROOT=/data/datasets/nextvideo-training
export RUN_DIR=/data/runs/qwen35-9b-sft-001
```

12 个脚本均可直接使用这三个变量。未另设缓存变量时，缓存位于 `$RUN_DIR/cache`。
文本任务仍兼容优先级更高的 `DATA_ROOT`，`PT_SOURCE` / `DPO_SOURCE` 可直接指定源文件；
`RUN_ROOT` 可单独指定共享缓存根目录，方便多次运行复用缓存。相对路径按启动脚本时的工作目录解析。

模型目录需要完整的 HF 权重、`config.json`、tokenizer / processor 配置及权重索引、全部分片。
可从团队模型库复制，或从对应模型仓库下载；例如
[Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)：

```bash
hf download Qwen/Qwen3.5-9B --local-dir "$MODEL_DIR"
```

数据按任务准备，运行一个任务时只需对应的数据文件：

```text
$DATASET_ROOT/
├── train.jsonl                         # 视频 SFT：NeXTVideo 标注
├── NExTVideo/                         # 解压的视频，保留原目录层级
├── raw_nextvideo/                     # 下载的原始标注和视频压缩包
├── raw/wikitext2-train.parquet         # 文本 CPT
└── raw_hf2/data/train-00000-of-00001.parquet  # 文本 DPO
```

**视频 SFT：下载并整理 NeXTVideo。** 上游
[rhymes-ai/NeXTVideo](https://huggingface.co/datasets/rhymes-ai/NeXTVideo/tree/7e8ea8e056742292b95688d92a0773e05df00393)
提供 `train.jsonl` 和约 **24.3 GB** 的 `NExTVideo.zip`，需同时预留压缩包和解压后的空间。
已有整理好的 NeXTVideo 子集可跳过下面两步，保留标注中的相对视频路径。

```bash
hf download rhymes-ai/NeXTVideo train.jsonl NExTVideo.zip --repo-type dataset \
  --revision 7e8ea8e056742292b95688d92a0773e05df00393 \
  --local-dir "$DATASET_ROOT/raw_nextvideo"
python3 -m zipfile -e "$DATASET_ROOT/raw_nextvideo/NExTVideo.zip" "$DATASET_ROOT"
```

原始标注的 `video` 是 `{"path":"./NExTVideo/...mp4","num_frames":8}`；本例要求路径字符串。
执行下面的一次性整理，保留原始问答与内容块。默认选前 32 条便于试跑，
`NEXTVIDEO_LIMIT=0` 可选全量；这只控制训练样本数，不减少上一步视频包下载量。

```bash
NEXTVIDEO_LIMIT=32 python3 - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["DATASET_ROOT"]).resolve()
limit = int(os.environ["NEXTVIDEO_LIMIT"])
if limit < 0:
    raise ValueError("NEXTVIDEO_LIMIT must be nonnegative")
rows = []
with (root / "raw_nextvideo/train.jsonl").open(encoding="utf-8") as source:
    for line in source:
        if not line.strip():
            continue
        row = json.loads(line)
        row["video"] = row["video"]["path"]
        if not (root / row["video"]).is_file():
            raise FileNotFoundError(root / row["video"])
        rows.append(row)
        if limit and len(rows) >= limit:
            break
if not rows:
    raise ValueError("No training samples")
with (root / "train.jsonl").open("x", encoding="utf-8") as output:
    for row in rows:
        output.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"Prepared {len(rows)} samples: {root / 'train.jsonl'}")
PY
```

脚本不会覆盖已有的 `train.jsonl`；重新取样时先将旧文件改名备份。
`num_frames` 原始提示不参与转换，训练采样由训练脚本配置控制。
整理后的 `video` 相对于标注文件所在目录，`messages` 可保留上游内容块，也可使用字符串：

```json
{"video":"NExTVideo/1164/3238737531.mp4","messages":[{"role":"user","content":"<video>原始问题与选项"},{"role":"assistant","content":"原始答案"}]}
```

启动 SFT 时再自动将内容块转为字符串、视频路径转为绝对路径，并检查视频。

文本 CPT / DPO 使用本地切片，训练时不访问数据集 Hub。下表路径相对于 `$DATASET_ROOT`：

| 任务 / 数据集 | 本地文件 | 下载大小（约） | 许可证 / 固定 revision |
|---|---|---|---|
| CPT：[Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext)，`wikitext-2-raw-v1` | `raw/wikitext2-train.parquet` | 6.1 MB | CC-BY-SA-3.0 / GFDL；`b08601e04326c79dfdd32d625aee71d232d685c3` |
| DPO：[trl-lib/ultrafeedback_binarized](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized) | `raw_hf2/data/train-00000-of-00001.parquet` | 130.7 MB | 原数据记录中数据集卡未声明许可证；`47124cb5778f5d50de1c7676a412828f3ea7c555` |

下载上述固定版本的训练文件：

```bash
mkdir -p "$DATASET_ROOT/raw" "$DATASET_ROOT/raw_hf2/data"
curl -fL --retry 3 \
  'https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet' \
  -o "$DATASET_ROOT/raw/wikitext2-train.parquet"
curl -fL --retry 3 \
  'https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized/resolve/47124cb5778f5d50de1c7676a412828f3ea7c555/data/train-00000-of-00001.parquet' \
  -o "$DATASET_ROOT/raw_hf2/data/train-00000-of-00001.parquet"
```

已有文件也可直接设置 `PT_SOURCE` / `DPO_SOURCE` 指向它们。脚本默认取 256 条，
用 `DATA_LIMIT` 调整；DPO 转换保留真实 chosen/rejected 对，不从 SFT 答案构造负样本。
视频偏好训练需另外准备包含 `videos` 的偏好数据；`openbmb/RLAIF-V-Dataset` 是原记录中的
候选（单个 parquet 约 1.1 GB），未包含在本例下载与训练流程中。

**三个任务都需要预处理，但训练脚本会自动完成训练输入转换：**

| 任务 | 转换内容 | 本目录工具 |
|---|---|---|
| 视频 SFT | 整理后的 `train.jsonl` → `messages` 字符串、`<video>` 占位符和 `videos` 绝对路径 | [prepare_dataset.py](prepare_dataset.py)；原始 `video.path` 对象需先按上文整理 |
| CPT | Parquet `text` 列 → 非空文本切片 `{"text": ...}` JSONL | [prepare_text_data.py](prepare_text_data.py) 的 `pt` 子命令 |
| DPO | Parquet `chosen/rejected` → 共同上下文的 `messages` 与 `rejected_response` JSONL | 同一工具的 `dpo` 子命令 |

9B、32B 和 35B 脚本调用上述工具；Qwen3.8 的三个脚本内嵌各自的转换逻辑。
生成文件位于 `RUN_DIR`，原始数据保留。正常训练无需手动执行 `prepare_*`，
`DRY_RUN=1` 也会完成转换；若只想单独检查预处理结果，可运行：

```bash
python3 examples/ms_swift/prepare_dataset.py \
  --source "$DATASET_ROOT/train.jsonl" --output "$RUN_DIR/preview/sft.jsonl" --check-video
python3 examples/ms_swift/prepare_text_data.py pt \
  --source "$DATASET_ROOT/raw/wikitext2-train.parquet" --output "$RUN_DIR/preview/pt.jsonl" --limit 256
python3 examples/ms_swift/prepare_text_data.py dpo \
  --source "$DATASET_ROOT/raw_hf2/data/train-00000-of-00001.parquet" --output "$RUN_DIR/preview/dpo.jsonl" --limit 256
```

这些是检查用输出；训练脚本仍读取原始标注或 Parquet 并自行转换，不要将预处理后的 JSONL
传给 `PT_SOURCE` / `DPO_SOURCE`（它们要求 Parquet）。

## 4. 启动训练

环境和三个路径准备好后，选择上表中与模型对应的脚本即可：

```bash
SCRIPT=examples/ms_swift/run_qwen3_5_9b_full_sft.sh
DRY_RUN=1 bash "$SCRIPT"   # 检查路径、转换数据并打印命令，不加载训练权重
bash "$SCRIPT"             # 正式训练；已在脚本内启用 adaptor 自动加载
```

所有脚本均支持 `CHECK_ONLY=1 bash "$SCRIPT"`：文本任务只转换数据，视频 SFT 还检查 CPU 解码。
`CHECK_ONLY` 和 `DRY_RUN` 均只接受 `0/1`，不能同时开启。这些检查不加载模型，也不验证
训练中的模板编码与前反向；需要时可先用 `MAX_STEPS=1` 运行所选脚本。
9B 的三个脚本使用 ms-swift 官方 Trainer CLI，正常返回后的 MUSA/MCCL
清理由 adaptor 的入口补丁处理；普通 Python API 调用仍由调用方管理进程组。
默认设备为 `MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`，同一组设备上的任务应顺序运行。
输出日志为 `$RUN_DIR/train.log`，checkpoint 位于 `$RUN_DIR/checkpoints/`；预留权重、
保存峰值和 CPU offload 所需空间。Trainer 保存 HF 格式，Megatron 默认保存 MCore 分片。

| 常用变量 | 含义 |
|---|---|
| `MAX_STEPS` | 默认 `-1` 按 epoch；正整数限制训练步数，Megatron 同时设置训练与学习率衰减步数 |
| `NUM_TRAIN_EPOCHS` | 默认 9B 文本 CPT/DPO 为 3，其余为 1；正的 `MAX_STEPS` 优先 |
| `MICRO_BATCH_SIZE` / `MAX_LENGTH` / `LEARNING_RATE` | 默认 `1` / `4096` / `1e-5` |
| `TP` / `PP` / `GLOBAL_BATCH_SIZE` | Megatron 默认 `1` / `8` / `8`，脚本先检查 worker 与 batch 整除关系 |
| `REF_MODEL_DIR` / `BETA` / `RPO_ALPHA` | DPO 默认与 MODEL_DIR 相同 / `0.1` / `0.1` |

12 个脚本均支持在命令末尾追加对应后端的 CLI 参数；并行和 batch 优先通过环境变量设置，
使脚本校验与实际运行一致。DPO 会跳过空、无效或相同的 chosen/rejected 响应，
`DATA_LIMIT` 统计过滤后保留的有效对，实际取样可能与旧脚本不同。

## 5. 可选：torch_musa_op_extension 加速

如需提升 Qwen3.5 / 3.8 的训练性能，可尝试**仍在开发中的 [torch_musa_op_extension](https://sh-code.mthreads.com/ai/torch_musa_op_extension)**。
使用前需将当前环境的两个编译依赖升级到以下 MUSA 版本；从团队获取对应 wheel 和
torch_musa_op_extension 开发版本，按该库说明安装：

```bash
APACHE_TVM_FFI_VERSION=0.1.11.post1+musa.1
TILELANG_MUSA_VERSION=0.1.12+musa.2
python3 -m pip install --no-deps --find-links /path/to/musa-wheels \
  "apache-tvm-ffi==$APACHE_TVM_FFI_VERSION" "tilelang-musa==$TILELANG_MUSA_VERSION"
```

这里有意升级指定的两个包，不沿用安装 ms-swift 时的旧版本 constraints。
开发版的支持范围与性能以实际训练验证为准；未安装时可先运行上述基础训练流程。
历史训练结果与限制见 [验证记录](../../docs/archive/SWIFT_NEXTVIDEO_FIX_2026-10-20.md)。
