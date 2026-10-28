# ms-swift 视频 SFT、文本 CPT / DPO 快速开始

本目录提供 **4 个模型 × 3 个任务，共 12 个训练脚本**。以下命令均在
`training-musa-adaptor` 仓库根目录、同一个 Bash 会话中执行。

## 1. 准备运行环境

使用已配好 MUSA 驱动和厂商训练栈的 RC5 更新版镜像 `v2.2.0-rc5-py312-20261026`：Python 3.12、
Torch/Torch-MUSA 2.9.0.post1，以及厂商 DeepSpeed、TransformerEngine、MATE / FlashAttention、
TileLang、Triton（版本见 [Bridge 环境 SOP](../../docs/archive/MEGATRON_BRIDGE_QWEN_SOP_2026-10-26.md#1-进入容器核对基础栈)）。
默认训练使用单机 8 卡；Megatron 脚本还需要足够的主机内存用于 optimizer CPU offload。
下列命令补齐 Python 依赖，不负责安装驱动或替换厂商训练栈。

```bash
python3 -m pip install ms-swift[megatron]==4.5.3
python3 -m pip install transformers==5.16.1
python3 -m pip install flash-linear-attention==0.5.2
```

**视频依赖：CPU TorchCodec 0.8.1 + FFmpeg 共享库。** Debian/Ubuntu 中执行：

```bash
# root 执行；普通用户加 sudo。已有可用 FFmpeg 可跳过。
apt-get update

apt-get -y --no-remove --no-install-recommends --fix-broken \
  -o Dpkg::Options::="--path-exclude=/usr/lib/x86_64-linux-gnu/libOpenCL.so.1.0.0" \
  -o Dpkg::Options::="--path-exclude=/usr/lib/x86_64-linux-gnu/libglapi.so.0.0.0" \
  -o Dpkg::Options::="--path-exclude=/usr/lib/x86_64-linux-gnu/libxshmfence.so.1.0.0" \
  -o Dpkg::Options::="--path-exclude=/usr/lib/x86_64-linux-gnu/libGL.so.1.7.0" \
  install ffmpeg ocl-icd-libopencl1 libglapi-mesa libxshmfence1 libgl1

python3 -m pip install --no-deps --only-binary=:all: \
  --index-url https://pypi.org/simple 'torchcodec==0.8.1'
```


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
export MODEL_DIR=/path/to/models/Qwen3.5-9B
export DATASET_ROOT=/path/to/datasets/nextvideo-training
export RUN_DIR=/path/to/runs/qwen35-9b-sft-001
```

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

**文本 CPT / DPO 数据集** 使用本地切片，训练时不访问数据集 Hub。下表路径相对于 `$DATASET_ROOT`：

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

脚本默认取 256 条，用 `DATA_LIMIT` 调整；DPO 转换保留真实 chosen/rejected 对，不从 SFT 答案构造负样本。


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
短步数试跑建议追加 `--logging_steps 1`，逐步记录 loss / grad_norm；默认间隔为 5，
第 1 步会单独记录，但 3 步运行不会记录全部步骤。

35B CPT 的基础环境短跑示例，使用前面设置的新输出目录：

```bash
SCRIPT=examples/ms_swift/run_qwen3_5_35b_continued_pretrain.sh
DRY_RUN=1 bash "$SCRIPT"
MAX_STEPS=1 MASTER_PORT=29673 bash "$SCRIPT" --logging_steps 1
```

9B 的三个脚本使用 ms-swift 官方 Trainer CLI，正常返回后的 MUSA/MCCL
清理由 adaptor 的入口补丁处理；普通 Python API 调用仍由调用方管理进程组。
默认设备为 `MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`，同一组设备上的任务应顺序运行。
启动前用 `mthreads-gmi` 确认设备空闲；并行审计使用独立 `MASTER_PORT` 和新 `RUN_DIR`。
冷启动可能在各 PP stage 顺序编译 FLA / MATE 前向和反向，数分钟无 step 输出不能单独判定
挂起；应同时核对调用栈、编译进度和 step。保留 TileLang 静态检查警告，不关闭检查来获得通过。
输出日志为 `$RUN_DIR/train.log`，checkpoint 位于 `$RUN_DIR/checkpoints/`；预留权重、
保存峰值和 CPU offload 所需空间。Trainer 保存 HF 格式，Megatron 默认保存 MCore 分片。
35B CPT 脚本的 `SAVE_ONLY_MODEL=true` 默认不保存 optimizer / RNG；正式可恢复训练应显式
设置 `SAVE_ONLY_MODEL=false`，并另做恢复验收。CPT 默认冻结视觉编码器与 aligner，更新语言模型。
`MAX_LENGTH=4096` 是上限，默认 256 条文本切片不等于有效 4k 满负载验证。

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

Qwen3.5 的基础训练先使用环境原有 MATE、FlashAttention、TileLang 和 FLA 路径。
2026-10-26 镜像已有 `mate==0.2.8`、`flash-attn==2.8.3.post2`、
`tilelang-musa==0.1.12+musa.4`、`apache-tvm-ffi==0.1.11.post1+musa.1`。
不要套用旧镜像的 `tilelang-musa==0.1.12+musa.2` 安装命令；这会降级当前环境。

如需尝试开发中的 [torch_musa_op_extension](https://sh-code.mthreads.com/ai/torch_musa_op_extension)，
按 [Bridge SOP 的可选 GDN 说明](../../docs/archive/MEGATRON_BRIDGE_QWEN_SOP_2026-10-26.md)，
核对源码 revision 与镜像原有编译栈的兼容性，再单独做训练验收。
本轮基础训练不安装该扩展、不修改 MATE、FlashAttention、TileLang。
历史训练结果见 [原验证记录](../../docs/archive/SWIFT_NEXTVIDEO_FIX_2026-10-20.md)；
升级镜像的基础环境范围见 [2026-10-26 验证记录](../../docs/archive/SWIFT_QWEN35_CPT_UPDATED_RC5_2026-10-26.md)。
