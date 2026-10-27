# ms-swift 视频 SFT、文本 CPT / DPO 快速开始

本目录提供 **4 个模型 × 3 个任务，共 12 个训练脚本**。以下命令均在
`training-musa-adaptor` 仓库根目录、同一个 Bash 会话中执行。

## 1. 准备运行环境

使用已配好 MUSA 驱动和厂商训练栈的 RC5 更新版镜像 `v2.2.0-rc5-py312-20261026`：Python 3.12、
Torch/Torch-MUSA 2.9.0.post1，以及厂商 DeepSpeed、TransformerEngine、MATE / FlashAttention、
TileLang、Triton（版本见 [Bridge 环境 SOP](../../docs/archive/MEGATRON_BRIDGE_QWEN_SOP_2026-10-26.md#1-进入容器核对基础栈)）。
默认训练使用单机 8 卡；Megatron 脚本还需要足够的主机内存用于 optimizer CPU offload。
下列命令补齐 Python 依赖，不负责安装驱动或替换厂商训练栈。

**先注册镜像自带的 Megatron-Core。** 镜像只有源码 `/home/Megatron-LM`（`5be962670`，自报
`0.19.1+5be962670`），没有安装记录；不先注册，下一步的 `ms-swift[megatron]` 会从 PyPI 另装一版 Core。
其他机器先设置 `MEGATRON_LM_PATH`；已安装 Core 时自动跳过。

```bash
export MEGATRON_LM_PATH="${MEGATRON_LM_PATH:-/home/Megatron-LM}"
python3 -m pip show megatron-core >/dev/null 2>&1 \
  || python3 -m pip install --no-deps --no-build-isolation -e "$MEGATRON_LM_PATH"
```

**安装 ms-swift：锁定已有包的版本，只允许补装缺失依赖。**

```bash
INDEX="${INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
TMA_CONSTRAINTS="$(mktemp /tmp/tma-existing-packages.XXXXXX.txt)"
python3 -m pip list --format=freeze \
  | grep -viE '^(transformers|tokenizers|huggingface[-_]hub|peft)==' > "$TMA_CONSTRAINTS"
# flash-linear-attention / fla-core 是 Qwen3.5 / 3.8 的 GDN 依赖；不要添加 CUDA extras
python3 -m pip install --index-url "$INDEX" -c "$TMA_CONSTRAINTS" \
  'ms-swift[megatron]==4.5.3' 'mcore-bridge==1.6.5' \
  'transformers==5.16.1' 'qwen-vl-utils==0.0.14' \
  'flash-linear-attention==0.5.2' 'fla-core==0.5.2'

# 安装本仓库，使训练进程可以自动加载 MUSA patches
python3 -m pip install --no-build-isolation --index-url "$INDEX" -c "$TMA_CONSTRAINTS" -e .
```

使用 [pip constraints](https://pip.pypa.io/en/stable/user_guide/#constraints-files) 保留已有版本，
缺失的间接依赖由 pip 解析补齐；不使用 `-U`、`--force-reinstall`、`--ignore-installed`，
也不用 `--no-deps` 安装 ms-swift（会漏装缺失依赖）。冻结清单只放开四个包：

- transformers / tokenizers / huggingface-hub：镜像的 4.57.0 / 0.22.2 / 0.36.2 不能识别 Qwen3.5，
  明确更新为 5.16.1 / 0.23.3 / 1.33.0；
- peft：镜像的 0.21.2 不满足 ms-swift 4.5.3、mcore-bridge 1.6.5 声明的 `peft<0.21`
  （ms-swift 4.6.0 同样），由 pip 降为 0.20.0。

其余已有包（包括 Torch、TE、MATE、FlashAttention、TileLang、DeepSpeed）版本不变。本镜像实测补装
22 个包（另有 Core 与本仓库），见 [验证记录](../../docs/archive/SWIFT_QWEN35_CPT_UPDATED_RC5_2026-10-26.md#2026-10-27-constraints-安装复测)。
如果 pip 报其他冲突会停止安装；应核对镜像与依赖要求，不移除保护来覆盖厂商包。
安装末尾 pip 打印的 `miles 0.1.0 requires ...` 是镜像原有的依赖问题，与本次安装无关，
`python3 -m pip check` 中镜像原有的 miles / vLLM / grpc 项同理。

**以下视频依赖只用于视频任务；文本 CPT 可跳过。**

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

worker35020 的 35B 文本 CPT 路径示例（不要直接使用脚本中的历史 `/home/mount` 默认值）：

```bash
export MODEL_DIR=/mnt/his_test/models/Qwen3.5-35B-A3B
export DATASET_ROOT=/mnt/his_test/sam.chen/datasets/ms_swift_preference
export RUN_DIR=/mnt/his_test/sam.chen/runs/ms-swift-pt/qwen35-new-run
```

除检查 `config.json` 外，还应按 `model.safetensors.index.json` 确认全部分片真实存在；
`/mnt/his_test/sam.chen/qwen35vl_train/models/qwen35-vl-35b-a3b` 只有配置，不是完整权重目录。

12 个脚本均可直接使用这三个变量。脚本显式设置的 HF / ModelScope / Torch extension
缓存默认位于 `$RUN_DIR/cache`；这不包括所有 JIT 缓存。
Triton / TileLang 等使用各自的缓存设置；本轮 TileLang 默认为 `/root/.tilelang/cache`。
如需持久化，可显式设置 `TILELANG_CACHE_DIR`，按编译栈版本隔离目录。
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
