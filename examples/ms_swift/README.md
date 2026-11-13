# ms-swift 视频 SFT / LoRA、文本 CPT / DPO 快速开始

本目录提供 **4 个模型 × 4 类任务，共 16 个训练脚本**。以下命令均在
`training-musa-adaptor` 仓库根目录、同一个 Bash 会话中执行。

## 1. 准备运行环境

使用已配齐依赖的 RC5 更新版训练镜像：Python 3.12、Torch/Torch-MUSA 2.9.0.post1，
以及厂商 DeepSpeed、TransformerEngine、MATE / FlashAttention、TileLang、Triton。
镜像已预装 ms-swift、mcore-bridge、Transformers、FLA、training-musa-adaptor，
以及视频任务所需的 CPU TorchCodec 和 FFmpeg 共享库；不再执行旧版镜像的 pip 安装、
constraints 补依赖或卸载包步骤。具体镜像 tag 和包构建以交付信息及下方输出为准。
默认训练使用单机 8 卡；Megatron 脚本还需要足够的主机内存用于 optimizer CPU offload。

先在训练容器内核对解释器与预装依赖，不加载模型权重：

```bash
python3 - <<'PYENV'
import sys
from importlib import metadata

print("Python:", sys.executable, sys.version.split()[0])
for name in ("torch", "torch-musa", "deepspeed", "transformer-engine", "mate",
             "flash-attn", "tilelang-musa", "triton", "ms-swift", "mcore-bridge",
             "megatron-core", "transformers", "flash-linear-attention",
             "training-musa-adaptor"):
    print(name, metadata.version(name))
PYENV
```

Megatron 后端另检查 swift 所需的导出接口：

```bash
python3 -c 'from mcore_bridge import unwrap_model; print("mcore-bridge API OK")'
```

已知 `ms-swift 4.5.3` 会从 mcore-bridge 顶层导入 `unwrap_model`；2026-11-13 检查的
`mcore-bridge 1.7.0` 不再导出该接口，`1.6.3` wheel 保留该接口。仅满足 pip 声明的
最低版本不代表接口兼容。若预检失败，应核对镜像中的配套版本；不要在训练步骤中临时
升级、降级或替换厂商栈。接口预检通过也不等于完整训练验收。

视频 SFT / LoRA 再检查 FFmpeg 与 TorchCodec：

```bash
ffmpeg -version
python3 -c 'from torchcodec.decoders import VideoDecoder; print("TorchCodec import OK")'
```

`libgbm.so.1` 缺失或 `libGLX.so.0: file too short` 属于系统动态库缺失/损坏；
包元数据显示已安装也不能证明文件完整。先修复镜像的系统库，再运行视频检查，
不要通过重装 Torch 或跳过解码检查绕过错误。以上只检查加载，实际视频解码见第 4 节的 `CHECK_ONLY=1`。

## 2. 选择训练脚本

| 模型 | 视频全参数 SFT | 视频 LoRA SFT | 文本继续预训练（CPT） | 文本偏好优化（DPO） | 后端 |
|---|---|---|---|---|---|
| Qwen3.5-9B | [run_qwen3_5_9b_full_sft.sh](run_qwen3_5_9b_full_sft.sh) | [run_qwen3_5_9b_lora_sft.sh](run_qwen3_5_9b_lora_sft.sh) | [run_qwen3_5_9b_continued_pretrain.sh](run_qwen3_5_9b_continued_pretrain.sh) | [run_qwen3_5_9b_dpo.sh](run_qwen3_5_9b_dpo.sh) | Trainer + ZeRO-3 |
| Qwen3-VL-32B-Instruct | [run_qwen3_vl_32b_full_sft.sh](run_qwen3_vl_32b_full_sft.sh) | [run_qwen3_vl_32b_lora_sft.sh](run_qwen3_vl_32b_lora_sft.sh) | [run_qwen3_vl_32b_continued_pretrain.sh](run_qwen3_vl_32b_continued_pretrain.sh) | [run_qwen3_vl_32b_dpo.sh](run_qwen3_vl_32b_dpo.sh) | Megatron |
| Qwen3.5-35B-A3B | [run_qwen3_5_35b_full_sft.sh](run_qwen3_5_35b_full_sft.sh) | [run_qwen3_5_35b_lora_sft.sh](run_qwen3_5_35b_lora_sft.sh) | [run_qwen3_5_35b_continued_pretrain.sh](run_qwen3_5_35b_continued_pretrain.sh) | [run_qwen3_5_35b_dpo.sh](run_qwen3_5_35b_dpo.sh) | Megatron |
| Qwen3.8-27B | [run_qwen3_8_27b_full_sft.sh](run_qwen3_8_27b_full_sft.sh) | [run_qwen3_8_27b_lora_sft.sh](run_qwen3_8_27b_lora_sft.sh) | [run_qwen3_8_27b_continued_pretrain.sh](run_qwen3_8_27b_continued_pretrain.sh) | [run_qwen3_8_27b_dpo.sh](run_qwen3_8_27b_dpo.sh) | Megatron |

默认训练 **30 步**、BF16、8 卡；Megatron 默认 TP=1 / PP=8，使用 `mcore-bridge`。
Qwen3.8-27B 的脚本已设置 `model_type=qwen3_5` 和 `template=qwen3_8`，无需手动修改。
SFT 使用视频问答，CPT 使用 WikiText-2，DPO 使用 UltraFeedback 的真实 chosen/rejected 对，
并额外加载 reference model。CPT/DPO 默认取 256 条，可用 `DATA_LIMIT` 调整。
LoRA SFT 与视频全参数 SFT 使用相同的数据、并行配置和 DRY_RUN / CHECK_ONLY 入口，
仅把 tuner 换成 LoRA：`--tuner_type lora --target_modules all-linear`，并保持
`--freeze_llm false --freeze_vit true --freeze_aligner true`，即 LoRA 只加在语言模型线性层，
视觉塔与 aligner 冻结。LoRA 脚本已于 2026-11-10 完成同规格真机验收（见第 6 节）。

## 3. 准备权重和数据

**先填写三个绝对路径**；切换模型或任务时，修改模型目录并使用新的输出目录：

```bash
export MODEL_DIR=/path/to/models/Qwen3.5-9B
export DATASET_ROOT=/path/to/datasets/nextvideo-training
export RUN_DIR=/path/to/runs/qwen35-9b-sft-001
```

`DATASET_ROOT` 用于视频 SFT / LoRA；文本 CPT / DPO 可用独立的 `DATA_ROOT`，
或直接指定 `PT_SOURCE` / `DPO_SOURCE`。文本脚本未设置 `DATA_ROOT` 时会回退到
`DATASET_ROOT`，所以切换自 Bridge / LLaVA 或视频任务时要显式填写当前任务的数据路径。
例如团队已有数据目录可分别使用：

```bash
# 视频任务：目录内有 train.jsonl 和相对路径引用的视频。
export DATASET_ROOT=/mnt/his_test/datasets/NeXTVideo
# 文本 CPT / DPO：目录内有 raw/ 和 raw_hf2/。
export DATA_ROOT=/mnt/his_test/sam.chen/datasets/ms_swift_preference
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
所有脚本默认 `--logging_steps 1`，逐步记录 loss / grad_norm 和累计训练计时。

35B CPT 的基础环境短跑示例，使用前面设置的新输出目录：

```bash
SCRIPT=examples/ms_swift/run_qwen3_5_35b_continued_pretrain.sh
DRY_RUN=1 bash "$SCRIPT"
MAX_STEPS=1 MASTER_PORT=29673 bash "$SCRIPT" --logging_steps 1
```

9B 的四个脚本使用 ms-swift 官方 Trainer CLI，正常返回后的 MUSA/MCCL
清理由 adaptor 的入口补丁处理；普通 Python API 调用仍由调用方管理进程组。
默认设备为 `MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`，同一组设备上的任务应顺序运行。
启动前用 `mthreads-gmi` 确认设备空闲；并行审计使用独立 `MASTER_PORT` 和新 `RUN_DIR`。
冷启动可能在各 PP stage 顺序编译 FLA / MATE 前向和反向，数分钟无 step 输出不能单独判定
挂起；应同时核对调用栈、编译进度和 step。保留 TileLang 静态检查警告，不关闭检查来获得通过。
输出日志为 `$RUN_DIR/train.log`，checkpoint 位于 `$RUN_DIR/checkpoints/`；预留权重、
保存峰值和 CPU offload 所需空间。Trainer 保存 HF 格式，Megatron 默认保存 MCore 分片。
LoRA SFT 只保存 adapter：Trainer 写出 HF 格式 PEFT adapter（`adapter_model.safetensors` +
`adapter_config.json`）；Megatron 在 MCore checkpoint 目录内保存 adapter 的 `distcp` 分片，
不含底座权重（恢复训练需另备原模型目录；`merge_lora` 跟随 `--save_safetensors`，
脚本默认 false，不合并）。
35B CPT 脚本的 `SAVE_ONLY_MODEL=true` 默认不保存 optimizer / RNG；正式可恢复训练应显式
设置 `SAVE_ONLY_MODEL=false`，并另做恢复验收。CPT 默认冻结视觉编码器与 aligner，更新语言模型。
`MAX_LENGTH=4096` 是上限，默认 256 条文本切片不等于有效 4k 满负载验证。

| 常用变量 | 含义 |
|---|---|
| `MAX_STEPS` | 默认 `30`；设为 `-1` 按 epoch，正整数限制训练步数；Megatron 同时设置训练与学习率衰减步数 |
| `NUM_TRAIN_EPOCHS` | 默认 9B 文本 CPT/DPO 为 3，其余为 1；正的 `MAX_STEPS` 优先 |
| `MICRO_BATCH_SIZE` / `MAX_LENGTH` / `LEARNING_RATE` | 默认 `1` / `4096` / `1e-5`；LoRA SFT 学习率默认 `1e-4` |
| `TP` / `PP` / `GLOBAL_BATCH_SIZE` | Megatron 默认 `1` / `8` / `8`，脚本先检查 worker 与 batch 整除关系 |
| `OPTIMIZER_OFFLOAD_FRACTION` | Megatron 默认 `0.5`；VL 视频 SFT 为 `0.25`，VL DPO 为 `0.75`（50% 在本轮 80 GiB 卡上 OOM） |
| `REF_MODEL_DIR` / `BETA` / `RPO_ALPHA` | DPO 默认与 MODEL_DIR 相同 / `0.1` / `0.1` |
| `LORA_RANK` / `LORA_ALPHA` / `LORA_DROPOUT` | LoRA SFT 默认 `8` / `32` / `0.05`，只校验数值范围 |

16 个脚本均支持在命令末尾追加对应后端的 CLI 参数；并行和 batch 优先通过环境变量设置，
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


## 6. 30 步性能结果（2026-11-01—02 全参数/CPT/DPO；2026-11-10 LoRA）

12 个脚本均完成 30 步并退出 0（该轮尚无 LoRA SFT 脚本，LoRA 见下方 2026-11-10 轮次），
下表每项取一轮完整的逐步日志。
35B/9B 的 CPT、DPO 首轮日志间隔为 5，另以间隔 1 补测；其他重试见下方失败记录。
本轮使用上述脚本的最终默认训练配置，单机 8 × MTT S5000（每卡 80 GiB），
驱动 3.3.5-server、Torch 2.9.0.post1、Torch-MUSA 2.9.0.post1+f021653、
ms-swift 4.5.3、Transformers 5.16.1。adaptor 基线为 `140b7bc`，
本轮修改限于示例的步数、日志、VL DPO offload 比例和性能整理。所有任务顺序运行，BF16、最大长度 4096、
micro batch 1、全局 batch 8；9B 使用 ZeRO-3/梯度累积 1，其他模型 TP=1/PP=8。
SFT 使用完整 NeXTVideo 标注（34,132 条，视频预算按脚本默认），CPT/DPO 取 256 条文本。
DPO 的一个 sample 表示一对 chosen/rejected，不按两个样本计数。

吞吐窗口固定为第 11–30 步，不剔除窗口内的慢步或 JIT。Swift 的 `train_speed(s/it)`
为累计平均步时，先恢复 `T_i = i × train_speed_i`，再计算单步耗时 `T_i - T_(i-1)`。
唯一报告的吞吐指标为窗口吞吐 `160 / (T_30 - T_10)`，即第 11–30 步的总样本数除以总耗时。
计时包含训练循环中的数据处理、前反向、通信和优化器，不含训练结束后的 checkpoint 保存。
从原始 `logging.jsonl` 读取精度，避免使用终端舍入值或最终全程 summary。

峰值显存主列为整次脚本运行（含加载和保存）中 `mthreads-gmi` **8 卡最大的单卡已用显存**，
每次查询后间隔 2 秒，实际间隔还包含查询和写盘时间；采样可能漏掉短暂峰值。
Swift reserved 仅作补充：Megatron 为模型并行组最大 allocator reserved 峰值，
Trainer 日志仅代表记录 rank，不能代替全卡峰值。

| 模型 / 任务 | 第 11–30 步窗口 samples/sec | 单卡采样峰值 GiB | 状态 |
|---|---:|---:|---:|
| Qwen3.5-35B-A3B SFT | 0.2920 | 72.248 | 30 步、退出 0 |
| Qwen3.5-35B-A3B CPT | 0.4650 | 62.738 | 逐步日志补测 30 步、退出 0 |
| Qwen3.5-35B-A3B DPO | 0.3504 | 78.414 | 逐步日志补测 30 步、退出 0 |
| Qwen3.5-9B SFT | 2.7447 | 29.817 | 30 步、退出 0 |
| Qwen3.5-9B CPT | 2.8051 | 29.742 | 逐步日志补测 30 步、退出 0 |
| Qwen3.5-9B DPO | 1.6576 | 37.510 | 逐步日志补测 30 步、退出 0 |
| Qwen3.8-27B CPT | 0.7231 | 59.893 | 重试 30 步、退出 0 |
| Qwen3.8-27B DPO | 0.2284 | 73.290 | 30 步、退出 0 |
| Qwen3.8-27B SFT | 0.2328 | 66.081 | 30 步、退出 0 |
| Qwen3-VL-32B-Instruct CPT | 0.6501 | 61.552 | 30 步、退出 0 |
| Qwen3-VL-32B-Instruct DPO | 0.4226 | 71.693 | 30 步、退出 0 |
| Qwen3-VL-32B-Instruct SFT | 0.4451 | 75.105 | 30 步、退出 0 |

35B DPO 初次在第 12 步后报 MUSA unknown error（rank 7，退出 1）；
27B CPT 初次在首步阶段长时间停顿后被人工终止（退出 143；最终 JSONL 有第 1 步，原因未定位），二者随后重试退出 0。
VL DPO 首次完成第 1 步后在 rank 0 反向申请 1.45 GiB 时 OOM（退出 1）；
仅设置 `PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True` 的重试也在相同位置 OOM。
使用原分配配置、仅设 `OPTIMIZER_OFFLOAD_FRACTION=0.75` 后完成 30 步退出 0，
该脚本默认值现为 `0.75`。解析后的其他训练参数一致，两轮数据 SHA-256 相同；
此调整增加 CPU optimizer 工作比例，表中吞吐仅对应 75% offload，不作为相对 50% 的提速结论。
35B DPO 单卡采样峰值达到 78.414 GiB，接近每卡 80 GiB 容量；本轮数据不能外推为更大负载的显存保证。
每项仅报告一轮成功测量，未进行评估波动的重复基准或计算置信区间。所有记录的 loss/grad_norm 均有限，
但这不等于独立数值对照或长期稳定性验收；成功重试也不消除首次失败记录。

原始证据目录（本机路径）：`/mnt/his_test/sam.chen/runs/ms_swift_30step_20261101/`。
每项包含 `driver.log`、`train.log`、`gpu_mem.log`、配置、JSONL 和退出状态；
`environment.json` 记录包版本与 import 来源；`performance-summary.json` 保存全部 12 项原始精度
结果及对应路径，`final-audit.json` 保存退出码、步骤和原始日志/配置/脚本的 SHA-256。
结果目录为 `<模型键>_<sft|cpt|dpo>`；模型键为 `qwen3_5_35b`、`qwen3_5_9b`、
`qwen3_8_27b`、`qwen3_vl_32b`。35B/9B 的 CPT/DPO 取 `_logging1` 后缀，
27B CPT 取 `_retry1`，VL DPO 取 `_offload75`，其余无后缀。
部分已完成作业的临时权重分片已清理以释放空间，目录不作为可恢复 checkpoint 发布。
该目录此后已从本机移除，不再可访问（2026-11-10 确认）；数值仅保留在本节与本仓库交付记录中。

**LoRA SFT 轮次（2026-11-10）。** 4 个 LoRA 脚本以相同方法完成真机验收：单机 8 × MTT S5000（每卡 80 GiB），
驱动 3.3.5-server、Torch/Torch-MUSA 2.9.0.post1、ms-swift 4.5.3、Transformers 5.16.1。
数据、并行与训练口径与上表 SFT 行一致（完整 NeXTVideo 34,132 条、BF16、最大长度 4096、
micro batch 1、全局 batch 8；9B ZeRO-3/梯度累积 1，其余 TP=1/PP=8），tuner 换为 LoRA
（r=8/α=32/dropout 0.05，`all-linear` 仅语言模型线性层，ViT/aligner 冻结），学习率默认 `1e-4`；
adaptor 基线为 `1d94ecc`（4 个 LoRA 脚本为本轮未提交的新文件）。四项均通过 30 步并退出 0：

| 模型 / LoRA SFT | 第 11–30 步窗口 samples/sec | 单卡采样峰值 GiB | 可训练参数（按 rank 日志口径） | 状态 |
|---|---:|---:|---|---:|
| Qwen3.5-9B | 2.1766 | 22.655 | 21.639 M（0.229%） | 30 步、退出 0 |
| Qwen3-VL-32B-Instruct | 0.6226 | 19.307 | 每 stage 5.554–8.331 M（0.129–0.190%） | 30 步、退出 0 |
| Qwen3.5-35B-A3B | 0.2963 | 27.236 | 每 stage 58.669–58.694 M（1.124–1.377%） | 30 步、退出 0 |
| Qwen3.8-27B | 0.5669 | 25.729 | 每 stage 6.067 M（0.127–0.199%） | 30 步、退出 0 |

Megatron 各 rank 只看见本 stage 的参数分片，可训练参数为逐 rank 日志口径，非全模型汇总；
9B 数值为保存的 HF PEFT adapter 全部 LoRA 张量求和（与日志一致）。LoRA 与同模型全参数 SFT 的
吞吐/显存差异未做同条件对照分析，不作因果解读。

9B 首次尝试在数据准备完成后的 import 阶段退出 1：8 个 rank 同报
`ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.1`（`swift.cli.sft` 无条件导入
datasets→pyarrow）。该问题源于 2026-11-05 的外部环境变动：pyarrow 升至 26.0.1，而 numpy
被钉在 1.26.1（vllm 要求 `==1.26.1`，llamafactory 与 tilelang_musa 要求 `<2`，numpy 无法升级）。
分类为外部条件、非本轮回归；numpy 不能动，故将 pyarrow 降回 datasets 4.8.4 声明下限 `21.0.0`
（同时满足 mlflow/verl/pandas 等约束）后恢复，变更与验证记录在证据目录 `environment.json` 的
`environment_changes` 中；首轮现场保留为 `qwen3_5_9b_lora_fail1`。
vllm_musa 声明的 `pyarrow==20.0.0` 与 datasets 的 `>=21` 相互冲突属既有问题，本轮不处理。

LoRA 只保存 adapter：9B（Trainer）为 HF PEFT adapter；三个 Megatron 模型为 adapter-only
MCore `distcp` 分片（VL 115 MB、35B 1.1 GB、27B 95 MB，不含底座权重）。LoRA 轮次原始证据目录
（本机路径）：`/mnt/his_test/sam.chen/runs/ms_swift_lora_30step_20261110/`，结构与上轮相同
（`<模型键>_lora`、`environment.json`、`performance-summary.json`、`final-audit.json`）。

确认退出码为 0 后，可用以下命令复核完整逐步日志（脚本拒绝缺步、重复步和非有限 loss/梯度）：

```bash
python3 examples/ms_swift/summarize_performance.py \
  --logging "$RUN_DIR/checkpoints/logging.jsonl" \
  --memory "$RUN_DIR/gpu_mem.log" --global-batch-size 8
```

部分 Megatron 脚本在 `checkpoints/v0-日期时间/` 写入 JSONL，按实际日志路径替换。
