# 在 MUSA 上使用 LLaMA-Factory 0.9.5

[项目首页](../../README.md) · [首次训练](#1-首次训练单卡-lora-sft) · [选择其他任务](#2-选择模型和任务) · [验证边界](VALIDATION.md#2-验证两档-trl)

使用社区原版 LLaMA-Factory（LF）的 `llamafactory-cli` 和 YAML 即可。Training MUSA Adaptor（TMA）检测到 LF 后自动启用适配，无需修改上游源码，也无需运行仓库验收脚本。

## 1. 首次训练：单卡 LoRA SFT

下面用 Qwen2-1.5B-Instruct 和 LF 中文示例数据训练 3 步，第 2 步保存断点。在**同一个 Bash 会话**中操作，命令中的路径替换为本地绝对路径。任一步失败先排查，不要继续执行后续步骤。

### 选择安装环境

**A、B 二选一**，不要在同一环境里先后安装两套依赖。请激活独立的 Python 3.12 环境，保留镜像中匹配的厂商 PyTorch。LF 的发行包名是 `llamafactory`。

| 环境 | Transformers / TRL | 适用情况 |
| --- | --- | --- |
| A · TrainingSuite 3.0.0 | `5.16.1` / `0.29.1` | 保留预装训练栈，推荐用于此镜像 |
| B · 上游 pip 兼容 | `5.6.0` / `0.24.0` | 另建独立环境，按 LF 发行元数据解析依赖 |

**A · 先核对预装版本。** 主组合实测 MTT S5000、MUSA SDK 5.3.0、torch 和 torch-musa `2.13.0.post1+musa5.3.0`、Accelerate `1.11.0`、PEFT `0.18.1`。

若其他框架已安装 **PEFT `0.21.0`**，可保留它，配合 Transformers `5.16.1` 或 `5.17.0` 和 TRL `0.29.1`。这两组需要包含[本次适配](VALIDATION.md#peft-0210)的 TMA 构建。Transformers `5.18.0` 和 `5.19.0` 仍沿用 LF 原有的 PEFT 检查。

```bash
python -m pip show torch torch-musa transformers trl accelerate peft datasets
```

**A · 安装依赖。** 仅当 LF 的其他依赖已备齐，才用 `--no-deps` 安装 LF，避免降级镜像组件。不要全局关闭版本检查。

```bash
python -m pip install --no-deps 'llamafactory==0.9.5'
python -m pip install 'torchada==0.1.121'
```

**B · 安装依赖。** 已选 A 则跳过此段。

```bash
python -m pip install 'llamafactory==0.9.5' 'transformers==5.6.0' \
  'trl==0.24.0' 'torchada==0.1.121'
```

### 安装与自检

两种环境都需要包含 LF 适配的 TMA 构建。已安装对应构建可直接自检。若 [PyPI](https://pypi.org/project/training-musa-adaptor/) 发行版已包含所需适配，使用以下命令安装或升级。省略 `--upgrade` 时，pip 可能保留已安装的旧版本。

```bash
python -m pip install --upgrade training-musa-adaptor
```

**使用本地候选 wheel 时**，请先核对构建来源和依赖。同一版本号可能对应不同构建，pip 可能跳过安装。用以下命令替换旧构建并保留现有依赖，路径应只匹配一个 wheel。

```bash
python -m pip install --force-reinstall --no-deps /path/to/training_musa_adaptor-*.whl
```

**TE 导入递归的临时处理。** 如果使用 torchada `0.1.121` 和本地构建的 MUSA Transformer Engine `2.20.2` 时遇到导入递归，可在当前会话中执行 `export TORCHADA_TRANSFORMER_ENGINE_FA2=0`。其他环境无需预设此开关。

**安装后用新进程检查 LF 训练入口。** LF 在导入阶段检查版本，此时尚未解析训练设备参数。只有当前进程能看到并使用 MUSA 设备时，TMA 才会改写对应的版本要求。以下命令不启动训练。A 环境的 `pip check` 预期返回非零，请按下方说明判断。

```bash
unset USE_V1 FORCE_TORCHRUN NPROC_PER_NODE DISABLE_VERSION_CHECK
export MUSA_VISIBLE_DEVICES=0  # 换成分配给你的单张卡
export PYTHON_EXEC="$(python -c 'import sys; print(sys.executable)')"
command -v llamafactory-cli
llamafactory-cli version
python -c 'from llamafactory.train.tuner import run_exp'
training-musa-adaptor list --suite llamafactory
python -m pip check
```

- 确认 CLI 来自当前环境、LF 为 `0.9.5`，`list` 列出 LF 补丁。它只说明构建包含注册声明；另开终端运行 `report` 也看不到训练进程的实际状态。
- A 的主组合会报告 LF 要求 Transformers ≤ `5.6.0` 和 TRL ≤ `0.24.0`。使用 PEFT `0.20.0` 或 `0.21.0` 时还会报告 PEFT ≤ `0.18.1`。这是 LF 发行包声明的上限，`--no-deps` 只跳过安装时的依赖解析。TMA 仅适配运行期检查，`pip check` 仍会返回非零。B 应无冲突。其他异常请单独排查。

### 准备模型、数据和一张卡

准备含权重、模型配置和分词器的本地 Qwen2 基座，以及 [LF v0.9.5 示例数据](https://github.com/hiyouga/LlamaFactory/tree/v0.9.5/data)。这一步不需要安装 LF 源码副本。

**创建独立工作目录，检查输入与设备，不训练：**

```bash
export MODEL=/path/to/Qwen2-1.5B-Instruct
export DATA=/path/to/LlamaFactory/data
WORK=$(mktemp -d "$HOME/lf-musa.XXXXXXXX")
export WORK
python - <<'PY'
import os
from pathlib import Path
import torch

model, data = Path(os.environ['MODEL']), Path(os.environ['DATA'])
for path in (model / 'config.json', data / 'dataset_info.json', data / 'alpaca_zh_demo.json'):
    if not path.is_file():
        raise SystemExit(f'缺少输入文件：{path}')
if not hasattr(torch, "musa") or not torch.musa.is_available() or torch.musa.device_count() != 1:
    raise SystemExit('请检查 MUSA 环境和 MUSA_VISIBLE_DEVICES，应只看到一张卡')
print('设备：', torch.musa.get_device_name(0))
PY
```

### 写入配置并训练 3 步

**写入配置，不训练。** Bash 会把前面设置的路径展开到 YAML 中；手工编写 YAML 时请直接填入实际路径。

```bash
cat > "${WORK:?}/sft.yaml" <<YAML
model_name_or_path: "$MODEL"
template: qwen
stage: sft
do_train: true
finetuning_type: lora
lora_target: all
lora_rank: 8
dataset_dir: "$DATA"
dataset: alpaca_zh_demo
max_samples: 48
cutoff_len: 256
bf16: true
per_device_train_batch_size: 2
gradient_accumulation_steps: 1
learning_rate: 1.0e-5
max_steps: 3
logging_steps: 1
save_strategy: steps
save_steps: 2
report_to: none
output_dir: "$WORK/sft"
YAML
```

**启动训练，占用 1 张卡：**

```bash
printf '工作目录：%s\n' "$WORK"
llamafactory-cli train "$WORK/sft.yaml"
```

### 确认训练结果

1. 用训练日志和设备占用确认**当前任务**运行在 MUSA 上。
2. 打开 `$WORK/sft/trainer_state.json`，确认 `global_step` 为 `3`，`log_history` 中第 1、2、3 步的 `loss` 均为有限值。
3. 确认以下产物存在（默认安全序列化）：

```text
sft/
├── adapter_config.json       # 最终 LoRA 配置
├── adapter_model.safetensors # 最终增量权重，不含基座
├── checkpoint-2/             # 第 2 步的完整训练断点
└── trainer_state.json        # 步数和训练日志
```

要[继续训练](#从第-2-步恢复到第-5-步)，保留完整的 `checkpoint-2/`；要[聊天或导出](#聊天与合并导出)，使用基座和最终 adapter。三步短训只检查流程，不证明收敛。

## 2. 选择模型和任务

### 模型与模板

下表为文本短训使用的模板。生成器默认使用 Qwen2 一行，不会根据权重目录自动选择模板。切换模型时更换 `MODEL` 和配方目录。

| 模型 | v0 `template` | v1 CP `template` |
| --- | --- | --- |
| Qwen2-1.5B-Instruct | `qwen` | `qwen3_nothink` |
| Qwen3-8B | `qwen3_nothink` | `qwen3_nothink` |
| Llama3-8B | `llama3` | `chatml` |

### 任务入口

卡数指下文生成器提供的配方，不是所有可用卡数或所有组合的验证承诺。普通 v0 任务用 `llamafactory-cli train`；v1 上下文并行用 `llamafactory-cli sft`。

| 任务与示例 | 入口 / 卡数 | 必要设置或输入 |
| --- | --- | --- |
| [LoRA SFT](#启动-v0-任务) | v0 · 1、8 | BF16，`alpaca_zh_demo` |
| [DPO](#启动-v0-任务) | v0 · 1、8 | 成对偏好数据、sigmoid |
| [PPO](#ppo-的采样设置) | v0 · 1、8 | 本地奖励 LoRA；多卡还需 ZeRO-2 |
| [Neat Packing](#可选训练能力) | v0 · 1、8 | `neat_packing`、SDPA |
| [QLoRA](#可选训练能力) | v0 · 1、8 | bitsandbytes、NF4 |
| [TE FP8](#可选训练能力) | v0 · 1、8 | 显式 `fp8_backend: te` |
| [Ulysses CP](#启动-v1-上下文并行) | v1 · 2、8 | FSDP2、CP=2、MCCL、FA2 |

## 3. 进阶配方

### 生成独立配方

仅在使用仓库工具时，另备 TMA 源码、LF v0.9.5 源码和 PyYAML。以下命令从 **TMA 仓库根目录**执行，沿用第 1 节的 `MODEL` 和 `WORK`。使用无空格的绝对路径。

`LF_ROOT/data` 中需保留示例注册表、中文 SFT 和英文 DPO 数据，以及供 v1 转换的 `alpaca_en_demo.json`（至少 48 条）。

**仅生成文件，不启动训练。** `RUN_ROOT` 必须尚不存在；重跑请换新名称。

```bash
export LF_ROOT=/path/to/LlamaFactory
VENV=$(python -c 'import sys; print(sys.prefix)')
RUN_ROOT="$WORK/recipes-qwen2"
python scripts/llamafactory/generate_matrix.py \
  --lf-root "$LF_ROOT" --model "$MODEL" \
  --dataset-dir "$LF_ROOT/data" --run-root "$RUN_ROOT"
```

检查 `$RUN_ROOT/manifest.json`、`configs/` 和 `data/`。默认生成 SFT、DPO、Packing、QLoRA、FP8、CP 六种任务；**不会生成 RM 或 PPO 配方**。

训练后各任务结果分别写入 `outputs/`。生成的 v0 配方默认 `save_strategy: "no"`，与首次训练示例不同，没有中间断点。

### 启动 v0 任务

**启动 DPO 训练，占用 8 张卡。** 请先确认卡号已分配。改单卡时同时设置 `WORLD=1` 和 `CARDS=0`；切换任务时将 `TASK` 改成 `sft`、`packing`、`qlora` 或 `fp8`。

```bash
TASK=dpo
WORLD=8
CARDS=0,1,2,3,4,5,6,7
TEMPLATE=qwen
MUSA_VISIBLE_DEVICES="$CARDS" NPROC_PER_NODE="$WORLD" \
  llamafactory-cli train "$RUN_ROOT/configs/${TASK}_${WORLD}gpu.yaml" \
  template="$TEMPLATE"
```

本例写入 `$RUN_ROOT/outputs/dpo_8gpu`。CLI 覆盖不会改写 YAML，复现时需保留覆盖参数。更换模型后按[模板表](#模型与模板)设置 `TEMPLATE`。

**DPO（TRL 0.29.1）**：使用有明确列信息的非流式文本偏好数据。默认配方为 `dpo_en_demo`、sigmoid、β = 0.1。

- 继续训练一个已有普通 LoRA 且不指定 `ref_model` 时，需要额外的冻结基座显存。TRL 0.29.1 的裸基座隐式参考要求已有 LoRA 未启用 `layer_replication`，`bias: none`，且 `init_lora_weights` 为布尔值或 `gaussian`。未转换的 PiSSA、OLoRA 等可能改变基座，请显式指定符合预期的 `ref_model` 或先转换为普通 LoRA。已有量化 adapter 或多 adapter 也请指定参考模型；量化 DPO 不与 DeepSpeed/FSDP 分片训练组合。
- TRL 0.29.1 DPO 续训已有 LoRA 且需要独立加载裸基座作为隐式参考时，模板处理后的 tokenizer 长度不能超过原始基座的 `vocab_size`，无论 `resize_vocab` 是真是假。请先扩表并保存匹配的基座和 tokenizer；只把未扩表的原路径填入 `ref_model` 不能解决问题。容量足够时不因开启 `resize_vocab` 被拒绝。
- 同一次训练如需恢复根目录 `default` 和 `ref/`，须保留完整非分片断点及优化器状态。此布局不支持 DeepSpeed/FSDP 分片续训。
- 低精度 logits（包括普通 BF16 基座）在计算概率前转为 FP32，会增加峰值显存。不支持 TRL 的 `use_liger_kernel: true` 融合损失。详见[偏好训练专项判据](VALIDATION.md#4-专项正确性判据)。

### PPO 的采样设置

**先准备奖励模型。** 下面以 Qwen2 和已有的 LF 奖励 LoRA 为例。使用非流式、未拼接的文本提示；PAD 和 EOS 必须已定义且不同。奖励目录必须同时包含：

- 配置 `adapter_config.json`；
- 权重 `adapter_model.safetensors` 或 `adapter_model.bin`，二选一；
- 价值头 `value_head.safetensors`。

**仅生成文件。** 按[配方准备说明](#生成独立配方)设置 `LF_ROOT`、`MODEL` 和 `WORK`，使用新目录。`--reward-model` 会额外生成 RM 和 PPO 配方，不会训练 RM，也不会自动把新 RM 接给 PPO。

```bash
RM=/path/to/reward_adapter
PPO_ROOT="$WORK/recipes-ppo"
python scripts/llamafactory/generate_matrix.py \
  --lf-root "$LF_ROOT" --model "$MODEL" --dataset-dir "$LF_ROOT/data" \
  --reward-model "$RM" --run-root "$PPO_ROOT"
```

**启动 PPO 训练，占用第 1 节设置的 1 张卡：**

```bash
llamafactory-cli train "$PPO_ROOT/configs/ppo_1gpu.yaml"
```

**手写 YAML 时**，在模型、模板、训练数据和输出目录之外，按下列设置配置 PPO。以下是关键字段，不是完整配方；替换奖励模型路径。

```yaml
stage: ppo
do_train: true
finetuning_type: lora
reward_model: /path/to/reward_adapter
reward_model_type: lora
do_sample: true
num_beams: 1
top_k: 0
top_p: 1.0
repetition_penalty: 1.0
max_new_tokens: 16
ppo_buffer_size: 1
ppo_epochs: 2
disable_gradient_checkpointing: true
gradient_checkpointing: false
save_strategy: "no"
```

- 两档 TRL 都要显式设 `top_k: 0`、`top_p: 1.0`。LF 默认 `50` 和 `0.7` 会被拒绝。训练禁用重复惩罚，使用固定 KL 系数 `0.05`，不要显式设置 `ppo_target`（包括 `6.0`）。请使用 LF 解析入口。CLI 缩写、自动加载的同名 `.args` 中显式指定也会被拒绝，禁用 warmup 转换不影响判断。
- 训练保留主 EOS 或 tokenizer 额外停止符中的第一个，后续位置不参与策略更新。单 beam 采样不会继承基座的 `min_p` 过滤；不支持的生成处理器和 Liger 设置会被拒绝。
- 训练不接受继承的时间限制 `max_time`、非中性 `encoder_repetition_penalty` / `encoder_no_repeat_ngram_size`、非零函数式 attention dropout 或 FP8。评分回调仍使用策略原始 EOS，不受训练停止集合覆盖。
- 使用已有策略 LoRA 且未指定 `ref_model` 时，活动 adapter 必须未启用 `layer_replication`、可确认 `bias: none`，且 `init_lora_weights` 为布尔值或 `gaussian`；特殊初始化请先转换为普通 LoRA 或显式指定参考模型。若 tokenizer 超出原始 embedding 容量，先离线扩表并保存各角色一致的基座；训练时不分别随机初始化新行。
- 非 DeepSpeed 的训练生成复用 Accelerator 实际启用的 AMP 上下文，包括 FP32 基座搭配 BF16 AMP；评分回调不受此上下文影响。
- 普通单卡 PPO 不要求 ZeRO-2。要生成八卡 PPO，在生成命令中另传 `--deepspeed-z2 "$LF_ROOT/examples/deepspeed/ds_z2_config.json"`，换新目录，按 v0 八卡方式启动 `ppo_8gpu.yaml`。
- 本例在 `$PPO_ROOT/outputs/ppo_1gpu` 保存策略，在其 `critic/` 子目录保存价值模型。**只支持训练结束时导出，不支持 `resume_from_checkpoint`、评估或预测。**

### 可选训练能力

沿用[启动 v0 任务](#启动-v0-任务)的命令，按下表选 `TASK`。厂商扩展须匹配当前 torch ABI，TMA 不代装。

| `TASK` | 配方设置 | 使用前确认 |
| --- | --- | --- |
| `packing` | `packing: true`、`neat_packing: true`、`flash_attn: sdpa` | 短样本能装入同一行；单段不证明拼接生效 |
| `qlora` | `quantization_bit: 4`、`quantization_method: bnb`、`quantization_type: nf4` | 实测 bitsandbytes `0.50.2`、torchada `0.1.121` |
| `fp8` | `fp8: true`、`fp8_backend: te` | 需匹配的 Transformer Engine，实测 `2.0.0+85fd462e` |

显式 TE 训练保留 DDP 等其他 handler；若已有 TE 配方，要求唯一且格式、历史长度、算法为 `HYBRID / 16 / max`。TE FP8 仅接入 v0 显式选择 TE 的非 DeepSpeed SFT/PT（单卡或 DDP）；Accelerate 1.11.0 的 DeepSpeed 路径不能保证传递 LF 配方，因此拒绝此组合。`auto` 不强制改为 TE，DPO/PPO 不接受 FP8。检查实际计算请看[验证入口](VALIDATION.md#1-按任务判断是否通过)。

### 启动 v1 上下文并行

**启动 CP 训练，占用 2 张卡。** 需要 MCCL 和厂商原生 MUSA FA2。Qwen2 和 Qwen3 使用默认 v1 模板。八卡时改为 `--world-size 8 --devices 0,1,2,3,4,5,6,7`，CP 仍为 2，数据并行度由 1 变为 4。

```bash
bash scripts/llamafactory/run_case.sh \
  --env "$VENV" --run-root "$RUN_ROOT" \
  --case cp --world-size 2 --devices 0,1
```

`--env` 指向环境根目录，不是 `bin/`。运行器在子进程内设置 `USE_V1=1`，离线运行 `sft`，拒绝已有输出目录，不接受 `template=...` 覆盖。v1 配方使用 `model` 和 `train_dataset`，不要照搬 v0 字段。

**Llama3 八卡 CP：仅复制并修改配方。** 先用 Llama3 权重和新的 `RUN_ROOT` 重新生成配置，再更换模板和输出目录。

```bash
python - "$RUN_ROOT" <<'PY'
from pathlib import Path
import sys, yaml
root = Path(sys.argv[1])
cfg = yaml.safe_load((root / 'configs/cp_8gpu.yaml').read_text())
cfg['template'] = 'chatml'
cfg['output_dir'] = str(root / 'outputs/llama3_cp_8gpu')
with (root / 'configs/llama3_cp_8gpu.yaml').open('x') as out:
    yaml.safe_dump(cfg, out)
PY
```

**启动 Llama3 CP 训练，占用 8 张卡：**

```bash
USE_V1=1 MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NPROC_PER_NODE=8 \
  llamafactory-cli sft "$RUN_ROOT/configs/llama3_cp_8gpu.yaml"
```

## 4. 自定义数据与使用训练结果

以下命令回到第 1 节的**单卡 Qwen2 示例**。确认 `MODEL` 指向原基座，`WORK` 为原工作目录，不在当前 shell 全局设置 `USE_V1`。每个示例使用新的输出目录。

### 换成自己的数据

在独立数据目录中创建以下两个文件，不覆盖上游注册表。`train.json` 存放样本数组，实际训练前请补足样本。DPO 需要成对偏好数据，不能直接复用这条 SFT 样本。

```json
[
  {"instruction": "把下面的词翻译成英文", "input": "春天", "output": "spring"}
]
```

`dataset_info.json` 将 LF 数据集名 `my_sft` 映射到样本文件和各列：

```json
{
  "my_sft": {
    "file_name": "train.json",
    "columns": {"prompt": "instruction", "query": "input", "response": "output"}
  }
}
```

**用新数据启动训练，占用 1 张卡。** 结果写到 `$WORK/custom-sft`，不覆盖首次训练。

```bash
llamafactory-cli train "$WORK/sft.yaml" \
  dataset_dir=/path/to/my-data dataset=my_sft \
  output_dir="$WORK/custom-sft"
```

### 从第 2 步恢复到第 5 步

**继续同一次训练，占用 1 张卡。** `max_steps` 指总步数，不是额外步数。

```bash
llamafactory-cli train "$WORK/sft.yaml" \
  resume_from_checkpoint="$WORK/sft/checkpoint-2" \
  max_steps=5 output_dir="$WORK/resumed"
```

检查 `$WORK/resumed/trainer_state.json` 的 `global_step` 为 `5`。此例不适用于 v1 分片断点。只想加载已有 LoRA 时，用 `adapter_name_or_path` 指向最终 adapter，不恢复优化器、调度器或步数。

### 评估与生成预测

**安装中文指标依赖。** 此示例使用 B 环境；切换解释器后请重新核对 `MODEL`、`WORK` 和 `PYTHON_EXEC`。

```bash
python -m pip install 'jieba==0.42.1' 'nltk==3.9.1' 'rouge-chinese==1.0.3'
```

**运行预测，占用 1 张卡。** v0 通过 `train` 入口执行，不是 `llamafactory-cli eval`。此处复用示例数据只检查流程，正式评估请换独立验证集。

```bash
llamafactory-cli train "$WORK/sft.yaml" \
  do_train=false do_eval=true do_predict=true predict_with_generate=true \
  adapter_name_or_path="$WORK/sft" eval_dataset=alpaca_zh_demo \
  max_samples=3 max_new_tokens=32 per_device_eval_batch_size=1 \
  output_dir="$WORK/predict"
```

查看 `$WORK/predict/generated_predictions.jsonl` 中的输入、预测和标签。保存生成文本需要 `predict_with_generate=true`。

### 聊天与合并导出

**交互推理，占用 1 张卡。** 加载基座和最终 adapter，进入对话提示后输入问题。退出聊天后再导出。

```bash
llamafactory-cli chat --model_name_or_path "$MODEL" \
  --adapter_name_or_path "$WORK/sft" --template qwen --finetuning_type lora
```

**在 CPU 上合并并写入新目录。** 使用非量化基座，不在同一次操作中合并与量化。

```bash
llamafactory-cli export --model_name_or_path "$MODEL" \
  --adapter_name_or_path "$WORK/sft" --template qwen --finetuning_type lora \
  --export_dir "$WORK/merged" --export_device cpu
```

`$WORK/merged` 是可独立加载的合并模型，不要再次叠加原 adapter。请保留原始权重；BF16 合并前后 logits 可能有差异。

## 5. 常见问题

### 安装或启动失败

| 现象 | 先检查什么 |
| --- | --- |
| 版本冲突或找不到 LF 补丁 | 核对[安装与自检](#安装与自检)。从 0.9.3 迁移请用独立环境，不再加载旧 profile 的 `env.sh`、`train.sh`，不注入 `PYTHONPATH` 或强制升级 TRL。 |
| 多卡 worker 找不到 LF | 检查 `command -v torchrun`，激活正确环境后重新设置 `PYTHON_EXEC`。 |
| 找不到配方或输出目录已存在 | 检查任务、卡数和生成条件。使用新目录，不删除旧断点。 |
| PPO 启动报错或响应不足 | 核对[奖励模型与配置](#ppo-的采样设置)。每个 rank 的完整 rollout 中每条响应非空，合计至少两个有效 token；可增加本地 batch 或累积步数。 |
| 等长 GQA 报后端错误 | 使用匹配 torch ABI 的厂商 FA2，Qwen2 BF16、head dim 128 实测 `2.8.3.post4` 原生路径。旧 `2.6.3+musa5.3.0` 的 dense GQA 在此栈会失败，LF 不再兜底。 |
| NF4 重载失败或 FP8 未生效 | 检查 torchada 和 TE 的 ABI。torchada `0.1.117`、`0.1.120` 有导入顺序风险，正式版 `0.1.121` 已含 [NF4 派发修复](https://github.com/MooreThreads/torchada/pull/168)。 |

### 分布式训练

- 普通 LF 入口无需强设 `DS_ACCELERATOR`。原配方使用社区 DeepSpeed `0.19.9`，另在 [PEFT 0.21.0 的两组环境](VALIDATION.md#peft-0210)验证了社区 DeepSpeed `0.20.3`。请按对应组合选择版本。
- **ZeRO-3 首步后超时**：社区 `0.19.9` 在 S5000 双卡 Qwen2-1.5B 已用默认预取完成 SFT、DPO 和 SFT 续训。仅排查旧厂商栈时对照 `stage3_prefetch_bucket_size: 0`，不要无条件关闭预取。
- **FSDP2 + SDPA + dropout 出现 `SIGFPE`**：保留日志，用相同数据和 dropout 做 eager 对照。eager 通过不代表 SDPA 已修复。

[回到首次训练](#1-首次训练单卡-lora-sft) · [开发验证与支持边界](VALIDATION.md) · [适配器配置](../../docs/configuration.md)
