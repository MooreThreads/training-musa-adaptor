# LLaMA-Factory 0.9.5 验证指南

训练命令成功、指定计算生效、新进程能重载、断点续训等价，是四种不同的结论。先按任务选证据，再按对应命令采集。日常训练请看[使用指南](README.md)。

[版本组合](#2-验证两档-trl) · [复现命令](#3-采集和检查回执) · [专项判据](#4-专项正确性判据) · [实测范围](#5-实测范围和限制) · [维护者检查](#6-维护者检查)

## 1. 按任务判断是否通过

| 任务 | 验证入口 | 通过条件 | 不能单独作为证明 |
| --- | --- | --- | --- |
| SFT | [单卡计算审计](#单卡-sft) | 各 rank 微批损失有限、参数有更新，独立重载成功 | 进程退出码为 0 |
| DPO | [偏好矩阵](#偏好训练矩阵) | 成对样本、步数和指标完整，策略可重载；[续训另验](#dpo训练评估和恢复) | `global_step` 恢复不等于策略恢复 |
| PPO | [偏好矩阵](#偏好训练矩阵) | 策略、critic 有更新，奖励与参考冻结；[概率与停止另验](#ppo概率与停止) | 仅凭最终 loss 推断分布一致 |
| Packing | [真实批次与隔离对照](#packing-和-cp2-对照) | 至少一个 rank 实际输入多段，后段不受前段扰动影响 | 仅配 `neat_packing` 或只有 padding |
| NF4 | [计算审计及重载](#单卡-sft) | 查实际量化状态、前向和重载的 NF4 层 | 配置写了 4-bit |
| FP8 | [八卡 FP8](#八卡-fp8) | 每个 rank 都有 TE FP8 生效期间的前向 | 仅存在 TE 模块 |
| CP2 | [双卡数值对照](#packing-和-cp2-对照) | MCCL 双卡与未切分参考的 logits、loss、梯度对照通过 | 只看 `cp_size=2` 或启动成功 |

计算审计只接受 v0 `stage: sft` 或 `stage: pt`，并通过 LF 的 `run_exp` **实际训练**。下文计算审计后的重载示例针对 SFT adapter，不能直接套用到 PT 或 v1 CP。核对输出时可直接查[回执字段与失败判据](#按文件检查回执)。

## 2. 验证两档 TRL

| 组合 | Transformers / TRL | 验证范围 |
| --- | --- | --- |
| TrainingSuite 3.0.0 主组合 | `5.16.1` / `0.29.1` | 指定预装栈；偏好训练、精度和恢复等专项 |
| 其他已测发行版 | `5.17.0`、`5.18.0`、`5.19.0` / `0.29.1` | 分版本 DPO 恢复；七项短训见历史记录 |
| 上游 pip 兼容 | `5.6.0` / `0.24.0` | LF 发行依赖范围内的组合；另验 PPO 对照 |
| 专项交叉对照 | `5.16.1` / `0.24.0` | 仅作 DPO 损失与梯度对照 |

五个 Transformers 版本不是连续支持区间，也不代表每个版本都完成同样的验收。`5.16.0`、`5.20.0` 是版本拒绝边界，不计为正向验证。各组合使用独立环境；主组合高于 LF 发行元数据上限，按[安装说明](README.md#选择安装环境)准备，不要全局关闭版本检查。

### PEFT 0.21.0

社区 LF `0.9.5` 的发行元数据要求 PEFT ≤ `0.18.1`，而 [训练入口的版本检查](https://github.com/hiyouga/LlamaFactory/blob/7af909522a951e3ad9f022ea6f88b6755257eaa5/src/llamafactory/extras/misc.py#L95-L101)要求 `peft>=0.18.0,<=0.20.0`。按[安装说明](README.md#选择安装环境)使用 `--no-deps` 后，原入口仍会拒绝 `0.21.0`。TMA 仅在下表最后一行的组合上将这一条运行期要求替换为 `peft==0.21.0`。LF、Transformers 和 TRL 按公开版本匹配。PEFT 版本字符串必须恰为 `0.21.0`，带 `+local`、预发布或后发布后缀的构建沿用 LF 原检查。保持 `DISABLE_VERSION_CHECK` 未设置。

LF 导入训练入口时会执行 `check_dependencies()`。TMA 在检查对应要求时通过 `torch.musa.is_available()` 判断当前进程是否有可见且可用的 MUSA 设备。即使随后指定 CPU 训练，导入阶段也可能已经改写了版本要求。

2026-12-23 在 S5000 上使用 Qwen2-1.5B-Instruct、torch / torch-musa `2.13.0.post1+musa5.3.0`、Accelerate `1.11.0`、torchada `0.1.121`、本地构建的 MUSA TE `2.20.2` 及社区 DeepSpeed `0.20.3`。设置 `TORCHADA_TRANSFORMER_ENGINE_FA2=0` 规避导入递归。六组都通过 LF 入口导入、单卡 BF16 LoRA SFT 3 步及新进程重载。

| Transformers | TRL | PEFT | 本轮额外验证 |
| --- | --- | --- | --- |
| `5.6.0` | `0.24.0` | `0.18.1` | `pip check` 通过 |
| `5.16.1` | `0.29.1` | `0.18.1`、`0.20.0` | 保留 LF 的 PEFT 检查 |
| `5.17.0` | `0.29.1` | `0.20.0` | 与 Megatron-Bridge 双向导入 |
| `5.16.1`、`5.17.0` | `0.29.1` | `0.21.0` | 下列单卡及双卡验证 |

- 单卡通过 NF4 QLoRA、Neat Packing、DPO、RM、PPO 短训及重载。两组双卡 v1 Ulysses CP2 均完成训练和重载，另用小型 Qwen3 各通过 4 组 logits、loss 和梯度对照。
- 使用 LF 的 `ds_z2_config.json` 和 `ds_z3_config.json`，保留 ZeRO-3 默认预取。每组双卡各跑 7 项，覆盖 ZeRO-2 和 ZeRO-3 的 LoRA SFT、DPO、SFT 续训，以及 ZeRO-2 PPO。两个 rank 均实际使用 DeepSpeedEngine、MUSA 和 MCCL。各任务均能重载并前向。这里的 DPO 从头训练，未验证分片续训。
- 单卡和双卡 SFT 均从第 2 步断点在新进程续训到第 3 步。首次更新前，单卡 adapter、双卡各分片的 FP32 主权重、优化器和随机数状态与断点一致。在上述训练矩阵中，续训一步后与连续训练的 loss 绝对差最大为 `3.58e-7`。按 Transformers `5.16.1`、`5.17.0` 的顺序，ZeRO-2 保存的 adapter 相对 L2 差异为 `2.80e-5` 和 `0`，ZeRO-3 均约为 `4.93e-6`。另用原生 CLI 重跑 ZeRO-3，从同一断点恢复后的 loss 绝对差最大为 `4.77e-7`。独立从头训练的对照也有波动，末步 loss 绝对差最大为 `1.20e-3`。本轮确认可恢复训练，未证明逐位可复现。
- 在两组 `5.17.0` 环境中验证了 Megatron-Bridge `0.7.1` / Core `0.20.1` 和 LF 的两个导入顺序。未覆盖 Bridge 训练、普通 pip 联合解析、TE 默认导入或此组合下的 FP8。

## 3. 采集和检查回执

### 准备独立验证目录

从 **TMA 仓库根目录**开始，在同一 Bash 会话中操作。激活已安装 LF、PyYAML 和 TMA 的环境，准备本地 Qwen2-1.5B-Instruct、LF v0.9.5 源码及完整示例数据。只使用已分配的卡号。切换版本或重新验收时，新开会话并使用新目录。

**准备待验 wheel。** `WHEEL_DIR` 只放一个与当前非 editable 安装一致的 TMA wheel。
若本次验证的是 [PyPI 发行版](https://pypi.org/project/training-musa-adaptor/)，可按当前安装版本下载到新目录。
验证自建版本时应直接使用对应的构建产物。

```bash
WHEEL_DIR=$(mktemp -d "$HOME/lf-wheel.XXXXXXXX")
TMA_VERSION=$(python -c 'from importlib.metadata import version; print(version("training-musa-adaptor"))')
python -m pip download --only-binary=:all: --no-deps --dest "$WHEEL_DIR" "training-musa-adaptor==$TMA_VERSION"
```

**检查输入并创建工作目录，不训练。** 自建版本请先设置 `WHEEL_DIR`。审计器校验发行清单、实际文件及 wheel 内容。
版本号相同不足以证明文件一致，还需[比对 wheel 与源码](../../CONTRIBUTING.md#构建-wheel-与发布验收)。

```bash
unset USE_V1 FORCE_TORCHRUN NPROC_PER_NODE DISABLE_VERSION_CHECK
TOOLS=scripts/llamafactory
MODEL=/path/to/Qwen2-1.5B-Instruct
LF_ROOT=/path/to/LlamaFactory
: "${WHEEL_DIR:?请指定包含待验 wheel 的目录}"
DATA="$LF_ROOT/data"
Z2="$LF_ROOT/examples/deepspeed/ds_z2_config.json"
CARD=0
WORK=$(mktemp -d "$HOME/lf-check.XXXXXXXX")
RUN_ROOT="${WORK:?}/recipes"
TF=$(python -c 'from importlib.metadata import version; print(version("transformers"))')
TRL=$(python -c 'from importlib.metadata import version; print(version("trl"))')
WHEEL=$(python - "$WHEEL_DIR" <<'PY'
from pathlib import Path
import sys
wheels = list(Path(sys.argv[1]).glob('training_musa_adaptor-*.whl'))
if len(wheels) != 1:
    raise SystemExit('请只保留一个待验的 TMA wheel')
print(wheels[0].resolve())
PY
)
python - "$MODEL" "$DATA" "$WHEEL" <<'PY'
from pathlib import Path
import sys
model, data, wheel = map(Path, sys.argv[1:])
for path in (model / 'config.json', wheel, data / 'dataset_info.json',
             data / 'alpaca_zh_demo.json', data / 'alpaca_en_demo.json', data / 'dpo_en_demo.json'):
    if not path.is_file():
        raise SystemExit(f'缺少输入文件：{path}')
PY
```

检查报错时先修正输入，不继续训练。

**仅生成配方，不占卡。** 生成器创建 `RUN_ROOT`，不要提前创建该目录。只运行偏好矩阵时跳过此命令。

```bash
python "$TOOLS/generate_matrix.py" \
  --lf-root "$LF_ROOT" --model "$MODEL" \
  --dataset-dir "$DATA" --run-root "$RUN_ROOT"
```

### 单卡 SFT

**训练并记录，占用 1 张卡。** 使用新配方的输出目录，不要先用普通 CLI 跑同一个配置。审计从新进程进入 LF，避免提前导入 Transformers 回调缓存错误的设备状态。

```bash
TASK=sft
CFG="$RUN_ROOT/configs/${TASK}_1gpu.yaml"
AUDIT="$WORK/$TASK-audit"
MUSA_VISIBLE_DEVICES="$CARD" python -I "$TOOLS/compute_audit.py" run \
  --wheel "$WHEEL" --config "$CFG" --label "$TASK" --evidence "$AUDIT"
```

**只聚合回执，不训练：**

```bash
python -I "$TOOLS/compute_audit.py" aggregate \
  --evidence "$AUDIT" --output "$WORK/$TASK-proof.json"
```

**新进程重载，占用 1 张卡，不训练：**

```bash
MUSA_VISIBLE_DEVICES="$CARD" python -I "$TOOLS/forward_check.py" \
  --yaml "$CFG" --case sft_1gpu --evidence "$WORK/$TASK-forward"
```

默认查看 `$WORK/sft-proof.json` 和 `$WORK/sft-forward/sft_1gpu_forward.json`。检查 NF4 或 Packing 时，把 `TASK` 改为 `qlora` 或 `packing`，重新执行以上三步。这两个配方的 `stage` 仍是 `sft`，所以重载标签不变，回执按任务分目录保存。相同任务重跑请用新目录。

### 八卡 FP8

仅验证非 DeepSpeed 的 TE FP8。除有效调用次数外，首次有效前向应核对真实配方 `HYBRID / 16 / max`；仅 `fp8_enabled` 不算配方证据。已有一致配方不重复追加；重复或冲突的 TE handler 应在前向前拒绝。TE FP8 + DeepSpeed 在当前组合下明确拒绝。

**训练并记录，占用 8 张卡。** 使用显式 TE 配方，检查 8 张卡均已分配。此处的八卡命令是复现示例，不代表每个版本均做过八卡复验。

```bash
CFG="$RUN_ROOT/configs/fp8_8gpu.yaml"
AUDIT="$WORK/fp8-audit"
MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  python -I -m torch.distributed.run --standalone --nproc_per_node=8 \
  "$TOOLS/compute_audit.py" run --wheel "$WHEEL" --config "$CFG" \
  --label fp8 --evidence "$AUDIT"
```

**只聚合回执，不训练：**

```bash
python -I "$TOOLS/compute_audit.py" aggregate \
  --evidence "$AUDIT" --output "$WORK/fp8-proof.json"
```

**新进程重载，占用 1 张卡，不训练：**

```bash
MUSA_VISIBLE_DEVICES="$CARD" python -I "$TOOLS/forward_check.py" \
  --yaml "$CFG" --case sft_qwen2_fp8 --evidence "$WORK/fp8-forward"
```

分别查看 `$WORK/fp8-proof.json` 和 `$WORK/fp8-forward/sft_qwen2_fp8_forward.json`。重载检查已保存的 SFT adapter；FP8 是否在训练中实际启用，要看各 rank 的训练回执。

### 偏好训练矩阵

[偏好矩阵](../../scripts/llamafactory/preferences_matrix.py)默认先训练 RM，再执行 DPO、PPO、SFT。它不是只写 YAML 的配方生成器。**该脚本即使只跑单卡，也会读取 DeepSpeed 包版本并要求传 `--deepspeed-z2`**。这是工具要求，不是普通单卡 PPO 的要求。实测社区 DeepSpeed `0.19.9`。

**检查前提，不训练。** 缺少 DeepSpeed 或 ZeRO-2 配置时，先补齐再运行矩阵。

```bash
python - "$Z2" <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys
print('DeepSpeed:', version('deepspeed'))
if not Path(sys.argv[1]).is_file():
    raise SystemExit(f'缺少 ZeRO-2 配置：{sys.argv[1]}')
PY
```

**单卡训练与独立重载，占用 1 张卡。** 使用尚不存在的 `PREF` 目录。默认 RM 5 步，DPO、PPO、SFT 各 3 步。

```bash
PREF="$WORK/pref-$TF-$TRL-single"
python -I "$TOOLS/preferences_matrix.py" \
  --single-only --devices "$CARD" --model "$MODEL" \
  --dataset-dir "$DATA" --wheel "$WHEEL" --deepspeed-z2 "$Z2" \
  --run-root "$PREF"
```

**可选：训练与重载，最多占用 2 张卡。** 不传 `--single-only` 时，矩阵会在单卡任务之外再运行双卡 DPO（DDP）和 PPO（ZeRO-2），并非只跑双卡。DPO 的 ZeRO 验证须另用 LF 原生配方显式指定 `deepspeed`。

```bash
PREF2="$WORK/pref-$TF-$TRL-dual"
python -I "$TOOLS/preferences_matrix.py" \
  --devices 0,1 --model "$MODEL" --dataset-dir "$DATA" \
  --wheel "$WHEEL" --deepspeed-z2 "$Z2" --run-root "$PREF2"
```

**可选：只复验 PPO，占用 1 张卡。** 使用上面已完成的单卡 RM，或改为已有的[奖励 LoRA 目录](README.md#ppo-的采样设置)。

```bash
python -I "$TOOLS/preferences_matrix.py" \
  --single-only --devices "$CARD" --cases ppo --reward-model "$PREF/rm-1/model" \
  --model "$MODEL" --dataset-dir "$DATA" --wheel "$WHEEL" \
  --deepspeed-z2 "$Z2" --run-root "$WORK/ppo-$TF-$TRL-only"
```

打开各自运行根目录的 `receipt.json`，在 `<stage>-<卡数>/` 下查看 `train.log` 和 `reload/`。多卡 DPO 在 `dpo-<卡数>/workers/rank<N>.json` 保存每个实际进程的完成证据。核对 `requested_world`、`observed_world`、`observed_ranks`、同一次运行 ID、配置摘要及可见卡到逻辑设备的映射；缺少任一 rank 不算通过。

默认单卡应有 4 个任务，双卡扩展共 6 个，定向 PPO 仅 1 个。矩阵不包含 DPO 纯评估、断点等价或 PPO 概率比测试。

### 按文件检查回执

| 打开哪份文件 | 查看字段 | 什么算失败 |
| --- | --- | --- |
| 单 rank：`<label>.rank<N>.json` | `events`、`expected_steps`、`raw_losses` | 步序不完整，微批 loss 非有限、缺失或不来自 MUSA |
| 聚合：`<任务>-proof.json` | `world_size`、`all_finite`、`parameter_update_ranks` | rank 缺失或重复、参数检查失败，或任一 rank 未观测到更新 |
| 聚合：Packing | `packed_ranks`、`packed_rank_count` | 开启 neat packing 但没有 rank 命中真实多段输入 |
| 聚合：FP8 | `ranks[i].module_audit.fp8.active_forward_calls` | 任一 rank 没有有效 TE FP8 前向，或计数异常 |
| 聚合：NF4 | `ranks[i].module_audit.quantization` | 量化状态、类型、设备或实际计算不符合要求 |
| 独立重载：`<case>_forward.json` | `pass`、`device`、任务对应权重记录 | `pass` 不为 `true`、设备不是 `musa:0` 或预期权重证据缺失 |
| 偏好矩阵：`receipt.json` | `versions`、`wheel_sha256`、`cases[]` 的 `stage`、`world`、`steps`、`pass` | 版本或摘要不符、任务不全、步数不对、任一任务未通过 |

**计算审计的范围**（[schema 2](../../scripts/llamafactory/compute_audit.py)）：

- 比对 `wheel_sha256` 和 `config_sha256`。`raw_losses` 记录 HF 日志过滤前的损失，非标准 JSON 浮点值不作为成功证据。
- `all_finite` 只汇总训练开始与结束的可训练参数有限性，**不证明所有参数在每一时刻均有限**。更新摘要每个张量最多采样前 4096 个元素，不证明每个元素都更新。

**独立重载的范围**（[重载脚本](../../scripts/llamafactory/forward_check.py)）：`musa:0` 是子进程的逻辑卡号。

- SFT 检查 `policy.nonzero_saved_lora_B`；固定输入的 BF16 logits 差可能因舍入为零。NF4 还看 `nf4_reloaded_layers`。
- 偏好矩阵的 PPO 重载必须在 `runtime_to_saved_weight_witnesses` 中包含 `policy_lora`、`critic_lora`、`critic_head`。

### Packing 和 CP2 对照

**Packing 隔离检查，占用 1 张卡，不训练。** 先按[单卡审计](#单卡-sft)运行 `TASK=packing`，确认真实训练批次的分块 mask、位置重置和至少两条非空样本。再对同一 SDPA 后端做合成双段扰动：

```bash
MUSA_VISIBLE_DEVICES="$CARD" python -I "$TOOLS/packing_parity.py" \
  --model "$MODEL" --backend sdpa --output "$WORK/packing-parity.json"
```

检查 `pass_check=true`：隔离后扰动前段不改变后段，后段与单独计算的相对 L2 小于 `0.015`，去掉隔离的对照必须能检测到变化。合成检查不能替代真实多段输入证据。

**CP2 数值对照，占用 2 张卡。** 需 pytest 和已安装的 LF/TMA。以下是 Qwen3 的独立数值测试，不是[启动 v1 训练](README.md#启动-v1-上下文并行)的命令。

```bash
MUSA_VISIBLE_DEVICES=0,1 TMA_RUN_INTEGRATION=1 \
  python -m pytest -q tests/test_llamafactory_cp_parity.py
```

[双卡测试](../../tests/test_llamafactory_cp_parity.py)检查长度 33、64 及独立 `[B,S]`、广播 `[1,S]` 位置，共 4 组。临时回执 `cp_parity_<长度>.json` 要求 MCCL、两卡 MUSA，`loss_ok`、`grad_ok`、`logits_ok`、`finite` 均为真。跳过不算通过。广播只适合共享相同位置或重置边界的样本。

## 4. 专项正确性判据

以下项目需要专门的数值对照或训练进程内观测。第 3 节的普通回执不会自动证明这里的所有结论。

### PPO：概率与停止

- **概率**：首次更新前，固定响应、原始 logits、温度、掩码和计算精度，逐有效 token 检查 `exp(new_logp - old_logp)` 与 1 的绝对差不超过 `1e-5`。训练不应启用重复惩罚处理器；评分回调沿用基座配置。BF16 逐 token 缓存生成与整段前向另用同精度、无惩罚参考比较偏差和裁剪判断，不要求两种前向逐位相等。
- **停止**：分别测试 `should_training_stop` 和 `should_epoch_stop`。多卡仅一个 rank 请求时所有 rank 都要正常退出，不进入下一次生成，`on_train_end` 恰好执行一次。

`max_steps` 表示 rollout 次数，不是优化器更新数。下表仅对应 `gradient_accumulation_steps=2`、`ppo_epochs=2`、一个 mini-batch 的两轮实验：

| 情形 | rollout | 实际优化器更新 | scheduler 步数 |
| --- | ---: | ---: | ---: |
| 启动回调请求停止 | 0 | 0 | 0 |
| 首轮结束请求停止 | 1 | 2 | 1 |
| 正常完成 | 2 | 4 | 2 |

该双卡 ZeRO-2 正常实验的标量检查轨迹是 `entry → (stop → rollout → loss × 4) × 2`：启动预检一次，每轮取数前检查停止，完整生成批次检查一次，每个微批反向前检查 loss。rank 0 单独评分不增加归约。该轨迹不是所有 PPO 配方的固定次数。

### PPO：更新和拒绝条件

- 原生 Trainer 构造后，用户回调直接生成应保留策略原始 EOS。训练只在本轮副本使用 tokenizer 停止集合。入口预检后，每轮依次检查停止请求、生成前实际二维 prompt 下的模式/处理器/停止准则、生成后的完整响应和每次反向前的有限性。多卡每个完整 rollout 增加一次标量归约，不按生成分块或 token 归约。仅 rank 1 配置非法时，两个 rank 的训练生成次数都必须为 0。
- 训练只接受能与 TRL 重算一致的采样；非中性编码器惩罚、隐藏 `max_time`、非零 attention dropout 均拒绝。用相同 logits、相同动作验证未更新概率比；用无 EOS 序列验证响应长度。已有策略 LoRA 的隐式参考要求活动 adapter 未启用层复制、`bias=none` 且为普通初始化（布尔值或 `gaussian`）。对照实际加载的 PiSSA、OLoRA 及其转换产物，不能用目录名判断。非 DS 生成与更新按 Accelerator 生效的 AMP 对齐，不从权重 dtype 推断是否开启 AMP。PPO 要求事先完成必要的词表扩展。
- 可选 PPO 审计的 v2 回执核对策略 LoRA、critic LoRA 与 critic head 的保存键、原 shape、dtype、偏移、长度和最终切片 SHA-256，每个角色最多 2,048 个元素。还须验证非零更新和冻结角色不变。仅比较最大更新幅度的旧回执不满足严格验收，不代表全量权重一致。仅初始策略和奖励 adapter 允许使用 safetensors 或安全加载的本地 `.bin`。最终策略和 critic adapter 以及值头均须为 safetensors，即使不提供见证文件也会校验。审计 worker 在合并 YAML/JSON 与 LF 覆盖参数后要求 `stage: ppo`，否则在权重预检和训练前拒绝；普通 LF CLI 不变。

- 用参数变化、AdamW 动量及引擎步数交叉核对更新。数据集末批不应提前更新。单卡在真实更新前联合裁剪策略和 critic，`max_grad_norm: 0` 关闭；ZeRO-2 由引擎裁剪。AMP 溢出检查参数与已有动量保持不变、降尺度后恢复，不能只数优化器调用或裁剪次数。
- 每个 rank 的完整 rollout 中每条响应非空，合计至少两个有效 token；首个主 EOS 或额外停止符计入，PAD 和提示词不计。另测只命中额外停止符时保留该动作的 log-prob、后缀不影响评分和梯度，未命中任何停止符时才适用缺失惩罚。增加生成上限不能保证有效长度。非有限 loss 必须在反向前一致拒绝。
- 按 epoch 折算不足一批会拒绝；要精确控制轮数请显式指定正数 `max_steps`。原生训练入口不接管自定义训练循环或未支持的优化器；显式 `loraplus_lr_ratio: 0` 也不是省略设置。

### DPO：训练、评估和恢复

TRL 0.29.1 对续训已有 LoRA 的裸基座隐式参考，按模板处理后 tokenizer 长度与原始基座容量核对。模板新增 token 但 `resize_vocab=false` 时也必须拒绝容量不足；预扩表并保存匹配基座与 tokenizer 后，对照禁用 adapter 和参考模型的输出。非空 `layer_replication` 即使不改变层数也需要显式参考。

以下针对 TRL `0.29.1` 的文本 sigmoid DPO。

| 场景 | 必须核对的内容 |
| --- | --- |
| 非量化训练 | `disable_shuffling: true` 时的样本顺序；如配置 `loraplus_lr_ratio: 16`，核对 A/B 学习率。已有 LoRA 在 ZeRO-3 下不能合并，即使要求创建新 adapter，也要核对冻结参考的选择。 |
| 量化训练 | 比较进入 TRL 前、`on_init_end` 和优化器首次使用时的参数对象、dtype 与值；不能从 `pure_bf16` 推断 LoRA 参数精度。 |
| 纯评估 | 单卡 `do_train: false`、`do_eval: true`、非空 `eval_dataset`，无优化步。无显式参考时以当前策略作参考，不代表相对其他模型的提升；分片自参考评估不支持。 |
| 完整非分片断点 | 根目录 `default` 与 `ref/` 必须同时正确恢复。单独重载 adapter、只看步数或训练能继续均不足以证明等价。 |

断点专项使用非零策略权重和新进程，按三个时点与同版本连续训练对照：

1. **模型加载后**：按参数名核对键、形状、dtype 和数值，检查活动策略和参考冻结。参数对象身份只在同一进程内比较。
2. **优化器恢复后、首次更新前**：核对优化器参数引用、步数、动量、调度器和学习率，不能只看 `global_step`。
3. **下一步更新后**：在数据顺序和随机状态一致的条件下，比较策略更新、冻结参考与优化器状态；缺权重或布局不兼容应在更新前拒绝。

### DPO：纯 BF16 与 WSD

- 非融合路径按实际 logits dtype（含普通 BF16 基座和 `pure_bf16=true`）在 log-softmax **之前**把策略、在线参考和预计算参考的 logits 提升至 FP32，并用 FP32 累加序列 log-prob。保留 LF 实际参数 dtype。以长回复的小偏好差核对损失、策略梯度和参考无梯度；比较显存须固定模型、批量和长度。
- WSD 复用同一非空调用方字典，零预热时 30 步和 90 步应分别推导稳定/衰减段 `10/20` 和 `30/60`，原字典不变。若只给稳定段 7，则为 `7/20`、`7/60`；只给衰减段 9，则为 `10/9`、`30/9`。LF 按总步数补缺项，不反推另一项；HF 自身的合法性检查仍适用。
- 对[版本表](#2-验证两档-trl)中的 Transformers `5.16.1`、`5.17.0`、`5.18.0`、`5.19.0`，沿用 `warmup_ratio: 1.0` 时须同时指定正整数 `max_steps`；仅按 epoch 计划时请使用明确的 `warmup_steps`，显式正步数优先。

## 5. 实测范围和限制

日期和构建用于定位结果。下列专项文件名是归档标识，不是第 3 节脚本的默认输出；原始验收材料不随源码分发。各组结果不合并计数。

### 2026-12-15 · TMA 3.0.0，提交 `7dc1744`

单机 S5000、MUSA SDK 5.3.0、torch / torch-musa 2.13.0.post1、正式 torchada 0.1.121，Qwen2-1.5B-Instruct。PPO 使用主组合和上游 pip 兼容组合；DPO 恢复使用表中 TRL 0.29.1 对应的四版 Transformers。

| 专项 | 规模与实测结论 | 对照材料 |
| --- | --- | --- |
| PPO 概率 | 两版各 8 个有效 token，同 logits 比值均为 1；BF16 整段重算与独立无惩罚对照逐 token 一致 | 专项 `ratio/<环境>-candidate/result.json` |
| PPO 回调 | 单卡及双卡 ZeRO-2，正常两轮。9 个正常、16 个按请求停止、7 个预期拒绝，另有 4 次独立重载 | 专项 `rank<N>.json` 与重载 `*_forward.json` |
| DPO 恢复 | 各版本单卡从第 1 步恢复到第 2 步，策略和参考各 392 个张量，三个时点均无差异，动量与调度一致 | 专项 `resume/<环境>/resume/result.json` |
| DPO 精度 | 256-token 对照恢复约 0.09844 奖励差，损失和梯度与 FP32 参考一致。单卡单对 268/267-token 回复实训 1 步，峰值增加约 356–357 MiB | 专项 `precision/<用例>/result.json` |
| 原生 FA2 | 厂商 `2.8.3.post4`，4 组 GQA、1 组 MHA 前反向通过；单卡 D128 两步 SFT 观测到 56 次原生 dense 调用 | 专项 `post4_lf.json` 和 `sft/result.json` |

### 历史结果

<details>
<summary>候选 12385c0 · Qwen2 四版短训与重载 28/28</summary>

S5000、MUSA SDK 5.3.0、正式 torchada `0.1.121`、TRL `0.29.1`。主组合与三版扩展组合分别完成 Qwen2-1.5B 单卡 SFT、DPO、PPO、Neat Packing、NF4、TE FP8 及双卡 v1 CP2，各 3 步并独立重载。另有主组合双卡 DDP DPO、ZeRO-2 PPO 对照。多段拼接以真实训练批次和独立扰动为证，不以有效 token 数推测。

</details>

<details>
<summary>2026-12-13 · C5 历史三模型八卡训练与重载 18/18</summary>

TMA `3.1.0.dev4` 的 `5lfquality` 开发构建，S5000、Transformers `5.6.0` / TRL `0.24.0`，torchada `0.1.121` 发布前构建。每个模型各做 SFT、DPO、Neat Packing、NF4、TE FP8、CP2 六项八卡三步短训和独立重载。下列计数不是其他模型或批量的验收阈值。

| 模型 | 训练与重载 | NF4 重载层数 | TE FP8 有效前向 / rank |
| --- | --- | --- | --- |
| Qwen2-1.5B | 6/6 | 196 | 591 |
| Qwen3-8B | 6/6 | 252 | 759 |
| Llama3-8B | 6/6 | 224 | 675 |

</details>

### 明确拒绝与未覆盖范围

- **明确拒绝**：原生 PPO 断点续训、非 ZeRO-2 的多卡 PPO、DPO/PPO FP8、量化 DPO 同时分片、双 adapter 混合布局的分片续训、TRL 0.29.1 DPO 的 Liger 融合损失、PPO 的 Liger 选项。
- **未覆盖**：多机、原生 HF TP、长期收敛和吞吐收益。已测 FA2 头维度不外推到 D65 等未测情形。Web 回环探针不等同于公网部署或浏览器端到端验收。
- **CP 超时**：严格入口用本次运行的 rank、PID、父进程与启动时间交叉确认。登记不足或身份不匹配时必须报告清理未验证，并保留超时异常链；不能用 PID 总数推算已回收。登记后 `/proc` 身份信息不可读不等于已退出；已持有 pidfd 时按其退出事件确认。
- **CP 全遮蔽**：只检查 attention 输出及 Q/K/V 梯度，不推断所有标签都被忽略时的最终 loss。
- **区分 FA2 路径**：`2.8.3.post4` 的等长 GQA 走厂商原生实现，不再为 `2.6.3` 提供 LF 专用路由。Transformers `5.6.0` 的空 sink 兼容作用于 FA2 分发表，不改 FA3、FA4 或直接调用的集成函数。缓存过旧后端状态时请重启进程。

## 6. 维护者检查

**PEFT 0.21.0 训练入口专项验收。** 在[两组目标环境](#peft-0210)中分别安装待验 TMA 构建，从仓库根目录运行。每次使用一张已分配的空闲卡，无需模型或数据。两组都使用 LF `0.9.5`、PEFT `0.21.0` 和 TRL `0.29.1`。请按任务指定预期的 Transformers 版本，避免从当前环境反推预期值。

```bash
# Transformers 5.16.1
MUSA_VISIBLE_DEVICES=0 TMA_RUN_INTEGRATION=1 TMA_LF_EXPECTED_TRANSFORMERS=5.16.1 \
  python -m tests.test_llamafactory_peft_integration

# Transformers 5.17.0
MUSA_VISIBLE_DEVICES=0 TMA_RUN_INTEGRATION=1 TMA_LF_EXPECTED_TRANSFORMERS=5.17.0 \
  python -m tests.test_llamafactory_peft_integration
```

每组都要在两个独立进程中通过 `lf-first` 和 `torch-first`。测试核对真实 LF 入口交给 Transformers 的版本要求及原检查器的拒绝行为。专用命令在缺包、版本不符、未启用集成测试、跳过或漏跑任一导入顺序时返回非零。父进程与隔离子进程的依赖版本或模块路径不同也会失败，请检查虚拟环境和 `PYTHONPATH`。

普通 pytest 回归无需设置 `TMA_LF_EXPECTED_TRANSFORMERS`。未启用集成测试或环境不在适用范围内时，允许跳过这两项。此类跳过不计入专项验收。

**只做静态检查，不训练。** 改动 LF 配方或验收工具后，在 TMA 仓库根目录单独执行，不扩展公共 CI 的检查范围。

```bash
ruff check scripts/llamafactory
black --check --quiet scripts/llamafactory
isort --check-only scripts/llamafactory
```

**独立 DeepSpeed smoke，占用 1 张卡。** 下列设置只适用于社区 DeepSpeed `0.19.9` 的这项检查，不是普通 LF 启动要求。

```bash
MUSA_VISIBLE_DEVICES=0 TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 DS_ACCELERATOR=musa \
  python tests/deepspeed_followup_smoke.py
```

使用 `spawn` 或 `forkserver` 显式传递 ZeRO 捕获的 `_orig_torch_tensor` 时，子进程须在反序列化前加载设备翻译层。将 `partition_parameters` 导入放在脚本模块级，将创建进程的逻辑放在 `if __name__ == "__main__":` 下。仅在 worker 函数体内导入可能太晚。

[脚本索引与接口探针](../../scripts/llamafactory/README.md) · [补丁台账](../../docs/PATCH_LEDGER.md) · [使用指南与排障](README.md#5-常见问题)
