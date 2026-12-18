# training-musa-adaptor

[English](README.en.md) · [文档导航](docs/README.md) · [贡献指南](CONTRIBUTING.md)

让上游训练框架在摩尔线程 MUSA GPU 上运行的 Python 运行时适配库。它在框架导入时，
为指定函数、方法和初始化边界应用兼容性修复，并在已接入的调用点选择适用的计算实现。
你继续使用原有模型、训练入口和配置，无需维护一份修改过的上游源码。

适配范围包括 PyTorch 设备接口与算子、Transformers、Megatron-Core、Transformer Engine、
DeepSpeed、PEFT，以及 LLaMA-Factory、NeMo AutoModel、Megatron-Bridge / mcore-bridge 的指定调用点。
**支持以具体补丁、软件栈和负载为单位**：参见[能力与兼容性](docs/compatibility.md)和
[逐 ID 验证台账](docs/PATCH_LEDGER.md)。安装本库并不代表所有模型或训练模式都已验证。

DeepSpeed 0.19.9 在 MUSA 上可直接运行 v2 BLAS Linear；ZeRO++ 对整批已满足 reduce-scatter 回退条件的梯度跳过量化扩展构建，FP16 unfused optimizer 按参数设备初始化梯度。在已激活的 torchada 翻译栈可显式指定 `DS_ACCELERATOR=musa`。验证范围见 [DeepSpeed 补丁台账](docs/PATCH_LEDGER.md#deepspeed)。

在 DeepSpeed 0.20.3 上，启用适配器后，无论先导入 torch 还是 DeepSpeed，都可以选择 MUSA。新版 op builder 可通过 mcc 构建并加载 MUSA 扩展。双卡 S5000 已验证 Llama、DeepSeek-V3、Kimi-K2.5、Kimi Linear、GLM-4-MoE 和 MiniMax-M2 六种缩小配置的 BF16 ZeRO-3 预训练、ZeRO-2 LoRA SFT、ZeRO-3 LoRA DPO 及各自的断点续训。AutoTP 使用该版本上游的首批输入一致性检查。[0.20.3 验收记录](docs/PATCH_LEDGER.md#deepspeed-0203-续验2026-12-16)

AutoTP 首批输入检查在 TP 源 rank 发送 MUSA 输入的 CPU 快照，保留逐值一致性检查。双卡 BF16 的全参预训练、LoRA SFT/DPO 及断点续训有独立的[模型训练验收矩阵](docs/PATCH_LEDGER.md#deepspeed-模型训练验收2026-12-11)，涵盖 Llama、DeepSeek-V3、Kimi-K2.5、Kimi Linear、GLM-4-MoE 和 MiniMax-M2 的缩小配置。

在 S5000 与 torch_musa 2.13 上，已验证双节点 Ulysses（4096 tokens / ZeRO-2、8192 tokens / ZeRO-3）以及 GLM-4-MoE 的 TP=4、EP=4。厂商 TransformerEngine 2.20.2+ce2766ea 的 eager DelayedScaling FP8 已通过 DeepSpeed ZeRO 0–3 的 Linear 训练与双卡 ZeRO-2 断点续训；缩小版 Kimi、GLM、MiniMax 等六种模型也完成了使用 FP8 Linear 的全参预训练步与 SFT 步。[配置与验收边界](docs/PATCH_LEDGER.md#双节点长上下文与-delayedscaling-fp82026-12-11)

面向多模态异构并行的 `multi_modal_hetero` 套件默认随 Megatron-Bridge / Megatron-Core 激活（可通过 `TRAINING_MUSA_ADAPTOR_DISABLE=multi_modal_hetero` 关闭），在零改动上游源码前提下提供 Colocated MIMO、WinPlan、ViT-in-PP-Bubble 与异步 Encoder Offload 能力；详见[多模态异构说明](examples/multi_modal_hetero/README.md)与[套件台账](docs/PATCH_LEDGER.md#multi-modal-hetero-套件multi_modal_hetero28-项)。

## 功能与工作方式

| 需求 | 本库提供的机制 |
|---|---|
| 原有代码使用 CUDA 风格设备接口 | 通过 torchada 接入 MUSA（硬绑定，缺失即报错），补齐经过验证的设备接口契约 |
| 框架或算子在 MUSA 上存在特定缺口 | 按版本、设备和输入条件应用局部补丁，保留其他输入的原路径 |
| 同一调用点有多个计算实现 | 在执行前检查能力，按配置选择 attention 实现；执行错误原样传播 |
| 排查或逐项验证适配行为 | 按 suite / 补丁 ID 选择，查询状态、原因和有效配置 |
| 开发、测试和维护补丁 | 显式注册、延迟加载、目标所有权保护与有边界的撤销 |

## 自动激活

安装后无需额外设置。PyTorch 在 `import torch` 末尾通过 `torch.backends` entry point
启用本库的自动通道；默认配置（包内置 `config.toml`）为 `on-framework`：按白名单侦测
ms-swift / Megatron-Bridge / LLaMA-Factory，任一真实导入即激活（等效强制开启），白名单为空时等效
关闭。需要手动控制时设置 `TRAINING_MUSA_ADAPTOR_AUTOLOAD`：`1` 强制开启，`0` 关闭，
也可直接写 `force` / `off` / `on-framework`。

激活后，引擎监听相关模块的真实导入边界：导入前运行准备 Hook，导入后替换目标属性；
普通框架模块在自身导入过程中首次加载 torch 时，已声明的属性补丁也会在该导入完成前
交付。仅 `import training_musa_adaptor` 不会安装补丁。完整机制见
[架构与生命周期](docs/design.md)。

wheel 安装还会把 `training_musa_adaptor.pth` 写入 site-packages：解释器启动时
（早于任何 import）以 setdefault 语义引导环境变量——`CUDA_VISIBLE_DEVICES`
翻译为 `MUSA_VISIBLE_DEVICES`（源未设或目标已设则不动；显式空串是有效值，
表示无可见设备）；`CUDA_LAUNCH_BLOCKING`、`PYTORCH_CUDA_ALLOC_CONF` 翻译为
`MUSA_LAUNCH_BLOCKING`、`PYTORCH_MUSA_ALLOC_CONF`（torch_musa 的孪生实现）；
`NCCL_ALGO` / `NCCL_PROTO` / `NCCL_BUFFSIZE` / `NCCL_CHECK_POINTERS` 翻译为
同名 `MCCL_*` 旋钮（MCCL 2.30.4 是 NCCL 2.30.4 的 fork，值原样透传、由消费者
自行解析；注意是单数名，没有 `MCCL_ALGOS` / `MCCL_PROTOS` 消费者）；`MUSA_HOME`
在未设置且默认前缀存在时补齐；`TORCHADA_FORCE_CUDA_AVAILABLE` 默认设为 `1`：
`torch.cuda.is_available()` 报告 MUSA 可见性，CUDA-only 的可用性门控（框架
accelerator 探测、`"cuda" if torch.cuda.is_available() else "cpu"` 式选路）得以
落到 GPU 路径。翻译对只收录两侧消费者均已核实的名字（源码与二进制字符串表
审计，2026-12-07）。显式设置优先：设为 `0` 恢复 torchada 原生行为。torch_musa
与 torchada 都在导入时一次性读取环境，因此翻译必须在 `import torch` 之前生效。
关闭自动通道（`TRAINING_MUSA_ADAPTOR_AUTOLOAD=0` 或 `autoload = "off"`）时
什么都不设置，进程环境保持 stock；开启时写入的 MUSA 专用名在没有相应消费者的
栈上只是无效名，bootstrap 不探测 torch_musa。

**Megatron 补丁 provider：** 在配置文件 `[activation]` 中设
`megatron_patches = "megatron-musa-titan"` 可把本库的 `megatron` 套件整体交给外部的
megatron-musa-titan 适配：这些补丁保持 skipped（让渡优先于 only / disable），
adaptor 在 `import torch` 时布防该 provider 自己的启动开关。provider 须自进程启动起
位于 `PYTHONPATH`，否则按配置错误处理；该选择与自动通道模式正交（通道关闭时同样
布防），且无环境变量覆盖。默认 `megatron_patches = "adaptor"` 由本库自行适配，
详见[配置说明](docs/configuration.md#启动与冻结)。

## 快速上手

### 1. 准备环境并安装

使用 Python **3.12+**（当前维护镜像为 Python 3.12；旧 Python 3.10 镜像不再支持），
在训练所用解释器中预先安装相互匹配的 MUSA 驱动、`torch`、`torch_musa`、`torchada`
（**≥ 0.1.112**，环境侧前置依赖，不写入 pyproject）和目标框架。可选加速库由实际路径
决定。本库不代为安装或升级厂商软件栈；轻量依赖为 `packaging`。本库与 torchada 硬绑定：
缺失或版本过旧时，激活报 `MusaUnavailable` 并附安装/升级指引，不提供无 torchada 的
原生 CUDA 兼容回退。

在训练环境中选择一种安装方式。

- 从源码安装时，在本仓库根目录执行 `python3 -m pip install --no-deps .`。
- 正式版发布到 [PyPI](https://pypi.org/project/training-musa-adaptor/) 后，可执行
  `python3 -m pip install training-musa-adaptor` 安装 wheel。

安装后检查补丁套件和配置。

```bash
python3 -m training_musa_adaptor list --suites
python3 -m training_musa_adaptor config
```

开发安装用 `--no-deps -e .`：仓库内置的 PEP 517 后端会把同一份 `.pth` 环境引导
追加进 editable wheel，editable 与 wheel 安装的启动行为一致。单独设置 `PYTHONPATH`
仍不会安装自动加载 entry point 和 `.pth` 引导（没有安装动作，`site` 无从处理），
需要时手动复制 `src/training_musa_adaptor.pth` 到 site-packages。各 worker 应使用
一致的软件栈和配置。

#### 内部 GitLab 开发版 wheel（master）

- [浏览最新 Wheel 构建产物](https://sh-code.mthreads.com/ai/training-musa-adaptor/-/jobs/artifacts/master/browse?job=build-wheel)
- [下载最新 Wheel 构建产物（ZIP）](https://sh-code.mthreads.com/ai/training-musa-adaptor/-/jobs/artifacts/master/download?job=build-wheel)

以上链接自动指向 `master` 最近一次成功 Pipeline 的 `build-wheel` Job。下载的是
Artifacts ZIP 包（不是 `.whl` 本身）：解压后 `dist/` 目录内为带短 Git hash 的
`.whl` 文件，用 `python3 -m pip install --no-deps dist/<文件名>.whl` 安装。
以上链接仅供有内部 GitLab 访问权限的用户使用。Job Artifacts 有保留期限（当前
7 天），链接长期有效依赖实例“保留各 ref 最近一次成功 Pipeline 产物”的设置。

### 2. 在新进程中检查一个真实调用点

下面的示例需要包含 Qwen3-VL 的适用 Transformers 版本，不下载模型，也不需要 Megatron。
它检查自动激活及一次前反向；完整数值比较见 [RMSNorm 测试](tests/integration/test_rms_norm_musa.py)。

```bash
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=1
python3 - <<'PY'
import torch
import torch_musa
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRMSNorm
import training_musa_adaptor as tma

assert torch.musa.is_available(), "请检查 MUSA 运行时和可见设备"
patch_id = "transformers.qwen3-vl.text-rms-norm.fused-torch"
assert tma.is_applied(patch_id), tma.report()
norm = Qwen3VLTextRMSNorm(128).to(device="musa", dtype=torch.bfloat16)
x = torch.randn(2, 8, 128, device="musa", dtype=torch.bfloat16, requires_grad=True)
y = norm(x)
y.float().square().mean().backward()
assert torch.isfinite(y).all().item()
assert torch.isfinite(x.grad).all().item()
print("MUSA RMSNorm forward/backward OK")
PY
```

### 3. 启动原有训练任务

在同一环境执行原有的 `python` 或 `torchrun` 命令，每个 worker 独立激活。默认自动识别的框架无需额外设置；其他入口可用 `TRAINING_MUSA_ADAPTOR_AUTOLOAD=1` 强制激活。

`examples/` 下提供 Megatron-Core、Megatron-Bridge 与 ms-swift 的样例启动脚本：Megatron-Core 原生入口见
[Qwen3-30B-A3B MoE 预训练](examples/megatron_core/qwen3_30b_a3b/README.md)；Megatron-Bridge 侧见
[Qwen3-VL 多模态](examples/megatron_bridge/qwen3_vl/README.md)、
[Qwen3 文本 SFT](examples/megatron_bridge/qwen3_sft/README.md)和
[Qwen3.5 系列](examples/megatron_bridge/qwen35_vl/README.md)示例；ms-swift 侧见
[快速开始](examples/ms_swift/README.md)（视频 SFT、文本 CPT / DPO）。各示例的环境
预检、启动步骤与验证边界见对应 README。

NeMo AutoModel 原生 VLM recipe 的运行环境、设备验证和训练命令见 [AutoModel 接入示例](examples/automodel/README.md)。

LLaMA-Factory 0.9.5 的安装、单卡及多卡配方见 [LLaMA-Factory 快速开始](examples/llamafactory/README.md)，验证方法和支持边界见[开发验证](examples/llamafactory/VALIDATION.md)。

## 配置

配置优先级为 **内置默认值 < 包内置 `config.toml` < 用户 TOML 文件 < 环境变量**，
列表整体替换、不做合并。不设置 `TRAINING_MUSA_ADAPTOR_CONFIG` 时，直接使用包内置
`config.toml` 的默认配置——无需任何配置文件即可使用。配置在首次相关执行边界冻结，
变更配置后使用新进程。

| 常用变量 | 默认值 | 用途 |
|---|---|---|
| `TRAINING_MUSA_ADAPTOR_AUTOLOAD` | `on-framework` | 自动识别 ms-swift / Megatron-Bridge / LLaMA-Factory（任一命中即激活）；`1` 强制开启，`0` 关闭自动通道；也可直接指定 `force` / `off` / `on-framework` |
| `TRAINING_MUSA_ADAPTOR_CONFIG` | 未设置 | 指定用户 TOML 文件（整体覆盖包内置默认配置），无隐式文件搜索 |
| `TRAINING_MUSA_ADAPTOR_DISABLE` | 空 | 排除补丁 ID 或 suite |

白名单 `only` 只能在 TOML 文件 `[patches]` 中设置（非空时忽略 `disable`，不自动启用
依赖）；除上表三个变量外，其他 `TRAINING_MUSA_ADAPTOR_*` 名称一律报错。例如，排除
一个补丁或查看 Torch 计算适配集合：

```bash
export TRAINING_MUSA_ADAPTOR_DISABLE=transformers.qwen3-vl.text-rms-norm.fused-torch
python3 -m training_musa_adaptor list --suite torch_ops
```

完整字段、suite 边界、attention 策略和优先级示例见[配置参考](docs/configuration.md)，
可直接复制[带注释的 TOML 样例](examples/configs/training-musa-adaptor.toml)。

## 诊断

```bash
python3 -m training_musa_adaptor list             # 所有注册补丁及目标
python3 -m training_musa_adaptor list --suites    # 可配置的 suite 与补丁数
python3 -m training_musa_adaptor config          # 当前环境的有效配置
python3 -m training_musa_adaptor report --json   # 当前 CLI 进程的状态
```

CLI 无法读取另一个训练进程的状态。要确认训练中的行为，在实际 worker 内调用：

```python
import json
import training_musa_adaptor as tma

print(json.dumps(tma.report(), indent=2, default=str))
```

`applied` 表示目标绑定或 Hook 已安装，不代表每个输入都使用加速 kernel；
`pending` 表示目标尚未导入，`skipped` 表示门控 / 配置 / 白名单拒绝（report 含原因），
`failed` 表示工厂或应用异常。导入顺序、版本门控和撤销限制见
[架构与生命周期](docs/design.md)与[配置参考](docs/configuration.md)。

## 验证边界

逐补丁的适用条件与验证状态只在[逐 ID 台账](docs/PATCH_LEDGER.md)维护；整体能力、
已知缺口和软件栈记录见[能力与兼容性](docs/compatibility.md)。数值、梯度、RNG、通信、
恢复、offload 和 graph 需要各自验证；本库未承诺运行中热切换，部分回退包含主机复制或
同步开销。需要无补丁对照时，在新进程设置 `TRAINING_MUSA_ADAPTOR_AUTOLOAD=0`。

许可证见 [LICENSE](LICENSE)，源码归属见 [NOTICE](NOTICE)。开发与维护见
[贡献指南](CONTRIBUTING.md)。
