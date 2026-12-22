# Training MUSA Adaptor (TMA)

[English](https://github.com/MooreThreads/training-musa-adaptor/blob/main/README.en.md) · [PyPI](https://pypi.org/project/training-musa-adaptor/) · [临时 wheel](https://github.com/MooreThreads/training-musa-adaptor/actions/workflows/preview-wheel.yml) · [文档与示例](https://github.com/MooreThreads/training-musa-adaptor/blob/main/docs/README.md) · [贡献指南](https://github.com/MooreThreads/training-musa-adaptor/blob/main/CONTRIBUTING.md)

**用原来的 CUDA 训练脚本，在摩尔线程 MUSA GPU 上训练。** TMA 在运行时适配 Megatron-Bridge、ms-swift、LLaMA-Factory 等开源框架，无需修改框架源码。

我们的目标是让上游自带的训练脚本开箱即用，也让你能复用已有的模型、数据和训练配置，在 CUDA 与 MUSA 上对比 loss 和梯度，降低迁移成本。参见 [Wan2.1-14B 在 S5000 和 H20 上的 500 步对比](https://github.com/MooreThreads/training-musa-adaptor/blob/main/examples/megatron_bridge/wan21/ACCURACY.md)。

## 快速上手

**1. 在训练环境中安装 TMA。** 推荐使用已配好 PyTorch、`torch_musa` 和 `torchada`（≥ 0.1.112）的 TrainingSuite 开发镜像（Python 3.12）。请先确认 MUSA 设备可用，并安装目标训练框架。TMA 不会替你安装或升级这些组件。

```bash
pip install training-musa-adaptor
```

**2. 直接运行框架自带的训练脚本。** 默认配置下，导入 Megatron-Bridge、ms-swift 或 LLaMA-Factory 就会自动激活 TMA，无需添加 Python 代码或改启动命令。

例如，安装 ms-swift 4.5.3 后，在 ms-swift 源码根目录运行[单卡 LoRA 微调脚本](https://github.com/modelscope/ms-swift/blob/v4.5.3/examples/train/lora_sft.sh)。首次运行需要能下载或已缓存 Qwen2.5-7B-Instruct 和示例数据集。

```bash
bash examples/train/lora_sft.sh
```

未设置 `MUSA_VISIBLE_DEVICES` 时，脚本中的 `CUDA_VISIBLE_DEVICES=0` 会自动映射为 `MUSA_VISIBLE_DEVICES=0`。想先做一个小规模验证，也可以按 [LLaMA-Factory 单卡示例](https://github.com/MooreThreads/training-musa-adaptor/blob/main/examples/llamafactory/README.md)训练 3 步。

## 框架与版本

| 训练框架 | 主要补丁适用版本 | 训练示例与记录 |
|---|---|---|
| Megatron-Bridge | `>=0.4.2,<0.8` | [Qwen3-VL 多模态训练](https://github.com/MooreThreads/training-musa-adaptor/blob/main/examples/megatron_bridge/qwen3_vl/README.md) |
| ms-swift | `>=4.0,<4.7` | [视频微调、文本预训练与 DPO](https://github.com/MooreThreads/training-musa-adaptor/blob/main/examples/ms_swift/README.md) |
| LLaMA-Factory | `>=0.9.5,<0.9.6` · `torch_musa 2.13.x` | [单卡和多卡微调](https://github.com/MooreThreads/training-musa-adaptor/blob/main/examples/llamafactory/README.md) |
| NeMo AutoModel | `>=0.8,<0.9` · `torch_musa 2.13.x` | [VLM 和 MoE 启动脚本](https://github.com/MooreThreads/training-musa-adaptor/blob/main/examples/automodel/README.md) |
| DeepSpeed | `>=0.19.3,<0.21` | [ZeRO 训练与断点续训](https://github.com/MooreThreads/training-musa-adaptor/blob/main/docs/PATCH_LEDGER.md#deepspeed-0203-续验2026-12-16) |

具体补丁可能有更窄的版本要求。模型、精度和并行方式的实测范围见[兼容性说明](https://github.com/MooreThreads/training-musa-adaptor/blob/main/docs/compatibility.md)。
单独运行 DeepSpeed、Megatron-Core 或 Transformers 时，可在启动前设置 `TRAINING_MUSA_ADAPTOR_AUTOLOAD=1` 强制激活。设为 `0` 可关闭自动加载。更改后请启动新进程，详见[配置](https://github.com/MooreThreads/training-musa-adaptor/blob/main/docs/configuration.md)和[排查指南](https://github.com/MooreThreads/training-musa-adaptor/blob/main/docs/troubleshooting.md)。

## TMA 如何工作

**环境变量映射。** 默认情况下，Python 启动时会将 shell 脚本导出的以下变量原样复制到对应的 MUSA 变量。已设置的目标值优先，父 shell 保持不变。

| CUDA / NCCL | MUSA / MCCL |
|---|---|
| `CUDA_VISIBLE_DEVICES` | `MUSA_VISIBLE_DEVICES` |
| `CUDA_LAUNCH_BLOCKING` | `MUSA_LAUNCH_BLOCKING` |
| `PYTORCH_CUDA_ALLOC_CONF` | `PYTORCH_MUSA_ALLOC_CONF` |
| `NCCL_ALGO` | `MCCL_ALGO` |
| `NCCL_PROTO` | `MCCL_PROTO` |
| `NCCL_BUFFSIZE` | `MCCL_BUFFSIZE` |
| `NCCL_CHECK_POINTERS` | `MCCL_CHECK_POINTERS` |

**按需加载补丁。** TMA 在相关模块导入时应用补丁。每个补丁有独立 ID，可单独禁用。TMA 根据补丁声明的版本范围（version gate）和运行条件判断是否应用。

**自动选择算子。** TMA 为上层框架提供统一的 MUSA 算子入口。例如，多个框架共用的注意力分派器会根据输入类型、布局和后端能力，自动选择 muDNN、MATE 等实现。

## 如何适配新框架

以在 MUSA 上运行上游完整测试集为起点，收集失败用例，按根因归类。对可复现的兼容性问题编写小范围补丁，重跑原用例，再用真实训练验证数值与恢复行为。跳过和未运行的用例单独记录。你也可以按[测试与适配流程](https://github.com/MooreThreads/training-musa-adaptor/blob/main/docs/testing.md#适配一个上游框架)接入新框架。

[MIT 许可证](https://github.com/MooreThreads/training-musa-adaptor/blob/main/LICENSE) · [源码归属](https://github.com/MooreThreads/training-musa-adaptor/blob/main/NOTICE)
