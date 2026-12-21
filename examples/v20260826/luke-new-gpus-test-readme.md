# Qwen3.5 视频 SFT 冒烟测试（2026-08-26）

这组历史脚本用于在指定平台验证训练能否启动并运行。首次使用 TMA 请从
[ms-swift 快速开始](../ms_swift/README.md)进入。

当时运行了 Qwen3.5-9B、35B-A3B、122B-A10B，三种模型均通过冒烟测试。基础镜像为
`pytorch:2.9.0-gpu-py312-cu130-ubuntu24.04-accl`，ac3 平台使用封装镜像
`luke-new-gpus-test-v04`。[环境脚本](env.sh)当时未做端到端验证。
这组记录没有提供同一配置下 CUDA 与 MUSA 的数值对照。

## 核对脚本与资源

同一编号有原始脚本和 `.musa.sh` 副本。下表按当前脚本的启动参数列出单节点进程数。
**文件名中的卡数、梯度累积步数和 ZeRO 阶段可能已过时。** 特别留意 01 和 04。

| 模型 | 原始脚本 | MUSA 副本 | 核对要点 |
|---|---|---|---|
| 9B | [01](01_qwen_3.5_9B_1gpu_bs1_ga2_8k.sh) · 8 | [01](01_qwen_3.5_9B_1gpu_bs1_ga2_8k.musa.sh) · 8 | 序列长度 8192，梯度累积 2 步 |
| 9B | [02](02_qwen3.5_9b_1gpu_bs1_ga2_16k.sh) · 1 | [02](02_qwen3.5_9b_1gpu_bs1_ga2_16k.musa.sh) · 1 | 序列长度 16384，梯度累积 2 步 |
| 9B | [03](03_qwen3.5_9b_2gpus_bs1_ga2_8k_ddp.sh) · 2 | [03](03_qwen3.5_9b_2gpus_bs1_ga2_8k_ddp.musa.sh) · 2 | DDP，梯度累积 1 步 |
| 9B | [04](04_qwen3.5_9b_2gpus_bs1_ga2_8k_zero3.sh) · 2 | [04](04_qwen3.5_9b_2gpus_bs1_ga2_8k_zero3.musa.sh) · 8 | 原始脚本用 ZeRO-3，MUSA 副本用 ZeRO-1，单卡 batch 也有差异 |
| 35B-A3B | [05](05_qwen3.5_35b.sh) · 4 | [05](05_qwen3.5_35b.musa.sh) · 默认 4 | 先核对并行参数和可见设备 |
| 122B-A10B | [06](06_qwen3.5_122b.sh) · 探测设备 | [06](06_qwen3.5_122b.musa.sh) · 默认 8 | MUSA 默认 PP2、EP4，需要 8 个进程 |

## 准备数据

按[视频数据准备步骤](../ms_swift/README.md#视频-sft-和-lora-数据集)下载并整理
[rhymes-ai/NeXTVideo](https://huggingface.co/datasets/rhymes-ai/NeXTVideo/tree/main)。
原记录提及的样本 `dataset/v0721.jsonl` 未随仓库提供。手动准备消息格式时，每行写入一个对象，
将 `videos` 改成所有节点可读的实际视频路径。

```json
{"messages": [{"role": "user", "content": "<video>\nWhat is the other boy doing while the boy with green shorts jumped at the end of the video?\nAnswer the question using few words or phrase."}, {"role": "assistant", "content": "looking at the boy."}], "videos": ["/path/to/NExTVideo/1102/8903248754.mp4"]}
```

原环境使用 NAS 工作区和 CPFS 模型数据目录。复现时请核对脚本中的模型、数据、输出目录及
设备设置。脚本内的固定赋值会覆盖同名环境变量。为每次运行指定独立的可写输出目录，
避免依赖历史挂载点或在共享目录下创建全局软链接。
