# TMA 文档

[项目首页与安装](../README.md) · [English](../README.en.md) · [PyPI](https://pypi.org/project/training-musa-adaptor/)

## 开始训练

- **已有 CUDA 训练脚本**，先核对[框架版本与依赖](compatibility.md#训练框架)，再按[默认激活方式](configuration.md#启动与冻结)启动原命令。
- **只想确认环境可用**，先[检查设备和安装](troubleshooting.md#检查安装与设备)，再[运行一次 RMSNorm 前反向](troubleshooting.md#在新进程中检查一个真实调用点)，无需模型权重。
- **第一次跑训练**，可从 [LLaMA-Factory 单卡 LoRA 微调](../examples/llamafactory/README.md#1-首次训练单卡-lora-sft)开始，用 3 步检查训练日志和断点保存。

下表是本仓库的示例与实测记录。运行示例脚本需要检出本仓库，并按对应说明准备框架、权重、数据和设备。

| 框架 | 任务 |
|---|---|
| Megatron-Bridge | [Qwen3 文本 SFT 与断点续训](../examples/megatron_bridge/qwen3_sft/README.md) · [Qwen3-VL 多模态训练](../examples/megatron_bridge/qwen3_vl/README.md) · [Qwen3.5 系列](../examples/megatron_bridge/qwen35_vl/README.md) |
| Megatron-Bridge 视频生成 | [Wan2.1-14B 预训练](../examples/megatron_bridge/wan21/README.md) · [S5000 和 H20 的 500 步精度对比](../examples/megatron_bridge/wan21/ACCURACY.md) |
| Megatron-Core | [Qwen3-30B-A3B MoE 预训练](../examples/megatron_core/qwen3_30b_a3b/README.md) · [多模态异构并行](../examples/multi_modal_hetero/README.md) |
| ms-swift | [视频 SFT、LoRA、文本继续预训练和 DPO](../examples/ms_swift/README.md) |
| LLaMA-Factory | [训练配方](../examples/llamafactory/README.md) · [分版本验证](../examples/llamafactory/VALIDATION.md) · [配方与验证工具](../scripts/llamafactory/README.md) |
| NeMo AutoModel | [原生 VLM 与 MoE 训练](../examples/automodel/README.md) · [VLM and MoE guide in English](../examples/automodel/README.en.md) |
| DeepSpeed | [ZeRO 训练与恢复](PATCH_LEDGER.md#deepspeed-0203-续验2026-12-16) · [双节点与 FP8 验证](PATCH_LEDGER.md#双节点长上下文与-delayedscaling-fp82026-12-11) |

## 配置与排查

| 要解决的问题 | 阅读入口 |
|---|---|
| 如何切换自动加载、禁用补丁或指定 attention 实现？ | [配置参考](configuration.md) · [带注释的 TOML 样例](../examples/configs/training-musa-adaptor.toml) |
| 为什么可见设备不同，或补丁没有生效？ | [环境变量映射](configuration.md#cuda-与-nccl-环境变量映射) · [在 worker 里查状态](troubleshooting.md#查看配置与补丁状态) |
| 我的模型和并行配置验证过吗？ | [兼容性说明](compatibility.md) · [逐 ID 补丁台账](PATCH_LEDGER.md) · [MUSA 能力限制记录](MUSA_CAPABILITY_LIMITATIONS.md) |

## 开发与验证

第一次接入新框架，先看[上游测试与失败归因](testing.md#适配一个上游框架)，再按[贡献指南](../CONTRIBUTING.md)编写和注册补丁。
在 Codex 中安装 [TMA 全量适配 skill](../skills/tma-full-adaptation/SKILL.md) 后，可用 `$tma-full-adaptation` 指定首次适配的框架与版本，或给出升级前后的版本和测试环境。

- [架构与生命周期](design.md)介绍导入时机、补丁依赖、失败处理和撤销。
- [测试与验证](testing.md)说明本地和 CI 的检查范围，[上游批量测试](../scripts/ut_sweep/README.md)提供 Core 和 Bridge 的批跑步骤。
- [Checkpoint 元数据校验](CHECKPOINT_VALIDATION.md)介绍两个校验补丁的契约、微基准和验证边界。
- [维护与发布](../CONTRIBUTING.md#发布到-pypi)说明如何构建和发布 wheel。[AGENTS.md](../AGENTS.md)列出本仓库的编码代理约定。
