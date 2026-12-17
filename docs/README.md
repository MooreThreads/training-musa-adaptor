# 文档导航

从[项目首页](../README.md)完成安装与首次运行，再按要完成的事情进入对应文档。

| 你要完成的事情 | 阅读入口 |
|---|---|
| 判断项目是否适用于自己的框架和负载 | [能力与兼容性](compatibility.md) |
| 查阅 MUSA 硬件/软件栈能力限制、绕过补丁与对应失败用例 | [MUSA 能力限制清单](MUSA_CAPABILITY_LIMITATIONS.md) |
| 开启、排除补丁或选择 attention 实现 | [配置参考](configuration.md)、[TOML 样例](../examples/configs/training-musa-adaptor.toml) |
| 运行 Megatron-Core / Megatron-Bridge / ms-swift 示例 | [Qwen3-30B-A3B MoE 预训练](../examples/megatron_core/qwen3_30b_a3b/README.md)、[Qwen3-VL 多模态](../examples/megatron_bridge/qwen3_vl/README.md)、[Qwen3 文本 SFT](../examples/megatron_bridge/qwen3_sft/README.md)、[Qwen3.5 系列](../examples/megatron_bridge/qwen35_vl/README.md)、[ms-swift 快速开始](../examples/ms_swift/README.md) |
| 运行 LLaMA-Factory 0.9.5 示例 | [LLaMA-Factory 快速开始](../examples/llamafactory/README.md)、[开发验证](../examples/llamafactory/VALIDATION.md) |
| 理解补丁为何生效、何时生效和如何撤销 | [架构与生命周期](design.md) |
| 开发一个补丁或修改公共机制 | [贡献指南](../CONTRIBUTING.md) |
| 选择正确的测试层级 | [测试与验证](testing.md) |
| 查询某个补丁或 checkpoint 校验的真实验证范围 | [逐 ID 台账](PATCH_LEDGER.md)、[checkpoint 校验](CHECKPOINT_VALIDATION.md) |

用户指南说明当前使用方法，源码定义实际行为，台账记录验证范围。
2026-11-24 起不再维护 `docs/archive/` 归档目录：历史结论已并入台账与各文档的行内
说明，一次性实验证据放任务临时目录，文档中只保留带日期与环境的简明结论。
Coding agent 的工作约束另见 [AGENTS.md](../AGENTS.md)。
