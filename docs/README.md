# 文档导航

从[项目首页](../README.md)完成安装与首次运行，再按需要进入以下文档。

| 你要完成的事情 | 阅读入口 |
|---|---|
| 向团队介绍项目设计、使用与开发方式 | [团队分享讲稿](team-introduction.md) |
| 判断项目是否适用于自己的框架和负载 | [能力与兼容性](compatibility.md) |
| 开启、排除补丁或选择 attention 实现 | [配置参考](configuration.md)、[TOML 样例](../examples/configs/training-musa-adaptor.toml) |
| 在 Transformers / Trainer 中使用 | [Transformers 指南](guides/transformers.md) |
| 运行 Megatron-Bridge 多模态示例 | [Qwen3-VL 示例](../examples/megatron_bridge/qwen3_vl/README.md)、[Qwen3.5 系列专用 Python / bash 入口](../examples/megatron_bridge/qwen35_vl/README.md) |
| 补依赖并拉起 Qwen 系列（RC5 更新版，2026-10-26） | [环境与训练 SOP](archive/MEGATRON_BRIDGE_QWEN_SOP_2026-10-26.md) |
| Bridge 0.6.2 + Core 0.19 适配验收（2026-11-03） | [适配验证记录](archive/MEGATRON_BRIDGE_0.6.2_ADAPTATION_2026-11-03.md) |
| Bridge 0.6.2 四模型实测训练 SOP（2026-11-03） | [实测 SOP](archive/MEGATRON_BRIDGE_QWEN_SOP_2026-11-03.md) |
| RC5 旧版镜像（2026-10-16）的拉起记录（已不支持） | [RC5 SOP](archive/MEGATRON_BRIDGE_RC5_QWEN_EXAMPLE_2026-10-19.md) |
| 理解补丁为何生效、何时生效和如何撤销 | [架构与生命周期](design.md) |
| 判断补丁是否应用、定位错误 | [诊断与排障](troubleshooting.md) |
| 开发一个补丁或修改公共机制 | [贡献指南](../CONTRIBUTING.md) |
| 选择正确的测试层级 | [测试与验证](testing.md) |
| 包版本策略与上游版本范围 | [版本契约核查](versioning.md) |
| 构建 wheel 并验证发布入口 | [构建与发布验收](releasing.md) |
| 查询某个补丁的真实验证范围 | [逐 ID 台账](PATCH_LEDGER.md) |
| 追溯特定实验、review 或源码审计 | [证据归档](archive/README.md) |

用户指南说明当前使用方法，源码定义实际行为，台账记录验证范围。
带日期的归档保留当时的环境和结论；其中的计划、问题数量和历史命令不代表当前支持状态。
Coding agent 的工作约束另见 [AGENTS.md](../AGENTS.md)。
