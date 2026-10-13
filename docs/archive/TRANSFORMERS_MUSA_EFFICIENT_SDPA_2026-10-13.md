# Efficient SDPA 候选撤回与 FA2 复核（2026-10-13）

本记录取代上一轮“Efficient 缺口已修复”的结论。整体适配仍未完成。

## Efficient-only 候选撤回

原始 `TestAttentionImplementation.test_gqa_in_sdpa_uses_a_fused_kernel` 明确排除 Math，
要求融合后端。候选 `torch.ops.sdpa.efficient-small-ops` 直接执行 matmul/softmax，
绕过后端限制，虽使四个节点返回 passed，却没有提供 Efficient kernel。
因此上一轮 4 passed 不能作为这三个 Efficient 节点关闭的证据；此前 Flash256 的独立
FA3 验收仍有效。普通小算子替换仅适用于调用契约允许数学实现的路径。

候选还有未覆盖的语义问题：bool 全屏蔽行使用有限最小值会得到均匀权重；
半精度矩阵乘法会在 scale 前舍入或溢出；GQA 被等 head 数预检排除；
mask/causal 组合和输出 dtype 未经完整验收。603 项相关测试通过和单个前向
对照不能证明这些契约，也不能证明融合后端存在。

已撤回该候选函数、注册 ID、候选专用测试和台账新增行。原生 Efficient-only 拒绝行为
应保留；不修改上游测试，不把该缺口归入 compile 延期。
候选完整差异保留在相邻报告 `development/20261013-candidate-contract-review/withdrawn-candidates.diff`。

## FA2 历史失败复核

本轮初始按 09-29 报告再次选中的四个 FA2 continuation 节点已经在 10-08 修复：
AXK1、LongcatFlash 的通过证据在 `20261008-fa-width/models-width12-48`；
DeepSeekV3、Kimi-K2.5 的通过证据在 `20261008-mla-stages/related-fixed`。
当前 `observations.jsonl` 四项均为 passed。

实际 HF flash integration 已将 V 补齐到 Q/K 宽度。模型配置中的 48/32、12/8
不能推导为 bridge 的真实输入不等宽，见[已有源码及输入审计](TRANSFORMERS_MUSA_FA2_WIDTHS_2026-10-08.md)。
本轮新增不等宽候选仍被 `k.shape != v.shape` 拒绝，直接 helper 测试绕过了该边界，
不能证明真实入口支持。因此也撤回本轮不等宽扩展及其 helper 测试；保留原有已验证
12/48 等宽填充、梯度和 paged 支持。

## 后续验收要求

下一批必须从最新 active 非 passed 清单选取，而不是再次修复原始报告中的历史签名。
显式后端需求必须检查真实 provider/dispatch；数值比较至少覆盖前反向、全屏蔽行、
AMP、RNG 和输入拒绝。torch.compile/Inductor 延期规则仍见 [AGENTS](../../AGENTS.md)。
