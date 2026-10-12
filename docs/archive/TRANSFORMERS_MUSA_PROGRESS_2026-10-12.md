# 2026-10-12 原始失败清单进度核对

本记录更新的是 2026-09-29 原始失败节点的跨轮最近观察，不是当前工作树的完整测试报告。
整体目标尚未完成；本地替代模型、独立数值对照和 adaptor 单测不计入原始节点 passed。

## 最新逐节点观察

重新检查并运行相邻报告的 `development/20261009-full-scope-audit/audit.py`：扫描到 156 份
selected-v2 冻结源码 manifest，排除 7 份显式 CPU 对照，JUnit 解析错误为0。

| 当前范围 | 最近观察数 |
|---|---:|
| active passed | 916 |
| active failed | 99 |
| active skipped | 3 |
| active not-observed | 1 |
| deferred_compile | 500 |

与上次清单相比，唯一 outcome 改变的是
`TestAttentionImplementation.test_gqa_in_sdpa_uses_a_fused_kernel_0`：failed→passed，
证据来自 provider 所有权修复后的原始节点复跑，见 [SDPA 验收](TRANSFORMERS_MUSA_SDPA_FUSED_ASSESSMENT_2026-10-12.md)。
其它修复虽然改善了真实模型能力，或越过旧异常暴露后续错误，但不能因此将原测试计成通过。

99 个 failed 的原始分类仍包括：其他/待复核56、DeepSpeed测试启动器配置17、gated模型权限7、
accelerate device_map 6、flash内核/仓库4、图片/处理器依赖2、eager/SDPA数值2，以及
exporter版本、ZeRO resize、依赖缺失、HF限流、账号/网络各1。分类沿用原报告，后续归因记录
可能更精确，不用这张分类表替代具体异常证据。唯一 not-observed 是 W&B hyperparameter search，
原基线因无 API key 失败；当前不重跑需要凭据的外部服务，也不将它标为已通过。

FP8/GGUF 文件级 collection failure 不能由几个子节点或恢复收集自动改成整文件通过。
原始节点的 skipped 保留 skipped，未用扩大 skip 或撤销用例来减少 failed 计数。

## 后续优先级

1. 对仍标“其他/待复核”的节点持续区分实际适配缺口、上游契约漂移与环境前提。已有证据的
   配置遗漏、CPU残差、设备期望和旧API问题不重复新增生产 workaround。
2. 继续处理实际调用边界：offload 单设备 metadata 的 framework-first 导入遗漏尚有范围限制；
   外部设备规范只能解决测试设备标识，不能假装消除真正的导入生命周期缺口。
3. 对未覆盖的原始量化 checkpoint、mask/Efficient后端和训练路径，分别取得实际能力证据。
   已验证的本地 FP8 MiniMax 双卡推理与恢复，不代替远程全部权重或训练验收。
4. 所有原始非 compile 节点闭环前，不标整体完成。当前 torch_musa2.7.1 的 compile/Inductor
   继续按 AGENTS 规则延期；普通 eager JIT、graph、export 不仅凭名称延期。

本轮证据在相邻报告 `development/20261012-current-inventory/`：旧观察清单备份、audit.log、
changes.json、result.json。权威逐节点输出仍是 `development/20261009-full-scope-audit/observations.jsonl`，
每行关联冻结 manifest/JUnit。统计是不同快照的最近观察，不能解释为本轮重跑了全部1517个失败。


## 后续逐节点工作矩阵

纳入图像整数参数原始节点通过后，最新跨快照观察为 **917 passed、98 failed、3 skipped、
1 not-observed**，deferred_compile 仍500。扫描164份冻结manifest，排除7份CPU对照，解析错误0。
该更新不改原始基线，也不将独立模型对照变为原测试通过。

相邻报告 `development/20261012-residual-matrix/matrix.jsonl` 对102个 active 非passed条目逐一
记录 node、observed、triage、next_action、review_record、JUnit证据和 closed=false。
分类并不意味着问题已关闭；源码证据、部分图像对验证、环境前提与实际失败分别保留。

| 后续类别 | 节点数 |
|---|---:|
| `export_api_version_gap` | 2 |
| `external_access` | 8 |
| `needs_further_analysis` | 19 |
| `test_contract_evidence` | 15 |
| `kernel_api_or_build_request` | 2 |
| `test_batch_configuration` | 17 |
| `test_api_source_evidence` | 3 |
| `device_label_expectation` | 2 |
| `needs_budget_or_dispatch_analysis` | 16 |
| `infeasible_test_budget` | 3 |
| `test_reference_sensitive` | 1 |
| `test_contract_after_fix` | 1 |
| `checkpoint_configuration` | 2 |
| `partial_expectation_evidence` | 2 |
| `missing_test_dependencies` | 1 |
| `partial_collection_scope` | 2 |
| `skipped_not_validated` | 3 |
| `missing_efficient_backend` | 3 |

仍有19项需要进一步根因分析，16项需要逐配置预算/dispatch分析。不能因为其它模型预算不足，
就批量归因所有offload失败；也不能因为固定输入CPU/MUSA一致就认为整个模型或训练均通过。
矩阵中的export API gap与缺少Efficient后端仍保持active，不混入compile延期。

环境补查通过importlib与ctypes库发现接口执行：phonemizer包未找到，espeak/espeak-ng动态库
均未发现；这是当前环境可发现性的证据，不是用stub伪造依赖后的通过。该项后续需要真实依赖栈。

可复现入口和汇总分别在同目录build.py、summary.json、audit.log。所有剩余节点都保持开放，
后续优先按矩阵定位可执行的缺口；本轮未新增生产patch，也未提交。
