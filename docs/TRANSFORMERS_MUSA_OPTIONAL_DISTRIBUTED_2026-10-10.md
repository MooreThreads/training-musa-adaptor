# Transformers 可选分布式导入修复与本轮收尾（2026-10-10）

本轮修复 DTensor 补丁在 `torch.distributed` 不可用时仍导入其内部模块的问题；原始导入测试已通过。完成此轮后按用户要求暂停，不启动下一批适配。本文不宣称剩余 Transformers 用例已经全部通过。

## 修复与边界

涉及已有 ID：`transformers.dtensor.shard-size-offset`、`transformers.dtensor.strided-shard.classification`。
两个工厂先读取 `torch.distributed.is_available()`；模块不存在或能力不可用时，Hook 返回 False、AttrPatch 工厂返回 None，且不查询 MUSA、不导入 DTensor、不修改目标或所有权记录。分布式能力可用时，内部依赖损坏仍传播原始异常，不以宽泛异常捕获掩盖问题。

原有切片算法、方法签名、所有权处理和版本门控均不变：HF >=5.14,<5.18；size/offset 为 torch >=2.7,<2.8，strided classification 为 torch ==2.7.1；两者均限定 torch_musa ==2.7.1。

本轮核对固定提交源码：

| 项目 / 版本 | commit | 相关契约 |
|---|---|---|
| PyTorch 2.6.0 | `1eba9b3aa3c43f86f4a2c807ac8e12c4a7767340` | is_available 检查 `_c10d_init` |
| PyTorch 2.7.1 | `e2d141dbde55c2a4370fac5165b0561b6af4798b` | 同上 |
| PyTorch 2.8.0 | `ba56102387ef21a3b04b357e5b183d48f0afefc7` | 同上 |
| Transformers 5.14.0 | `2fa8c195a03938aa148febcc5a696435b4327a47` | sharding_utils 无条件导入 DTensor |
| Transformers 5.15.1 | `550d7b3834670483a4df436541272c055dc364bf` | 使用分布式能力保护导入 |
| Transformers 5.16.1 | `93c8b7b485963a10800c91f55304db6be211c2bd` | 同上；本轮实际验收版本 |
| Transformers 5.17.0 | `856157a2f3e9594954310df18fdccc31ffddebe9` | 同上 |

因此本次修复不等于 HF 5.14 在无分布式构建下可完整导入；该版本上游自身无保护的导入仍是限制。相邻 PyTorch 版本仅核对能力 API，不扩大硬件支持范围。

## 验证与证据

环境：torch / torch_musa 2.7.1，Transformers 5.16.1（上述 commit），MTT S5000。证据位于相邻报告 checkout 的 `development/20261010-image-remaining/`，独立检出本仓库时需另取报告目录。

- 原始 `tests/utils/test_import_utils.py::test_import_without_torch_distributed`：1 passed，见 `import-fixed/` 的冻结源码、命令和 JUnit。测试通过子进程模拟分布式不可用，不是另编译 USE_DISTRIBUTED=0 的 torch 二进制验收；精确 nodeid 以 `import-node.txt` 为准。
- 原始 `tests/utils/test_distributed_sharding_utils.py`：14 passed，见 `sharding.log`、`sharding.xml`。覆盖真实张量切片与 FakeMesh，不代表多 rank collective 验收。
- `python -m pytest tests/test_transformers_dtensor.py -q`：11 passed；覆盖缺失/不可用能力提前拒绝及可用能力下损坏依赖错误传播，见 `dtensor-unit.log`，收尾与台账合并重验 377 passed，见 `final-unit.log`。
- `bash scripts/ci/quick-check.sh`、`python -m mypy src`：通过；后者检查 69 个源码文件。
- `distributed-availability-audit.json`、`hf-distributed-guard-audit.json` 保存固定源码地址与哈希；相关源码片段保留在同目录。

## 图像相关剩余节点的复验

本轮最初选择 8 个原始节点，结果 4 passed / 4 failed；修复导入后，8 个唯一节点的最新结果为 5 passed / 3 failed。timm 已升级、codec 已修复的环境变化已纳入实际复测。

| 节点 | 本轮结果与处理 |
|---|---|
| timm_wrapper CPU offload、disk offload bin/safetensors | 3 passed，无需新增 patch |
| TVP batched backend equivalence | passed |
| 无分布式能力导入 | 修复后 passed |
| Fuyu device handling torchvision | 真实设备类型 musa 与测试硬编码 cuda 不同，保留失败，不伪造设备 |
| TVP 单样本 backend equivalence | 两条 resize 路径均在 CPU；uint8 插值舍入差 1，do_rescale=False 后经 std 归一化放大到约 3.82699585，保留失败 |
| video_utils torchvision 读取 | 实现显式请求 TCHW，实际 (243,3,360,640)，测试要求 THWC；不是 codec 解码失败，保留失败 |

TVP 诊断见 `tvp_device_probe.py/json` 与 `tvp-device.log`：PIL/torchvision 输入输出均在主机，resize 有 168 个元素相差 1。无需引入 MUSA 数值 patch。上述三项需要核对/修正上游测试或接口契约后再评估，不修改生产像素、布局或设备语义来消除断言，不放宽测试容差。

## 范围审计修正

`run_selected.py` 记录 `TRANSFORMERS_TEST_DEVICE` 与 `RUN_SLOW`；审计排除明确的 CPU 对照，旧冻结 manifest 不改写，以独立 `evidence-context.json` 补充已知 CPU 命令来源。

按真实调用链补充 3 个 deferred_compile 覆盖：continuous batching 的 SDPA/default_compile_level=1 路径；`test_cpu_offload_doesnt_compile` 中先运行 GPU static-cache 编译；`test_export_falls_back_to_torch_implementation` 在 export 前显式 torch.compile(fullgraph=True)。原始 JUnit 结果保留，选择器在启动前拒绝这些节点。覆盖表位于报告目录 `development/20261009-full-scope-audit/scope-overrides.json`；拒绝行为见 `runner-scope-validation.json`。

跨冻结快照最新观察统计（不是当前工作区一次全量回归）：

| 口径 | passed | failed | 未观察 | skipped |
|---|---:|---:|---:|---:|
| 原始 active 1022 节点 | 895 | 92 | 32 | 3 |
| 应用 compile 覆盖后 active 1019 节点 | 895 | 91 | 30 | 3 |

deferred_compile 从 497 变为 500；排除 1 份 CPU 对照 manifest。完整剩余项继续保存在审计 observations 中，本轮不扩展到下一批修复。未运行性能基准，无性能提升声明。
