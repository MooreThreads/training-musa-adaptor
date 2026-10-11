# Higgs CPU offload 剩余失败诊断（2026-10-10）

原始 `HiggsAudioV2TokenizerModelTest::test_cpu_offload` **仍失败**。本轮用相同冻结适配源码区分了两个独立问题，没有放宽预算、修改 no-split 或伪造设备映射。

## 导入边界

原始 pytest 入口下，`transformers.loading.single-device-map-metadata` 为 pending，而预算后备分配、empty-no-split 和 tied-disk 补丁均 applied。加载已成功，但上游单设备路径没有发布 hf_device_map，最终 AttributeError。

只作诊断时显式先 import torch 再进入 pytest，元数据补丁 applied，原始节点继续失败：实际映射只有 cpu，测试要求同时出现 GPU 0 和 cpu。因此不能把补齐元数据等同于实际 offload 成功，也不能将 Torch-first 诊断计为原始入口通过。

## 原预算下无有效混合分配

在真正被 modeling_utils 使用的 `_get_device_map` 绑定处记录了输入与输出：

| 项目 | 字节 |
|---|---:|
| 模型总大小 | 3,839,428 |
| 测试首个 GPU 预算（80%） | 3,071,542 |
| CPU 预算 | 7,678,856 |
| 不可拆分 quantizer | 3,370,008 |
| quantizer 相对 GPU 预算的缺口 | 298,466 |

quantizer 类型为 HiggsAudioV2TokenizerResidualVectorQuantization。即使不考虑其它驻留模块，这个原声明不可拆分模块也不能在该 GPU 预算内执行；实际分配 `{"": "cpu"}` 并非虚假映射。原日志还提示 offloaded layer 的 buffer 为 3,170,328 字节，应在后续内存分析中考虑，不能直接打开 offload_buffers 来改变原配置。

## 下一步指导

- 导入边界 pending 是独立的适配限制，需在保留普通 AttrPatch 生命周期、所有权与撤销契约的前提下处理。不能为弥补时机遗漏增加无边界的全模块扫描，也不能只改测试启动顺序便宣布任意导入顺序支持。
- 即使该边界修复，这个原节点的 80% 预算仍不成立。应向上游提供此精确尺寸证据，为该模型选择能满足 no-split/峰值暂存约束的测试预算；生产 patch 不应悄悄增加用户预算或伪造混合设备。
- 若要研究更细粒度 offload，必须先证明量化模块各部分可拆分、buffer/方法直接访问能被 hook 正确处理，并验证数值、状态、梯度与峰值内存；不能直接删除 no-split 声明。

证据需相邻报告 checkout：`development/20261010-offload-import-order/current/`（冻结源码、原始 JUnit 与补丁状态）、`torch-first.log`（诊断仍失败）、`budget-final.json/log` 与 `conclusion.json`（真实尺寸及结论）。最初 budget 探针只替换定义模块，未捕获已绑定到 modeling_utils 的函数，产生空记录；该失败诊断保留，最终数据来自实际调用绑定。

环境为 Transformers 5.16.1 commit 93c8b7b485963a10800c91f55304db6be211c2bd、torch/torch_musa 2.7.1、MTT S5000。上述结论只针对该配置与预算，不推广为所有 Higgs offload 不可用。
