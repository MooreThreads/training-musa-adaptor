# FX device 常量绑定修复与缓存导出边界（2026-10-09）

## 问题与实现

新增 `torch.fx.device-literal-binding`，目标 `torch.fx.graph:_is_from_torch`。
FX 导入时把原生 device 构造器存入 `_custom_builtins`，MUSA 随后安装公开的
`torch.device` 代理。`CodeGen.add_global` 通过对象比较排除 device 的逻辑因此失效：
它认为旧构造器可直接使用 torch 全限定名，不再绑定 `device` 全局变量，但设备字面量
仍生成 `device(type=...)`。执行导出图时出现 `NameError`。

补丁只在注册项仍持有原生构造器且公开构造器已不同的情况下，把该对象交回原始
namespace/global 绑定路径。其余对象、第三方注册项及恢复原生构造器的情况委托原函数。
不改写生成代码、builtin 注册表、export 参数或缓存行为；工厂不修改目标。
补丁注册在 `torch_ops` 套件，使用现有 AttrPatch 生命周期。

## 验收范围

环境：torch2.7.1、torch_musa2.7.1、Transformers5.16.1
（`93c8b7b485963a10800c91f55304db6be211c2bd`），MTT S5000。

三个原始缓存导出节点中两个通过：

- `DynamicCacheExportPytreeTest::test_export_preserves_sliding_cache_behavior`
- `CacheExportIntegrationTest::test_dynamic_cache_exportability`

`CacheExportIntegrationTest::test_dynamic_cache_exportability_multiple_run` 已越过设备
常量错误，但仍失败于 `torch.export.Dim.DYNAMIC(max=512)`：本机 `_DimHint` 不可调用。
该节点继续记为 active/failed，不归入 compile/inductor 延期项。

专用测试覆盖 CPU/MUSA device 字面量、局部节点名冲突、前反向、pickle 往返以及
CPU strict=False export/执行；另有第三方注册所有权与七个版本门控场景。
最终 FX、double 算子和台账相关回归合计 323 passed，退出码 0，无 skip。
局部节点名冲突不等于参数名冲突：原生 FX2.7 对名为 device 的 placeholder 仍可能
让函数参数遮蔽全局构造器，本补丁不宣称修复该独立问题。早期误用 placeholder 的测试
已按这一事实修正，失败日志保留，最终结果以 unit-corrected.log 和 regression.log 为准。

没有运行 Inductor，也不宣称 compile、所有动态形状或模型吞吐已受支持。
修复在图代码生成阶段工作，不新增逐 tensor 同步或训练算子替换。

## 源码版本核查

| PyTorch | commit | 实际契约与范围 |
| --- | --- | --- |
| 2.6.0 | `1eba9b3aa3c43f86f4a2c807ac8e12c4a7767340` | device builtin 与 add_global 身份排除存在；分类器直接检查模块前缀；仅源码核查 |
| 2.7.1 | `e2d141dbde55c2a4370fac5165b0561b6af4798b` | 分类器改用 _torch_but_not_dynamo；device 绑定契约未变；本机实际验收 |
| 2.8.0 | `ba56102387ef21a3b04b357e5b183d48f0afefc7` | device 绑定契约仍在，重复全局检查从 is 改为 ==；仅源码核查 |

目标 helper 和 CodeGen 调用方均已逐版本阅读，不仅检查符号存在。
运行 gate 保守限定 torch==2.7.1 / torch_musa==2.7.1；相邻版本排除代表未完成设备验收，
不是已经证明不兼容。未来扩大范围需重验代理安装时机、pickle、命名及原始 export。

## 剩余动态 API 项的开发指导

本机 `_DimHint` 是 AUTO/STATIC/DYNAMIC 枚举。dynamic_shapes 校验和约束收集直接识别
枚举成员，DYNAMIC 调用 mark_dynamic，不携带 min/max。因此不能只给枚举添加可调用
包装，忽略 max，或用单一命名 Dim 替代：复用同一命名 Dim 会强制不同 tensor 维度相等，
而动态提示允许根据真实计算推导关系。这会改变用户导出契约。

下一步若回移有界提示，必须一起核查新版提示对象、shape 校验、约束处理与序列化消费方。
验收至少包括：同一提示用于不等长输入时不凭提示强加相等、max=512 边界有效、超界拒绝、
被特化的 DYNAMIC 报错、ShapesCollection 与真实 cache 多次执行。当前没有引入这种
跨 export 子系统的回移，原失败保留供后续选择依赖兼容方案。
独立 CPU 实验已验证：同一 DYNAMIC 提示接受初始长度 3/4 及后续长度 5/6；
同一命名 Dim 则在初始长度 3/4 报维度不相等，证据为 dynamic-api-contract.log。

## 复现与证据

在 adaptor 目录：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_torch_fx.py tests/test_torch_double.py tests/test_ledger.py -q
bash scripts/ci/quick-check.sh
python -m mypy src
```

相邻 checkout 的 `transformers-musa-report/development/20261009-fx-device/` 保存：

- models.nodes：三个原始节点；accepted/：最终冻结源码、环境 manifest 和 JUnit。
- unit-corrected.log：最终专用测试 9 passed；regression.log：相关补丁及台账回归。
- source-audit.json、torch-*-graph.py：固定提交源码和 SHA256。
- fixed/：开发阶段的 2 passed / 1 failed，与最终执行区分保留。

156 节点子集现为 84 passed / 70 failed / 2 collection-error；其中 1 个 failed 是
已记录的 compile 延期项，active 为 84 passed / 69 failed / 2 collection-error。
统计只用于本次已选的子集，不代表全部 09-29 失败范围。
