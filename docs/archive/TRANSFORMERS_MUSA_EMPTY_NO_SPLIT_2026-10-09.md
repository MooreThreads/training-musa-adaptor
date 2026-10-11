# 空 no-split 匹配的加载规划修复（2026-10-09）

## 实际结果

新 ID `transformers.loading.empty-no-split-balance` 已使 12 个原始失败通过：
DepthProModelTest 3、SamVisionModelTest 3、SamModelTest 3、SamHQVisionModelTest 3。
各组包括 CPU offload、bin disk offload、safetensors disk offload。
最终 JUnit 为 **12 passed / 0 failed / 0 skipped**；没有修改模型测试或内存预算。

相关加载/门控测试 57 passed；真实 planner 独立预算检查和 4 组 BFS/tied-weight
CPU/disk 分配检查通过。静态检查、mypy（53 源文件）通过。

## 根因与 patch

HF `transformers.integrations.accelerate.get_balanced_memory` 遍历实际模块，寻找
`no_split_module_classes` 对应的不可拆分块，再计算最大块预留空间。
DepthPro 等模型声明的类在当前配置的实例中全部缺席，集合为空，上游对空集合调用
`max()` 抛出 `ValueError`，模型尚未进入加载/dispatch。

使用普通 AttrPatch 捕获原 helper；只在 MUSA 栈、类列表非空且实际实例中没有任何匹配类
时，将本次调用的 `no_split_module_classes` 规范化为空列表。原 helper 执行一次，继续
计算平均叶模块预留、quantizer 大小、low_zero 和用户预算；模型的声明字段不被改写。
若至少一个类实际存在，参数对象原样传递，保留全部原始约束。None/空列表原样透传。
异常不捕获、不重试，没有 tensor 数据复制或设备规约。

注册必须先于 `transformers.loading.offload-bfs-fallback`，让 BFS 工厂捕获已修复的
`get_balanced_memory`；否则原有 helper 身份检查会拒绝 BFS。已有 4 组真实 BFS 验证
确认二者组合仍正常。未新增别名扫描，也没有复制 planner 或修改 engine。

成本为每次加载规划额外遍历模块直到首个匹配项，最坏 O(模块数)，不会增加训练每步算子。
本轮不宣称模型加载速度提升；设备仍有共享训练负载，未作稳定吞吐基准。

## 源码审计与 gate

以下五个版本的完整 `get_balanced_memory` 源码相同，均缺少空集合保护：

| HF 版本 | commit |
| --- | --- |
| v5.15.0 | `5eddc12edfaf8cafde8c9bae4ccb12f8a139b4f9` |
| v5.15.1 | `550d7b3834670483a4df436541272c055dc364bf` |
| v5.16.0 | `93d1bcfbd2af5798e2f66bf7955e31a537902b64` |
| v5.16.1 | `93c8b7b485963a10800c91f55304db6be211c2bd` |
| v5.17.0 | `856157a2f3e9594954310df18fdccc31ffddebe9` |

函数文本 SHA256：`7c3d4b977906349e8ef9ef60d0a910865a0b57c604f3f6a8671cfb80ed2576e2`。
实际调用方 `_get_device_map` 传入模型 `_no_split_modules`；原有 helper 的参数顺序、
返回预算字典、mean-leaf reserve 与 low_zero 保留。
运行 gate 保守限定 Transformers 5.16.1 / torch_musa 2.7.1；源码一致不等于跨版本设备验收。
已测相邻版本拒绝、5.16.1rc1 拒绝、5.16.1 与 vendor 后缀接受。其他版本未宣称支持。
实际栈 torch 2.7.1、torch_musa 2.7.1、Accelerate 1.12.0、MTT S5000。

## 独立预算验证

两层 Linear 各占 80 和 24 bytes，总计 104；两叶平均 52 bytes。
两个 GPU 预算均为 1000、CPU 为 2000：

- 缺席类：GPU0 为 `104 // 2 + int(1.25 * 52) = 117`，GPU1 保留 1000。
- 存在 Linear（可与缺席类混合）：GPU0 为 `52 + int(1.25 * 80) = 152`。
- low_zero=True：GPU0 为 0，GPU1 保留 1000。

调用后原预算字典、模型 no-split 声明、参数对象及 data_ptr 均不变。
真实 smoke 同时验证已有 BFS 的权重字节、最大 offload 层预留、buffer 和 tied alias。

## 复现与后续

在 adaptor 目录运行：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest \
  tests/test_transformers_model_loading.py tests/test_offload_fallback.py -q
bash scripts/ci/quick-check.sh
python -m mypy src
```

相邻报告 checkout 的 `development/20261009-empty-nosplit/` 保存：
`models.nodes`（12 原始节点）、`fixed/`（冻结源码、manifest、JUnit）、
`source-audit.json` 和五份函数源码、`unit-final.log`、`reserve-smoke.log`。
`run_selected.py` 仍必须显式传入 `development/20261008-baseline/inventory-20260929.jsonl`，
使用 ordinary 模式和新的输出目录；不要用默认的 09-28 inventory。

更新后的 156 节点复验子集为 **68 passed / 86 failed / 2 collection-error**。
这不是全部报告的剩余失败数。全盘 disk 的 12 个节点属于另一个规划/dispatch 问题，
本轮不据此关闭；下一轮应保留预算和真实不可拆分块，逐例追溯全 disk 计划的产生原因。
compile/inductor 继续按当前 torch_musa 2.7.1 范围延期。
