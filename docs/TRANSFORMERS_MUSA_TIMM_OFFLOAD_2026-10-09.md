# Timm wrapper offload 执行设备修复（2026-10-09）

## 结果

新增 `transformers.timm-wrapper.offload-execution-device`。
PE AudioVideo Encoder的原始CPU offload、bin disk offload、safetensors disk offload
三节点全部通过：**3 passed / 0 failed / 0 skipped**，没有修改预算或上游测试。
相关加载、属性、版本门控及真实生命周期测试 **75 passed**。
quick-check、mypy（53源文件）、diff whitespace及新增文档链接检查通过。

## 根因

TimmWrapperModel / TimmWrapperForImageClassification.forward 执行
`pixel_values.to(self.device, self.dtype)`。继承的ModuleUtilsMixin.device直接读取
第一个参数的device；Accelerate按原计划offload子模块后，该参数为meta。

因此实际图像输入被转为meta（原失败形状[288,3,14,14]），下一层AlignDevicesHook再把
输入搬到MUSA时，报 `Cannot copy out of meta tensor; no data!`。
这不是缺少checkpoint权重，不能用空tensor替代输入或重新随机初始化模型解决。

## 局部 patch 与边界

仅覆盖 `TimmWrapperPreTrainedModel.device` 属性，使用普通AttrPatch保留继承descriptor。
先调用原getter；仅当返回meta且当前wrapper直接挂载真实Accelerate AlignDevicesHook，
并且hook.execution_device为MUSA或当前MUSA栈的非负整数设备编号时，返回执行设备。
原getter的异常、setter/deleter/docstring保留，engine撤销后恢复原继承关系。

读取的是已经生效的dispatch元数据，不创建新device_map，不搬动权重、不修改hook或预算。
`parameter.device`仍描述真实存储，仍可为meta；只有符合条件的Timm wrapper的
`model.device`描述执行目的地，以满足其现有前向代码。
其他模型类不受影响，普通CPU/MUSA参数、没有hook的meta模型、外部自定义hook、
没有MUSA执行目标的hook均保持原属性。SequentialHook组合未新增支持，不能据此声称
所有自定义offload组合都已验证。

这不放宽Timm的no-split约束，也不会修复前轮记录的预算不足导致全disk问题。
不从CUDA或CPU参数设备推断MUSA执行目的地。只在实际MUSA可用时安装。

## 验证与成本

- 16组初始属性/门控：meta与非meta、整数/字符串/device对象、无hook/外部hook、
  非MUSA执行目标；descriptor属性保留、继承撤销、版本拒绝不执行工厂。
- 后续补齐原getter异常透传和不满足条件时拒绝安装。
- 真实ResNet18 Timm wrapper（num_labels=3，输入[2,3,32,32]）：原MUSA模型作为参考，
  conv1权重offload CPU，其余子模块MUSA；底层原device仍为meta，修复后的wrapper
  device为MUSA。重复两次前向逐位一致，每次结束conv1.weight仍为meta，hf_device_map不变。
- 移除hook后权重全部离开meta，model.device恢复为实际首参数device；移回MUSA再执行
  仍逐位一致；将无hook模型转meta后，device仍为meta，没有虚构物化状态。
- 三个原始PE AudioVideo用例同时覆盖实际输出数值对照与权重分配检查。

每次属性访问只增加常量级Python元数据判断；没有tensor复制、扫描、主机同步或新kernel。
输入的正常设备/dtype转换仍由原Timm forward和Accelerate负责。
未做吞吐测量，不宣称性能提升；上述是offload推理生命周期，不能替代分布式训练验收。

## 版本源码审计

运行gate为 Transformers==5.16.1 / Accelerate==1.12.0 / torch_musa==2.7.1。
下列HF版本的两个Timm forward和ModuleUtilsMixin.device分别完全一致：

| HF版本 | commit |
| --- | --- |
| v5.15.1 | `550d7b3834670483a4df436541272c055dc364bf` |
| v5.16.0 | `93d1bcfbd2af5798e2f66bf7955e31a537902b64` |
| v5.16.1 | `93c8b7b485963a10800c91f55304db6be211c2bd` |
| v5.17.0 | `856157a2f3e9594954310df18fdccc31ffddebe9` |

PyPI官方sdist的Accelerate1.10.0、1.11.0、1.12.0经SHA256校验后，核查
AlignDevicesHook.__init__、pre_forward、detach_hook；三个方法在这些版本分别完全一致。
execution_device明确是pre_forward发送输入和装载权重的目的地；detach_hook负责恢复原设备。
源码证据不代替跨版本硬件验收，gate未扩到其他版本。

测试覆盖HF下邻版本、rc、vendor后缀、上邻版本，Accelerate1.11/1.13以及MUSA2.7.2拒绝。
实际环境torch/torch_musa2.7.1、HF5.16.1、Accelerate1.12.0、MTT S5000。

## 证据与复现

相邻 `transformers-musa-report/development/20261009-timm-offload/`：

- `models.nodes` / `fixed/`：三原始节点，冻结源码、manifest、JUnit与返回码。
- `unit-final.log`：75项最终回归。
- `lifecycle.log`：真实ResNet18 offload和hook移除。
- `source-audit.json`及逐版本函数源码：HF四版本审计。
- `accelerate-audit.json`及三份hooks.py：sdist URL/SHA256、hook方法hash和执行目标检查。

在adaptor目录：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest \
  tests/test_timm_offload_device.py tests/test_transformers_model_loading.py tests/test_offload_fallback.py -q
bash scripts/ci/quick-check.sh
python -m mypy src
```

156节点复验子集更新为 **74 passed / 80 failed / 2 collection-error**。
这不是完整测试报告的剩余数；原始全量目标继续推进，compile/inductor仍按当前栈延期。
