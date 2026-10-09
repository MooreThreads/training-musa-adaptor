# MaskFormer 双初始化入口的 ZeRO 修复（2026-10-09）

## 修复范围

原始 `MaskFormerModelTest::test_resize_embeddings_untied_with_deepspeed` 在父初始化器
对分片后的FPN子权重执行Xavier时失败。该原始节点现已通过，退出码0。

同一上游文件有两个独立父初始化器，本轮分别注册：

- `transformers.maskformer.zero3.initialize-detr-children`
- `transformers.maskformer.zero3.initialize-main-children`

DETR入口仅处理SmallConv mask head中的Conv2d、attention map的q/k投影、learned
position的row/column embedding。main入口仅处理可选input_projection、FPN stem/proj/
conv指定权重及MLP head中的Linear。原代码本身在小head内遍历Conv2d/Linear，补丁
保持这一范围，不递归gather整个检测器。

按参数身份去重，排除外层gather已持有的参数，在modifier_rank=0上下文调用完整
原函数并广播rank0修改、重新分片。`input_projection=None`不构造或gather额外对象；
FPN只初始化weight的分支不扩大为bias/norm初始化。BatchNorm特殊初始化、loss buffer、
原公式、HF初始化标志、RNG与非ZeRO路径都继续由原函数负责。

## 验证

环境：MTT S5000、torch/torch_musa2.7.1、DS0.19.7、HF5.16.1。

- 原始ZeRO节点：1 passed，初次冻结源码在fixed/，补充局部列表类型注解后的最终源码在accepted/。
- 普通分割头、带标签前向、hidden states和训练：4 passed，无skip；维护台账283 passed。
- 新补丁与既有ZeRO/独立性回归：357 passed，包含两gate、两个父分支隔离、空projection、
  外层所有权和原异常清理。
- 真实两rank：十种实际模块/条件×外层gather有/无，加buffer-only loss分支，42条rank
  场景记录，退出码0。所有参数、buffers与原初始化器逐位一致，CPU/MUSA RNG与跨rank
  参数一致，退出后恢复分片。
- 重点覆盖：无projection时所有参数不变；FPNLayer只改proj而不改block；原BN权重分布
  与running stats；loss权重末项eos_coef；MLP前向与未分片参考逐位一致。

两rank脚本主动销毁process group，不宣称修复默认退出顺序。本轮未完成完整多rank
训练、optimizer更新或新进程checkpoint恢复；初始化collective成本也尚无大模型基准。

## 多版本源码核查

两个父初始化器和八种实际子模块构造器在下列四版分别一致，已保存源码、commit与SHA256：

| HF tag | commit |
| --- | --- |
| v5.15.1 | 550d7b3834670483a4df436541272c055dc364bf |
| v5.16.0 | 93d1bcfbd2af5798e2f66bf7955e31a537902b64 |
| v5.16.1 | 93c8b7b485963a10800c91f55304db6be211c2bd |
| v5.17.0 | 856157a2f3e9594954310df18fdccc31ffddebe9 |

gate限定HF==5.16.1 / DS==0.19.7 / torch_musa==2.7.1，其他HF版本仅源码审计。
FPNConvLayer虽为nn.Module，仍以数字名称注册子层，补丁使用原get_submodule("0")契约；
MLP虽然保存Python列表，也已注册PredictionBlock，按原modules遍历其Linear。
不改变上游模块注册/序列化结构。

## 复现与证据

在adaptor目录：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_zero_shape_children.py tests/test_zero_mamba.py tests/test_zero_blt.py tests/test_zero_frozen_bn.py tests/test_transformers_zero_init.py tests/test_transformers_model_zero_gates.py tests/test_patch_independence.py -q
# PYTHONPATH包含本包src和相邻transformers/src
MUSA_VISIBLE_DEVICES=4,5 TORCH_DEVICE_BACKEND_AUTOLOAD=1 python -m torch.distributed.run --standalone --nproc_per_node=2 tests/zero_maskformer_smoke.py
```

相邻checkout `transformers-musa-report/development/20261009-zero-maskformer/` 保存
fixed/、source-audit.json与逐版本源码、regression.log、two-rank.log、ordinary.xml。
原始失败可在zero-remaining/current追溯。普通回归与两rank初始化结果分开登记，
不把单rank前向/训练通过推广为完整ZeRO训练。

本批ZeRO剩余三项现关闭MaskFormer，还剩DiffusionGemma resize元数据和CSM上游
测试布尔调用问题。后续先核对真实Parameter与配置在resize前后的变化、测试调用链，
不通过放宽断言、伪造维度或改模型方法接受布尔调用来关闭。完整09-29非compile目标
仍继续，不能以本批子集代替全量验收。

完整baseline-active最近观测为546 passed / 72 failed / 404未观察，是跨轮次冻结
源码索引，不代表当前源码全量通过率；MaskFormer原始节点已同步为通过。

最终阶段为Conv2d/Linear混合叶列表补充类型注解；与两rank验收版本相比，工厂及内部
函数运行字节码一致（annotation-check.json）。最终原始节点仍以accepted/的冻结源码复测。

最终accepted/原始节点通过；整仓quick-check、mypy 55个源码文件及git diff --check通过。
