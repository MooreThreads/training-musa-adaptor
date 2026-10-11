# T5Gemma2 / Whisper / Siglip2 的 ZeRO 子参数初始化（2026-10-09）

## 已修复的问题

三个初始化器在 ZeRO 已分片子模块后读取或写入其完整权重，而既有通用边界只 gather
当前模块直接参数。本轮增加三个普通 AttrPatch，位于 zero_init_shapes.py：

| ID | 原始失败 | gather 范围 |
| --- | --- | --- |
| transformers.t5gemma2.zero3.initialize-shape-children | classification out_proj.shape[0] 为0，求负次幂失败；两个resize节点 | 分类头out_proj的weight/bias |
| transformers.whisper.zero3.initialize-shape-children | 空位置embedding只有一维，sinusoids缺channels；一个节点 | WhisperEncoder.embed_positions.weight |
| transformers.siglip2.zero3.initialize-shape-children | attention子投影为空，xavier无法计算fan-in；Lfm2VL两个节点 | 原Siglip2特殊分支读取的有限参数，详见下文 |

五个原始单rank ZeRO resize节点均已通过，进程退出码0。没有修改测试断言或添加skip。

Siglip2覆盖：VisionEmbeddings的位置embedding、Attention的q/k/v/out weight和bias、
MLP两层的weight和bias、pooling probe及MultiheadAttention的in_proj weight/bias、
ForImageClassification的classifier.weight。其余普通层、buffer和全模型参数不递归gather。

每次按参数身份去重，只选择ds_id参数，排除外层gather已持有的对象。
所有rank进入modifier_rank=0上下文，执行完整原初始化器，再广播rank0修改并重新分片。
原初始化公式、默认dtype、HF初始化guard和RNG调用不变；不从config拼造形状、不跳过
空参数初始化、不把CPU数据搬运作为替代。非ZeRO路径直接调用原函数。
外层写上下文继续负责其参数的广播和释放，本层不抢占所有权。

## 验收

设备MTT S5000，torch/torch_musa2.7.1，DeepSpeed0.19.7，HF5.16.1。

- 原始节点：5 passed（T5Gemma2×2、Whisper×1、Lfm2VL×2）。
- 新补丁与既有ZeRO回归：249 passed；包括版本门控、无关参数排除、外层持有、异常清理。
- 三模型普通前向/训练：6 passed，无skip；维护台账273 passed，整仓quick-check、mypy 55个源码文件及diff检查通过。
- 两rank MCCL：七种真实模块×无/有外层gather，共28条rank场景记录，退出码0。
  所有参数（包括不该改动的参数）与原初始化器逐位一致，CPU/MUSA RNG状态一致，
  两rank参数一致，退出后重新分片。分类头和MLP前向也逐位一致。
- Whisper位置表另用Python双精度sin/cos公式构建独立参考，按1e-6容差验证完整8×8表，
  不只比较同一个上游helper的两次输出。

两rank脚本主动barrier并destroy_process_group，不宣称修复默认DeepSpeed退出顺序。
没有完成三个完整模型的多rank训练、优化器更新或checkpoint恢复；单rankresize和
两rank局部初始化通过不能替代这些验收。新增collective仅在初始化边界；未测大模型
构造耗时或峰值显存，不宣称性能收益。

## 多版本核查

四个HF版本的三个 `_init_weights` 函数分别一致；七种实际模块构造器也分别一致。
函数与构造器均已读取，并保存源码、commit及SHA256。

| HF tag | commit |
| --- | --- |
| v5.15.1 | 550d7b3834670483a4df436541272c055dc364bf |
| v5.16.0 | 93d1bcfbd2af5798e2f66bf7955e31a537902b64 |
| v5.16.1 | 93c8b7b485963a10800c91f55304db6be211c2bd |
| v5.17.0 | 856157a2f3e9594954310df18fdccc31ffddebe9 |

运行gate保守限定HF==5.16.1 / DS==0.19.7 / torch_musa==2.7.1。
其他HF版本只有源码审计，不宣称设备支持。DeepSpeed所有权沿用既有0.19.7适配契约，
由本轮真实两rank外层持有/分片恢复实验复核。

## 复现与证据

在adaptor目录：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_zero_shape_children.py tests/test_zero_blt.py tests/test_zero_frozen_bn.py tests/test_transformers_zero_init.py tests/test_transformers_model_zero_gates.py -q
# PYTHONPATH包含本包src和相邻transformers/src
MUSA_VISIBLE_DEVICES=4,5 TORCH_DEVICE_BACKEND_AUTOLOAD=1 python -m torch.distributed.run --standalone --nproc_per_node=2 tests/zero_shape_children_smoke.py
```

相邻checkout `transformers-musa-report/development/20261009-zero-shape-children/`：

- fixed/：冻结源码、manifest、五节点JUnit和退出码。
- source-audit.json、constructor-audit.json、逐版本源码：实际接口与调用对象。
- two-rank.log：完整两rank结果；regression.log：249项局部回归。
- ordinary-final.xml：正确节点名下的普通模型/训练回归；首次ordinary.xml因两个不存在的
  test_model节点未收集测试，不能作为通过证据。

完整非compile目标继续；上一轮17个ZeRO剩余项本轮关闭5个，仍有12个。
下一轮优先审计参数化音频Conv1d的weight_norm原参数，再处理Mamba、GroundingDino/
MaskFormer、OmDetTurbo等父初始化器。DiffusionGemma resize及CSM测试调用缺陷保持
单独跟踪，不通过伪造模型参数/方法来关闭。compile延期范围仍见AGENTS.md第9节。

完整baseline-active最近观测为536 passed / 82 failed / 404未观察；这是跨源码快照的
观测索引，不是当前源码全量验收。五个新通过节点已同步；未观察节点仍属于完整目标。
