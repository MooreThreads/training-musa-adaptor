# OmDetTurbo ZeRO 子参数初始化修复（2026-10-09）

## 修复与边界

新增 `transformers.omdet-turbo.zero3.initialize-child-parameters`，包装
OmDetTurboPreTrainedModel._init_weights，位于zero_init_shapes.py。
原始 `test_resize_embeddings_untied_with_deepspeed` 在读取encoder子Linear的
weight.shape[0]后求倒数平方根，由于ZeRO分片形状为0而除零；现在原节点通过，退出码0。

选择的参数均来自原函数实际访问：

- EncoderLayer：fc1/fc2的weight和bias。
- Decoder：encoder_bbox_head与各decoder_bbox_head末层weight/bias；
  encoder_vision_features[0]的weight/bias；启用learn_initial_query时的tgt_embed.weight；
  query_position_head前两层weight；各channel_projection_layers[0].weight。

按身份去重，排除外层gather已持有的参数，使用modifier_rank=0，调用完整原函数并
广播rank0修改。保留先uniform后Xavier的原顺序，不从配置拼造shape，不递归gather
整个检测器；decoder分类头、其他MLP层、norm等未被原分支访问的参数不加入。
语言backbone的text_projection属于直接参数，仍由既有通用初始化边界处理。

## 验证

环境为MTT S5000、torch/torch_musa2.7.1、DS0.19.7、HF5.16.1。

- 原始ZeRO resize：1 passed。
- 新补丁与既有ZeRO/独立性回归：315 passed；维护台账279 passed。
- 普通检测头与hidden states：2 passed；上游训练用例未配置训练而skip，不计为通过。
- 两rank MCCL：encoder/decoder、learned query开/关、外层gather有/无，共16条rank场景
  记录，退出码0。全部参数与原初始化器逐位一致，CPU/MUSA RNG及两rank参数一致，
  上下文退出后恢复分片。
- 另检查encoder初始化范围按原输出维度确定、bbox末层权重/bias为0、未处理分类头保持
  测试设置的值。与原函数逐位/RNG对照保证没有省掉uniform后再Xavier的随机调用。
- 单元覆盖无关参数排除、外层所有权、原异常清理和非ZeRO透传。

两rank脚本显式销毁process group，不声称修复默认退出顺序。本轮不是完整多rank
训练/optimizer/checkpoint恢复验收；初始化collective的耗时和峰值显存尚未做大模型测量。

## 源码版本核查

OmDetTurbo父初始化器、EncoderLayer/Decoder构造器在四版分别一致，已保存实际源码与SHA256：

| HF版本 | commit |
| --- | --- |
| v5.15.1 | 550d7b3834670483a4df436541272c055dc364bf |
| v5.16.0 | 93d1bcfbd2af5798e2f66bf7955e31a537902b64 |
| v5.16.1 | 93c8b7b485963a10800c91f55304db6be211c2bd |
| v5.17.0 | 856157a2f3e9594954310df18fdccc31ffddebe9 |

gate限定HF==5.16.1 / DS==0.19.7 / torch_musa==2.7.1，其余版本仅源码审计。
DeepSpeed gather所有权沿用既有0.19.7契约，并经本轮两rank验证。

## 剩余检测模型的具体入口

本轮同时审计了以下初始化器的四版本源码，未把源码核查记成修复：

| 模型 | 后续需覆盖的原分支 |
| --- | --- |
| GroundingDino | learned position的row/column embedding；deformable attention的sampling/attention/value/output投影；双向attention的六个投影；prediction head末层；非two_stage时reference_points及直接level_embed |
| MMGroundingDino | 上述对应类；另保留contrastive embedding直接bias分支，不能误套类名 |
| MaskFormer | 存在MaskFormerDetrPreTrainedModel与MaskFormerPreTrainedModel两个入口：前者含小mask-head内Conv2d、attention map的q/k投影、learned position；后者含transformer input projection、FPN stem/proj/conv、MLP内Linear；保留BN及loss buffer原逻辑 |

这些初始化器当前版本也分别与三个相邻HF版本一致。开发应按明确的叶参数集合gather，
对子模块遍历分支仅遍历原代码指定的小head，不收集整个模型。需复用原初始化器并验证
参数/RNG、外层所有权、两rank一致性及原始节点；不能只修正第一个shape错误后忽略
其他对空参数的静默写入。

本批ZeRO剩余六项关闭OmDetTurbo后还剩五项：上述三个模型，加DiffusionGemma resize
元数据和CSM测试调用缺陷。完整09-29非compile目标继续，不能用本批子集替代全部验收。

## 证据与复现

相邻checkout `transformers-musa-report/development/20261009-zero-grounding/`：
source-audit.json与逐版本初始化器、omdet-constructor-audit.json与构造器、omdet-fixed/
冻结源码和JUnit、omdet-two-rank.log、omdet-regression.log、omdet-ordinary.xml。

在adaptor目录：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_zero_shape_children.py tests/test_zero_mamba.py tests/test_zero_blt.py tests/test_zero_frozen_bn.py tests/test_transformers_zero_init.py tests/test_transformers_model_zero_gates.py tests/test_patch_independence.py -q
# PYTHONPATH包含本包src和相邻transformers/src
MUSA_VISIBLE_DEVICES=4,5 TORCH_DEVICE_BACKEND_AUTOLOAD=1 python -m torch.distributed.run --standalone --nproc_per_node=2 tests/zero_omdet_smoke.py
```

完整baseline-active最近观测为543 passed / 75 failed / 404未观察，属于跨轮次冻结
源码索引，不是当前源码全量验收；OmDetTurbo原始节点已同步为通过。

整仓quick-check、mypy 55个源码文件及git diff --check均通过。
