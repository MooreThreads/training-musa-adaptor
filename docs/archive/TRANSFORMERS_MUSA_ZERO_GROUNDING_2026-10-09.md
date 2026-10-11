# GroundingDino / MMGroundingDino ZeRO 初始化修复（2026-10-09）

## 修复与参数范围

两个原始 `test_resize_embeddings_untied_with_deepspeed` 在父初始化器对子投影执行
Xavier时读到ZeRO空分片，无法计算fan-in/fan-out。新增两个ID：

- `transformers.grounding-dino.zero3.initialize-child-parameters`
- `transformers.mm-grounding-dino.zero3.initialize-child-parameters`

它们包装各自PreTrainedModel._init_weights，位于zero_init_shapes.py。只选择原函数
实际访问的参数，按身份去重，排除外层已gather的对象，modifier_rank=0后执行原函数，
广播rank0修改并重新分片。

| 原始分支 | 选取对象 |
| --- | --- |
| LearnedPositionEmbedding | row/column embedding权重 |
| MultiscaleDeformableAttention | sampling_offsets、attention_weights、value_proj、output_proj的weight/bias |
| BiMultiHeadAttention | vision/text、values_vision/values_text、out_vision/out_text六个投影的weight/bias |
| FusionLayer | vision_param、text_param |
| MLPPredictionHead | 最后一层weight/bias |
| 属性分支 | two_stage=False时reference_points的weight/bias，以及存在时的level_embed |
| MM专有ContrastiveEmbedding | bias；不把这个分支套到GroundingDino |

保留原采样网格、初始化分布、融合缩放、预测头置零和MM偏置公式，以及HF初始化标志、
RNG和非ZeRO行为。不递归gather整个检测器，不根据配置伪造shape，不重新分配Parameter。

## 验收

环境：MTT S5000、torch/torch_musa2.7.1、DS0.19.7、HF5.16.1。

- 两个原始ZeRO节点：2 passed，退出码0，冻结源码在fixed/。
- 新补丁与既有ZeRO回归：335 passed，含两gate、two-stage条件、外层持有与异常清理。
- 普通模型、检测头和hidden states：6 passed，无skip；维护台账281 passed。
- 真实两rank：两模型的五种共同实际模块、MM专有contrastive模块，以及属性型reference/
  level分支；外层gather有/无，共60条rank场景记录，退出码0。
- 全部参数与原初始化器逐位一致，包括不该改动的参数；CPU/MUSA RNG一致、跨rank参数
  一致，退出后恢复分片。
- 另核对两头/两level/两points的正负x轴采样网格、sampling/attention零权重、预测头
  末层置零但首层不变、融合系数1e-4、MM偏置-log(99)、two_stage=True不改reference权重。

reference/level分支的测试使用真实MUSA/ZeRO参数的最小属性容器，因为原分支本来按
hasattr而非类型判断；不把它描述为完整检测器两stage前向。其余测试对象为实际上游类。
两rank脚本主动销毁process group，不声称修复默认退出顺序；本轮未完成完整多rank
训练、optimizer更新和新进程checkpoint恢复。初始化collective的大模型成本尚未测量。

## 版本与源码

两个父初始化器、两模型的root构造器和六种相关子模块构造器，在四版分别一致。
已保存实际源码、commit与SHA256，并核对reference_points的条件构造及MM的额外bias。

| HF tag | commit |
| --- | --- |
| v5.15.1 | 550d7b3834670483a4df436541272c055dc364bf |
| v5.16.0 | 93d1bcfbd2af5798e2f66bf7955e31a537902b64 |
| v5.16.1 | 93c8b7b485963a10800c91f55304db6be211c2bd |
| v5.17.0 | 856157a2f3e9594954310df18fdccc31ffddebe9 |

gate保守限定HF==5.16.1 / DS==0.19.7 / torch_musa==2.7.1，其余HF版本仅源码审计。
DeepSpeed所有权使用已有0.19.7契约，并由本轮两rank验证。退役需禁用补丁重跑原始
节点、值/RNG、conditional分支和外层所有权，而非只检查初始化不报错。

## 复现与证据

在adaptor目录：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_zero_shape_children.py tests/test_zero_mamba.py tests/test_zero_blt.py tests/test_zero_frozen_bn.py tests/test_transformers_zero_init.py tests/test_transformers_model_zero_gates.py tests/test_patch_independence.py -q
# PYTHONPATH包含本包src和相邻transformers/src
MUSA_VISIBLE_DEVICES=4,5 TORCH_DEVICE_BACKEND_AUTOLOAD=1 python -m torch.distributed.run --standalone --nproc_per_node=2 tests/zero_grounding_smoke.py
```

相邻checkout `transformers-musa-report/development/20261009-zero-grounding/`：
fixed/为本轮两节点冻结结果；omdet-fixed/是上一轮单独结果，不混用计数。
source-audit.json、grounding-constructor-audit.json、逐版本源码记录契约；
two-rank.log、regression.log、ordinary.xml分别记录两rank、局部和普通模型回归。

本批ZeRO剩余五项关闭两项，还剩MaskFormer、DiffusionGemma、CSM三项。
MaskFormer已有源码审计，需同时处理DetrPreTrainedModel与PreTrainedModel两个入口，
分别限定小mask-head/attention-map/position以及FPN/MLP的实际叶参数。DiffusionGemma
核对resize元数据，CSM保留测试布尔调用缺陷。完整非compile目标仍继续，不能将本批
子集通过视作全量验收；延期规则保留AGENTS.md第9节。

完整baseline-active最近观测为545 passed / 73 failed / 404未观察。这是跨轮次冻结
源码的观测索引，不是当前源码全量通过率；两个原始Grounding节点已同步通过。

整仓quick-check、mypy 55个源码文件及git diff --check均通过。
