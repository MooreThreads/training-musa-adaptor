# LwDetr ZeRO 子参数初始化修复（2026-10-09）

新增 `transformers.lw-detr.zero3.initialize-child-parameters`，包装LwDetrPreTrainedModel
的原_init_weights。原始ZeRO resize在采样网格复制到空sampling_offsets.bias时失败，
现在该原始节点通过，退出码0。

选择范围与原分支一致：deformable attention的sampling/attention/value/output四组
weight/bias；存在时level_embed、非None的refpoint_embed.weight、class_embed.bias、
bbox_embed最后一层weight/bias。不把class_embed.weight或bbox前层一起初始化。
按身份去重并排除外层持有项，modifier_rank=0执行原函数、广播rank0并重新分片。
独立的LwDetrViTPreTrainedModel初始化器保持不变；不递归gather全模型或改写公式。

## 验证

环境：MTT S5000、torch/torch_musa2.7.1、DS0.19.7、HF5.16.1。

- 原始ZeRO节点1 passed；当前runner显式设置适配器和torch两个AUTOLOAD开关。
- 相关初始化/门控回归331 passed；包含可选参数为None、仅bias被写入、外层所有权、
  原异常清理与无关参数排除。
- 普通模型及检测头2 passed，无skip。
- 两rank MCCL十二条场景记录、退出码0：真实attention及按原属性契约构造的最小head
  容器（启用/None）分别覆盖外层gather有/无，全部参数与原函数逐位一致，CPU/MUSA
  RNG及跨rank参数一致，退出后恢复分片。
- 独立核对两头两level两points采样网格、sampling零权重、reference与bbox末层为零、
  class bias=-log(99)，class weight保持原值。最小属性容器不是完整模型两rank前向。

本轮不是完整多rank训练、optimizer更新或checkpoint恢复验收。脚本显式销毁process
 group，不宣称修复默认退出顺序；初始化collective的大模型成本未测量。

## 版本核查

父初始化器、真实attention以及model/detection构造器在四版分别一致，已保存实际源码
和SHA256。原模型属性叫reference_point_embed，与初始化器可选refpoint_embed分支不同；
补丁保留原属性条件，不擅自重命名或把它套到另一个参数上。

| HF tag | commit |
| --- | --- |
| v5.15.1 | 550d7b3834670483a4df436541272c055dc364bf |
| v5.16.0 | 93d1bcfbd2af5798e2f66bf7955e31a537902b64 |
| v5.16.1 | 93c8b7b485963a10800c91f55304db6be211c2bd |
| v5.17.0 | 856157a2f3e9594954310df18fdccc31ffddebe9 |

gate保守限定HF==5.16.1 / DS==0.19.7 / torch_musa==2.7.1，其余版本仅源码审计。

## 证据与后续

相邻checkout `transformers-musa-report/development/20261009-zero-lwdetr/` 保存fixed/
冻结源码与JUnit、source-audit.json及逐版本源码、two-rank.log、regression.log、ordinary.xml。

在adaptor目录，PYTHONPATH包含本包src与相邻transformers/src：

```bash
MUSA_VISIBLE_DEVICES=4,5 TORCH_DEVICE_BACKEND_AUTOLOAD=1 python -m torch.distributed.run --standalone --nproc_per_node=2 tests/zero_lwdetr_smoke.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_zero_shape_children.py tests/test_zero_frozen_bn.py tests/test_transformers_zero_init.py -q
```

两rank脚本自行install，普通pytest另需TRAINING_MUSA_ADAPTOR_AUTOLOAD=1。
端口批次297节点现295 passed / 2 failed，剩余OneFormer、Mask2Former。
完整报告仍有其他失败/未观察节点，不能以本批代替全量验收。

类型检查通过（66个源码文件），ruff和diff检查通过。整仓quick-check当前退出码1：
Black检查时仅另一个同期修改文件tests/test_transformer_engine.py需格式化，本轮文件
不在列表中；不将此状态写成全仓格式通过。

完整baseline-active最近观测为842 passed / 73 failed / 107未观察，是跨轮次冻结源码
索引，不代表当前源码全量通过率。本轮源码与fixed/快照逐字一致。
