# Mask2Former ZeRO 初始化修复（2026-10-09）

新增 `transformers.mask2former.zero3.initialize-child-parameters`，包装原父_init_weights。
原始ZeRO节点在采样网格复制到空bias时失败；另有decoder按p.dim()>1选矩阵的静默问题：
ZeRO本地分片为一维，原矩阵被误跳过。

补丁按原类型分支选择TransformerModule非Sequential输入投影、deformable attention
四组投影、decoder逻辑rank>1参数及cross_attn.in_proj_bias、PixelDecoder.level_embed、
可选reference_points。仅在decoder小模块中按ds_shape选择逻辑矩阵，gather后仍执行
原p.dim判断和原公式，不替换shape或扩大到整个模型。参数去重、外层持有过滤、rank0
广播与重新分片保持既有契约；BN和loss buffer原逻辑不变。

## 验证

环境：MTT S5000，torch/torch_musa2.7.1、DS0.19.7、HF5.16.1。

- 原始ZeRO resize节点1 passed，退出码0。
- 门控与既有ZeRO回归340 passed。
- 普通模型、分割头、带标签前向和训练4 passed，无skip。
- 两rank五类实际模块×外层gather有/无，共20条rank记录，退出码0。全部参数与原函数
  逐位一致，CPU/MUSA RNG和跨rank参数一致，退出后恢复分片。
- 独立检查采样网格、decoder cross-attention bias置零、fc1矩阵确实重初始化而bias
  不变、pixel level_embed置零、Sequential投影分支不改权重。

上游TransformerModule把input_projections保存在普通Python列表。本轮设备测试显式
收集该列表参数，避免只检查named_parameters而遗漏关键路径；生产补丁保留原注册结构。
本轮不解决该上游列表结构的其他设备迁移/保存语义，也不宣称完整多rank训练、optimizer
更新或checkpoint恢复。两rank脚本主动销毁process group；初始化大模型成本未测量。

## 多版本源码

父初始化器及四种相关构造器在四版分别一致，实际源码与SHA256见source-audit.json。

| HF tag | commit |
| --- | --- |
| v5.15.1 | 550d7b3834670483a4df436541272c055dc364bf |
| v5.16.0 | 93d1bcfbd2af5798e2f66bf7955e31a537902b64 |
| v5.16.1 | 93c8b7b485963a10800c91f55304db6be211c2bd |
| v5.17.0 | 856157a2f3e9594954310df18fdccc31ffddebe9 |

gate限定HF==5.16.1 / DS==0.19.7 / torch_musa==2.7.1，其余仅源码审计。

## 复现与后续

相邻checkout transformers-musa-report/development/20261009-zero-mask2former/保存
fixed/、source-audit.json、two-rank.log、regression.log和ordinary.xml。

在adaptor目录，PYTHONPATH包含本包src和相邻transformers/src：

```bash
MUSA_VISIBLE_DEVICES=4,5 TORCH_DEVICE_BACKEND_AUTOLOAD=1 python -m torch.distributed.run --standalone --nproc_per_node=2 tests/zero_mask2former_smoke.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_zero_shape_children.py tests/test_zero_frozen_bn.py tests/test_transformers_zero_init.py -q
```

设备脚本显式install；普通pytest需要TRAINING_MUSA_ADAPTOR_AUTOLOAD=1。
297节点端口批次现296 passed / 1 failed，剩OneFormer。其父初始化器还包含text encoder/
transformer及其他decoder分支，不能仅复用本patch按名称替换；应逐分支审计有限参数。
完整目标其他失败/未观察节点继续保留。

类型检查66个源码文件通过，ruff及diff检查通过。整仓quick-check退出码1：Black仍有
其他同期修改文件tests/test_transformer_engine.py需格式化，本轮文件不在列表中。

完整baseline-active最近观测843 passed / 72 failed / 107未观察，属于跨轮次冻结源码
索引，不代表当前源码全量通过率；本轮补丁与原始验收冻结副本一致。
