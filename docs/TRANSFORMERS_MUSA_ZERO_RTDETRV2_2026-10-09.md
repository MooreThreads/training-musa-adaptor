# RTDetrV2 ZeRO 初始化修复（2026-10-09）

新增两个独立AttrPatch：

- `transformers.rt-detr-v2.zero3.frozen-batch-norm`：复用只读直接BN affine参数gather，
  调用原recursive converter，保留running buffers、外层所有权及退出后重新分片。
- `transformers.rt-detr-v2.zero3.initialize-detector-children`：在已审计的检测器工厂中
  显式加入V2类型，选择原分支使用的sampling/attention/value/output投影、enc_score_head、
  detection class heads、bbox末层、可选query和denoising embedding等有限叶参数。

不按字符串替换上游模块、不递归gather整个模型。参数去重、外层持有过滤和modifier_rank=0
保持原契约。V2额外的n_points_scale是buffer，仍由原初始化器按n_points_list重置，
不会作为ZeRO Parameter处理；默认值与其他V2 forward差异不改变。

## 验证

环境：MTT S5000、torch/torch_musa2.7.1、DeepSpeed0.19.7、HF5.16.1。

- 原始RTDetrV2ModelTest::test_resize_embeddings_untied_with_deepspeed通过，进程退出码0。
- 局部与既有ZeRO回归321 passed，包含两个新增gate及已有所有权/参数集合契约。
- 扩展两rank设备脚本至五模型：D-Fine、DeformableDETR、PPDocLayoutV3、RT-DETR、RTDetrV2。
  共40条rank场景记录，退出码0。BN复制/独立参考前向、采样网格、投影零值/非零值、
  跨rank参数一致、外层gather持有与退出恢复分片均通过。
- V2 n_points_scale在初始化前置0，初始化后按两level×两points逐位恢复到四个0.5，
  独立验证了新增buffer分支，而非只沿用RT-DETR测试。

两rank数值验收针对BN和实际deformable attention模块。顶层分类/bbox/query分支由原始
模型构造节点覆盖，尚未做这些head逐参数原函数RNG对照，不能把本轮结果扩展为完整
模型多rank训练/optimizer/checkpoint恢复。脚本主动清理process group，不声称修复
默认退出顺序；初始化collective的大模型时间/显存成本未测量。

## 源码核查

converter、ConvEncoder、父初始化器、deformable attention以及root/detection构造器
在四个HF版本分别一致，实际源码、commit和SHA256保存在source-audit.json。

| HF tag | commit |
| --- | --- |
| v5.15.1 | 550d7b3834670483a4df436541272c055dc364bf |
| v5.16.0 | 93d1bcfbd2af5798e2f66bf7955e31a537902b64 |
| v5.16.1 | 93c8b7b485963a10800c91f55304db6be211c2bd |
| v5.17.0 | 856157a2f3e9594954310df18fdccc31ffddebe9 |

gate限定HF==5.16.1 / DS==0.19.7 / torch_musa==2.7.1；其余版本仅源码审计。
退役需要验证原始节点、BN和采样buffer数值、外层所有权，不只观察未崩溃。

## 复现与后续

相邻checkout `transformers-musa-report/development/20261009-zero-rtdetrv2/` 保存
fixed/、source-audit.json及逐版本源码、two-rank.log、regression.log、ordinary.xml。

在adaptor目录，PYTHONPATH包含本包src和相邻transformers/src：

```bash
MUSA_VISIBLE_DEVICES=4,5 TORCH_DEVICE_BACKEND_AUTOLOAD=1 python -m torch.distributed.run --standalone --nproc_per_node=2 tests/zero_frozen_bn_smoke.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_zero_frozen_bn.py tests/test_zero_shape_children.py tests/test_transformers_zero_init.py -q
```

设备脚本显式install；普通pytest要同时设置TRAINING_MUSA_ADAPTOR_AUTOLOAD=1和
TORCH_DEVICE_BACKEND_AUTOLOAD=1。默认自动通道关闭的生产策略不变。
297节点端口批次现为294 passed / 3 failed；剩余OneFormer、Mask2Former、LwDetr继续
按各自父初始化器的采样/投影写入定位。完整目标还包含其他失败与未观察节点。

普通模型及检测头2 passed，无skip。完整baseline-active最近观测为841 passed / 74 failed /
107未观察，是跨轮次冻结源码索引，不代表当前源码全量验收。mypy当前66个源码文件通过。

维护台账351 passed；整仓quick-check和git diff --check通过。
