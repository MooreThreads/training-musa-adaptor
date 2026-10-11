# 端口失败全批复测与 DETR-family ZeRO 修复（2026-10-09）

## 297个历史节点的实际结果

从09-29原始基线选择此前近期冻结运行未覆盖、被归为“分布式端口/启动器”的297个节点。
使用run_selected.py冻结启动时源码，并分配独立cooperative端口：

| 运行方式 | 节点数 | 终态 |
| --- | --- | --- |
| 显式单rank zero模式 | 264（包括一个Trainer checkpoint with_deepspeed节点） | 250 passed / 14 failed，134个文件：122 ok / 12 rc1 |
| ordinary模式的Trainer checkpoint | 33 | 33 passed，文件退出码0 |

没有把普通Trainer节点误塞进ZeRO启动，也没有把旧EADDRINUSE归因继续套用到新错误。
两批均已终止；本次未出现端口冲突。初测使用修复DETR前的冻结源码，后续三个DETR
节点单独修复通过，因此297节点最近观测为286 passed / 11 failed，而不是全部通过。

## 新增 DETR-family 补丁

三个模型各新增两个独立ID，前缀为transformers.<model>.zero3：

| model | 转换后缀 | 初始化后缀 |
| --- | --- | --- |
| detr | frozen-batch-norm | initialize-child-parameters |
| conditional-detr | frozen-batch-norm | initialize-child-parameters |
| dab-detr | frozen-batch-norm | initialize-child-parameters |

BN转换复用已验收的只读边界：只gather当前直接BN子模块的weight/bias，排除外层持有的
参数，以modifier_rank=None调用完整原replace_batch_norm；保留buffer值和原遍历，
不递归gather整个backbone。

父初始化使用modifier_rank=0，限定原类型分支的实际叶参数：

- DETR/ConditionalDETR：小mask-head内Conv2d、q_proj/k_proj attention map、row/column
  learned position embedding。遍历仅发生在原代码指定的小head内。
- DAB-DETR：其attention map使用q_linear/k_linear；ForObjectDetection只处理bbox末层
  weight/bias与class_embed.bias；PReLU保留原reset_parameters行为。

参数按身份去重并排除外层持有项，原公式/RNG/初始化标志与非ZeRO路径继续委托。
不把DAB与DETR的字段名混用，不替换初始化算法或伪造形状。

## 验收

环境为torch/torch_musa2.7.1、DeepSpeed0.19.7、HF5.16.1、MTT S5000。

- 三个原始ZeRO节点修复后全部通过，独立文件进程退出码0。
- 局部与既有ZeRO回归411 passed，覆盖六个新增ID的版本边界与既有所有权契约。
- 普通三个模型及检测头：6 passed。
- 两rank MCCL：三模型BN转换的有/无外层gather，buffer值和前向符合独立batch_norm参考；
  无关Linear不被gather，旧参数退出后重新分片。
- 实际特殊模块含两类小mask head/attention/position，以及DAB attention、完整小型
  ForObjectDetection和PReLU；有/无外层gather时参数与原函数、CPU/MUSA RNG、跨rank
  参数逐位一致。初始化前统一置0.37，特意不同于PReLU默认0.25，以捕获静默空写入。

两rank脚本主动销毁process group，不声称修复默认退出顺序。未验证完整多rank训练、
optimizer更新和checkpoint恢复；初始化collective的大模型耗时与峰值显存仍未测量。

## 版本审计

三个replace_batch_norm、三个父初始化器及13个实际构造/调用方，在四个版本分别一致。
源码及SHA256保存在source-audit.json、constructor-audit.json与逐版本文件中。

| HF tag | commit |
| --- | --- |
| v5.15.1 | 550d7b3834670483a4df436541272c055dc364bf |
| v5.16.0 | 93d1bcfbd2af5798e2f66bf7955e31a537902b64 |
| v5.16.1 | 93c8b7b485963a10800c91f55304db6be211c2bd |
| v5.17.0 | 856157a2f3e9594954310df18fdccc31ffddebe9 |

gate保守限定HF==5.16.1 / DS==0.19.7 / torch_musa==2.7.1，其他HF版本仅源码审计。

## 本批剩余11项的后续入口

| 模型/节点数 | 当前真实根因与开发方向 |
| --- | --- |
| ChineseCLIP×2 | TextEmbeddings父初始化对空word embedding的padding行索引；同时审计position/type embedding、vision attention/MLP及顶层projection的其他写入，不能只修最后一行索引。 |
| UniSpeech / WavLM各1 | weight_norm原参数未gather就求值，维度错误；分别审计是否有原生嵌套gather，不能仅扩展类名前缀。 |
| RTDetrV2 / TableTransformer各1 | BN冻结复制空权重；核对转换与后续父初始化后，再复用只读/写gather边界。 |
| OneFormer / Mask2Former / LwDetr各1 | deformable attention采样偏置复制到空子参数；按其真实层结构和其他特殊初始化分支选择有限集合。 |
| FalconMamba×2 | 时间步bias复制到空参数；核对与Mamba的构造顺序和rescale差异，不能凭名称直接复用。 |

这些是修复端口隔离后新暴露的生产错误，不是新增回归结论。完整调用栈保存在
final-failures.json；remaining-after-detr.json排除了本轮已关闭三项。其他未观察的
依赖/量化/分布式训练节点仍属于完整目标。compile延期规则仍按AGENTS.md第9节。

## 证据与复现

相邻checkout：

- transformers-musa-report/development/20261009-zero-launcher/：models.nodes、trainer.nodes、
  current/、trainer-current/、final-failures.json、remaining-after-detr.json。
- transformers-musa-report/development/20261009-zero-detr-family/：源码审计、fixed/原始通过、
  regression.log、ordinary.xml、two-rank-final.log（加强PReLU反例后的最终设备实验）。

在adaptor目录，PYTHONPATH包含本包src与相邻transformers/src：

```bash
MUSA_VISIBLE_DEVICES=6,7 TORCH_DEVICE_BACKEND_AUTOLOAD=1 python -m torch.distributed.run --standalone --nproc_per_node=2 tests/zero_detr_family_smoke.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_zero_shape_children.py tests/test_zero_frozen_bn.py tests/test_transformers_zero_init.py -q
```

最终质量状态：维护台账290 passed；两rank最终实验48条记录且退出码0；整仓quick-check、
mypy 55个源码文件和diff检查通过。完整baseline-active最近观测为833 passed / 82 failed /
107未观察，这是跨轮次冻结源码索引，不是当前源码全量通过率。未观察及其他失败仍保留
在完整目标中，不因本批大幅通过而缩小任务范围。
