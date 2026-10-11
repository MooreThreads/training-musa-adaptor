# TableTransformer ZeRO 初始化修复（2026-10-09）

新增两个独立AttrPatch：

- `transformers.table-transformer.zero3.frozen-batch-norm`：复用现有只读BN转换边界，
  仅gather当前直接BN子模块的weight/bias，再调用原递归转换；保留running buffers和
  外层所有权，不递归gather整个backbone。
- `transformers.table-transformer.zero3.initialize-position-children`：只gather实际
  TableTransformerLearnedPositionEmbedding的row/column权重，按身份去重、排除外层
  持有项，modifier_rank=0后调用完整原初始化器。默认正弦位置路径及其他模块委托原函数。

第一项解决原始空BN权重复制错误；第二项防止可选learned position对子embedding空分片
写入时静默漏掉uniform初始化。未改变原公式、RNG、初始化标志、模块类型或前向算法。

## 验收

环境：MTT S5000，torch/torch_musa2.7.1、DeepSpeed0.19.7、HF5.16.1。

- 原始TableTransformerModelTest::test_resize_embeddings_untied_with_deepspeed：通过，
  文件退出码0；events确认两个ID均applied。runner显式设置两个AUTOLOAD开关。
- 相关ZeRO回归303 passed，包含两个gate、共享row/column参数去重、无关参数排除、
  外层持有、非ZeRO与原异常清理。
- 普通模型和检测头2 passed，无skip。
- 两rank MCCL八条场景记录：BN无/有外层gather时，buffer和独立batch_norm前向参考一致；
  learned position无/有外层gather时全部参数与原函数逐位一致，CPU/MUSA RNG和跨rank
  参数一致，上下文退出后恢复分片。无关Linear始终未被gather。

两rank脚本显式清理process group，不宣称修复默认退出顺序。未验证完整多rank训练、
optimizer更新或checkpoint恢复；初始化collective的大模型耗时和显存未测量。

## 多版本审计

replace_batch_norm、父_init_weights、ConvEncoder调用类与LearnedPositionEmbedding
四项源码在下列四版分别一致，见source-audit.json与逐版本源码。

| HF tag | commit |
| --- | --- |
| v5.15.1 | 550d7b3834670483a4df436541272c055dc364bf |
| v5.16.0 | 93d1bcfbd2af5798e2f66bf7955e31a537902b64 |
| v5.16.1 | 93c8b7b485963a10800c91f55304db6be211c2bd |
| v5.17.0 | 856157a2f3e9594954310df18fdccc31ffddebe9 |

gate保守限定HF==5.16.1 / DS==0.19.7 / torch_musa==2.7.1，其余HF版本仅源码核查。

## 复现与后续

相邻checkout `transformers-musa-report/development/20261009-zero-table/` 保存fixed/
冻结源码、原始JUnit与应用事件，two-rank.log、regression-final.log、ordinary.xml和源码审计。

在adaptor目录，PYTHONPATH包含本包src与相邻transformers/src：

```bash
# 脚本自行tma.install()，不依赖默认关闭的自动入口
MUSA_VISIBLE_DEVICES=4,5 TORCH_DEVICE_BACKEND_AUTOLOAD=1 python -m torch.distributed.run --standalone --nproc_per_node=2 tests/zero_table_smoke.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_zero_shape_children.py tests/test_zero_frozen_bn.py tests/test_transformers_zero_init.py -q
```

普通pytest需显式设置TRAINING_MUSA_ADAPTOR_AUTOLOAD=1；不能仅设置PyTorch开关。
297节点端口批次现为293 passed / 4 failed；剩余RTDetrV2、OneFormer、Mask2Former和
LwDetr继续按其真实初始化分支处理。完整目标还包含其他失败与未观察节点。

完整baseline-active最近观测为840 passed / 75 failed / 107未观察，为跨轮次冻结源码
索引，不是当前源码全量通过率；本轮原始节点已同步通过。mypy当前66个源码文件通过。

维护台账349 passed，ruff及diff检查通过。整仓quick-check当前退出码1：Black列出
8个其他同期修改文件（torch_sort、Megatron attention、Megatron-Bridge及其测试等）
需要格式化；本轮修改的文件不在列表中。保留同期工作，不把整仓格式门禁写成通过。
