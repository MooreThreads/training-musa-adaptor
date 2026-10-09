# ChineseCLIP ZeRO 父初始化修复（2026-10-09）

## 根因与范围

两个ChineseCLIPTextModelTest原始ZeRO resize节点在父初始化器索引word embedding的
padding行时失败。子Embedding已经分片为空，通用“当前模块直接参数”gather不能覆盖。
同一父函数还初始化视觉embedding、attention、MLP和顶层projection，部分空写入可能
不报错，因此本轮覆盖原函数全部明确的子参数分支。

新增 `transformers.chinese-clip.zero3.initialize-child-parameters`，目标
ChineseCLIPPreTrainedModel._init_weights，位于zero_init_shapes.py：

| 原类型分支 | gather对象 |
| --- | --- |
| VisionEmbeddings | class_embedding、patch_embedding.weight、position_embedding.weight |
| TextEmbeddings | word/position/token_type embedding权重 |
| VisionAttention | q/k/v/out四个投影权重，不包含原分支未写入的bias |
| VisionMLP | fc1/fc2权重，不包含bias |
| ChineseCLIPModel | text_projection/visual_projection权重 |

只处理ds_id参数，按身份去重，排除外层gather持有的对象。所有rank在modifier_rank=0
上下文执行完整原函数，广播rank0修改并重新分片。原std/factor、padding清零、position_ids
和token_type_ids buffer逻辑、HF初始化标志、RNG及非ZeRO路径均保留；不收集整个模型。

## 验证

环境为MTT S5000、torch/torch_musa2.7.1、DS0.19.7、HF5.16.1。

- 两个原始ZeRO resize节点均通过，文件进程退出码0。
- 新gate及既有ZeRO/独立性回归421 passed，验证未处理bias/norm不被gather、外层所有权、
  原异常清理与非ZeRO透传。
- 真实两rank：五类实际上游模块×外层gather有/无，20条rank场景记录，退出码0。
  全部参数和buffer与未分片原初始化器逐位一致，CPU/MUSA RNG及两rank参数一致，
  上下文退出后重新分片。
- 额外核对word padding行全零、position_ids恢复连续编号、token_type_ids为零、
  attention bias保持测试设置的0.37；文本embedding与MLP前向同未分片参考逐位一致。

测试为text/vision/组合模型选择各自真实config，保持原initializer_range/factor读取契约。
两rank脚本显式清理process group，不宣称修复默认退出顺序；未完成完整多rank训练、
optimizer更新或checkpoint恢复。新增初始化collective未测大模型耗时和峰值显存。

## 源码与门控

父初始化器及五个实际子模块/组合模型构造器在四版分别一致，已保存源码、commit与SHA256。

| HF tag | commit |
| --- | --- |
| v5.15.1 | 550d7b3834670483a4df436541272c055dc364bf |
| v5.16.0 | 93d1bcfbd2af5798e2f66bf7955e31a537902b64 |
| v5.16.1 | 93c8b7b485963a10800c91f55304db6be211c2bd |
| v5.17.0 | 856157a2f3e9594954310df18fdccc31ffddebe9 |

gate限定HF==5.16.1 / DS==0.19.7 / torch_musa==2.7.1，其他HF版本仅源码审计。
退役需禁用补丁复测原始节点、padding/buffer、参数/RNG与两rank所有权，而不是只看
shape错误消失。

## 复现与剩余工作

在adaptor目录，PYTHONPATH包含本包src和相邻transformers/src：

```bash
MUSA_VISIBLE_DEVICES=4,5 TORCH_DEVICE_BACKEND_AUTOLOAD=1 python -m torch.distributed.run --standalone --nproc_per_node=2 tests/zero_chinese_clip_smoke.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_zero_shape_children.py tests/test_zero_mamba.py tests/test_zero_blt.py tests/test_zero_frozen_bn.py tests/test_transformers_zero_init.py tests/test_transformers_model_zero_gates.py tests/test_patch_independence.py -q
```

相邻checkout `transformers-musa-report/development/20261009-zero-chinese-clip/` 保存
source-audit.json与逐版本源码、fixed/冻结原始结果、two-rank.log、regression.log、ordinary.xml。

297节点端口批次继三个DETR修复后，再关闭ChineseCLIP两项：现288 passed / 9 failed。
剩余为UniSpeech、WavLM、RTDetrV2、TableTransformer、OneFormer、Mask2Former、LwDetr，
以及FalconMamba两项。继续逐类核对原初始化器，特别检查内部已有gather与原参数化结构；
不根据名称批量扩大既有gate。完整非compile目标仍包含其他失败和未观察节点。

普通回归为3 passed / 1 skipped；跳过不算通过。维护台账291 passed。完整baseline-active
最近观测为835 passed / 80 failed / 107未观察，为跨轮次冻结源码索引，不代表当前源码
全量通过率。端口批次剩余九项保存在remaining-after-chinese-clip.json。

上游跳过的是组合模型hidden_states用例，理由为该项由独立模型测试覆盖；本轮不把
该skip计作通过。整仓quick-check、mypy 55个源码文件及diff检查通过。
