# UniSpeech / WavLM ZeRO 初始化修复（2026-10-09）

## 修复与审计结论

原始UniSpeechRobustModelTest与WavLMModelTest两个ZeRO resize节点在读取参数化
Conv1d.weight时失败，weight_norm的original0/original1仍为分片形状。

新增两个独立ID：

- `transformers.unispeech.zero3.initialize-audio-children`
- `transformers.wavlm.zero3.initialize-audio-children`

复用zero_init_shapes.py的局部音频边界，仅在对应原初始化分支gather：当前weight参数化
原参数和bias、PositionalConvEmbedding的单一conv、FeatureProjection的projection、
GumbelVectorQuantizer的weight_proj与codevectors。gather前不求值计算出来的conv.weight。

参数按身份去重并排除外层已持有项，modifier_rank=0后执行原函数、广播修改并重新分片。
原构造器的weight_norm gather保留；已确认这两个父初始化器内部没有额外嵌套gather，
没有必要套用其他音频模型的全局GatheredParameters过滤包装。
Wav2Vec2/Conformer特有的ForPreTraining重置投影分支仍仅对原两模型启用，未扩展到新模型。

保留原公式、初始化标志、buffers、RNG、非ZeRO行为与参数身份；不递归gather整个encoder。

## 验收

环境为MTT S5000、torch/torch_musa2.7.1、DS0.19.7、HF5.16.1。

- 两个原始ZeRO节点：2 passed，文件退出码0。
- 新gate与既有ZeRO/独立性回归：439 passed。
- 扩展真实两rank脚本至五个音频模型，保留原UniSpeechSAT/Wav2Vec2/Conformer回归，
  同时加入UniSpeech/WavLM的conv/position/feature/quantizer，覆盖有/无外层gather。
  共88条rank场景记录，退出码0。
- 全部参数与未分片原初始化器逐位一致，CPU/MUSA RNG和跨rank参数一致，退出后恢复分片。
  参数化卷积与位置卷积前向、输入及参数梯度也逐位一致；有效weight用CPU double独立
  weight_norm公式核对（1e-6容差）。旧三模型没有因共用工厂新增类型范围而退化。

两rank脚本显式销毁process group，不声称修复默认DeepSpeed退出顺序。未完成完整
多rank训练、optimizer更新或checkpoint恢复；初始化collective的大模型成本尚未测量。

## 多版本源码

两个父初始化器及positional-conv、feature-projection、quantizer构造器在四版分别一致，
已保存实际源码和SHA256。先核对初始化/构造边界，再扩展类型范围，不按名称直接放行。

| HF tag | commit |
| --- | --- |
| v5.15.1 | 550d7b3834670483a4df436541272c055dc364bf |
| v5.16.0 | 93d1bcfbd2af5798e2f66bf7955e31a537902b64 |
| v5.16.1 | 93c8b7b485963a10800c91f55304db6be211c2bd |
| v5.17.0 | 856157a2f3e9594954310df18fdccc31ffddebe9 |

gate限定HF==5.16.1 / DS==0.19.7 / torch_musa==2.7.1，其他HF版本仅源码审计。
退役须禁用新ID验证原始节点、计算weight的时机、值/梯度/RNG和外层所有权。

## 复现与证据

在adaptor目录，PYTHONPATH包含本包src与相邻transformers/src：

```bash
MUSA_VISIBLE_DEVICES=4,5 TORCH_DEVICE_BACKEND_AUTOLOAD=1 python -m torch.distributed.run --standalone --nproc_per_node=2 tests/zero_audio_smoke.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_zero_shape_children.py tests/test_zero_mamba.py tests/test_zero_blt.py tests/test_zero_frozen_bn.py tests/test_transformers_zero_init.py tests/test_transformers_model_zero_gates.py tests/test_patch_independence.py -q
```

相邻checkout `transformers-musa-report/development/20261009-zero-audio-more/` 保存
fixed/、source-audit.json与逐版本源码、two-rank.log、regression.log、ordinary.xml。
旧三模型首次验收仍在zero-audio/；本轮扩展脚本的记录以zero-audio-more/为准。

297个端口历史节点现为290 passed / 7 failed。剩余RTDetrV2、TableTransformer、
OneFormer、Mask2Former、LwDetr及FalconMamba两项继续按真实初始化分支修复。
其他全量失败/未观察节点仍在目标范围，compile延期规则不变。

普通回归4 passed / 2 skipped；两项训练由上游ModelTester禁用，不计为训练通过。
维护台账293 passed。完整baseline-active最近观测为837 passed / 78 failed / 107未观察，
是跨轮次冻结源码索引而非当前源码全量通过率；端口批次剩余项保存在remaining-after-audio.json。

整仓quick-check、mypy 55个源码文件及git diff --check通过。
