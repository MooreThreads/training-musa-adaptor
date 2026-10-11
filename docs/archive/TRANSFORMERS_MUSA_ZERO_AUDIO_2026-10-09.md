# 参数化音频卷积的 ZeRO 初始化修复（2026-10-09）

## 问题与实现

UniSpeechSAT（普通/Robust）、Wav2Vec2Robust、Wav2Vec2Conformer 的四个原始ZeRO
resize节点都在初始化参数化Conv1d时失败：`weight_norm`计算weight需要完整original0 /
original1，但它们位于子ParametrizationList中，通用“当前模块直接参数”gather只覆盖bias。
因此基类读取weight属性就触发维度错误，尚未进入模型自己的特殊初始化分支。

新增三个ID，均包装对应PreTrainedModel._init_weights：

- `transformers.unispeech-sat.zero3.initialize-audio-children`
- `transformers.wav2vec2.zero3.initialize-audio-children`
- `transformers.wav2vec2-conformer.zero3.initialize-audio-children`

位于zero_init_shapes.py，选择范围严格受原初始化器分支限制：

| 分支 | gather对象 |
| --- | --- |
| 当前参数化Conv1d | weight参数化列表内的原参数和bias，gather前不求值conv.weight |
| PositionalConvEmbedding | 该单一conv的相同参数；非参数化形式取直接参数 |
| FeatureProjection | projection.weight/bias |
| GumbelVectorQuantizer | weight_proj.weight/bias及codevectors |
| Wav2Vec2 / Conformer ForPreTraining | project_hid与project_q的weight/bias；UniSpeechSAT没有此原分支，不加入 |

按身份去重，只处理ds_id且未由外层gather持有的对象。每个rank执行原函数，
modifier_rank=0负责广播修改并重新分片。普通Conv1d直接参数仍由既有通用边界处理，
不对整个encoder/卷积网络递归gather。

不仅修复显式形状异常，也补齐父初始化器写空feature/quantizer/head参数却未必报错的路径。
不移除weight_norm，不改写原初始化公式，不把计算得到的weight强行替换为新Parameter，
保留原函数对计算权重的行为、HF初始化标志、RNG及非ZeRO路径。

## 验收

环境为torch/torch_musa2.7.1、DeepSpeed0.19.7、HF5.16.1、MTT S5000。

- 四个原始ZeRO节点：4 passed，进程退出码0。
- 新补丁与既有ZeRO回归：277 passed，包含门控、外层所有权、无关参数排除及异常清理。
- 普通模型回归：4 passed / 4 skipped；跳过均为上游ModelTester未配置训练，不能计为训练通过。
  维护台账276 passed，整仓quick-check、mypy 55个源码文件及diff检查通过。
- 真实两rank MCCL：三模型的conv/position/feature/quantizer，以及两种预训练head，
  每种均覆盖无外层和已有外层gather。所有参数与未分片原初始化器逐位一致，
  CPU/MUSA RNG及跨rank参数一致，退出后恢复分片，共56条rank场景记录。
- 参数化卷积与位置卷积的前向、输入梯度、参数梯度均与未分片原模块逐位一致。
- 有效weight另按CPU double的 `v*g/sqrt(sum(v², dim=(0,1)))` 独立公式核对，容差1e-6。
- 单元测试在weight getter内断言gather已进入，避免只检查最终未崩溃而漏掉提前求值。

两rank实验显式销毁process group，不声称修复默认DeepSpeed退出顺序。
没有完成音频完整多rank训练、optimizer更新或checkpoint恢复；不把本轮局部梯度验收
扩展为这些能力。新增collective在初始化阶段，未测大模型构造耗时和峰值显存。

## 源码核查与门控

四个HF版本的三个父初始化器与positional-conv、feature-projection、quantizer、
pretraining构造器分别一致；已读原weight_norm构造路径和子参数访问，而非只核对符号。

| HF版本 | commit |
| --- | --- |
| v5.15.1 | 550d7b3834670483a4df436541272c055dc364bf |
| v5.16.0 | 93d1bcfbd2af5798e2f66bf7955e31a537902b64 |
| v5.16.1 | 93c8b7b485963a10800c91f55304db6be211c2bd |
| v5.17.0 | 856157a2f3e9594954310df18fdccc31ffddebe9 |

gate限定HF==5.16.1 / DS==0.19.7 / torch_musa==2.7.1，其余版本仅源码审计。
当前weight_norm路径使用torch2.7.1的parametrizations API；不宣称其他torch构建已验收。
移除前需禁用补丁验证原始节点、weight getter顺序、有效权重/梯度、RNG及两rank所有权。

## 复现与证据

在adaptor目录：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_zero_shape_children.py tests/test_zero_blt.py tests/test_zero_frozen_bn.py tests/test_transformers_zero_init.py tests/test_transformers_model_zero_gates.py -q
# PYTHONPATH包含本包src和相邻transformers/src
MUSA_VISIBLE_DEVICES=4,5 TORCH_DEVICE_BACKEND_AUTOLOAD=1 python -m torch.distributed.run --standalone --nproc_per_node=2 tests/zero_audio_smoke.py
```

相邻checkout `transformers-musa-report/development/20261009-zero-audio/`：
fixed/为冻结源码、manifest与四个原始节点；source-audit.json和逐版本源码记录接口；
two-rank.log记录初次两rank验收，two-rank-final.log记录改用显式partial绑定后的最终脚本验收；regression.log记录277项回归；ordinary.xml记录普通
模型/训练回归，结果与初始化验收分开登记。

完整目标继续。上一轮12个ZeRO剩余项本轮关闭4个，仍有8个：Mamba×2、
GroundingDino/MMGroundingDino/MaskFormer×3、OmDetTurbo×1、DiffusionGemma×1、CSM×1。
前六个继续审计父初始化器实际读写的子参数；后两个分别核查resize元数据和上游测试
调用缺陷。不能用该子集替代完整09-29非compile目标，延期规则保留AGENTS.md第9节。

完整baseline-active最近观测更新为540 passed / 78 failed / 404未观察；这是跨轮次
冻结源码的观测索引，不是当前源码全量通过率，所有未观察节点仍保留在完整目标中。
