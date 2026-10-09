# BLT ZeRO 子投影初始化修复与剩余项复测（2026-10-09）

## 本轮修复

新增 `transformers.blt.zero3.initialize-child-projections`，包装
`BltPreTrainedModel._init_weights`。原父 MLP 初始化器读取
`down_proj.weight.shape[1]` 时，ZeRO 已把该子参数分片为空，造成 IndexError；
同一函数还需初始化 attention/MLP 的其他子投影。

补丁仅选择原分支中的 q/k/v 与 o_proj/dense，或 gate_proj/fc1、up_proj、down_proj/fc2
的 weight/bias；保留原代码已有的 Mllama 类型名兼容分支。只 gather 带 ds_id 且未被
外层 gather 持有的参数，按参数身份去重，使用 modifier_rank=0，随后调用原初始化器。
普通 Linear/Embedding 仍由原路径处理，不递归 gather 全模型，不重写截断正态公式。
初始化 flags、RNG 调用与异常保留，外层上下文继续拥有其已 gather 参数的广播/释放责任。

原始两个 BLT ZeRO resize 节点现在全部通过，退出码0，未修改断言或添加skip。

## 验证

环境为 torch/torch_musa2.7.1、DeepSpeed0.19.7、HF5.16.1、MTT S5000。

- 两个原始 `test_resize_embeddings_untied_with_deepspeed` /
  `test_resize_tokens_embeddings_with_deepspeed`：2 passed；fixed/保留初次源码，accepted-current/对应后续同期签名修改后的组合源码。
- 局部与既有 ZeRO 回归：初次220 passed；整合同期显式签名修改并补充位置/关键字调用后，当前221 passed，包括当前、相邻版本和厂商后缀门控；维护台账268 passed。
- 当前普通模型、输出等价、hidden states及训练反向：4 passed，无skip。
- 真实两rank MCCL：MLP、SelfAttention、CrossAttention分别在无外层及已有外层写gather
  场景下，与未分片原初始化器的参数逐位一致；CPU与MUSA RNG状态也逐位一致。
  两rank参数相同，MLP前向逐位相同，所有参数在上下文退出后重新分片。
- Mllama fc1/fc2兼容分支、无关模块排除、外层参数所有权、原异常及清理有单元覆盖。

两rank脚本显式清理process group，退出码0；不宣称修复默认DeepSpeed退出顺序。
尚未验证完整BLT多rank训练、optimizer更新或新进程checkpoint恢复。新增gather发生于
初始化阶段，未测大模型构造耗时及峰值显存，不宣称性能收益。

## 多版本源码与gate

| HF版本 | commit |
| --- | --- |
| v5.15.1 | 550d7b3834670483a4df436541272c055dc364bf |
| v5.16.0 | 93d1bcfbd2af5798e2f66bf7955e31a537902b64 |
| v5.16.1 | 93c8b7b485963a10800c91f55304db6be211c2bd |
| v5.17.0 | 856157a2f3e9594954310df18fdccc31ffddebe9 |

初始化器与attention/MLP构造契约均已阅读。5.16起父类no-split声明增加CrossAttention；
四版初始化代码一致。gate保守限定HF==5.16.1 / DS==0.19.7 / torch_musa==2.7.1，
其余版本仅源码核查，不视作设备验收。DeepSpeed所有权沿用现有0.19.7 gather契约。

## 本轮全量范围复测

从完整09-29基线选出近期冻结运行未观察的40个单rank ZeRO初始化/resize节点，
另选5个普通训练节点。runner均冻结启动时源码，并使用独立端口与正确模式：

| 批次 | 原始结果 | 本轮后续 |
| --- | --- | --- |
| 40个ZeRO节点 | 21 passed / 19 failed | BLT两节点修复后通过，其余17项继续开放 |
| 5个普通训练节点 | 5 passed | D-Fine训练和OlmoHybrid、Qwen3.5、Qwen3.5MoE、Qwen3Next overfit均通过 |

这说明已有修复覆盖了26个此前缺少冻结观测的节点，本轮另修复BLT2个节点。
不能将剩余训练启动器用例塞进single-rank resize模式；19个被本次筛选排除的Trainer
ZeRO-3节点仍保留在全量目标内，后续用真实分布式启动方式验收。

### 17个剩余节点的具体开发入口

| 类别/节点数 | 当前证据与下一步 |
| --- | --- |
| GroundingDino、MMGroundingDino、MaskFormer、Lfm2VL共5 | 仍在父初始化器对子模块做xavier时看到空参数。Lfm2VL落在Siglip2，不要误套仅Siglip的已验收类型；逐类型审计实际投影/头集合再增加有限gather。 |
| Mamba共2 | init_mamba_weights复制长度32值到空参数；先审计dt projection等子参数的读写与特殊标志，再按真实参数所有权gather。 |
| UniSpeechSAT×2、Wav2Vec2、Wav2Vec2Conformer共4 | 通用初始化器读取参数化Conv1d维度时遇到分片形状；核对weight_norm原参数路径，不能对全部Conv1d递归gather。 |
| OmDetTurbo、T5Gemma2×2、Whisper共4 | 分别读取子Linear weight.shape[0]、classification out_proj.shape[0]、位置embedding.shape。恢复真实子参数而非替换shape为配置常数或跳过初始化。 |
| DiffusionGemma共1 | resize断言0!=10，需要核对padding/embeddings真实形状及多模态配置更新；尚未确定生产根因。 |
| CSM共1 | 测试类把test_resize_embeddings_untied设为False，而继承的with_deepspeed包装仍调用它。保留测试缺陷记录，不把模型方法改成“接受布尔调用”。 |

以上都是当前真实复测的错误签名，长调用栈见current-failures.json。尚未通过的节点不
计为已修复，后续每个新gate仍需多版本源码、独立数值/生命周期及原始用例验收。

## 复现与证据

在adaptor目录：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_zero_blt.py tests/test_zero_frozen_bn.py tests/test_transformers_zero_init.py tests/test_transformers_model_zero_gates.py -q
# 配置本包与相邻transformers的src为PYTHONPATH
MUSA_VISIBLE_DEVICES=6,7 TORCH_DEVICE_BACKEND_AUTOLOAD=1 python -m torch.distributed.run --standalone --nproc_per_node=2 tests/zero_blt_smoke.py
```

相邻checkout的 `transformers-musa-report/development/20261009-zero-blt/` 包含
source-audit.json与逐版本类源码、fixed/、regression.log、two-rank.log、ordinary-final.xml。
同期签名修改整合后的结果以accepted-current/、current-regression-final2.log、
two-rank-current.log、ordinary-current.xml为准。
`20261009-zero-remaining/` 包含40+5节点冻结运行、models.nodes、training.nodes与剩余栈。
初次ordinary.xml因误选其他测试类中的方法而未收集测试，不能当通过证据；修正后的
普通模型回归以ordinary-final.xml为准。

完整目标继续；compile/inductor延期规则保持AGENTS.md第9节的既有定义。


## 同期工作区修改与验证边界

最终源码核对发现其他初始化/算子包装器正在同期改为显式签名，已保留这些修改，未还原。
原HF `_initialize_weights` 的真实契约包含 `is_custom_code=False`；旧桩有的只接受两参，
有的只记录位置参数形态，不能用来拒绝合法关键字透传。已据真实签名更新桩，并验证位置/
关键字调用、默认False、原异常和collective顺序。DeepSpeed GatheredParameters桩也按真实
`modifier_rank/fwd_module/enabled` 参数验证透传。测试编辑中一度误改子初始化器事件期望，
已恢复；失败日志保留，最终局部结果为221 passed。

不同快照的结果分别保留，不把首次回归直接当作后续整个工作区验收。完整baseline-active
最近观测为531 passed / 87 failed / 404未观察；这是跨轮次、跨源码索引，不是当前版本全量通过率。


最终质量状态：ruff通过，mypy 54个源码文件通过，git diff --check通过；整仓quick-check
退出码1，Black在检查时仍列出18个其他同期修改文件需要格式化。本轮zero_init.py与新增/
更新的BLT、ZeRO测试文件不在该列表中。未批量重排其他任务正在修改的文件，因此不能
把整仓质量门禁写成绿色；下轮应在同期工作稳定后重新核查全仓格式与相关签名测试。
