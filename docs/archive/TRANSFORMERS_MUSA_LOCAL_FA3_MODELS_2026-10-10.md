# 本地 FA3 三模型接入（2026-10-10）

## 问题与实现

Granite SWA、GraniteMoE SWA、GPT-OSS 的兼容列表原先只认可指定 Hub FA3 和 FA4
（GPT-OSS 另有 Metal），导致普通 FA2/FA3 请求被原生自动纠正到无 MUSA build 的
Hub 实现。当前本地 MATE-backed FA3 导入链已经完整，无需新增 loader。

新增三个 AttrPatch，均在 `patches/transformers/local_flash_attention.py`：

| ID | 目标基类 |
| --- | --- |
| `transformers.granite-swa.local-fa3-compatibility` | GraniteSWAPreTrainedModel |
| `transformers.granitemoe-swa.local-fa3-compatibility` | GraniteMoeSWAPreTrainedModel |
| `transformers.gpt-oss.local-fa3-compatibility` | GptOssPreTrainedModel |

工厂返回以 flash_attention_3 开头的新列表，不修改原列表。HF 原生方法继续负责
验证、自动纠正和日志。显式 Hub、FA4、Metal 请求保留；不改 mask、sink、位置、
窗口、dtype 或 trust 参数，不在加载失败后重试其他后端。修改属性真正定义的基类，
使 LM wrapper 和嵌套模型一致；仅修改 LM 子类的早期诊断不能覆盖嵌套模型，失败日志保留。

精确门控：transformers 5.16.1、torch/torch_musa 2.7.1、mate 0.2.6、
flash-attn-3 0.2.6+musa。仅 MUSA 可用且 torch.version.cuda 为 None 的进程启用；
静态读取 FA3 interface，确认 MATE 调用和 learnable sink 转发。未知源码、未知模型
列表、CPU/CUDA 进程拒绝；不通过执行 kernel 做能力探测。

训练使用已独立注册的 `mate.attention.learnable-sink-gradient`，见
[MATE 记录](MATE_SINK_GRADIENT_2026-10-10.md)。本次策略不会偷偷启用 mate 套件。
默认全套补丁是验收配置；若用 ONLY 裁剪，不应遗漏设备兼容层和 MATE sink 梯度修复，
只启用三个列表 ID 不等于具备完整训练栈。

## 源码证据

已读取 HF v5.15.1/v5.16.0/v5.16.1/v5.17.0 的兼容列表、attention.forward 与
PreTrainedModel._check_and_adjust_attn_implementation。三模型列表及各自 attention
forward 在四版一致；其他文件差异没有被推广为全框架兼容证明，仅当前版本设备验收。

MATE v0.2.5（e3e10c32545931024565efb80ef5712ed9d1e0c8）与 v0.2.6
（bbcd8b8c715eabddf663a30e000e0f2ebcb39bc3）的 FA3 wrapper 已核查参数和 sink 转发。
安装版 dense/varlen/sink resolver 目标体与 v0.2.6 一致，旧版本未扩大门控。

相邻 checkout 证据目录：
`transformers-musa-report/development/20261010-local-fa3-models/`。
source-audit.json、attention-contracts.json、fa3-provider-audit.json、
fa3-provider-contracts.json 保存固定提交、路径和哈希。目录需要相邻报告仓库。

## 验收与数值边界

环境为 MTT S5000 与上述精确软件栈。验证 BF16 小型未量化模型：hidden_size=32，
两层、两个 attention/KV heads、head width=16，训练输入 [2,7]。

- fixed/：三个原始续写节点全部通过，3 passed / 0 failed / 0 skipped；上游断言未改。
- train-verified.json：同权重 CPU double eager 对照；对 padding 标签设 ignore_index=-100，
  比较有效 token logits、loss、所有参数梯度，并完成 AdamW 更新，sink 参数真实更新。
  三模型都通过，实际 backend 为 flash_attention_3。最初把 padding query 也计入 loss
  的诊断保留于 train-probe.log，不作为等价性结论。
- 普通窗口为 128，大于输入长度。另设 window=3 真正截断：两种 Granite 在相同
  梯度检查下通过。GPT-OSS 的前向/loss 通过，但第一层 sink 梯度超过原诊断界限
  `0.03*max(abs(reference_gradient))+1e-5`：误差 2.0821e-5，参考尺度 2.0801e-4。
  train-window.json 的失败保留，不能写成原检查通过。
- 对 GPT-OSS 固定 Q/K/V 与同一上游梯度重放，第一层 Q/K 最大梯度误差约
  4.91e-7/4.01e-7，sink 约 6.13e-6。整模型中逐 token 正负贡献抵消放大了小梯度
  的相对误差。CPU 参考第一层逐 head 绝对贡献和为 0.002683/0.006968。
  gpt-window-conditioned.json 补充以 `max(原界限, BF16 epsilon*绝对贡献和)`
  作为 sink 的精度预算，其余参数不变，检查及 AdamW 更新通过。这是记录清楚的
  数值条件分析，不是严格 IEEE 误差定理，也没有修改上游断言；原失败仍保留。
- unit-final.log：61 passed / 3 deselected。含新策略的精确门控、来源/设备拒绝、
  原列表不变与显式选择保留，以及已有 FA2 参数、异常和探针逻辑。
  三个无关既有 real_ FA2 重型用例未重复执行，不计为本轮通过。

普通窗口有效 logits 最大误差依次为 0.001419、0.002024、0.001748；loss 差异均小于
0.0002。未更改原 BF16 续写容差。本地 FP16 sink 限制仍在；本轮不宣称量化 20B/120B、
CP、paged graph、非零 dropout 或高阶梯度的完整覆盖，也未做吞吐基准。

train_verified.py、train_window.py、gpt_window_conditioned.py 保存配置和参考计算。
原始节点可用 run_selected.py、09-29 inventory 与本目录 nodes.txt 复现，设置
TRANSFORMERS_TEST_DEVICE=musa，ordinary 模式，指定新的 output 目录。

维护回归补齐了旧 probe 测试中缺失的 audio_quantization 套件预期；保留显式套件
断言。整体适配仍未完成：指定 Hub kernel、MiMoV2Flash 的 FA4、SAM3 不支持 FA3
及其他失败项仍开放，不能把整个 attention 家族计为关闭。

最终维护检查：台账 366 passed，quick-check 与 git diff --check 通过，mypy
68 个源文件通过。fixed/ 冻结运行记录确认三个 ID 均 applied；与交付源码的唯一差异
是随后补上的 PATCHES 元组类型注解，工厂和门控未变，见 final-evidence.json。
全量 baseline-active 跨快照观察为 889 passed / 91 failed / 39 not-observed /
3 skipped；它不是当前源码的一次全量验收。本轮保留可审查 diff，未进行 commit/push。
