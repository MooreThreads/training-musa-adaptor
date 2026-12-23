# 能力与兼容性

[文档导航](README.md) · [配置参考](configuration.md) · [诊断与排查](troubleshooting.md) · [逐 ID 台账](PATCH_LEDGER.md)

选择环境时，先按框架查版本，再核对示例中的软件组合、模型、精度和并行配置。
**版本门控只决定哪些补丁可以尝试应用。** 同一框架的不同功能可能依赖不同版本，实际执行还取决于设备和输入。
查看某个补丁的适用条件，可在[训练进程的报告](troubleshooting.md#查看配置与补丁状态)里查 `version_gates`、`requires` 和 `detail`。

## 训练框架

默认自动识别前三个框架。其他入口的激活方式见[配置参考](configuration.md#启动与冻结)。
下列版本范围对应主要补丁，右栏列出有具体记录的组合和限制。

| 框架 | 主要补丁适用版本 | 选择版本和运行示例 |
|---|---|---|
| Megatron-Bridge | `>=0.4.2,<0.8` | [Qwen3-VL](../examples/megatron_bridge/qwen3_vl/README.md)有 0.4.2、0.6.2、0.7.1 三组记录。0.7.1 配合 Core 0.20.1 另有 [Qwen3 文本 SFT 与续训](../examples/megatron_bridge/qwen3_sft/README.md)和 [Wan2.1 预训练](../examples/megatron_bridge/wan21/README.md) |
| ms-swift | `>=4.0,<4.7` | [4.5.3 的 30 步训练记录](../examples/ms_swift/README.md)涵盖视频 SFT、LoRA、文本 CPT 和 DPO。Megatron attention 后端补丁从 4.3 起适用。[4.6.1 的上游测试](PATCH_LEDGER.md#2026-12-03-ms-swift-461-全量测试驱动补丁轮)仍有多卡失败 |
| LLaMA-Factory | `>=0.9.5,<0.9.6` | 需要 torch_musa 2.13.x。TrainingSuite 3.0.0 主验收用 Transformers 5.16.1 / TRL 0.29.1，超出上游声明上限。普通 pip 组合用 5.6.0 / 0.24.0。请按[安装说明](../examples/llamafactory/README.md#选择安装环境)二选一，并核对[分版本结果](../examples/llamafactory/VALIDATION.md#2-验证两档-trl) |
| NeMo AutoModel | `>=0.8,<0.9` | 需要 torch_musa 2.13.x。[VLM 和 MoE 示例](../examples/automodel/README.md)在每个 worker 中显式安装补丁。使用 DeepEP 时另查[版本和路由条件](PATCH_LEDGER.md#nemo-automodel-原生训练入口) |
| DeepSpeed | `>=0.19.3,<0.21` | [0.19.9](PATCH_LEDGER.md#deepspeed-模型训练验收2026-12-11) 和 [0.20.3](PATCH_LEDGER.md#deepspeed-0203-续验2026-12-16) 有双卡 BF16 训练与恢复记录。0.20.0 的扩展编译参数未被两代 JIT 补丁覆盖，见[版本核查](PATCH_LEDGER.md#deepspeed) |

TMA 的[安装元数据](../pyproject.toml)声明 Python ≥ 3.10。当前维护的训练镜像使用 Python 3.12，
旧版 Python 3.10 镜像的[兼容补丁已退役](PATCH_LEDGER.md#transformers--设备层)。
驱动、PyTorch、`torch_musa`、`torchada >= 0.1.112`、训练框架和可选算子库由训练环境提供。
TMA 与 TrainingSuite 的[版本号相互独立](../CONTRIBUTING.md#本包自身的版本)，升级时请逐项核对依赖。

### 选择训练路径

- **Megatron-Bridge 与 mcore-bridge 是两个项目。** 前者导入 `megatron.bridge`，
  后者导入 `mcore_bridge`。ms-swift 的 Megatron 后端需要核对后者的导出接口，
  例如 4.5.3 要求的 `unwrap_model` 在 mcore-bridge 1.6.3 和 1.7.0 上有差异，见[环境检查](../examples/ms_swift/README.md#1-准备运行环境)。
- **多模态异构并行。** `multi_modal_hetero` 默认随补丁集合启用，面向 Core 0.20.x，
  Bridge 侧另要求 0.7.x。Colocated MIMO、WinPlan、ViT 流水线调度和异步卸载需按[示例](../examples/multi_modal_hetero/README.md)配置。
  可单独禁用该套件，见[配置参考](configuration.md)和[验证记录](PATCH_LEDGER.md#multi-modal-hetero-套件multi_modal_hetero28-项)。
- **LLaMA-Factory。** 已有原生 CLI/YAML 的文本 SFT、DPO、PPO、neat packing、NF4、CP2 和 TE FP8 记录。
  LF `0.9.5` 的 [PEFT `0.21.0` 验证](../examples/llamafactory/VALIDATION.md#peft-0210)限 Transformers `5.16.1` 或 `5.17.0` 配 TRL `0.29.1`，包含双卡 DeepSpeed `0.20.3`。TMA 不改变 pip 依赖解析。
  NF4 使用 PyPI torchada 0.1.121。FA2、TE 等扩展还需匹配当前环境的 ABI。
- **AutoModel。** 默认 MoE 路径只接入非量化 BF16 的 `torch` 和 `deepep` 分发，拒绝 FP8、NVFP4、MXFP8 与 `nccl_ep`。
  `torch` 分发含可训练专家 bias 时需额外注册 `automodel.moe.public-torch-bias-edges`。
  [单机示例](../examples/automodel/_moe_recipe.py)对 TP、PP 和 CP 有额外限制。
- **DeepSpeed。** 启用 torchada 设备适配后可按需指定 `DS_ACCELERATOR=musa`。0.19.9 的 BLAS Linear、
  ZeRO++ 归约与 FP16 优化器修复各有条件。0.20.3 沿用上游 AutoTP 首批输入检查。
  训练记录涵盖 Llama、DeepSeek-V3、Kimi-K2.5、Kimi Linear、GLM-4-MoE 和 MiniMax-M2 的缩小配置。
  [双节点 Ulysses 和 DelayedScaling FP8](PATCH_LEDGER.md#双节点长上下文与-delayedscaling-fp82026-12-11)另有独立的设备和构建要求。

## 适配领域

框架之外，TMA 还适配 PyTorch 的设备接口、算子、分布式后端、checkpoint 和编译路径，
以及 Megatron-Core、Transformer Engine、Transformers、Accelerate、PEFT、MATE 等组件。
可用 `python3 -m training_musa_adaptor list --suites` 查看已安装版本的[补丁套件](configuration.md#按-suite-或-id-选择)。

以 Transformers 为例，一次训练会同时经过多个套件。只启用 `only = ["transformers"]` 会排除设备层、
Torch 和 DeepSpeed 等适配。做对照时通常保留默认集合，用 `disable` 排除单个补丁。

| 阶段 | 相关适配 | 应验证的行为 |
|---|---|---|
| 导入与探测 | 设备接口、本地 FlashAttention 探测和加载、可选分布式类型 | 实际加载的后端与异常原因 |
| 加载模型 | device_map、共享权重、磁盘索引、显存预算内的 offload、resize | 参数设备、预算、权重共享、保存与重新加载 |
| ZeRO 初始化 | 子参数分片后的父初始化、逻辑 shape、冻结参数与 buffer | 多 rank 参数值、RNG、梯度和参数更新 |
| 前反向与生成 | SDPA mask、布局、解码、模型归一化、位置编码、归约、MoE 和 SSM | dtype、全遮蔽行、cache、dropout、重算与梯度 |
| 量化与输入 | FP8 block / tensor-scale、UE8M0、GGUF 元数据、可选 PyAV 音频路径 | 量化语义、饱和、scale、后端错误和输入内容 |

## 已核对的软件栈

下表选取不同时间的实测组合。复现时请以对应记录中的构建、设备和运行条件为准。

| 软件栈 | 核对范围 |
|---|---|
| torch / torch_musa 2.13.0.post1，TE 2.20.2，MTT S5000 | [Core 0.20.1 与 Bridge 0.7.1](PATCH_LEDGER.md#2026-12-08--2026-12-09-rebase-后全量-ut-与-megatron-bridge-071-训练示例实测)有八卡 Qwen 多模态训练和文本 SFT 记录。[Wan2.1](../examples/megatron_bridge/wan21/README.md)另有两种并行配置的验证 |
| torch / torch_musa 2.9.0.post1，TE 2.13，MTT S5000 | [Core 0.20.1 八卡测试](PATCH_LEDGER.md#core-0201-八卡验证)涵盖 MCCL 子组、packed attention 与 eager activation offload。[Bridge 0.7.1](PATCH_LEDGER.md#bridge-071-在-s5000-的训练入口)有 Qwen3-VL-32B（PP8）、Qwen3.5-4B（TP2、DP4）的 BF16 四步训练记录 |
| torch / torch_musa 2.13.x，NeMo AutoModel 0.8.x | [源码基线与设备验证](PATCH_LEDGER.md#nemo-automodel-原生训练入口)含 `85ba620e` / `9686da02`、DeepEP 1.1 和 2.x 的接口核查。实装 DeepEP `2.1.0+musa5.3.0torch2.13.0.post1` |
| RC5 更新版，torch / torch_musa 2.9.0.post1，Python 3.12 | Qwen eager 训练使用 TE 2.13.0、MATE / flash-attn-3 0.2.8、flash-attn 2.8.3.post2、tilelang-musa 0.1.12+musa.4、Transformers 5.16.1。不同 Core / Bridge 组合见[示例](../examples/megatron_bridge/qwen3_sft/README.md) |
| torch / torch_musa 2.7.1 | 历史记录包括 TE 2.0.0、Megatron-Core 0.16.1 和 Transformers 5.16.1。请按[补丁 ID](PATCH_LEDGER.md)查证 |

2026-10-16 的 RC5 旧镜像（flash-attn 2.8.3.post1、MATE 0.2.4、tilelang-musa 0.1.12+musa.2）
已停止支持。该栈的 D=256 THD 触发 muDNN 报错，MATE 反向编译失败。
只为该栈提供的 `flash-attn.varlen-causal-window.musa` 和 7 个 `mate.tilelang.*` 补丁已退役。

## 证据层级

| 证据 | 能证明什么 |
|---|---|
| 源码核查 | 指定上游版本中的目标、签名和调用关系符合补丁要求 |
| CPU 或桩测试 | 局部行为、生命周期、拒绝路径和异常传播 |
| MUSA 算子验证 | 指定输入和软件栈的数值、梯度或设备行为 |
| 框架和多 rank 验证 | 指定模型、负载和并行组合下的运行行为 |
| 恢复与训练验证 | 对应配置的优化器、RNG 和 checkpoint 连续性 |

性能结论需要同栈、同输入的基准。补丁状态为 `applied` 或一次训练正常退出，都不足以证明数值等价或吞吐提升。

## 已知边界

- torch_musa 2.7.1 的 compile / Inductor / Dynamo fullgraph 未纳入支持范围。
  2.9.0 已有[定向编译验证](testing.md#编译与图捕获)，例如台账中的 `transformers.eomt.sdpa.fp32-additive-mask.torch29`。
  eager Triton / TileLang JIT、预热后的图捕获与模型端到端编译需要分别验证。
- 原生 TE 注意力、特定导入顺序和多卡训练仍有[已知缺口](PATCH_LEDGER.md#已知缺口如实记录)。
  [S5000 能力限制清单](MUSA_CAPABILITY_LIMITATIONS.md)保留指定构建上的失败和补偿方法。
- FP64 主机计算有传输成本。FP8 scale 和 UE8M0 编码修复只覆盖相应操作，完整 DeepGEMM、
  grouped / batched expert 路径仍需逐项验证。
- 训练恢复需在新进程中检查分片、优化器、RNG 和后续更新。仅通过 [checkpoint 元数据校验](CHECKPOINT_VALIDATION.md)
  无法证明训练可连续恢复。

## 升级与退役

升级驱动、torch_musa、框架或算子库后，重新核对实际加载的源码与相关行为。
新增或改变门控按[版本核查流程](../CONTRIBUTING.md#version_gates-的必做核查)执行。
退役补丁前，在新进程禁用它并复验原场景。
