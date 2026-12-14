# 能力与兼容性

[文档导航](README.md) · [逐 ID 台账](PATCH_LEDGER.md)

本库按经过核实的调用契约适配框架：版本门控限定某项补丁可以尝试应用的范围，设备与
输入检查进一步决定实际路径，两者都不能代替数值或完整训练验证。逐项验证状态以
[台账](PATCH_LEDGER.md)为准。

## 适配领域

| 领域 | 主要能力 | 使用前需核实 |
|---|---|---|
| 设备与 Torch | 与 torchada（**≥ 0.1.112**，环境侧前置依赖）硬绑定的设备接口适配；SDPA、FP64、UE8M0、SiLU、排序、checkpoint、FX 与分布式后端适配 | torchada 缺失或过旧时激活即报 `MusaUnavailable`（附安装指引），无原生 fallback；每项 dtype / 布局 / 设备条件仍需核实 |
| NeMo AutoModel | 原生 recipe 的设备初始化、DeviceMesh 与通信、RNG、checkpoint 控制、梯度范数、DP 计数归约、非量化 BF16 MoE 运行时核验（`dispatcher="torch"` / `"deepep"`）以及 DeepEP 1.1/2.x 兼容与确定性置换归约 | MUSA 适配按[补丁版本范围](../src/training_musa_adaptor/backends/automodel_support.py)和实际目标绑定 TorchAda；默认套件拒绝 FP8/NVFP4/MXFP8 与 `nccl_ep`，不施加单机或 TP/PP/CP 限制（单机示例约束位于 [examples/automodel/_moe_recipe.py](../examples/automodel/_moe_recipe.py)）；`torch` 路由下含可训练专家 bias 时需显式挂载外部按需补丁 `automodel.moe.public-torch-bias-edges`。Torch 2.13 的单卡和多 rank 设备验证见[台账](PATCH_LEDGER.md#nemo-automodel-原生训练入口)。训练恢复须按模型、配置和拓扑验证 |
| LLaMA-Factory 0.9.5 | TrainingSuite 3.0.0 主验收为 Transformers 5.16.1 / TRL 0.29.1；原生 CLI/YAML 已验文本 SFT、DPO、PPO、neat packing、NF4、CP2 和 TE FP8。 | MUSA 5.3.0 / torch 2.13.0.post1，NF4 实测 PyPI torchada 0.1.121；FA2/TE 需匹配 ABI。主组合超出 LF 发行依赖上限；普通 pip 组合为 5.6.0 / 0.24.0。见[安装](../examples/llamafactory/README.md)和[分版本验收](../examples/llamafactory/VALIDATION.md#2-验证两档-trl)。 |
| Transformers | attention 探针及本地 FA3 接入，模型数值修复、设备映射、offload、ZeRO 初始化、量化和音频加载 | 模型类、框架版本、加载方式和所选 kernel |
| Megatron-Core / TE | attention、norm、RoPE、MoE、GEMM、SSM，以及通信、checkpoint、图接口和训练系统适配 | Core / TE 版本组合、并行配置、dropout、重算和恢复语义 |
| DeepSpeed / PEFT | 指定调度器、优化器、ZeRO 及 PEFT 调用点 | provider 的真实实现、参数分片、优化器状态和多 rank 验证 |
| Megatron-Bridge | 训练接口及 Qwen3-VL 多模态接入 | 已适配 **0.4.2、0.6.2 和 0.7.1** 的训练接口与数据输入。见[示例](../examples/megatron_bridge/qwen3_vl/README.md) |
| mcore-bridge | 独立 SSM 调用点接入共享 GDN 实现 | 与 Megatron-Bridge 是不同项目；不能共用验证结论 |
| MATE | 指定本地构建的 attention sink 梯度修复 | 安装包的源码契约与该调用路径 |

Transformers 各使用阶段的相关适配与应验证的行为：

| 阶段 | 相关适配 | 应验证的行为 |
|---|---|---|
| 导入与探测 | 设备接口、本地 flash-attention 探针和 loader、可选分布式类型 | 实际加载的 provider 与异常原因，不能只看 available 标志 |
| 加载模型 | device_map、tied weight / disk index、预算内的 offload 回退、resize | 参数设备、预算、权重共享、保存与重新加载 |
| ZeRO 初始化 | 子参数分片后的父初始化、逻辑 shape、冻结参数与 buffer | 多 rank 参数值、RNG、梯度和参数更新 |
| 前反向与生成 | SDPA mask / 布局 / decode、模型 norm / 位置 / reduction / MoE / SSM 修复 | dtype、全遮蔽行、cache、dropout、重算与梯度 |
| 量化与输入 | FP8 block / tensor-scale、UE8M0、GGUF 元数据和可选 PyAV 音频路径 | 量化语义、饱和、scale、provider 错误和输入内容 |

这些能力由 `transformers`、`torch_ops`、`platform` 等 suite 共同提供，不要在
文件层用 `only = ["transformers"]` 期待自动补齐设备层、Torch 或 DeepSpeed 依赖；
通常保持默认集合，只在对照测试中 disable 某项补丁。

## 已核对的软件栈

| 软件栈 | 已核对内容 |
|---|---|
| torch / torch_musa 2.7.1（`>=2.7.1,<2.7.2`） | 台账主要历史设备记录：TE 2.0.0、Megatron-Core 0.16.1、transformers 5.16.1（transformers 门控 `>=5.16.1,<5.20`） |
| RC5：torch / torch_musa 2.9.0.post1（Python 3.12） | 指定 Qwen 训练配置的 eager 路径：TE 2.13.0、MATE / flash-attn-3 0.2.8、flash-attn 2.8.3.post2、tilelang-musa 0.1.12+musa.4、transformers 5.16.1 |
| Megatron-Core 0.19；Megatron-Bridge 0.4.2 / 0.6.2 | 专项记录 |
| Megatron-Core 0.20.1，8×MTT S5000 | 已用上游 UT 验证 MCCL 子组、packed attention 和 eager activation offload。逐项结果与图捕获限制见[八卡验证记录](PATCH_LEDGER.md#core-0201-八卡验证)。 |
| Megatron-Bridge 0.7.1 + Core 0.20.1，8×MTT S5000 | 真实 HF 权重与 LLaVA 数据下，Qwen3-VL-32B（PP8）和 Qwen3.5-4B（TP2、DP4）均完成 BF16 四步训练，进程正常退出。见[训练入口](PATCH_LEDGER.md#bridge-071-在-s5000-的训练入口)。 |
| Torch / torch_musa 2.13（`>=2.13,<2.14`）+ NeMo AutoModel（`>=0.8,<0.9`，源码基线 `85ba620e` / `9686da02`）+ DeepEP（`>=1.1,<1.2` / `>=2.0,<3.0`，实装 `2.1.0+musa5.3.0torch2.13.0.post1`） | 原生 AutoModel 启动（含 `initialize_distributed(..., legacy_nccl)`）、公共 BF16 MoE 运行时核验与单机启动示例、DeepEP 1.1/2.1 双版本门控与空路由/确定性置换归约（兼容 `max_num_local_experts` 与 `per_expert_output` 签名），以及原生 `torch.segment_reduce` / `GroupedExperts` bias 反向设备回归 |

具体 build、源码、设备和运行条件以[台账](PATCH_LEDGER.md)及各示例 README 为准：
这不是安装清单，也不是门控范围内全部版本的兼容承诺。RC5 范围只覆盖 eager 路径，
不扩展为 TE 2.13 全量接口、原生 FA2 的全部形状或 compile 的验收。设备层与 torchada
（≥ 0.1.112）硬绑定：缺失或过旧时激活报 `MusaUnavailable` 并附安装指引，本库不再
维护无 torchada 的原生 Python fallback。

RC5 旧版镜像（flash-attn 2.8.3.post1 / MATE 0.2.4 / tilelang-musa 0.1.12+musa.2，
2026-10-16）不再支持：其上 D=256 THD 会进入 muDNN 报错，MATE 0.2.4 backward 会
编译失败；只为该栈存在的 `flash-attn.varlen-causal-window.musa` 与 7 个
`mate.tilelang.*` 补丁已随新栈删除。

2026-10-14 至 10-26 的逐目标源码核查（transformers 5.16.0–5.19.0、151 个补丁
扩展、SGLang 厂商快照变体、两 rank ZeRO 恢复与局部设备验证）结论已收敛进台账及
各示例 README；旧 TE2.0、DeviceMesh 等门控没有整体放宽，上游已修复或契约变化的
目标按记录收窄。本包自身版本与 TrainingSuite 版本相互独立，规则见
[贡献指南](../CONTRIBUTING.md)。

## 证据层级

| 证据层级 | 能证明什么 |
|---|---|
| 源码契约核查 | 指定上游版本中的目标、签名和调用关系符合补丁要求 |
| CPU / 桩单元测试 | 局部行为、生命周期、拒绝路径和异常传播 |
| MUSA 算子 smoke | 指定输入和栈的数值、梯度或设备行为 |
| 框架 / 多 rank 验证 | 指定模型、负载和并行组合下的运行行为 |
| 恢复与训练验证 | 对应配置的 optimizer / RNG / checkpoint 连续性 |

测试文件存在、进程退出正常或 patch 状态为 applied 均不能代替这些验证；性能结论
必须来自同栈、同输入的基准，不能由使用了“融合”实现推导。

## 已知边界

- 历史 torch_musa 2.7.1 的 compile / inductor / Dynamo fullgraph 路径不作为已支持
  能力；包含 compile 的上游测试按实际调用链单独记录，不能改写为通过。2.9 镜像的
  版本门控核查未执行 compile / Inductor 验收，不能继承旧栈的延期分类或声明通过。
  eager Triton / TileLang JIT 和预热后的 eager graph 捕获分别判断与验证。
- 原生 TE DPA、部分框架先导入顺序、完整 ms-swift / mcore-bridge 训练与恢复仍有
  台账所列缺口。
- graph 支持取决于具体 provider、分配与同步行为：单个 SiLU / FP8 replay 通过不能
  证明整个训练图适用，旧 TE 图接口的限制也不能推广为所有 eager graph 都不可用。
- FP64 主机计算桥保留精度与输出设备，但有传输成本，不是所有 FP64 运算的透明
  高性能支持。
- FP8 block / tensor-scale 和 UE8M0 编码修复不提供完整 DeepGEMM 计算支持；
  grouped / batched expert 路径仍有未验证范围。
- checkpoint、通信、offload 和 RNG 必须单独验收；配置切换和卸载不保证复原全部
  进程状态。

## 升级与退役

升级驱动、torch_musa、框架或 kernel provider 后，应重新核对实际源码与相关行为，
不能因版本号仍满足 gate 就沿用全部结论。新增或改变门控按[贡献指南](../CONTRIBUTING.md)
的核查流程执行；补丁退役需在新进程禁用它后复现原场景并通过验证。
