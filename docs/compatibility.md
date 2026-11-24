# 能力与兼容性

[文档导航](README.md) · [逐 ID 台账](PATCH_LEDGER.md)

本库按经过核实的调用契约适配框架。版本门控限定某项补丁可以尝试应用的范围，
设备与输入检查进一步决定实际路径；两者都不能代替数值或完整训练验证。
本页解释能力边界，逐项验证状态以[台账](PATCH_LEDGER.md)为准。

## 适配领域

| 领域 | 主要能力 | 使用前需核实 |
|---|---|---|
| 设备与 Torch | torchada（若安装）或本库原生 Python fallback 的设备接口补偿；SDPA、FP64、UE8M0、SiLU、排序、checkpoint、FX 与分布式后端适配 | torchada 缺失时仅承诺已覆盖的 Python CUDA-style API；每项 dtype / 布局 / 设备条件仍需核实 |
| Transformers | attention 探针及本地 FA3 接入，模型数值修复、设备映射、offload、ZeRO 初始化、量化和音频加载 | 模型类、框架版本、加载方式和所选 kernel |
| Megatron-Core / TE | attention、norm、RoPE、MoE、GEMM、SSM，以及通信、checkpoint、图接口和训练系统适配 | Core / TE 版本组合、并行配置、dropout、重算和恢复语义 |
| DeepSpeed / PEFT | 指定调度器、优化器、ZeRO 及 PEFT 调用点 | provider 的真实实现、参数分片、优化器状态和多 rank 验证 |
| Megatron-Bridge | 训练接口及 Qwen3-VL 多模态接入 | 分别适配 **0.4.2 和 0.6.2** 的源码契约和输入数据；见[示例](../examples/megatron_bridge/qwen3_vl/README.md) |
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

## 软件栈与证据

台账中的主要历史设备记录对应 `torch / torch_musa 2.7.1`、
`Transformer Engine 2.0.0+651a47b7`、`Megatron Core 0.16.1` 和 `transformers 5.16.1`，
另有 Core 0.19 与 Bridge 0.4.2 / 0.6.2 专项记录。具体 build、源码、设备和运行条件
以[台账](PATCH_LEDGER.md)及各示例 README 为准。
这些记录不是自动选择依赖的安装清单，也不是对门控范围内全部版本的兼容承诺。

RC5（Torch / torch_musa 2.9.0.post1、TE 2.13.0+213a232e）的指定 Qwen 训练配置、
所需 attention 修复与实测结论已收敛进台账及各示例 README。
该范围只覆盖 eager 路径，不扩展为 TE 2.13 全量接口、原生 FA2 的全部形状或 compile 的验收。

2026-10-14 的历史核查中， transformers 补丁门控为 `>=5.16.1,<5.20`，torch / torch_musa 为
`>=2.7.1,<2.7.2`（该轮镜像为 transformers 5.19.0、torch / torch_musa 2.7.1.post1）；
该轮完成了 5.16.0–5.19.0 逐目标源码与调用点核对、契约差异处理和单元 + 真实栈回归，
上游已修复或契约变化的目标按记录收窄。设备层在 torchada 缺失时使用本库原生 fallback；
该 fallback 不包含 torchada 的 C++ 扩展翻译和 CUDA 扩展构建适配。该轮镜像的
`kernels` 缺失、mate / flash-attn-3 为 0.2.3 等差异与未完成验收以台账记录为准。

2026-10-19 镜像为 torch / torch_musa 2.9.0.post1、TE 2.13.0、MATE/FA3 0.2.4、
torchada 0.1.97，Transformers 经用户更新为 5.16.1。按逐目标核查扩展 151 个补丁，
另新增 SGLang 厂商快照变体；旧 TE2.0、DeviceMesh 等门控没有整体放宽。该轮执行了
两 rank ZeRO 恢复与局部设备验证；MATE/TVM 后向问题和未验证范围见[台账](PATCH_LEDGER.md)。

2026-10-26 的 RC5 更新版镜像为 Python 3.12、MATE 0.2.8、flash-attn 2.8.3.post2、flash-attn-3 0.2.8+musa、
tilelang-musa 0.1.12+musa.4、TE 2.13.0+4d33acc2，同时 RC5 旧版（2026-10-16 镜像）不再支持：只为该栈
（flash-attn 2.8.3.post1 / MATE 0.2.4 / tilelang-musa 0.1.12+musa.2）存在的
`flash-attn.varlen-causal-window.musa` 与 7 个 `mate.tilelang.*` 已删除（新栈已原生修复），
其余 FA/MATE 门控按新版本源码与设备核对后调整。在 RC5 旧版镜像上继续使用本包时，D=256 THD
会进入 muDNN 报错、MATE 0.2.4 backward 会编译失败。决策与证据见[台账](PATCH_LEDGER.md)。

本包自身版本与 TrainingSuite 版本相互独立；版本变更规则见[贡献指南](../CONTRIBUTING.md)。

| 证据层级 | 能证明什么 |
|---|---|
| 源码契约核查 | 指定上游版本中的目标、签名和调用关系符合补丁要求 |
| CPU / 桩单元测试 | 局部行为、生命周期、拒绝路径和异常传播 |
| MUSA 算子 smoke | 指定输入和栈的数值、梯度或设备行为 |
| 框架 / 多 rank 验证 | 指定模型、负载和并行组合下的运行行为 |
| 恢复与训练验证 | 对应配置的 optimizer / RNG / checkpoint 连续性 |

测试文件存在、进程退出正常或 patch 状态为 applied 均不能代替这些验证。
性能结论必须来自同栈、同输入的基准，不能由使用了“融合”实现推导。

## 已知边界

- 历史 torch_musa 2.7.1 的 compile / inductor / Dynamo fullgraph 路径不作为本项目
  已支持能力。包含 compile 的上游测试按实际调用链单独记录，不能改写为通过。
  eager Triton / TileLang JIT 和预热后的 eager graph 捕获需要分别判断与验证。
  2.9 镜像的版本门控核查未执行 compile / Inductor 验收，不能继承旧栈的延期分类或声明通过。
- 原生 TE DPA、部分框架先导入顺序、完整 ms-swift / mcore-bridge 训练与恢复仍有台账所列缺口。
- graph 支持取决于具体 provider、分配与同步行为。单个 SiLU / FP8 replay 通过不能证明整个
  训练图适用，旧 TE 图接口的限制也不能推广为所有 eager graph 都不可用。
- FP64 主机计算桥保留精度与输出设备，但有传输成本；它不是所有 FP64 运算的透明高性能支持。
- FP8 block / tensor-scale 和 UE8M0 编码修复不提供完整 DeepGEMM 计算支持；grouped / batched
  expert 路径仍有未验证范围。
- checkpoint、通信、offload 和 RNG 必须单独验收。配置切换和卸载不保证复原全部进程状态。

## 升级与退役

升级驱动、torch_musa、框架或 kernel provider 后，应重新核对实际源码与相关行为，
不能因版本号仍满足 gate 就沿用全部结论。新增或改变门控按[贡献指南](../CONTRIBUTING.md)
的核查流程执行；补丁退役需在新进程禁用它后复现原场景并通过验证。
