# ms-swift-adapted 迁移遗留问题审计（2026-10-30）

本文集中记录依据
[ms-swift-adapted 性能 patch 迁移指导](MS_SWIFT_ADAPTED_OPTIMIZATION_MIGRATION_2026-10-29.md)
仍未完全关闭的事项。它与逐 ID 台账配套使用：台账记录当前 patch 状态，本文记录
未完成原因、证据、风险和恢复工作时的验收要求。

本文不把“进程退出 0”“单步前向通过”“局部 benchmark 有收益”升级为完整训练支持，
也不通过放宽断言、改写 baseline 或强制回退来消除失败。

## 当前可使用范围

当前最适合性能转测的 GDN 入口是 mcore 默认 patch：

```text
mcore_bridge.qwen35.gdn.compile-helpers
MUSA BF16 training
Qwen3.5 dense/MoE mcore GatedDeltaNet
context parallel = 1
pipeline parallel = 1
expert parallel = 1
非 packed、非 decode、非 graph-capture
```

该范围已经完成单卡、TP=2、autocast、checkpoint 重算、world=1/2 新进程恢复、
tiny dense/MoE 更新和真实 Qwen3.5 shape 的局部 warm benchmark。PP/EP 会在 preflight
阶段保留上游 GDN 路径；HF selective compile 不在默认注册表中。

真实 shape 的单层 warm 结果为：9B、T=4096 约 1.0%，9B、T=8192 约 8.7%，9B、
T=16384 约 10.0%，35B-A3B、T=4096 约 2.9%。这些数字包含固定输入、前反向同步和
外部 GDN kernel，但不代表完整训练吞吐，也不包含冷启动成本。

## 1. PP/EP GDN compile：生产拒绝路径与强制编译诊断必须分开

### 1.1 当前生产实现为什么拒绝

当前 mcore patch 的 `_eligible` 在以下任一条件成立时返回 False：

```python
pipeline_model_parallel_size != 1
expert_model_parallel_size != 1
```

拒绝后调用原始 `GatedDeltaNet.forward`，不会创建 compile bundle，也不会改变 TileLang
主 kernel、通信或并行计划。这个限制是针对当前 bridge 版本和当前 rewrite/原生 L2
边界的保守保护，不是对所有 GDN 实现的数学结论。

### 1.2 生产拒绝路径的最新证据

8 rank TP=2、PP=2、EP=2、SP worker 中，baseline 和 enabled 两个作业都完成了两步，
各自退出码为 0；enabled 侧的 GDN compile 被 preflight 拒绝。随后比较两个独立作业
的状态时，`rank-0` 的 optimizer state 出现：

```text
state.23.exp_avg
dtype: float32
relative L2 difference: 0.034741
maximum absolute difference: 2.568216e-6
state norm: 3.741124e-4
```

因此该失败不能证明“compile 导致差异”：两侧在此场景都走了上游 GDN，差异发生在
独立 launcher 的 baseline/enabled 作业之间。它说明当前 PP/EP 训练本身仍有跨作业
归约、通信时序、kernel 非确定性或随机状态差异，不能用一次 enabled/baseline 对照
关闭 PP/EP 验收。

证据入口：

- `tests/qwen35_gdn_pp_ep_smoke.py`
- `tests/test_mcore_gdn_compile.py::test_eight_rank_pp_ep_training_state`
- 最近失败目录：`/tmp/pytest-of-root/pytest-100/test_eight_rank_pp_ep_training0/`

### 1.3 强制放行 compile 的独立诊断

为了验证拒绝路径没有掩盖 compile 问题，曾在临时 worker 中仅移除 PP/EP 两个 preflight
条件，保留其余实现：

```text
8 × MTT S5000
TP=2, PP=2, EP=2, SP
BF16, FP32 master AdamW
两步，每步四个 microbatch
```

compile 与新的 baseline-repeat 都完成运行，但全状态比较得到：

| 项目 | 结果 |
|---|---:|
| 比较 tensor 总数 | 1260 |
| 超过相对误差 0.02 | 44 |
| 最大相对误差 | 约 0.09784 |
| 典型 `exp_avg` 相对误差 | 约 0.04919 |
| 典型 `exp_avg` 最大绝对差 | 约 7.59e-6 |
| baseline-repeat 自身超过 0.02 | 0 项 |

这次诊断说明强制放行 compile 后确实存在额外状态差异，但不能把所有误差都解释成
BF16 量化。被比较的 optimizer `exp_avg` 是 **FP32**；`2.57e-6` 绝对差本身对训练
通常很小，但该 state 的范数也很小，所以相对 L2 可能达到数个百分点。当前断言只用
相对阈值，会放大这类近零 state 的比例误差。

临时关闭 `emulate_precision_casts` 后，差异降为 493 个 tensor、8 个超过 0.02，最大
相对误差约 0.04098；但同一设置会使单卡正式 smoke 的 `dt_bias` 梯度达到 0.023626，
因此不能直接写入生产实现。

已有的“只编译 normalized_qkv”与“只编译 expand_decay”实验也没有关闭 PP/EP 全状态
差异，不能简单把问题归因于某个单一 helper。所有这些实验都是诊断，不改变生产 gate。

### 1.4 为什么旧版 ms-swift-adapted 看起来可以 PP/EP compile

旧版实际存在两条不同路径，不能只按环境变量名称比较：

1. 旧版 selective compile 位于相邻 checkout 的
   `ms-swift-adapted/swift/megatron/model/mm_gpts/qwen3_5.py`，
   在 Qwen3.5 HF GDN wrapper 内显式编译 `prepare_qkv`、`g_beta`、`gated_norm`，并在
   sequence parallel 时执行 gather/reduce-scatter。
2. 旧版启动脚本要求 `SWIFT_GDN_TORCH_COMPILE=1` 时
   `SWIFT_USE_MCORE_GDN=0`，见相邻 checkout 的
   `ms-swift-adapted/examples/musa/qwen3_5/run_qwen3_5_397b_slice4_video_hhr.sh`。
   也就是说它编译的是 HF wrapper，而不是当前 mcore
   `mcore_bridge.model.modules.gated_delta_net.GatedDeltaNet.forward`。
3. 旧版的 PP/EP 脚本因此可以在每个 rank 的本地 HF GDN wrapper 上创建 compile helper；
   pipeline 只分配不同 layer，sequence parallel 由 wrapper 显式收集和散分。
4. 旧版测试
   `ms-swift-adapted/tests/megatron/test_musa_gdn_compile.py`
   主要验证 helper 数值、梯度和构造，不提供当前这种 8 rank mcore PP/EP compile 与
   optimizer 全状态的严格对照。

因此，旧版“PP/EP 可以 compile”与当前 mcore patch 的“PP/EP 暂不放行”并不矛盾：
它们编译的调用点、forward 结构、sequence-parallel 处理和数值边界不同。

### 1.5 恢复 PP/EP 验收时的正确判据

不能只把断言从相对误差 0.02 改大。建议分三层：

1. **状态误差层**：对 FP32 optimizer state 使用 `atol + rtol` 混合规则，单独报告
   state norm、最大绝对差和相对 L2；对参数、梯度和 loss 使用独立阈值。
2. **稳定性层**：至少多个 seed、多个连续 update、baseline-repeat 和 compile-repeat，
   检查误差是否随 step 单调放大；同时记录通信/归约顺序和随机状态。
3. **训练层**：完成 PP/EP checkpoint save/load、新进程 RNG 恢复、loss/grad norm 有限性、
   TileLang JIT 与通信无挂起，才考虑放宽 gate 或启用 compile。

在这些证据完成前，PP/EP 继续走上游是正确的 fail-closed 行为。

## 2. HF selective compile 性能回退

HF patch 仍是开发模块，未默认注册。它将 GDN 主 forward 外的三个纯 tensor 区域作为
compile 边界：

1. QKV reshape、Q/K L2 和 GQA head expansion；
2. `g` 与 `beta` 的 pointwise 计算；
3. gated RMSNorm。

当前实测中，HF 小 GDN 和较大 `hidden=2048, T=1024` 都比 eager 慢。现有证据不能
把回退归因于一个“缺失的融合算子”：

- recurrent FLA/TileLang 主 kernel 已在 compile graph 外；
- FLA 原生 L2 和 softplus 的前反向边界不能被普通 Inductor 分解替换；
- MUSA 现有 RMSNorm/GatedNorm kernel 可以作为候选，但必须保持 module hook、参数梯度、
  gate 激活和 dtype 语义；
- QKV reshape/GQA 本身可能只是 launch/contiguous 开销，compile graph 不一定比 eager
  kernel 更快；
- `torch.compile` 首次编译、specialization 和小 tensor graph 调度开销不能混入 warm
  kernel 数字中。

恢复工作时应分别测量三个 helper 的 eager/compiled forward、backward、compile cold time、
warm time 和峰值显存，再决定是否删掉某个区域或接入现成融合 kernel。不能直接把整个
GDN forward 交给 Dynamo，也不能用失败后 eager 重跑掩盖 compiler error。

证据入口：

- `src/training_musa_adaptor/patches/transformers/qwen35_gdn_compile.py`
- `tests/qwen35_gdn_compile_bench.py`
- [GDN 开发记录](QWEN35_GDN_COMPILE_2026-10-30.md)

## 3. 已实现但仍有验收缺口的其他 patch

| 范围 | 已有证据 | 遗留问题 |
|---|---|---|
| VisionPatchEmbed GEMM | 四类 Qwen vision tower 的 MUSA 前反向、梯度、hook、state dict；HF 5.16.1；Swift 已确认第三方 GEMM 所有权 | 长视频/更多版本/完整训练吞吐尚未关闭；Swift 侧本包不是实际 GEMM owner |
| Vision shape cache | 四类模型、mixed grid、temporal `t=4`、RoPE 组合、graph capture/backward、Swift 单卡 checkpoint | 长视频吞吐、多卡恢复、更多版本和完整模型性能未验收 |
| Accelerate bucket view | 2/8 rank、full SFT、LoRA、Swift 单卡/两卡 checkpoint | Swift 两卡 checkpoint 为隔离 DDP 状态而关闭 activation checkpointing；开启时当前 Swift/Transformers 栈出现 29→27 tensor 的上游 `CheckpointError`；长程/大模型性能未测 |
| mcore attention / MLP builder | 单卡、TP=2 和实际调用点验证 | 完整 SFT/DPO、跨版本和大模型训练未验收 |

## 4. 版本与环境遗留项

1. mcore GDN gate 已对 bridge 1.6.2–1.6.5 目标源码做过结构核对，但 Core/Torch/MUSA
   的完整发行线和 vendor build 变化仍未完成逐版本审计；不能把当前 wheel 通过推广到
   全部 2.9.x。
2. HF compile 的 Transformers 5.17+ 目标结构已观察到变化，当前 gate 保守限定；后续
   若要扩大范围，必须重新核对签名、decorator、helper anchor 和调用者。
3. 当前完整 `pre-push` 曾受到环境因素影响：`ruff` 缺失，以及 MATE cold TileLang
   编译超过测试 subprocess timeout。MATE 独立运行最终通过，但完整 pre-push 需要在
   工具齐全且明确 timeout 口径的环境重跑。
4. 这些环境问题不能被记作 patch 通过，也不能通过删除测试或增加无界 timeout 消除。

## 5. 恢复工作顺序

1. 先固定 PP/EP baseline-repeat，补齐 dtype、state norm、absolute/relative error、
   seed 和通信配置记录。
2. 将 compile 诊断拆成 QKV/L2、g-beta、norm 三个独立变量，确认误差是否由某个边界
   单独引入。
3. 只有在多 step、多 seed、checkpoint/RNG 和通信稳定后，才决定是否为 PP/EP 增加独立
   mcore 变体；不能复用 CP=1/PP=1/EP=1 的 patch ID 表示更宽行为。
4. 对 HF compile 先做 helper 级性能分解，再决定删除回退区域、接入现成融合 kernel
   或继续保持未注册。
5. 重新执行长视频、多卡 vision cache、Swift activation checkpoint、完整 pre-push 和
   版本边界测试，分别记录源码核查、硬件验收和完整训练验收。

## 证据索引

- [GDN compile 记录](QWEN35_GDN_COMPILE_2026-10-30.md)
- [DDP bucket view 记录](ACCELERATE_DDP_BUCKET_VIEW_2026-10-30.md)
- [Swift tiny SFT 记录](MS_SWIFT_TINY_SFT_2026-10-30.md)
- [补丁台账](../PATCH_LEDGER.md)
- [迁移实施指导](MS_SWIFT_ADAPTED_OPTIMIZATION_MIGRATION_2026-10-29.md)
