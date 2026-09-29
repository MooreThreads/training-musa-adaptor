# 补丁台账（逐 ID）

本表是唯一权威状态表：每个补丁 ID 的实现与验证状态逐条维护，不用通配符
代替；能力在通过相应检查前不进入"已验证"列。

门控策略：megatron 补丁全部声明 `megatron-core` 门控；上界按
core_v0.17/0.18/0.19 分支逐目标校准（接口在边界处明显变化的拆分为独立
变体补丁，目标被移除/改名的封在移除线；0.17 变体边界写作 `0.17.0rc0`，
因上游 `core_v0.17.0` tag 报告该版本号），策略见
`patches/megatron/__init__.py`。

验证记号：✅硬件 = 真实 MUSA 栈验证；✅单元 = CPU/桩单元测试通过；
⚠️ = 已知限制或缺口。

## 验证记录的适用范围

已有设备验证记录对应 torch / torch_musa 2.7.1、Transformer Engine
2.0.0+651a47b7、Megatron Core 0.16.1、transformers 5.16.1；这是指定栈的记录，
不是对版本门控内所有版本的硬件承诺。不同软件栈及改动后须按相关范围复验。
性能、硬件和训练结果必须附环境、命令及输出记录，不能由“已实现”或测试文件存在推断。

| 范围 | 本仓库验证入口 |
|---|---|
| 设备层与真实导入顺序 | [test_torch_cuda.py](../tests/test_torch_cuda.py) |
| RMSNorm / attention 前后向 | [RMSNorm](../tests/integration/test_rms_norm_musa.py)、[attention](../tests/integration/test_attention_musa.py) |
| GDN / RoPE / TE norm-linear | [SSM](../tests/test_ssm.py)、[RoPE](../tests/test_rope.py)、[TE norm](../tests/test_te_layer_norm.py)，按各用例条件启动硬件 worker |
| 控制通信 | [test_control_collectives.py](../tests/test_control_collectives.py)，包含两 rank 用例 |
| 注册表与逐 ID 覆盖 | [test_ledger.py](../tests/test_ledger.py) |

2026-09-22 静态审查修复及源码依据见 [审查记录](REVIEW_2026-09-22.md)。
2026-09-22 那轮按用户要求未运行测试；下表相关 ID 已注明待复验，历史结果不覆盖本轮修改。

## 已有场景验证记录

| 场景 | 结果 |
|---|---|
| Core wheel 端到端（pretrain_gpt.py，2 卡，5 迭代，local impl） | ⚠️ 待重新验收：当前仓库无对应启动器与完整执行记录，不能据局部单元测试声明原始训练入口通过 |
| 无 Megatron 自动激活（transformers-only，Qwen3-VL RMSNorm） | ✅ 通过：bf16 前向/反向有限、数值对照 <2e-2、dtype 提升保留、ENABLED=0 硬退出、DISABLE 生效 |
| attention 硬件矩阵 | ✅ mudnn/te_unfused/GQA 前向+反向、数值 ≤2e-2、mate d=192 前向+反向与参考一致、packed THD 含 padded offsets/空序列零梯度、force 不降级、策略切换改实际路径 |
| fp8 norm-linear（1/2 卡，TP/SP，checkpoint 分片） | ✅ TE_PASS（16 项） |
| Megatron-Core 0.16.1 / 0.19 上游单测全量（8 卡逐文件，d2a471a） | ✅ 0.16.1 对 `main` 0 回归、71 条转通过；0.19 对 megatron-musa-patch 适配 11 条转通过，2 条差异为旧包假通过；见 [0.16.1 / 0.19 验收记录](CORE019_SWEEP_2026-09-25.md) |
| Megatron-Bridge 0.4.2 Qwen3-VL-32B LLaVA-Pretrain（Core 0.19，8 卡 TP1 PP8，bf16，200 步 + 50 步重复） | ✅ 与 megatron-musa-patch 0.19 适配对齐：51–200 步 loss 逐步相对差均值 0.216%（old/new 之间 0.334%），1–50 步本包自身重复 0.146%；步时 22.18 s vs 22.37 s；见 [Bridge 0.4.2 验证记录](BRIDGE_0.4.2_2026-09-25.md) |
| RoPE 融合 | ✅ ROPE_PASS（8 项，真实 apex 核） |
| GDN TileLang | ✅ SSM_PASS：分发位级一致、与 FLA 前向/反向一致、fla-only 降级位级一致、DISABLE 新进程恢复 |
| factory-shim torchscript | ✅ 子进程端到端（ms-swift zigzag_ring_attn 形态）；✅ [09-23 链式 shim 修复](REVIEW_2026-09-23.md)（torchada 0.1.86 在下、TE 在上，`import swift.megatron` 真实链） |

## 逐 ID 状态

### transformers / 设备层

| ID | 目标位置 | 状态 | 验证 |
|---|---|---|---|
| `transformers.qwen3-vl.text-rms-norm.fused-torch` | `patches/transformers/rms_norm.py` | 已实现（已验证） | ✅硬件；fp16/bf16 同 dtype 才融合 |
| `python.typing.override.backport` | `patches/python_compat.py`（触发 `emerging_optimizers`） | 新增（emerging-optimizers 0.1/0.2 在模块顶层 `from typing import override`；core≥0.17 无保护导入，CPython 3.10 上 `import megatron.core` 失败） | ✅单元；✅硬件 0.16.1/0.19 上游单测全量无回归（[0.16.1 / 0.19 验收记录](CORE019_SWEEP_2026-09-25.md)） |
| `python.typing.override.backport.megatron-training` | 同上（触发 `megatron.training`） | 新增（core≥0.18 `training/models/hybrid.py`、0.19 `gpt.py` 顶层导入 `override`；与上一项共用安装器，先触发者拥有撤销） | ✅单元；✅硬件 0.19 上游单测全量无回归（[0.16.1 / 0.19 验收记录](CORE019_SWEEP_2026-09-25.md)）；⚠️ 专项硬件用例待验收 |
| `python.typing.concatenate.ellipsis` | 同上（触发 `emerging_optimizers`） | 新增（emerging-optimizers 0.2.0 `registry.py:88` 的 `Concatenate[ParamsT, ...]` 在 3.10 求值报错） | ✅单元；✅硬件 0.16.1/0.19 上游单测全量无回归（[0.16.1 / 0.19 验收记录](CORE019_SWEEP_2026-09-25.md)） |
| `torch.cuda.compat-layer` | `patches/platform.py` + `backends/torch_cuda.py` | 已实现（已验证；新增 `torch._C._cuda_attach_out_of_memory_observer` → torch_musa 别名与 fp32 matmul TF32 对齐 CUDA 契约，由 Megatron-Bridge 单测暴露，见 [Bridge 0.4.2 验证记录](BRIDGE_0.4.2_2026-09-25.md)） | ✅ 边界测试（torch-first/megatron-first 两种顺序） |
| `torch.cuda.compat-layer.megatron-late-boundary` | 同上（parallel_state 边界） | 已实现（边界修正） | ✅ megatron-first 顺序接管 |
| `torch.cuda.compat-layer.transformers` | 同上（transformers 根边界） | 已实现（多框架） | ✅ transformers-only 独立激活 |
| `torch.cuda.compat-layer.transformers-late-boundary` | 同上（modeling_utils 边界） | 已实现（边界修正） | ✅ modeling-first 顺序由 configuration_utils 边界接管，本 Hook 拒绝重复安装；⚠️ RMSNorm AttrPatch 仍错过边界 |
| `torch.sort.bool-keys` | `patches/torch_sort.py`（触发 `megatron.core`） | 新增（torch_musa 2.7.1 MUDNN 排序缺 `torch.bool` kernel；core≥0.17 MoE `permute` 对布尔 routing map 做 argsort；以 uint8 视图排序，置换与稳定性不变） | ✅单元；✅硬件 0.19 上游单测全量无回归（[0.16.1 / 0.19 验收记录](CORE019_SWEEP_2026-09-25.md)）；⚠️ 本栈（2.7.1.post1）dtype 矩阵待复测 |
| `torch.sort.bool-keys.megatron-late-boundary` | 同上（触发 `megatron.core.parallel_state`） | 新增（megatron-first 导入顺序的同一安装器，先触发者拥有撤销） | ✅单元 |
| `transformers.flash-attn-2.probe.rebind-integration` | `patches/transformers/flash_attention_probes.py`（`transformers.modeling_flash_attention_utils:is_flash_attn_2_available` 按值绑定） | 已实现 | ✅单元（False 透传/缺 API 报 False/bert_padding 缺失报 False/非可调用符号报 False/ABI 与内部缺依赖异常透传/compile-constant 标记/门控边界）；testing-first 测试流中 testing_utils 在 watcher 安装前 exec、装饰器探测无法修正，rebind 使 `_lazy_imports` 中 is_fa2 如实为 False → 走 transformers 自带 hub-kernel fallback（upstream 设计路径）。范围注记：仅 rebind integration 模块按值绑定；import_utils 探针本身与已执行的测试装饰器不受影响（R5）。kernels hub 当前无 MUSA 构建变体，最终失败点为 `Cannot find a build variant`——vendor 缺口见下方缺口节 |
| `torch.cuda.compat-layer.transformers-utils-boundary` | 同上（configuration_utils 边界） | 已实现（边界修正） | ✅ subprocess 边界测试：testing-first（`import transformers.testing_utils`）顺序接管；根/modeling 边界在该顺序均不可达（root 先于 torch、无 modeling 模块）。修复 transformers 测试套件与 trainer 进程的「设备层从未安装」家族（torch.Generator('cuda') → "Cannot get CUDA generator without ATen_cuda library"）。audit hook 实测 5.16.1：root/configuration_utils 之前 chat_template_utils 等已加载、configuration_utils 是首个 torch 后加载的 transformers 模块。同轮新增设备层子项：CUDA 内存统计/流入口族（reset_peak_memory_stats、default_stream、current_stream、set_stream、synchronize 等 13 项）路由 torch.musa（torch._C._cuda* 符号缺失：Trainer 内存统计 AttributeError、offloaded-cache `default_stream` 崩溃）、`torch.backends.musa.matmul.allow_tf32` 别名到 `mudnn.allow_tf32`（training_args musa 分支需要）、补注册 inductor 标准 device-op overrides（torch_musa 先注册 musa 使标准惰性注册被跳过，CPU 图 torch.compile 全量 `InductorError: KeyError: 'cpu'`——transformers test_import_utils 144 例根因）；SDPA/scatter/sampler 计算修复独立登记于 torch_ops，下列设备 Hook 不负责安装它们 |
| `torch.cuda.device-capability.nvidia-scale` | `patches/megatron/device_arch.py` | 已实现 | ✅单元；⚠️ [09-22 修复待复验](REVIEW_2026-09-22.md) |

### megatron attention / norm / RoPE / SSM

| ID | 目标位置 | 状态 | 验证 |
|---|---|---|---|
| `megatron.te.attention.capability-dispatch` | `patches/megatron/attention.py` + `ops/attention.py` | 已实现（已验证；需要反向的调用仅在 mate `>=0.2.5,<0.2.8` 时选 mate：0.2.3/0.2.4 的反向对 128/256 以外的 head dim 回落 muDNN，144–192 窗口实测 NOT_SUPPORTED；源码核对 0.2.3–0.2.7） | ✅硬件全矩阵（见上）；框架契约保留；⚠️ [09-22 修复待复验](REVIEW_2026-09-22.md) |
| `transformer_engine.dot-product-attention.capability-dispatch` | `patches/megatron/attention.py` | 已实现（原地替换 TE `DotProductAttention.forward`；稠密 sbhd/bshd 调用复用 Megatron 包装的资格判断与 ops 选择，Megatron 子类实例直接透传） | ✅单元；✅硬件 0.16.1 `test_mfsdp_fully_shard` 35 条转通过，0.19 `mfsdp_v1` 与旧包一致（[0.16.1 / 0.19 验收记录](CORE019_SWEEP_2026-09-25.md)） |
| `megatron.te.norm.unfused-musa` | `patches/megatron/layer_norm.py` | 已实现（门控收窄为 core <0.17.0rc0，见[core 0.17–0.19 契约核查](CORE019_PORT_2026-09-23.md)） | ✅单元 + fp8 集成 |
| `megatron.te.norm.unfused-musa.core17` | 同上 | 新增（core≥0.17 变体：`TENorm.__new__` 新增 `has_residual`；`fused_residual_rmsnorm` 与 `has_residual` 同时开启时保持上游 `TEFusedResidualRMSNorm`，不仿真） | ✅单元；✅硬件 0.19 上游单测全量无回归（[0.16.1 / 0.19 验收记录](CORE019_SWEEP_2026-09-25.md)）；⚠️ 专项硬件用例待验收 |
| `megatron.te.layer-norm-linear.unfused` | 同上 | 已实现 | ✅单元 + fp8 集成 |
| `transformer_engine.layer-norm-linear.native-unfused` | 同上 | 已实现 | ✅单元 |
| `transformer_engine.layer-norm-mlp.native-unfused` | 同上 | 已实现 | ✅单元 |
| `megatron.te.fused-mlp.unfused` | 同上 | 已实现 | ✅单元 |
| `megatron.fusions.fused-layer-norm.pure-torch` | 同上 | 已实现 | ✅单元 |
| `megatron.fusions.fused-layer-norm.have-apex-flag` | 同上 | 已实现 | ✅单元 |
| `megatron.fusions.persist-layer-norm.disable` | 同上 | 已实现 | ✅单元 |
| `megatron.transformer-block.layer-norm.impl-local` | 同上 | 已实现 | ✅单元 |
| `megatron.embeddings.fused-rope.aten` | `patches/megatron/rope.py` | 新增（torch 融合算子优先，apex 回退） | ✅单元 + ✅MUSA 数值（fp32/bf16 × interleaved 双模式、直通拆分、梯度，子进程对照 unfused 参考）+ ✅性能实测（bf16 3.4-4.9x vs apex、7.8-11.1x vs unfused，MTT S5000）；⚠️ thd 未接入（算子无 cu_seqlens 形态）；⚠️ [09-22 修复待复验](REVIEW_2026-09-22.md) |
| `megatron.embeddings.fused-rope.apex` | `patches/megatron/rope.py` | 已实现（已验证） | ✅硬件 smoke；⚠️ [09-22 修复待复验](REVIEW_2026-09-22.md) |
| `megatron.embeddings.fused-rope-thd.apex` | 同上 | 已实现（已验证） | ✅硬件 smoke；⚠️ [09-22 修复待复验](REVIEW_2026-09-22.md) |
| `megatron.embeddings.rope-fusion.unfused-fallback` | 同上 | 已实现（已验证；门控收窄为 core <0.19，见[core 0.17–0.19 契约核查](CORE019_PORT_2026-09-23.md)） | ✅硬件 smoke |
| `megatron.embeddings.rope-fusion.unfused-fallback.core19` | 同上 | 新增（core≥0.19 变体：dispatcher 新增 `mla_rotary_interleaved`，MLA/DSA/absorbed-MLA/dynamic inference 调用方按关键字传入；降级逻辑与 <0.19 共用） | ✅单元；✅硬件 0.19 上游单测全量无回归（[0.16.1 / 0.19 验收记录](CORE019_SWEEP_2026-09-25.md)）；⚠️ 专项硬件用例待验收 |
| `megatron.embeddings.fused-rope-thd.apex.core17` | 同上 | 新增（core≥0.17 变体：thd 调用点新增 interleaved=） | ✅单元（torch-free 桩）；⚠️ [09-22 修复待复验](REVIEW_2026-09-22.md) |
| `megatron.ssm.gated-delta-rule.tilelang` | `patches/megatron/ssm.py` + `ops/gated_delta_rule.py` | 已实现（已验证） | ✅硬件 smoke 全链路；⚠️ [09-22 修复待复验](REVIEW_2026-09-22.md) |
| `mcore_bridge.ssm.gated-delta-rule.tilelang` | `patches/mcore_bridge/ssm.py` | 已实现 | ✅单元；⚠️ mcore-bridge 未安装时真实桥接路径未跑（单元桩验证）；⚠️ [09-22 修复待复验](REVIEW_2026-09-22.md) |

### megatron MoE / GEMM / softmax

| ID | 目标位置 | 状态 | 验证 |
|---|---|---|---|
| `megatron.moe.router-gating.fp64-host` | `patches/megatron/moe.py` | 已实现 | ✅单元 |
| `megatron.moe.topk.fp64-reference` | 同上 | 已实现 | ✅单元（含 RNG 保持探测）；⚠️ [09-22 修复待复验](REVIEW_2026-09-22.md) |
| `megatron.moe.permutation.unfused-musa` | 同上 | 已实现 | ✅单元 |
| `megatron.moe.unpermutation.unfused-musa` | 同上 | 已实现 | ✅单元 |
| `megatron.moe.permutation.unfused-musa.core17` | 同上 | 新增（core≥0.17 变体：permute 新增 tokens_per_expert/align_size） | ⚠️ 单元已编写，待 torch 环境执行 |
| `megatron.moe.unpermutation.unfused-musa.core17` | 同上 | 新增（core≥0.17 变体：unpermute 新增 pad_offsets） | ⚠️ 单元已编写，待 torch 环境执行 |
| `megatron.moe.fused-router.topk-with-score-function` | 同上 | 已实现 | ✅单元 |
| `megatron.moe.fused-router.moe-aux-loss` | 同上 | 已实现 | ✅单元 |
| `megatron.moe.fused-router.score-for-aux-loss` | 同上 | 已实现 | ✅单元 |
| `megatron.moe.grouped-gemm.torch-ops` | `patches/megatron/grouped_gemm.py` | 已实现 | ✅单元 |
| `megatron.moe.grouped-gemm.available-flag` | 同上 | 已实现 | ✅单元 |
| `megatron.moe.grouped-gemm.assert-noop` | 同上 | 已实现 | ✅单元 |
| `transformer_engine.grouped-gemm.wgrad-reference` | 同上 | 已实现 | ✅单元 |
| `megatron.softmax.kernel-availability.musa` | `patches/megatron/softmax.py` | 已实现 | ✅单元：工厂仅探测一次；另有 pretrain smoke 间接覆盖 |

### megatron TE 适配

| ID | 目标位置 | 状态 | 验证 |
|---|---|---|---|
| `megatron.te.quantized-model-init.delayed-compat` | `patches/transformer_engine.py` | 已实现 | ✅单元 |
| `megatron.te.cpu-offload-context.signature-dispatch` | 同上 | 已实现（新增门控 core <0.17.0rc0，见[core 0.17–0.19 契约核查](CORE019_PORT_2026-09-23.md)） | ✅单元 |
| `megatron.te.cpu-offload-context.signature-dispatch.core17` | 同上 | 新增（core≥0.17 变体：公开包装新增 `retain_pinned_cpu_buffers`，TransformerBlock 按 7 个位置参数调用） | ✅单元；✅硬件 0.19 上游单测全量无回归（[0.16.1 / 0.19 验收记录](CORE019_SWEEP_2026-09-25.md)）；⚠️ 专项硬件用例待验收 |
| `megatron.te.grouped-linear.mem-monitor-compat` | 同上 | 已实现 | ✅单元 |
| `megatron.te.factory-shim.torchscript-compat` | 同上 | 已实现（已验证） | ✅子进程端到端；✅单元（[09-23 链式 shim 修复](REVIEW_2026-09-23.md)：torchada 层在 TE 之下时别名走查到真实 ATen 函数，真实 `import swift.megatron` 链验证） |
| `megatron.te.utils-module.safe-seed` | 同上 | 已实现 | ✅单元 |
| `megatron.te.make-weak-ref.graph-compat` | `patches/megatron/cuda_graphs.py` | 已实现 | ✅单元；⚠️ cuda graph 需 torch_musa>2.9，本栈 2.7.1 硬件验证延期 |
| `megatron.te.telinear.delayed-init` | `patches/megatron/delayed_wgrad.py` | 已实现 | ✅单元（含 requires 门控） |
| `megatron.te.telinear.delayed-forward` | `patches/megatron/delayed_wgrad.py` | 已实现 | ✅单元（含 requires 门控） |
| `megatron.te.telinear.delayed-backward` | `patches/megatron/delayed_wgrad.py` | 已实现 | ✅单元（含 requires 门控） |
| `megatron.te.tegroupedlinear.delayed-init` | `patches/megatron/delayed_wgrad.py` | 已实现 | ✅单元 |
| `megatron.te.tegroupedlinear.delayed-forward` | `patches/megatron/delayed_wgrad.py` | 已实现 | ✅单元 |
| `megatron.te.tegroupedlinear.delayed-backward` | `patches/megatron/delayed_wgrad.py` | 已实现 | ✅单元 |

### megatron 训练系统

| ID | 目标位置 | 状态 | 验证 |
|---|---|---|---|
| `megatron.dist-ckpt.musa-cpu-staging` | `patches/megatron/checkpointing.py` | 已实现 | ✅单元 |
| `megatron.dist-ckpt.no-fork-writer` | 同上 | 已实现 | ✅单元 |
| `megatron.serialization.signal-member-globals` | `patches/megatron/control_collectives.py` | 已实现 | ✅单元 |
| `megatron.training.checkpoint.host-barrier-context` | 同上 | 已实现 | ✅单元 |
| `megatron.training.checkpoint.host-barrier-proxy` | 同上 | 已实现 | ✅单元 |
| `megatron.training.get-device-arch-version.nvidia-scale` | `patches/megatron/device_arch.py` | 已实现 | ✅单元；⚠️ [09-22 修复待复验](REVIEW_2026-09-22.md) |
| `megatron.training.initialize.set-jit-fusion-options.noop` | `patches/megatron/training.py` | 已实现（门控收窄为 core <0.19，见[core 0.17–0.19 契约核查](CORE019_PORT_2026-09-23.md)） | ✅单元 |
| `megatron.training.set-jit-fusion-options.noop` | 同上 | 已实现（门控收窄为 core <0.19） | ✅单元 |
| `megatron.training.initialize.set-jit-fusion-options.noop.core19` | 同上 | 新增（core≥0.19 变体：`set_jit_fusion_options(tp_size=None)`） | ✅单元；✅硬件 0.19 上游单测全量无回归（[0.16.1 / 0.19 验收记录](CORE019_SWEEP_2026-09-25.md)）；⚠️ 专项硬件用例待验收 |
| `megatron.training.set-jit-fusion-options.noop.core19` | 同上 | 新增（core≥0.19 变体：training.py 以 `tp_size=` 调用） | ✅单元；✅硬件 0.19 上游单测全量无回归（[0.16.1 / 0.19 验收记录](CORE019_SWEEP_2026-09-25.md)）；⚠️ 专项硬件用例待验收 |
| `megatron.training.overlap-flags.noop` | 同上 | 已实现 | ✅单元 |
| `megatron.training.start-time.integer-microseconds` | `patches/megatron/control_collectives.py` | 已实现 | ✅单元 |
| `megatron.training.profile.pytorch` | `patches/megatron/training.py` | 已实现 | ✅单元 |
| `megatron.legacy.fused-kernels.load.noop` | 同上 | 已实现 | ✅单元 |
| `megatron.fsdp.premul-sum.device-prescale` | `patches/megatron/distributed.py` | 已实现 | ✅单元；⚠️ [09-22 修复待复验](REVIEW_2026-09-22.md) |
| `megatron.bridge-communicator.subgroups-backend` | 同上 | 已实现 | ✅单元 |
| `megatron.hyper-comm-grid.subgroups-backend` | 同上 | 已实现 | ✅单元 |
| `megatron.mimo-colocated-communicator.subgroups-backend` | 同上 | 新增（core≥0.18：`models/mimo/comm/colocated_communicator.py` 第三个 `new_subgroups_by_enumeration(backend='nccl')` 调用方，复用同一代理） | ✅单元；✅硬件 0.19 `test_mimo_colocated_correctness` 8 条转通过（[0.16.1 / 0.19 验收记录](CORE019_SWEEP_2026-09-25.md)） |
| `torch.distributed.clean-teardown` | 同上 | 已实现 | ✅单元 |
| `megatron.offloading.resident-parameters` | `patches/megatron/offloading.py` | 已实现 | ✅单元 |
| `transformer_engine.saved-tensors.offload-markers` | 同上 | 已实现 | ✅单元 |

### Megatron-Bridge（`megatron.bridge.*`，0.4.2）

Megatron-Bridge 与 mcore-bridge 是不同项目。Bridge 以源码树放在 `PYTHONPATH` 上时没有发行元数据，
`megatron-bridge >=0.4.2,<0.4.3` 门控不作判定；携带上游函数重写体的补丁另以 0.4.2 源码 sha256 守卫，
不一致即拒绝。验证记录见 [Bridge 0.4.2 验证记录](BRIDGE_0.4.2_2026-09-25.md)。

| ID | 目标位置 | 状态 | 验证 |
|---|---|---|---|
| `megatron.bridge.qwen3-vl.vision-recompute.bounded-chunks` | `patches/megatron_bridge/qwen3_vl_model.py` | 已移植（uniform 重算的 chunk 末端按层数截断（27 层 + recompute_num_layers=2/4 越界）；sha256 守卫） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.qwen3-vl.deepstack.index-add` | `patches/megatron_bridge/qwen3_vl_model.py` | 已移植（deepstack 用预计算的平坦索引做一次 index_add，bool mask 走上游） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.qwen3-vl.attention.padding-mask` | `patches/megatron_bridge/qwen3_vl_model.py` | 已移植（带 mask 的 BSHD 因果调用改用 padding_causal（左 padding 不再参与注意力）） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.qwen3-vl.model.forward.index-injection` | `patches/megatron_bridge/qwen3_vl_model.py` | 已移植（视觉嵌入按索引注入、保留数据集 3D MRoPE、CP 预切分 THD；sha256 守卫） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.qwen3-vl.vision.fast-pos-embed-interpolate.shape-cache` | `patches/megatron_bridge/qwen3_vl_vision.py` | 已移植（按 (t,h,w) 缓存插值索引/权重；sha256 守卫） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.qwen3-vl.vision.rot-pos-emb.shape-cache` | `patches/megatron_bridge/qwen3_vl_vision.py` | 已移植（按形状缓存旋转频率表与位置 id；sha256 守卫） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.qwen3-vl.vision.build-packed-seq-params.shape-cache` | `patches/megatron_bridge/qwen3_vl_vision.py` | 已移植（按形状缓存 cu_seqlens，max_seqlen 为 host int；sha256 守卫） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.qwen3-vl.vision.forward.shape-cache` | `patches/megatron_bridge/qwen3_vl_vision.py` | 已移植（grid_thw 只拷回 host 一次并传给三个 helper（requires 三者）；sha256 守卫） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.qwen3-vl.step.get-batch.first-stage-pixels` | `patches/megatron_bridge/qwen3_vl_step.py` | 已移植（非首 PP stage 只搬 *_grid_thw；sha256 守卫） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.qwen3-vl.step.pack-or-pad.no-host-sync` | `patches/megatron_bridge/qwen3_vl_step.py` | 已移植（不打包时不建 packed 参数、max_seqlen 取 host 值；sha256 守卫） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.qwen3-vl.step.forward-step.batch-positions` | `patches/megatron_bridge/qwen3_vl_step.py` | 已移植（去掉整批 clone、传递数据集 MRoPE id（requires pack-or-pad）；sha256 守卫） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.padding.position-ids.mrope-3d` | `patches/megatron_bridge/qwen3_vl_data.py` | 已移植（3D [3,B,S] MRoPE id 的 padding/截断；rebind `megatron.bridge`（qwen3_vl_step、vlm_step 按名导入）） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.qwen3-vl.task-encoder.mrope-batch` | `patches/megatron_bridge/qwen3_vl_data.py` | 已移植（loader 中用 NumPy 版 get_rope_index 生成 3D MRoPE id） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；⚠️ 不在已验收训练路径上 |
| `megatron.bridge.qwen3-vl.task-encoder.visual-inputs` | `patches/megatron_bridge/qwen3_vl_data.py` | 已移植（energon batch 携带视频张量与视觉 token 坐标） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；⚠️ 不在已验收训练路径上 |
| `megatron.bridge.qwen3-vl.rope.musa-fused` | `patches/megatron_bridge/qwen3_vl_rope.py` | 已移植（绝对 RoPE 在 MUSA 上走 torch.rope 融合核（性能）） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.qwen3-vl.vision.patch-embed.linear` | `patches/megatron_bridge/qwen3_vl_patch_embed.py` | 已移植（Conv3d(kernel==stride) 改为等价 GEMM（性能，参数/钩子/state dict 不变）） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；✅硬件 Qwen3-VL-32B bf16 训练对齐 |
| `megatron.bridge.energon.provider.optional-test-loader` | `patches/megatron_bridge/energon.py` | 已移植（EnergonProvider 增加 do_test；rebind `megatron.bridge`（3 处按名导入）；sha256 守卫） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；⚠️ 不在已验收训练路径上 |
| `megatron.bridge.energon.chatml.path-payloads` | `patches/megatron_bridge/energon.py` | 已移植（ChatML 分片允许存图片路径，按 vision_root / 邻近 zip 解码） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；⚠️ 不在已验收训练路径上 |
| `megatron.bridge.energon.chatml.vision-root` | `patches/megatron_bridge/energon.py` | 已移植（ChatMLWebdataset 接收 vision_root（requires path-payloads）） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；⚠️ 不在已验收训练路径上 |
| `megatron.bridge.run-plugins.profiler.collect-shapes` | `patches/megatron_bridge/training.py` | 已移植（profiler 插件的 record_shapes 映射到 pytorch_profiler_collect_shapes） | ✅单元（真实 Bridge 0.4.2 集成）；✅硬件 Bridge 0.4.2 上游单测（B1）；⚠️ 不在已验收训练路径上 |

### peft

| ID | 目标位置 | 状态 | 验证 |
|---|---|---|---|
| `peft.lora.torchao-probe.version-compat` | `patches/peft.py`（`peft.import_utils:is_torchao_available`） | 已实现 | ✅单元（含门控边界与异常透传）；✅LoRA SFT 训练入口（Qwen2.5-0.5B，1×MUSA，torchao 0.9.0 + peft 0.19.1 真实冲突链） |

门控证据（peft sdists 0.14.0/0.15.2/0.16.0/0.17.1/0.18.0/0.19.0/0.20.0/0.21.0，
证据副本在任务目录 `upstream-src/peft-*/`）：`is_torchao_available` 自 0.14.0 引入即对
低于最低版本的 torchao 抛 ImportError，但 0.14.0-0.18.x 的最低版本是 0.4.0；0.19.0 起
最低版本跳到 0.16.0，0.19.0-0.21.0 的消息与签名一致。本环境 torchao 0.9.0（社区构建）
能通过 0.14-0.18 的门、被 0.19+ 的门拒绝，而 `peft/tuners/lora/torchao.py:dispatch_torchao`
对每个 LoRA 目标先调用该探针再检查 weight 类型，因此 `get_peft_model` 全量崩溃。
补丁范围 `>=0.19,<0.22`：0.22 尚未发布，上界是保守核查边界，不是已证实的不兼容点。

### deepspeed

| ID | 目标位置 | 状态 | 验证 |
|---|---|---|---|
| `deepspeed.zero.grad-norm.fp32` | `patches/deepspeed.py`（`deepspeed.runtime.zero.utils:get_norm_dtype`） | 已实现 | ✅单元（CUDA 保持/MUSA 降级/门控边界）；✅ZeRO-3 LoRA SFT 训练入口（Qwen2.5-0.5B，2×MUSA，社区 deepspeed 0.19.7） |

门控证据（deepspeed sdists 0.17.2/0.18.9/0.19.7，证据副本在任务目录
`upstream-src/ds-*/`）：`get_norm_dtype` 0.19.0 引入（0.17.2/0.18.9 无此函数），
0.19.7 的 CUDA accelerator `is_fp64_supported()` 恒 True 而 torch_musa 无 fp64 norm
kernel，ZeRO-3 首个 optimizer step 在 `get_grad_norm_direct` 崩溃；MPS accelerator
`is_fp64_supported() -> False` 是上游对「无可用 fp64 设备」的既有先例。
补丁范围 `>=0.19,<0.20`：0.20 尚未发布，上界为保守核查边界。
deepspeed 采用社区版 0.19.7（用户指令：弃用 vendor fork `/home/DeepSpeed`）。

### sampler 适配背景

MT-TE 的 musa 模块改写 `torch.get_default_device`，使 accelerate 1.12.0
构造的 sampler generator 落到 MUSA，而索引张量在 CPU。当前修复位于下列
`torch.random-sampler.musa-cpu-generator`，不再注册 accelerate 套件。
旧 `accelerate.seedable-random-sampler.cpu-generator` 是未发布方案，已由新 ID 替代。
TE 对 `torch.is_autocast_enabled` 的改写仍是独立缺口，sampler 修复不代表该问题已解决。

### torch 算子层（torch_ops）

| ID | 目标位置 | 状态 | 验证 |
|---|---|---|---|
| `torch.ops.sdpa.fp32-bool-mask` | `patches/torch_ops.py`（`torch.nn.functional:scaled_dot_product_attention`） | 已实现 | ✅单元（CPU 位置/关键字契约透传、bf16/float mask 不改写）；✅硬件（部分遮蔽行与 native float-mask 一致、混合/全遮蔽前向和 Q/K/V 梯度对照 CPU、全遮蔽输出与梯度精确零、左 padding + 位置参数形态）。根因：musa fp32 SDPA 对 bool mask 的 -inf 填充返回 NaN（bf16/fp16/float mask 正常）。语义：部分遮蔽用 finfo.min，全遮蔽行进入 kernel 前使用零 bias、输出再置零；仅验证所测有限输入，不将有限 mask 推导为任意 Q/K/V 均数值安全 |
| `torch.ops.scatter.int32-index` | 同上（`torch:Tensor.scatter`） | 已实现 | ✅单元（musa int32→int64 提升、值一致、CPU/int64 透传）；✅硬件（out-of-place 与 int64 参考逐位一致、src 梯度有限）。根因：torch_musa scatter 拒绝 int32 index（CUDA 接受） |
| `torch.ops.scatter.int32-index-inplace` | 同上（`torch:Tensor.scatter_`） | 已实现 | ✅单元 + ✅硬件（与 out-of-place 结果一致） |
| `torch.random-sampler.musa-cpu-generator` | 同上（`torch.utils.data.sampler:RandomSampler.__iter__`） | 已实现 | ✅单元（真实 accelerate SeedableRandomSampler 序列逐位一致、replacement/num_samples/epoch 契约、CPU generator/None 透传、musa stub 归一化保种子）；根因：accelerate 以 `torch.get_default_device()` 建采样器生成器而 MT-TE musa 模块恒置 musa → randperm 拒绝。替代并退役原 `accelerate.seedable-random-sampler.cpu-generator` 方案（作用域收窄至 musa，且作用于非 seedable sampler；其跨 rank RNG 同步与恢复仍待验收） |

设备层同轮新增：`torch.backends.cuda.is_built` 恢复真实构建旗标（`torch._C._has_cuda`）。torchada 将其伪装 True，而本构建无 CUDA C++ 符号，
`torch._inductor.cudagraph_trees.py:100` 的 `if torch.backends.cuda.is_built(): from torch._C import _cuda_CUDAAllocator_AllocatorState...`
在 inductor import 时即 ImportError——torch.compile 全量失败与大量模型文件 `AllocatorState` 异常的根因。MUSA 可用性由
`torch.cuda.is_available` 独立表达，不受此修正影响。inductor CPU/MPS override 注册为持久副作用（无安全 undo，不进入 `_OVERRIDES`），
CPU 注册及内部依赖/ABI 错误原样抛出；仅 MPS 目标模块确实缺失可忽略。


本轮复审（2026-09-28）验证和限制见 [复审记录](REVIEW_TRANSFORMERS_2026-09-28.md)。
采样器仅以 initial_seed 建立新的 CPU RNG 流，不迁移已推进的 MUSA RNG 状态，
不更新外部持有的 generator 引用（如 Accelerate 的 synchronized_generator）。
SeedableRandomSampler 的逐 epoch 重播种已测；非 seedable 多 rank 同步/恢复未完成。
新门控仍为 `torch_musa >=2.7,<2.8` 和 `transformers >=5.16,<5.17`；本轮不改范围。
实际源码/硬件核对仅覆盖 2.7.1 和 5.16.1，发布线内其他版本的 tag/SHA 证据尚缺，
不能将当前边界比较测试写成整个发布线已验证。

### 2026-09-28 Transformers 增量适配

本轮源码、硬件和剩余失败见 [开发记录](TRANSFORMERS_ADAPTATION_ROUND_2026-09-28.md)，门控证据见 [源码审计](TRANSFORMERS_SOURCE_AUDIT_2026-09-28.json)。下列均为本轮新增独立 ID；设备验证限该记录中的 torch_musa 2.7.1 栈，不代表整个框架全量通过。

| ID | 目标 | 状态 / 验证边界 |
|---|---|---|
| `torch.cuda.compat-layer.deepspeed` | `deepspeed` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |
| `torch.cuda.compat-layer.deepspeed-late-boundary` | `deepspeed.accelerator.real_accelerator` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |
| `torch.ops.sdpa.half-bool-mask` | `torch.nn.functional:scaled_dot_product_attention` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |
| `torch.ops.sdpa.short-value-pad` | `torch.nn.functional:scaled_dot_product_attention` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |
| `torch.ops.pad.long-right-replicate` | `torch.nn.functional:pad` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |
| `torch.ops.sdpa.flash-small-head-pad` | `torch.nn.functional:scaled_dot_product_attention` | 已实现；显式 Flash 小 head 的独立前后向参考，受限输入窗口 |
| `torch.distributed.init_process_group.musa-backend` | `torch.distributed.distributed_c10d:init_process_group` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |
| `torch.distributed.new_group.musa-backend` | `torch.distributed.distributed_c10d:new_group` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |
| `torch.distributed.device-mesh.cpu-gloo` | `torch.distributed.device_mesh:DeviceMesh._init_process_groups` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |
| `transformers.flash-attention.loader.failure-atomic` | `transformers.modeling_flash_attention_utils:lazy_import_flash_attention` | 已实现；契约/真实入口已验，FA2 仍因无 MUSA build 失败 |
| `transformers.hub-kernels.empty-user-agent` | `kernels.utils:_get_hf_api` | 已实现；契约/真实入口已验，FA2 仍因无 MUSA build 失败 |
| `transformers.inkling.scale-plan.cpu-context` | `transformers.models.inkling.modeling_inkling:plan_out_scales` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |
| `transformers.granite_speech.projector.window-batch` | `transformers.models.granite_speech.modeling_granite_speech:GraniteSpeechEncoderProjector.forward` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |
| `transformers.granite_speech_plus.projector.window-batch` | `transformers.models.granite_speech_plus.modeling_granite_speech_plus:GraniteSpeechPlusEncoderProjector.forward` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |
| `transformers.deimv2.position-embedding.cpu-fp64` | `transformers.models.deimv2.modeling_deimv2:build_2d_sinusoidal_position_embedding` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |
| `transformers.d_fine.position-embedding.cpu-fp64` | `transformers.models.d_fine.modeling_d_fine:build_2d_sinusoidal_position_embedding` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |
| `transformers.pp_doclayout_v2.position-embedding.cpu-fp64` | `transformers.models.pp_doclayout_v2.modeling_pp_doclayout_v2:build_2d_sinusoidal_position_embedding` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |
| `transformers.pp_doclayout_v3.position-embedding.cpu-fp64` | `transformers.models.pp_doclayout_v3.modeling_pp_doclayout_v3:build_2d_sinusoidal_position_embedding` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |
| `transformers.rt_detr.position-embedding.cpu-fp64` | `transformers.models.rt_detr.modeling_rt_detr:build_2d_sinusoidal_position_embedding` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |
| `transformers.rt_detr_v2.position-embedding.cpu-fp64` | `transformers.models.rt_detr_v2.modeling_rt_detr_v2:build_2d_sinusoidal_position_embedding` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |
| `transformers.vit_mae.position-embedding.cpu-fp64` | `transformers.models.vit_mae.modeling_vit_mae:build_2d_sinusoidal_position_embedding` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |
| `transformers.pp_doclayout_v2.relation-buffer.device` | `transformers.models.pp_doclayout_v2.modeling_pp_doclayout_v2:PPDocLayoutV2PreTrainedModel._init_weights` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |
| `transformers.dtensor.shard-size-offset` | `transformers.distributed.sharding_utils` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |
| `transformers.dtensor.strided-shard.classification` | `transformers.distributed.sharding_utils:DtensorShardOperation.shard_tensor` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |
| `transformers.zero3.initialize.gather-parameters` | `transformers.modeling_utils:PreTrainedModel._initialize_weights` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |
| `transformers.zero3.initialize.partitioner-boundary` | `deepspeed.runtime.zero.partition_parameters` | 已实现；单元与本轮定点硬件验证，剩余覆盖见开发记录 |

## 已知缺口（如实记录）

1. `transformer_engine.dot-product-attention.capability-dispatch`（TE 原生 DPA
   包装，megatron-FSDP 直连 te.TransformerLayer 场景）已有 0.16.1/0.19 上游单测全量记录
   （[0.16.1 / 0.19 验收记录](CORE019_SWEEP_2026-09-25.md)）；两个 Core 版本上 megatron-FSDP 仍各有与旧包相同的剩余失败，不声明该 suite 完整支持。
2. ms-swift / mcore-bridge 尚无完整原始训练入口的验收记录：其中 transformers RMSNorm、平台设备层和 Core GDN 有独立验证；
   mcore-bridge 的实际桥接路径仍只有桩测试，
   完整上层入口验证列为下一步。
3. 两 rank 控制通信测试已通过：实际启动归约片段、checkpoint host-barrier
   控制流与 SIGTERM 序列化。subgroups-backend、完整 checkpoint 恢复及
   故障退出仍需独立的跨 rank 验收，不能据此声明通信域全部验证。
4. `megatron.softmax.kernel-availability.musa` 已补工厂探测次数回归；
   数值路径仍主要通过 pretrain smoke 间接覆盖。
5. modeling-first 极端导入顺序下 transformers 建模模块自身的 AttrPatch 错过
   边界（设备层仍经 modeling_utils 就位）——记录为兼容缺口，见
   `patches/platform.py` 头注。

## 2026-09-28 本地 FA2 kernel 续轮

| 补丁 ID | 状态与范围 | 验证及边界 |
| --- | --- | --- |
| `transformers.flash-attention.fa2-local-mate` | 已实现；22项算子输出/梯度/重复反向与三步Adam/checkpoint验收通过；原FA2节点156/177通过 | Transformers 5.16.1 / torch_musa 2.7.1 / MATE 0.2.6；拒绝非零 dropout 和 sink；paged/自定义 Hub/FA3 保留原路径。[评估与边界](TRANSFORMERS_LOCAL_KERNEL_ASSESSMENT_2026-09-28.md)；11失败、10上游skip保留。 |
| `transformers.vit-mae.masking.fp64-noise-sort` | 已实现；原始25节点全部通过，三种dtype的精确排序/梯度/RNG通过 | 保留 double 精度、原始 RNG 与 feature gather 梯度；仅移动排序输入，捕获时拒绝。 |
| `torch.checkpoint.musa-live-initialization` | 已实现；两种checkpoint的参数/loss/CPU与MUSA RNG对照通过；原SwitchTransformers3节点通过 | 不修改全局状态，不主动初始化；修复 dropout 重算漏存 RNG。torch / torch_musa 均限定 2.7.1。 |
| `triton.sglang.next-power-of-two.constexpr` | 已实现；host边界与独立eager JIT通过；与GLM5索引补丁合用70个原节点通过 | 只解包 `tl.constexpr`，保留 Python int 语义；以身份修复 `triton` 的既有别名。6个KDA训练/梯度节点仍未关闭，原生反向编译有600s超时证据。 |
| `transformers.glm5-next.topk-mask.int64-indices` | 已实现；六项精确mask检查通过；与constexpr补丁合用70个原节点通过 | 保留原始 sentinel 过滤、重复计数与 mask 生成；不包装全局 scatter_add_。 |

## 2026-09-28 模型初始化与 ZeRO 续轮

实现、源码核查与硬件证据见 [模型/ZeRO 开发记录](TRANSFORMERS_MODEL_ZERO_ROUND_2026-09-28.md)。版本门控命中不代表完整框架支持。

| 补丁 ID | 实现与验收 | 边界 |
| --- | --- | --- |
| `transformers.zero3.from-config.reuse-outer-init` | 复用真正处于 active 状态的外层 MUSA zero.Init；原始节点和两 rank 初始化/训练/恢复通过 | 不补batch，不更改配置；保留量化状态、CPU和无外层Init路径；非法训练配置仍拒绝 |
| `transformers.zero3.from-config.partitioner-boundary` | framework-first 的独立类方法补绑定；所有权/重复安装/异常恢复已测 | 只查看完成加载的HF模块；第三方后写descriptor保留 |
| `transformers.funnel.zero3.initialize-child-parameters` | 只gather父初始化器读取的embedding；原始节点、两rank padding row/广播/异常重新分片通过 | 不递归gather整模型，不按本地空分片决定collective |
| `transformers.t5gemma.zero3.initialize-child-parameters` | 只gather父head的out_proj weight/bias；原始节点与两rank LM/分类head初始化通过 | 保留原始缩放公式、bias及tie分支 |
| `transformers.bamba.initialize.log-arange-promotion` | 初始化器内精确整数range生成后提升到默认浮点dtype；原始节点与RNG检查通过 | 仅plain MUSA、起点1、未指定dtype的arange；不包装全局log |
| `transformers.falcon_h1.initialize.log-arange-promotion` | 同一局部提升契约；原始初始化/加载节点通过 | CPU/meta/显式dtype保留原路径 |
| `transformers.jamba.initialize.log-arange-promotion` | 局部初始化提升；原始加载节点通过 | 保留expand/contiguous、Parameter与原初始化逻辑 |
| `transformers.nemotron_h.initialize.log-arange-promotion` | 局部提升；checkpoint已加载参数guard和随机dt分支保留 | 原随机操作完整委托，不改整个构造设备 |
| `transformers.zamba2.initialize.log-arange-promotion` | 局部提升；原始构造/加载节点通过 | 保留dt采样的设备、顺序和RNG |
| `transformers.jamba.construct.log-arange-promotion` | 处理早于_init_weights的A_log构造；全局MUSA device原节点通过 | 不复制构造器，不将Parameter置于CPU |
| `transformers.glpn.silog.integer-target` | 整数depth target按默认dtype提升；原节点和三种默认dtype的loss/预测梯度通过 | 保留有效深度mask，浮点/CPU/子类输入委托 |
| `transformers.moe.grouped-experts.deterministic-counts` | sorted IDs以searchsorted计数；独立值/梯度、原实现零容差与确定性重复检查通过 | 仅同设备plain MUSA且deterministic开启；num_experts>=2；原grouped-linear/gating/bias保留，非多rank EP验收 |
| `transformers.moe.grouped-experts.registry-binding` | 修复原注册表按值持有的函数；MoE原节点76通过/1上游skip | 显式requires前一ID；不改字典；保留自定义/local/mock注册 |
| `transformers.zero3.resize.tied-bias-shape` | 新增：MUSA/ZeRO resize 的 tied bias shape 校验与显式 expand/shrink copy 契约，Longformer/Albert/Data2Vec 代表节点接管中 | 不使用无条件 min 截断；新行保留 HF 初始化；空/不一致 shape 抛错。 |
| `transformers.zero3.resize.partitioner-boundary` | 新增：framework-first 的 resize 方法 late binding | 仅已完成 modeling_utils，第三方后写绑定保留。 |
| `transformers.siglip.zero3.initialize-child-parameters` | 新增：Cohere2Vision/Siglip 嵌套 Linear 初始化 gather；原始 Cohere2Vision 两节点通过 | 仅 Siglip attention/MLP/pooling 子参数，保留外层 gather ownership。 |
