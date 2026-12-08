# MUSA 硬件与软件栈能力限制清单（Patch 与 UT 失败全量汇总）

[文档导航](README.md) · [能力与兼容性](compatibility.md) · [逐 ID 台账](PATCH_LEDGER.md)

本文集中盘点 **MTT S5000（`mp_31`，compute capability `3.1`）及当前 MUSA 软件栈**上的能力限制，包括：

1. **导致上游单元测试失败 / 超时的未绕过能力限制**（含 Megatron-Core `0.20.1` 与 Megatron-Bridge `0.7.1` 具体失败文件、报错位置及业务调用场景）；
2. **已通过 `training-musa-adaptor` 补丁绕过或降级补偿的能力限制**（覆盖全部能力补偿类 Patch、原因、策略及上游使用位置）；
3. **底层源码编译期显式排除的符号清单**（重点为 MUSA TE `2.20.2` 的 `NVTE_SKIP_MUSA_UNCOMPATIBLE` / `NVTE_WITH_NCCL_EP` 及 `flash_attn` MUSA backend）；
4. **按底层组件归口的解除条件汇总**（便于向 `torch_musa` / `muDNN` / `TE` / `MCCL` / `FA2` / `MATE` / `Triton` / `TileLang` 团队提单追踪）。

> [!NOTE]
> 本文**只统计硬件、驱动、底层库（`torch_musa` / `muDNN` / `TE` / `MCCL` / `FA2` / `MATE` / `Triton` / `TileLang` / CUDA 专属扩展）的能力限制**；单纯因为测试容器未安装常规 Python 测试包（如 `pytest-asyncio`、`pytest-mock`、`nemo_run`、`pyzmq`、`librosa`、`emerging-optimizers`）、`nvidia-resiliency-ext 0.4.1` 版本偏旧、或本地缺少 `/opt/data` 测试数据集导致的失败不归入能力限制。

---

## 0. 采集基线与软件栈版本（2026-12-05）

| 项目 | 版本 / 实测信息 |
|---|---|
| 硬件与驱动 | 8× MTT S5000（`mp_31`，`cc=(3, 1)`），Driver `5.3.0-server` |
| PyTorch / `torch_musa` | `torch 2.13.0.post1` / `torch_musa 2.13.0.post1+ea6d1ac` |
| 通信与加速库 | `MCCL 2.30.4dev`、`muDNN v3500`、`torchada 0.1.112` |
| Transformer Engine | `transformer-engine 2.20.2+14b44a12`（MUSA 构建，无 NVRTC / 无 cuDNN FusedAttention） |
| Attention / 编译器 | `flash-attn 2.8.3.post4`、`mate 0.2.8.post2`、`triton 3.2.0+musa5.3.0`、`tilelang-musa 0.1.12+musa.5`、`fla-core 0.5.2`、`flashinfer-python 0.2.8.post2+musa` |
| 上游测试框架 | `megatron-core 0.20.1`（602 个 UT 文件：410 PASS / 46 SKIP / 125 FAIL / 21 TIMEOUT，复跑 3 个偶发 MCCL 超时转 PASS）、`megatron-bridge 0.7.1+e5e4889`（517 个 UT 文件：469 PASS / 15 SKIP / 33 FAIL / 0 TIMEOUT） |
| 适配包基线 | `training-musa-adaptor`（`dev/core20adapt`，554 个注册补丁；2.13/TE 2.20.2 栈门控命中 361 个） |

---

## 一、导致测试失败 / 超时的能力限制（当前未绕过）

### 1.1 FP8 / MXFP8 / NVFP4 量化与低精度计算能力

| 能力限制 | 实测报错与底层位置 | 受影响的测试文件（FAIL / TIMEOUT） | 上游哪里用到（代码 / 配置 / 场景） |
|---|---|---|---|
| **FP8 执行要求 `cc >= 8.9`**（S5000 硬件及模拟 `cc=(8,3)` 均低于 Ada `8.9`） | `transformer_engine/pytorch/quantization.py:239` (`_compute_fp8_support`): `RuntimeError: Device compute capability 8.9 or higher required for FP8 execution.` | **Core (5)**：`a2a_overlap/test_delay_wgrad_compute.py`（报错后超时）、`a2a_overlap/test_schedule_chunk_1f1b.py`（报错后超时）、`a2a_overlap/test_schedule_layer_1f1b.py`（报错后超时）、`determinism/correctness/test_fp8_determinism.py`（2/5）、`transformer/test_transformer_block.py`（2/55：`test_gpu_forward_{full,selective}_checkpoint_fp8`）<br>**Bridge (1)**：`peft/test_utils.py`（2/134：`TestGroupedExpertLinearAdapter::test_grouped_expert_linear_adapter_te_fp8_*`） | 所有开启 FP8 `DelayedScaling` / `Float8CurrentScaling` 训练与推理的路径：Core `arguments.py` (`--fp8-format`), `transformer_block.py`, `moe/experts.py`；Bridge `mixed_precision.py`, `peft/utils.py`, `peft/lora_layers.py` 及全部 FP8 训练 recipes |
| **Rowwise-only FP8 量化 provider 未在 MUSA 启用** | `transformer_engine/common/cast/dispatch/quantize.cuh:117,321`: `RuntimeError: Rowwise-only FP8 quantization provider is not enabled on MUSA.` | **Core (1)**：`models/test_gpt_model.py`（3/22：`TestGPTWithFusedOps::test_forward`、`test_gpt_with_te_activation_func[False-None]`、`[False-4]`） | TE Op Fuser（`use_transformer_engine_op_fuser=True`）及 TE activation op（`transformer_engine/pytorch/ops/basic/activation.py`）在 GPT 前向中触发的 rowwise 量化/激活路径 |
| **MXFP8（`cc >= 10.0`）/ NVFP4（`cc >= 10.0`）/ FP8 BlockScaling（`cc >= 9.0`）未在 MUSA 构建启用** | `quantization.py` 能力检查拒绝；C++ 层 `quantizer.cpp:1885,2781,2785`、`cast.cpp:2206` 报 `NVFP4 ... is unavailable in this MUSA build (CUDA TMA/MMA providers excluded)`；`quantize.cuh:260,463` 报 `FP8 blockwise quantization is unavailable in this MUSA build`；`pybind.cpp` 通过 `NVTE_SKIP_MUSA_UNCOMPATIBLE` 排除全部 `nvfp4_*` / `mxfp8_scaling_*` 符号 | Core/Bridge 大多数 MXFP8/NVFP4 用例在 `check_mxfp8_support()` / `check_nvfp4_support()` 处 `SKIP`，未跳过路径或强制调用即报上述错误 | Core `inference/utils.py`、`inference/moe/permute.py`、`moe/experts.py`、`arguments.py`（`--fp8-recipe=mxfp8/blockwise/nvfp4`）；Bridge `mixed_precision.py` 及 90+ 个 Hopper/Blackwell 配方（`recipes/qwen/gb200`, `recipes/deepseek`, `recipes/llama` 等） |

### 1.2 Transformer Engine `2.20.2` MUSA 构建缺失的算子与特性

| 能力限制 | 实测报错与底层位置 | 受影响的测试文件（FAIL） | 上游哪里用到（代码 / 配置 / 场景） |
|---|---|---|---|
| **Fused RMSNorm backward + residual add 未实现** | `transformer_engine/pytorch/csrc/extensions/normalization.cpp:277` (`rmsnorm_bwd_add`): `RuntimeError: Fused RMSNorm backward + add is unavailable in this MUSA build.` | **Core (1)**：`fusions/test_rmsnorm_residual_fusion.py`（6/6 全挂） | Core `extensions/transformer_engine.py`（`TENorm(..., has_residual=True)`）、`models/gpt/gpt_layer_specs.py`、`models/hybrid/shortcut_block.py`、`models/backends.py`、`TE` `BackwardAddRMSNorm` op fuser |
| **原生 Grouped-Tensor `GroupedLinear` 不可用（SM90+/cuBLASLt 依赖 + 编译排除）** | `transformer_engine/pytorch/ops/basic/grouped_linear.py:1065`: `RuntimeError: Single grouped parameters require the native grouped-tensor GroupedLinear path...`；`pybind.cpp` 排除 `te_general_grouped_gemm_for_grouped_tensor` / `discrete_in` / `discrete_out` / `group_quantize` | **Core (2)**：`transformer/moe/test_grouped_mlp.py`（7/61：`single-weight`/`single-bias` 及 `test_gpu_fused_path_scales_fc2_bias`）、`transformer/moe/test_grouped_tensor_dispatcher_numerics.py`（alltoall 4 例报此错） | Core `moe_use_grouped_tensor=True`、`single_grouped_weight` / `single_grouped_bias`、以及 `use_transformer_engine_op_fuser=True` 叠加 `moe_grouped_gemm=True`（`transformer_config.py:1733` 自动开启）；Bridge `peft/utils.py`、GB200/GB300 Qwen3.5/DeepSeek MoE 配方 |
| **MUSA TE GEMM 不支持 `alpha != 1.0` 或自定义 `beta`** | `transformer_engine/pytorch/csrc/extensions/gemm.cpp:401`: `Assertion failed: alpha == 1.0f && beta.value() == (accumulate ? 1.0f : 0.0f). MUSA GEMM requires alpha=1 and beta matching accumulate.` | **Bridge (1)**：`peft/test_lora_layers.py`（8/46：`TestTEFusedLoRALinear::*` 全挂） | Bridge `megatron/bridge/peft/lora_layers.py` 与 `lora.py` 的 `TEFusedLoRALinear`（将 LoRA 缩放系数 `alpha/r` 直接传给 `te.gemm(..., alpha=scale, accumulate=True)` 融合主干与旁路 GEMM） |
| **TE `cuDNN FusedAttention` 完全关闭，且 FA2 不支持 `pad_between_seqs=True` 与 CP 下 `dropout_p > 0`** | `transformer_engine/pytorch/csrc/extensions/attention.cpp:19`: `cuDNN fused attention is unavailable in this MUSA build.`；`dot_product_attention/utils.py:1176`: `Disabling FlashAttention 2 for qkv_format = thd when there is padding between sequences`；`flash_attn/backends/musa.py:648`: `NotImplementedError: MUSA FlashAttention muDNN backend does not support dropout_p=0.1 yet.` | **Core (3)**：`determinism/kernels/test_runtime_cp_attention.py`（4/7）、`generalized_tensor_parallel/test_gtp_cp_overlap.py`（17/27）、`pipeline_parallel/test_pp_mhc_compatibility.py`（4/86，已从 900s 超时解除）<br>*注：TE 2.20.2 上 `megatron.attention.cp-ring-*.te220` 4 个变体已落盘并验证通过，`transformer/test_thd_correctness.py`（10/10）与 `test_transformer_block.py::test_mixed_pg_transformer_block[2-4]` 已转 PASS。* | Core/Bridge 所有开启 Context Parallel（`CP > 1`）并结合 THD 序列间 padding（`pad_between_seqs=True`，见 `rl/sequence_packing_utils.py`, `bridge/data/packing/*`）、或 `CP > 1` 且 `attention_dropout > 0`、或运行时切换 CP 组的训练路径 |
| **TE `fa_prepare_fwd` / `fa_prepare_bwd` 扩展未编译** | `pybind.cpp:571` 被 `NVTE_SKIP_MUSA_UNCOMPATIBLE` 排除；`transformer_engine/pytorch/attention/custom_ops.py:94` 报 `AttributeError: module 'transformer_engine_torch' has no attribute 'fa_prepare_fwd'` | **已由适配补丁绕过**（原 `transformer/test_transformer_block_custom_pgs.py` 12 例 `fa_prepare_fwd` 报错已全消除；但全量 8 卡连续跑时该文件在 MCCL 2.30.4 `ProcessGroupMCCL.cpp:4070` 偶发 `unhandled musa error`） | TE `FlashAttention.forward` 在 interleaved `sbh3d` 布局且 `head_dim == 128`、`seq_len >= 512` 时触发的 `_PrepareQKVForFA` 快速打包路径（`te.flash-attention.sbh3d-prepare` 已适配 TE 2.20.2 `custom_ops` 探针） |
| **TE `NCCL-EP`（`ep_initialize`）未编译启用** | `pybind.cpp:367` 需 `NVTE_WITH_NCCL_EP`；`transformer_engine/pytorch/ep.py:164` 报 `AttributeError: module 'transformer_engine_torch' has no attribute 'ep_initialize'` | **Core (1)**：`transformer/moe/test_grouped_tensor_dispatcher_numerics.py`（ncclep 7 例报此错） | Core MoE `fused_a2a.py` / `token_dispatcher.py` 的 `ncclep` / `hybrid_ep` 弹性分发后端；Bridge `flex_dispatcher_backend.py` 及 GB200/GB300 配方 |
| **TE `CommOverlap` / UserBuffers TP 通信计算重叠未编译** | `gemm.cpp:186`: `Communication overlap is unavailable in this MUSA build.`；`pybind.cpp:738,795` 排除 `CommOverlap` / `CommOverlapP2P` / `CommOverlapHelper` / `bulk_overlap_ag_with_external_gemm` | 相关测试按条件跳过或未启用 | Core `--tp-comm-overlap`（`training/initialize.py`, `arguments.py`）；Bridge `training/comm_overlap.py` 及 75 个带 TP overlap 配置的配方 |
| **TE `NVTE_SKIP_MUSA_UNCOMPATIBLE` 排除的其余 C++ 扩展** | `pybind.cpp` 额外排除：`dropout_fwd`/`dropout_bwd`、`cusolvermp_ctx_*` / `newton_schulz`、`multi_tensor_transpose_to_bhsd`；另无 NVRTC 动态编译（静默缺失原生 LayerNorm 与 FusedScaleMaskSoftmax 内核，目前由本库补丁替代） | LayerNorm / Softmax 已被本库补丁兜底；`newton_schulz` / `dropout_fwd` 无直接 UT 暴露，但开启对应特性即报错 | TE 分布式 Muon 正交化（`newton_schulz`）、TE 8-bit RNG Fused Dropout、TE Op Fuser LayerNorm/Softmax |

### 1.3 分布式通信、对称内存与硬件互联能力（NCCL / NVLS / DeepEP / MCCL）

| 能力限制 | 实测报错与底层位置 | 受影响的测试文件（FAIL / TIMEOUT） | 上游哪里用到（代码 / 配置 / 场景） |
|---|---|---|---|
| **PyTorch `SymmetricMemory` 缺少 NCCL/MUSA 分配后端** | `torch/distributed/_symmetric_memory/__init__.py:2038`: `RuntimeError: SymmetricMemory does not find allocation backend NCCL` | **Core (4)**：`distributed/mfsdp_v2/test_cuda_graph.py`（1 error）、`mfsdp_v2/test_dbuffer.py`（5 errors）、`mfsdp_v2/test_mcore_adapter.py`（`test_nccl_ub_enables_symmetric_memory`）、`mfsdp_v2/test_symmetric_memory.py`（3 errors） | Core MFSDP v2 对称内存零拷贝缓冲区（`nccl_ub=True`, `mcore_fsdp_adapter.py`, `megatron_fsdp/experimental/parameter_group.py`）、zero-CTA copy-engine all-gather、Bridge `training/gtp.py` / `config.py` |
| **`nccl_allocator` 与 `vmm_symm_allocator` 强依赖 `nvcc`/`libcuda` 及 `torch.cuda.nccl`** | `megatron/core/allocator/vmm_symm_allocator.py`: `Failed to build the VMM allocator extension (requires nvcc and libcuda at runtime)`；`megatron/core/nccl_allocator.py` JIT 产物 `nccl_allocator.so` 缺失；`torch_musa` 无 `nccl` 属性（仅有 `mccl`） | **Core (2)**：`generalized_tensor_parallel/test_gtp_symmetric_memory.py`（1/19）、`test_nccl_allocator.py`（收集阶段 `AttributeError: module 'torch_musa' has no attribute 'nccl'`） | Core `megatron/core/nccl_allocator.py`、`vmm_symm_allocator.py`、`gtp_symmetric_memory.py`、`distributed/param_and_grad_buffer.py`（开启 `--nccl-ub` / UserBuffer 注册） |
| **`NVLSAllGatherVDispatcher`（NVLink Switch 多播推理 MoE 分发）不支持 MUSA** | `NVLSAllGatherVDispatcher: symmetric memory init failed [RuntimeError: MUSA driver error: invalid device ordinal]` | **Core (1)**：`inference/test_moe_dispatching_and_routing.py`（31/64：`TestNVLSAllGatherVDispatcher::*`） | Core 动态推理 MoE EP 通信分发：`megatron/core/transformer/moe/token_dispatcher_inference.py`、`moe_layer.py`、`inference/contexts/dynamic_context.py` |
| **`DeepEP` 仅支持 NVIDIA Ampere/Hopper/Blackwell（且容器未安装 MUSA DeepEP）** | `ValueError: DeepEP is supported for Ampere, Hopper, and Blackwell (B200/B300) GPUs. Current GPU: MTT S5000.` | **Bridge (1)**：`training/test_config.py`（1/333：`test_native_energon_packing_allows_other_ep_dispatchers_with_fixed_width[flex]`） | Core `moe_token_dispatcher_type='flex'` + `moe_flex_dispatcher_backend='deepep'`；Bridge `flex_dispatcher_backend.py` 及 68 个 MoE 配方<br>*注：若容器安装了 MUSA `deep-ep >=1.1,<2.0`，本库 `megatron.bridge.training.flex-dispatcher.musa-deepep` 会放行 S5000。* |
| **`MCCL 2.30.4dev` 多卡 `AllToAllvOffsets` / 多子组通信挂死** | `DistStoreError: wait timeout after 60000ms, keys: .../MCCLAllToAllvOffsets:...`、`DistBackendError: retrieving McclUniqueId`、多子组通信超时 | **Core (6)**：`test_sequence_packing.py`（FAIL 4/108）、`resharding/test_model_swap.py`（TIMEOUT）、`models/mimo/test_mimo_1f1b_schedule.py`（TIMEOUT）、`models/mimo/test_mimo_noncolocated_cp_correctness.py`（TIMEOUT）、`pipeline_parallel/test_multimodule_communicator.py`（TIMEOUT）、`pipeline_parallel/test_multimodule_schedules.py`（TIMEOUT） | 动态 `all_to_all_single` 变长通信（序列打包重排、RL 权重重分片 resharding）、MIMO 异构多模块流水线通信（`MultiModuleCommunicator`）<br>*注：MCCL 2.30.4dev 跨流乱序已由本库 15 个 `mccl-single-stream` 补丁绕过，但 `AllToAllvOffsets` 与多子组初始化/P2P 仍存底层问题。* |

### 1.4 `muDNN` / `torch_musa 2.13` / 驱动算子与硬件代际限制

| 能力限制 | 实测报错与底层位置 | 受影响的测试文件（FAIL / TIMEOUT） | 上游哪里用到（代码 / 配置 / 场景） |
|---|---|---|---|
| **`muDNN v3500` / `flash-attn 2.8.3.post4` FA2 `deterministic=True` 反向 `dQ` 非确定性（2.9→2.13 明确回退）** | `flash_attn/backends/musa.py:856-876` 调用 `dense_bwd`（`csrc/mudnn/mudnn_flash_attn_dense.cpp:MuDNNFlashBwd`），同一 `(2, 4096, 16/4, 128)` BF16 causal 输入重放 3 次时 `o/dk/dv` bit-exact，但 `dq` 在 `deterministic=True` 下仍漂移（`max_diff = 4.88e-4 ~ 9.77e-4`，与 `deterministic=False` 行为相同）；对照 2.9 栈（`muDNN v3110`）4 项输出均为 `max_diff = 0.0` | **Core (1)**：`determinism/kernels/test_te_wrappers.py::test_te_dot_product_attention_replays[flash]`（1/40） | 所有在 Megatron-Core/Bridge 开启 `deterministic_mode=True` 且走 FA2 路径的确定性训练/重放验证（详见第 4 节最小复现） |
| **`muDNN` FP64 `addmm` / `RunWithBiasAdd` 不支持** | `RuntimeError: RunWithBiasAdd MUDNN failed in: mudnnBatchMatmulGetWorkspaceSize` | **Core (1)**：`transformer/moe/test_routers.py::test_router_gating_linear_bias[router_dtype2]`（1/149，测试中直接调用 `F.linear` 计算 FP64 参考值） | MoE 路由器开启 `moe_router_dtype='fp64'` 时的线性层与偏置加（生产路径 `router_gating_linear` 已由 `megatron.moe.router-gating.fp64-host` 补丁绕过，但 `torch.nn.functional.linear` 原生 FP64 仍受限） |
| **MUSA 驱动 / 内存访问异常（`illegal memory access` / `operation aborted` / `Segfault`）** | `torch.AcceleratorError: MUSA error: an illegal memory access was encountered` / `operation aborted` / `Fatal Python error: Segmentation fault` | **Core (4)**：`a2a_overlap/test_fsdp_1f1b_overlap.py`（TIMEOUT）、`transformer/experimental_attention_variant/test_dsa_native_parity.py`（TIMEOUT）、`distributed/mfsdp_v1/test_mcore_fully_sharded_data_parallel.py`（FAIL）、`distributed/mfsdp_v1/test_mfsdp_fully_shard.py`（FAIL） | FSDP 1F1B 通信计算重叠、DeepSeek-V4/DSA 原生稀疏注意力对齐、MFSDP v1 全分片训练 |
| **NVIDIA SM90+/SM100 专属内核与调优策略（S5000 无对应硬件/cuDNN 稀疏反向）** | 1）Core DSv4 默认选 `cudnn`（要求 `sm >= 90`），S5000 上 MATE `0.2.8.post2` 和 muDNN 均无稀疏反向 `dQ/dKV/d_sink`；<br>2）`test_autotune_policy.py` 断言内置 `sm100` Triton autotune 预设条目 | **Core (1)**：`tuning/test_autotune_policy.py`（1/46：`sm100` fused mHC kernel 预设校验）<br>*注：`test_dsv4_hybrid_attention.py`（43/43）已由 `megatron.dsv4.native-backend-default` 尊重 `get_device_capability()[0] < 9` 全部转 PASS。* | DeepSeek-V4 Hybrid Attention（`experimental_attention_variant='dsv4_hybrid'`）及 Blackwell SM100 预置 Triton 调优表（`megatron/core/fusions/fused_mhc_kernels.py`） |

### 1.5 CUDA 专属 C++ 扩展与 MUSA 生态包接口缺失

| 能力限制 | 实测报错与底层位置 | 受影响的测试文件（FAIL） | 上游哪里用到（代码 / 配置 / 场景） |
|---|---|---|---|
| **Apex `fused_weight_gradient_mlp_cuda` 扩展不可用** | `RuntimeError: ColumnParallelLinear was called with gradient_accumulation_fusion set to True but the custom CUDA extension fused_weight_gradient_mlp_cuda module is not found.` | **Core (4)**：`a2a_overlap/test_cuda_graphed_schedule_chunk_1f1b.py`（1/1）、`transformer/moe/test_moe_single_grouped_weight_numerics.py`（7/24）、`transformer/moe/test_upcycling.py`（9/9）、`transformer/test_multi_token_prediction.py`（34/48 用例）<br>**Bridge (7)**：`models/gemma/test_gemma4_provider.py`（1/79）、`models/test_auto_bridge.py`（2/102）、`peft/test_canonical_lora.py`（1/36）、`peft/test_dora.py`（4/18）、`peft/test_lora.py`（3/51）、`peft/test_multi_lora.py`（1/18）、`training/test_peft_checkpointing.py`（3/31） | Megatron-Core `tensor_parallel/layers.py`（`ColumnParallelLinear` / `RowParallelLinear` 开启 `gradient_accumulation_fusion=True`，将权重梯度直接累加到 `main_grad`）；Bridge `utils/fusions.py`、`peft/*` 及 41 个默认开启梯度累积融合的配方 |
| **`flashinfer-python 0.2.8.post2+musa` 缺少 `sampling` 与 `rope.apply_rope_with_cos_sin_cache` 接口** | `AttributeError: module 'flashinfer' has no attribute 'sampling'`；`AttributeError: module 'flashinfer.rope' has no attribute 'apply_rope_with_cos_sin_cache'` | **Core (3)**：`inference/contexts/test_dynamic_context.py`（仅剩 1/133）、`inference/contexts/test_dynamic_prefix_caching.py`（1/113）、`inference/text_generation_controllers/test_text_generation_controller.py`（4/171） | Megatron-Core 动态推理采样（`top_k`/`top_p` FlashInfer 融合采样）与 Prefix Caching 动态 RoPE 应用 |
| **CUDA 专属 `mamba-ssm` / `causal-conv1d` 扩展在当前 2.13 容器缺失** | `ImportError: MambaSSM is not installed.` | **Core (12)**：`ssm/{test_hybrid_block,test_mamba_layer,test_mamba_mixer,test_wide_shortcut_parallel}`、`models/{test_hybrid_model,test_hybrid_moe_model,test_wide_residual_mtp_mimo}`、`dist_checkpointing/models/{test_gpt_hybrid_interop,test_mamba}`、`determinism/correctness/test_hybrid_model`、`elastification/test_flextron_mamba_elasticity_manager`、`post_training/test_modelopt_module_spec`（另 MTP 中 6/48 用例）<br>**Bridge (2)**：`models/nemotron_omni/{test_nemotron_omni_model,test_vision_dp_over_cp_distributed}` | 所有 Mamba / Hybrid（Mamba+Attention）模型训练与推理（Nemotron-H、Nemotron-Omni、Hybrid GPT、MTP Hybrid）<br>*注：本库已针对 MUSA `mamba-ssm 2.3` 写了 3 个 Triton 兼容补丁，待新栈提供对应 wheel 后即可生效。* |

---

## 二、已通过 `training-musa-adaptor` Patch 补偿的能力限制全量清单

下表列出仓库中**因 MUSA 硬件、驱动、TE、MCCL、muDNN、FA2、MATE、Triton、TileLang 或 CUDA 专属扩展能力限制而存在的全部补丁**，区分 **当前 2.13 / TE 2.20.2 栈激活（ON）** 与 **仅旧栈 2.7.1 / 2.9 / TE 2.0 / 2.13 激活（OFF）**。完整验证状态见[逐 ID 台账](PATCH_LEDGER.md)。

### 2.1 `platform` 与 `torch_ops`：底层设备、算子、图捕获、编译与 MCCL 能力限制

| 补丁 ID（或补丁组） | 2.13 状态 | 底层能力限制说明 | 上游哪里用到 |
|---|:---:|---|---|
| `torch.cuda.compat-layer`（含 Megatron / Transformers / DeepSpeed 7 个入口边界） | **ON** | 缺少 CUDA API 命名空间、OOM observer (`_cuda_attach_out_of_memory_observer`)、graph-safe `Generator` 方法；`torch_musa` 忽略 `allow_tf32` 并默认开 TF32 导致 FP32 matmul 丢精度（RoPE 1024 位置误差 0.35 rad） | 所有 Megatron-Core、Megatron-Bridge、Transformers、DeepSpeed 训练与推理入口 |
| `torch.sort.bool-keys`（含 late-boundary，2 个） | **ON** | `muDNN` radix sort 无 `torch.bool` 内核，直接报 `NOT_SUPPORTED in Sort::Run` | Megatron-Core 0.17–0.20 MoE / token 排序与通用 bool 排序路径 |
| `torch.ops.softmax.double-{cpu,tensor-cpu}`、`mean.double-*`、`where.double-*`、`double.torchscript-builtins`（7 个） | **ON** | `muDNN` Softmax / Mean(INT64→FP64) / Ternary Select 不支持 `float64`（DOUBLE） | 高精度统计、SynthID、Megatron/Transformers 中的 FP64 掩码与归约计算 |
| `torch.ops.multinomial.double-{selection,tensor-selection}`（2 个） | **ON** | 原生 MUSA `float64` `multinomial` 缺少 double `topk` 与 `cumsum` | Transformers / 推理采样中的 FP64 多项式采样 |
| `torch.ops.pad.long-right-replicate` | **ON** | MUSA `PadImpl` 拒绝 `int64` (`Long`) 右侧 replicate padding | GLM-Image 等视觉模型的 Long 位置 ID 填充 |
| `torch.ops.bucketize.mixed-int-musa` | **ON** | `torch_musa 2.13` `Bucketize.mu` 缺少 `(int64, int32)` 与 `(int32, int64)` 混合整型核注册，报 `Bucketize func unsupported!` | Core 0.20 `context_parallel/sequence_roll.py`、`multi_token_prediction.py`、CSA packed CP 序列滚动 |
| `torch.ops.equal.fp8-{musa,tensor-musa}`（2 个） | **ON** | `muDNN` `Binary::Run` 拒绝 `FP8_E4M3` / `FP8_E5M2` 的 `EQ` 比较（`Run EqualTensor` 报错） | Core `test_mxfp8_utils`、Bridge `quantization/test_quant_bridge` 等 FP8 权重与量化张量等价校验 |
| `torch.ops.norm.empty-musa`、`torch.ops.mean.empty-{musa,tensor-musa}`（3 个） | **ON** | 1）`torch_musa` `torch_patches/torch_functional.py.patch` 注释掉 `torch.functional.norm` 中的 `_privateuse1_backend_name`，使 0 元素 MUSA 张量落回旧 `_VF.frobenius_norm`/`_VF.norm` 并漏初始化输出缓冲（读出已释放显存垃圾值如 `1000.0`）；<br>2）`torch_musa` `Reduce.cpp:255-261`（`Reduction`）对 0 元素 `MEAN` 填 `0.0` 而非 PyTorch/CUDA `NaN`，且 `ReduceCall:200` 在 `MeanOut` 下直接 `return` 导致 `out=` 未写/未 resize（详见第 4 节最小复现） | Core 0.20 `test_tensor_metrics.py`（全 padding router logits 的 `LayerRouterLogitsL2NormMetric` 与 `LayerRouterDecisionEntropyMetric`）及通用空 MUSA 张量 `.norm()` / `.mean()` 归约 |
| `torch.ops.ue8m0.{zero_-bytes,zeros-bytes,zeros-bytes.megatron-late-boundary}`（3 个） | **ON** | `torch_musa` `Fill.cpp` `SetMUTensorDType` 拒绝 `float8_e8m0fnu`，导致 `zeros` / `zeros_like` / `zero_` 失败 | Core 0.20 MXFP8 scale 工具（`inference/mxfp8_utils`）及 UE8M0 量化尺度初始化 |
| `torch.ops.ue8m0.{to-cpu,float-cpu,copy-fp32,to-fp32,contiguous,stack,cat}`（7 个） | **OFF** (`<2.10`) | 2.7.1/2.9 上 `muDNN` 拒绝 `float8_e8m0fnu` 的数值转换、拷贝、contiguous/stack/cat | FP8/MXFP8 模型加载、checkpoint 切分与反量化（2.13 暂未扩界） |
| `torch.ops.sdpa.{short-value-pad,unit-stride-operands,flash-head256-local-fa3}`（3 个） | **ON** | `muDNN` Math SDPA 拒绝 Q/K 与 V 不同 head dim；`muDNN` Flash SDPA 拒绝非单位步长 K/V 与 256 维 GQA | Transformers（Inkling、混合维度模型、Qwen3.5/D=256 GQA）及 PyTorch SDPA 调用方 |
| `torch.ops.sdpa.{empty-additive-rows,fp32-bool-mask,half-bool-mask,flash-small-head-pad,materialize-broadcast-mask,odd-half-head-math,fp32-single-query-math}`、`scatter.int32-index*`（9 个） | **OFF** (`<2.10`) | 2.7.1/2.9 上 `muDNN` SDPA 全 `-inf` 行 NaN、bool mask NaN、奇数/小 head dim 拒执行或错误、广播 mask 失败、`scatter` 拒 `int32` 索引 | Transformers 多种视觉/语音/文本模型（Parakeet、Arcee、BLIP-2、SAM、Pix2Struct 等） |
| `torch.ops.silu.{bf16,fp16}-fp32-intermediates`（2 个） | **ON** | 原生 BF16/FP16 `muDNN` SiLU 舍入误差影响 FP8 专家激活量化精度 | MoE 门控 SwiGLU / FP8 专家激活前反向 |
| `torch.inductor.baddbmm.musa-singleton-strides`（及旧栈 `bmm`） | **ON** | Inductor 生成的合法 size-1 zero stride 被 MUSA `BaddbmmOutImpl` 当作非法 leading dim 传给 muDNN | `torch.compile` 编译后的 attention / baddbmm 路径（如 GPTNeoXJapanese） |
| `torch.inductor.benchmark-default-device-musa` | **ON** | PyTorch 2.13 Inductor 断言 `len(avail_gpus) <= 1`，但 `torchada` 使 `cuda` 与 `musa` 同时可用 | 所有在 2.13 下触发 Inductor autotune/benchmarking 的 `torch.compile` 负载（如 Core `fused_mhc_kernels`） |
| `torch.dynamo.native-reduction-bindings`、`native-type-binding-213`（及 2.9 线 `native-type-binding`） | **ON** | 本库与 `torchada` 包装 `mean`/`softmax`/`where`/`bucketize`/`equal` 与 `Tensor.type`/`to`/`zero_`/`equal` 后，Dynamo 找不到原始 C builtin / descriptor 导致误标 skipped | 所有开启 `torch.compile` 的 Core/Bridge/Transformers 代码（CSA packed CP 等） |
| `torch.musa-graph.{backward-capture-thread,device-capture-stream}`（2 个；另 `relaxed-capture-allocation` `<2.10` OFF） | **ON** | autograd 后台线程新分配 segment 破坏松弛图捕获；`torch_musa` 图上下文跨卡复用单个默认捕获流导致非 0 卡重放脏数据 | Core/Bridge CUDA Graph 捕获与重放（含 GDN 反向图捕获、多卡图捕获） |
| `torch.distributed.{init_process_group,new_group}.musa-backend`、`mccl.process-group-options`（3 个） | **ON** | `DeviceMesh` 绕过 `torchada` 请求 CUDA/NCCL 后端；Core 高优先级通信组请求 `ProcessGroupNCCL.Options` | PyTorch `DeviceMesh`、DTensor、FSDP2、Core 高优先级通信组 |
| `torch.distributed.<op>.mccl-single-stream`（14 个 collective + `coalescing-manager`，共 15 个） | **ON** | `torch_musa 2.13` 将 `async_op=False` 放到调用方当前流而 `async_op=True`/P2P 留在 `mcclStreams_`，MCCL `2.30.4dev` 缺乏同通信器跨流隐式保序（且 `MCCL_LAUNCH_ORDER_IMPLICIT=1` 报错）导致跨步 broadcast 脏数据与挂死 | 所有多卡通信负载：MFSDP v2、分布式 checkpoint broadcast、PP/TP/DP 混合同步与异步集合通信 |
| `torch.random-sampler.musa-cpu-generator` | **ON** | MUSA 默认设备环境下 CPU `randperm`/`randint` 收到 MUSA generator 报错 | Accelerate / Trainer 数据采样器 |
| `triton.fla.fp32-chunk-ieee.torch213`（另 2.7/2.9 变体与 `triton.musa.autotune-current-stream` `<2.10` OFF） | **ON** (`torch213` `<2.14`) | `triton_musa 3.2` MTGPU 后端在 `mudnn.allow_tf32=False` 下仍默认选 TF32，导致 FP32 GDN chunk（含 fla 0.5.2 KKT solve 核）偏离参考；旧栈 `do_bench` 全设备同步与 MCCL 并发死锁 | FLA GDN FP32 训练（2.9/2.13）与 122B PP/EP 并行 autotune |

### 2.2 `transformer_engine`、`flash_attn`、`mate`：Attention / Norm / Softmax / FP8 / 图接口能力限制

| 补丁 ID（或补丁组） | 2.13 状态 | 底层能力限制说明 | 上游哪里用到 |
|---|:---:|---|---|
| `transformer_engine.attention.fa2-capability.s5000` | **ON** | TE `2.20.2` 仅在 `cc >= (8, 0)` 时启用 FA2，按 S5000 真实 `cc=(3, 1)` 会把可用 MUSA FA2 全部禁用 | 所有通过 TE `2.20.2` `DotProductAttention` 运行的 Megatron-Core / Bridge 模型 |
| `transformer_engine.softmax.kernel-availability.musa` | **ON** | TE `2.20.2` 无 NVRTC，未编译 `FusedScaleMaskSoftmax` 内核，但 `is_kernel_available` 仍返回 True 导致前向崩溃 | TE `FusedScaleMaskSoftmax`（Core/Bridge 注意力层） |
| `transformer_engine.layernorm.functional.musa` | **ON** | TE `2.20.2` 无 NVRTC，未编译 LayerNorm 内核，导致 `te.LayerNorm`、`LayerNormLinear(LayerNorm)`、`LayerNormMLP(LayerNorm)`、`ops.LayerNorm` 崩溃 | 所有使用 LayerNorm（非 RMSNorm）的 TE 线性层、MLP、Op Fuser 与 GPT/BERT 模型 |
| `transformer_engine.ops.gelu.bf16` | **ON** | S5000 上 TE operation-based GELU 在非量化 BF16 MLP 路径失败或结果不可复现 | TE Op Fuser GELU MLP 层 |
| `te.musa.autocast-dtype.te2134d33` | **ON** | MUSA TE 仍查询 CUDA autocast dtype，导致 MUSA BF16 autocast 上下文中 TE 线性层误选 FP16 | 所有使用 `torch.autocast("musa", dtype=torch.bfloat16)` 的 TE 线性层与 Transformer 层 |
| `te.flash-attention.sbh3d-prepare` | **ON** | MUSA TE 扩展未编译 `fa_prepare_fwd` / `fa_prepare_bwd`（被 `NVTE_SKIP_MUSA_UNCOMPATIBLE` 排除）；已适配 TE 2.20.2 `custom_ops` 探针 | TE `FlashAttention` `sbh3d` 布局 `D=128, S>=512` 快速路径（Core `test_transformer_block_custom_pgs`、多模块流水线） |
| `transformer_engine.graph.musa-{weak-storage,pool-handle}`（2 个） | **ON** | TE 通过 CUDA array interface 构建图输出弱引用且从 `torch._C` 导入 CUDA-only pool handle，MUSA 指针无法导入 | TE CUDA Graph（`make_graphed_callables` / Megatron `cuda_graphs.py`） |
| `transformer_engine.math-lcm.restore-variadic` | **ON** | MUSA TE `py_patch()` 版本比较写错，全局把 Python `math.lcm` 覆盖成只接 2 个参数的旧版 | Megatron-Bridge 0.7 多维并行尺寸计算与标准库 `math.lcm` 调用方 |
| `megatron.te.{quantized-model-init.delayed-compat,cpu-offload-context.signature-dispatch.core17,grouped-linear.mem-monitor-compat,factory-shim.torchscript-compat,utils-module.safe-seed}`（5 个） | **ON** *(部分在 2.20.2 自动探测跳过)* | 历史 MUSA TE fork 接口差异（缺 `quantized_model_init`、`get_cpu_offload_context` 参数个数不匹配、硬依赖 `musa_patch.MemMonitor`、`torch.jit.script` 冲突、遍历 `sys.modules` 崩溃） | Core `TransformerBlock.__init__`、FSDP delayed FP8、TEGroupedLinear、TorchScript、Transformers 5.x 混用 |
| `flash-attn.dense-gqa.native-mate.musa` | **ON** | S5000 256 维 dense FA2 GQA 反向在原生 `muDNN` 中产生 NaN `dK/dV`，需转接 MATE | `flash_attn.flash_attn_interface.flash_attn_func`（D=256 GQA 训练，如 Qwen3.5 / DPO） |
| `mate.attention.learnable-sink-gradient.mate028` | **ON** | MATE `0.2.8` `FlashAttnVarlenFunc.backward` 对可学习 attention sink 返回 `None` 且不保存 sink-only 上下文 | 带 learnable attention sink 的模型（GPT-OSS / DSv4 / 自定义 varlen attention） |
| `transformer_engine.fp8.*`（8 个：`quantize-row.{current,delayed}`, `grouped-wgrad`, `dequantize-row`, `normalized-row`, `delayed-bgrad-quantize`, `wgrad-tn`, `grouped-split-quantize`） | **OFF** (`TE <2.14`) | TE `2.13` S5000 上 row-only FP8 量化未初始化、反量化返回垃圾值、NT/grouped FP8 GEMM `muDNN RunLt` 失败、delayed bgrad 融合原语不支持 | TE `2.13` S5000 FP8 训练/推理路径（TE `2.20.2` 当前因 `cc<8.9` 与 `quantize.cuh` 直接禁用） |
| `transformer_engine.moe.{mask-permutation*,mask-permute*,padded-permute*}`、`rmsnorm.zero-centered-gamma`、`te.musa.runtime-state-probes`（6 个） | **OFF** (`TE <2.14`) | TE `2.13` S5000 上 MoE mask 置换反向报无效设备上下文/随机丢路由梯度/参数数量不匹配、`rmsnorm` 忽略 `zero_centered_gamma`、运行时探针硬编码 | TE `2.13` MoE 置换、zero-centered RMSNorm、meta 初始化与图状态检查 |

### 2.3 `megatron` 与 `megatron_bridge`：框架级内核、精度、并行、图捕获与推理能力限制

| 补丁 ID（或补丁组） | 2.13 状态 | 底层能力限制说明 | 上游哪里用到 |
|---|:---:|---|---|
| `megatron.te.attention.capability-dispatch.core20` | **ON** | MUSA FA2 拒绝非零 dropout、越界 head dim、FP32、特殊 mask 与带 pad THD，需按测量能力窗口在 muDNN FA2 / MATE / Unfused 间分发 | 所有 Megatron-Core `0.20` `TEDotProductAttention` 模型（训练、推理、本地图捕获） |
| `megatron.attention.cp-ring-{dropout.forward,dropout.backward,padded-offsets,padded-selector}.te220`（4 个；另 TE 2.13 同族 4 个 `<2.14` OFF） | **ON** (`TE >=2.20,<2.21`) | TE `2.20.2` MUSA FA2 拒绝 CP P2P ring 中的非零 dropout、D16/D32 窄头、以及 `pad_between_seqs=True` 的物理 offset 打包 | `CP > 1` 环形注意力、带 `pad_between_seqs` 的长序列打包训练（`test_thd_correctness` 10/10、`test_transformer_block` CP dropout 通过） |
| `megatron.dsa.{hadamard-rotation,tilelang-sparse-target,tilelang-indexer-backward,tilelang-sparse-mla-forward,tilelang-sparse-mla-backward}`（5 个） | **ON** | 缺少 `fast_hadamard_transform` CUDA 扩展；PH1（S5000）TileLang 编译器 BF16 swizzle 拒绝 576 列 Q/K 且无法在共享 operand 上同时分配冲突的转置/直连 GEMM layout | DeepSeek-V3.2/V4 DSA 稀疏注意力与索引器前反向（`experimental_attention_variant/dsa*.py`） |
| `megatron.csa.repeated-kv-gradient`、`megatron.tensor-parallel.embedding.deterministic-weight-gradient`（2 个） | **ON** | S5000 BF16 `index_select` / embedding 反向对重复索引行原子累加顺序不确定且丢精度 | DeepSeek-V4 CSA 稀疏注意力、开启 `deterministic_mode` 的词表 Embedding 反向 |
| `megatron.dsv4.native-backend-default` | **ON** | Core 默认给 `dsv4_hybrid` 选 `cudnn` 后端（需 SM90+），S5000 上 MATE 与 muDNN 均无稀疏反向，需默认切回 PyTorch `'none'` | Core `0.20` `TransformerConfig.__post_init__`（`experimental_attention_variant='dsv4_hybrid'`） |
| `torch.cuda.device-capability.nvidia-scale`、`megatron.training.get-device-arch-version.nvidia-scale`、`megatron.bridge.peft.grouped-mm-eligibility`（3 个） | **ON** | Megatron 与 Bridge 用 NVIDIA 架构号阈值（`>=8`）门控 GroupedGEMM、流优先级、连接数和 BF16 `grouped_mm`，MUSA `3.1` 不可直接比较 | Core `arguments.py`、`training/utils.py`、Bridge PEFT `grouped_mm` |
| `megatron.fusions.fused-layer-norm.{pure-torch,have-apex-flag}`、`persist-layer-norm.disable`、`megatron.softmax.kernel-availability.musa`（4 个） | **ON** | MUSA 环境缺失 Apex `fused_layer_norm_cuda` 与 `scaled_masked_softmax_cuda` CUDA 扩展 | Core local layer spec（非 TE 路径）、BERT LM Head、MoE Upcycling |
| `megatron.fusions.gated-norm-{fwd,bwd}.triton32`（2 个） | **ON** | `triton_musa 3.2` 前端拒绝 GDN 输出 RMSNorm 内核中的四操作数 stride 谓词 | Core `0.20` Gated DeltaNet 融合输出归一化（`fusions/fused_gated_norm.py`） |
| `megatron.inference.swiglu.{batch-invariant,bounded}`、`megatron.batch-invariant.persistent-matmul`（3 个） | **ON** | `triton_musa 3.2` 不支持 `tl.range(..., flatten=...)`、S5000 3-stage FP16 GEMM 超共享内存上限、Inductor 与 libdevice SiLU BF16 边界舍入不一致 | Core `0.20` 推理 batch-invariant SwiGLU 与持久化 GEMM（`determinism` / 确定性推理） |
| `megatron.inference.{paged-kv-append.musa,paged-decode.mate,paged-prefill.mate}`（3 个） | **ON** | Core `0.20` paged KV append 拒 MUSA 张量；MUSA FA2 缺少 `fwd_kvcache` CUDA 扩展且 `muDNN` 后端拒绝 `block_table`，需路由至 MATE | Core `0.20` 动态推理引擎（`dynamic_context.py`, `mtp_kv_cache`, `flash_attn_varlen_func` paged-KV） |
| `megatron.moe.{router-gating.fp64-host,topk.fp64-reference.torch29,permutation.unfused-musa.core20,unpermutation.unfused-musa.core20}`（4 个） | **ON** | `muDNN` 拒绝 FP64 `addmm`/`topk`；MUSA TE MoE `permute` 核拒绝 FP32/FP64 tokens | Core MoE 路由器（`moe_router_dtype='fp64'`）与 FP32/FP64 token dispatcher |
| `megatron.embeddings.{fused-rope.aten,fused-rope.apex,fused-rope-thd.apex.core17,rope-fusion.unfused-fallback.core20}`、`megatron.bridge.qwen3-vl.rope.{inv-freq,musa-fused}`（6 个） | **ON** | MUSA TE/Apex 缺少 interleaved RoPE 及 CP+THD 融合核；FP32 S5000 inv_freq 精度差异超 Bridge 容差；提供原生 `aten::rope` 融合与 unfused 回退 | Core/Bridge 所有 RoPE / MLA RoPE / Qwen3-VL mRoPE 层 |
| `megatron.ssm.{gated-delta-rule.tilelang,causal-conv1d-availability,fla-gdn-wide-state-{forward,backward},fla-dense-dqkwg-tile,fla-gdp-prefill-tile,mamba-chunk-scan.optional-state,mamba-training.{chunk-decay-backward,causal-convolution,packed-sequences},gdp-recurrent.optional-state-pointers,gdp-decode.eager-gates}`（12 个） | **ON** | `triton_musa 3.2` 在 FLA 256-wide GDN / GDP K16/K64 自动调优候选、Mamba 2D cumsum 反向、可选 state 指针类型检查上编译崩溃，且缺 `causal-conv1d` CUDA 扩展；GDN 用 TileLang 替换极慢的 Triton 路径 | Core `0.20` Gated DeltaNet（Qwen3.5）、GDP、Mamba / Hybrid 模型训练与推理 |
| `megatron.distributed.{initialize-reduce-scatter-sum}`、`megatron.fsdp.{premul-sum.device-prescale.core20,v2-context.musa}`、`megatron.multimodal.cp-gather-gradient`、`megatron.resharding.mccl-group-connect`、`megatron.{bridge-communicator,hyper-comm-grid,mimo-colocated-communicator}.subgroups-backend`、`megatron.straggler.{mccl-control-device,mtml-telemetry}`、`megatron.optimizer.tensor-clip-coefficient`、`megatron.ddp.multiple-optimizer-reduction-wait`、`torch.distributed.clean-teardown`（13 个） | **ON** | MCCL 不支持 `PREMUL_SUM`、不能广播 CPU 张量、多卡 list reduce-scatter 对 strided/expanded 梯度出错、eager connect 退出崩溃、`new_subgroups_by_enumeration` 绕过 `nccl→mccl` 转换、缺 `multi_tensor_scale` device 标量、Triton 大量加载后 pthread key 阻塞首次 reduce-scatter | Core DDP、MFSDP v2、HyperCommGrid、MIMO 通信器、多模态 CP、权重重分片、梯度裁剪、Straggler 监控 |
| `megatron.pipeline.host-shape-{init,exchange}`、`megatron.training.checkpoint.host-barrier-{proxy,context}`（4 个） | **ON** | 设备 P2P/barrier 等待对端冷编译或慢磁盘 I/O 易触发 MCCL 设备 watchdog；双向 P2P 需先正向后反向避免 MCCL 死锁 | 流水线并行（PP / VPP）shape 交换、分布式 checkpoint 存盘屏障 |
| `megatron.dist-ckpt.{replica-device,local-async-scope,local-async-pageable,musa-cpu-staging}`（4 个） | **ON** | NVRx 拒绝 `musa` 设备名；S5000 fork 子进程无法序列化 MUSA pinned 内存导致 `torch.save` segfault；DCP 误把 MUSA 张量当 CUDA 跳过 CPU staging | Megatron-Core 分布式 checkpoint 异步保存与本地恢复（NVRx / DCP） |
| `megatron.local-graph.current-thread-pool`、`megatron.offloading.musa-activation-device`、`megatron.training.{tensor-metric.fused-l2,packed-stats.fp64-median,profile.pytorch,overlap-flags.noop,set-jit-fusion-options.noop.core19}`（7 个；`torch.cuda.device_memory_used` 已归平台层 `backends/torch_cuda.py`） | **ON** | Core 硬编码 `device.type == 'cuda'`、`cudaProfilerStart/Stop`、缺少 CUDA 线程图池占位符、`muDNN` 拒 FP64 排序（`quantile`）、TE fused-wgrad 与 DDP `overlap_grad_reduce` 冲突 | Core 本地图捕获、Activation Offloading、动态推理显存挂起、packed SFT 统计、Profiler 与训练入口 |
| `megatron.bridge.{peft.mccl-cpu-broadcast,training.flex-dispatcher.musa-deepep,qwen3-vl.vision.patch-embed.linear}`（3 个） | **ON** | MCCL 不能广播 CPU 参数；Bridge 拒绝 S5000 DeepEP；MUSA `Conv3d` 反向极慢（patch embed 改等价线性投影） | Megatron-Bridge 0.7 共享专家 LoRA、显存统计、DeepEP 校验、Qwen3-VL 视觉编码器 |
| `megatron.grouped-gemm.*`、`megatron.delayed_wgrad.*`、`megatron.graph_rng.*`、`megatron.audio.rope-packed-policies`、`megatron.bridge.mapping.mxfp8-qkv-bytes` 等（旧栈） | **OFF** (`<2.10` / `TE <2.14`) | 旧栈缺少 `delay_wgrad_compute`、`fanshiqing grouped_gemm` CUDA 扩展、TE 2.13 BF16 grouped GEMM 非确定性、`MUSAGraph` 缺 Python generator 注册、TE 2.13 缺 `thd_attention_policies`、2.9 缺 FP8 E4M3 行索引 | 旧栈 Core `0.16–0.20` + TE `2.0/2.13` 对应路径 |

### 2.4 其他框架（`transformers` / `deepspeed` / `ms_swift`）中的代表性底层能力限制补丁

| 套件 | 代表性补丁 | 底层能力限制说明 | 上游哪里用到 |
|---|---|---|---|
| `transformers` | `transformers.fp8.{dynamic-block,static-block,tensor-scale,experts-block}-musa`、`fp8.explicit-musa-environment`、`fp8.offload-{read,write}-bytes`、`deepgemm.fp8-padding-bytes` | Hub v4 无 MUSA FP8 block/tensor-scale/DeepGEMM 构建；MUSA 缺少 FP8 `IndexPut`；cc `3.1` 被误判为不支持 FP8 的旧 NVIDIA 卡；NumPy 不支持 FP8 offload | HuggingFace Transformers FP8 量化模型加载、推理、微调与磁盘 offload |
| `transformers` | `transformers.flash-attn-2.probe.*`、`flash-attention.{fa2-local-mate,fa2-dense-unequal.musa,fa2-features.musa,wide-value-head}`、`mamba2.musa-kernel-method-fallback`、`hub-kernels.causal-conv1d-mapping` | MUSA FA2 不支持不等长 dense Q/K、softcap、window、unequal packed causal；Hub 无 MUSA `mamba2`/`causal-conv1d` kernel | Transformers 生成/推理（GraniteMoE SWA、MiMo-V2-Flash、Mamba2 等） |
| `deepspeed` | `deepspeed.{cpu-adam.musa-cpu-jit,accelerator.musa-fp16-capability,zero.grad-norm.fp32,fused-adam.local-musa-apex*}` | DeepSpeed 按 `cc 3.x` 拒绝 S5000 FP16；`muDNN` Norm 拒绝 `Double` 梯度范数；CUDA JIT 需 `nvcc` 不可用 | DeepSpeed ZeRO-2/3、CPUAdam、FusedAdam |
| `ms_swift` | `ms-swift.safe-ddp.host-barrier-{proxy,context}`、`ms-swift.{sft,pt,rlhf}.cli-mccl-cleanup` | MCCL barrier 触发设备 watchdog；进程退出未显式销毁 MCCL 组崩溃 | ms-swift SFT / PT / RLHF 多卡训练 |

---

## 三、按底层责任组件归口的解除条件汇总（供排期追踪）

| 底层组件 | 核心未解决限制（优先级从高到低） | 解除后可直接释放的能力 / 测试 |
|---|---|---|
| **Transformer Engine (MUSA)** | 1. 开放/实现 S5000 FP8（或明确 FP8 架构能力判定与 rowwise/blockwise provider）<br>2. 实现 `gemm.cpp` 非 `alpha=1.0` 支持<br>3. 实现 `rmsnorm_bwd_add`、原生 `GroupedTensor` GroupedLinear、`fa_prepare_fwd/bwd`<br>4. 评估 NVRTC / 静态编译 LayerNorm 与 FusedScaleMaskSoftmax、`NCCL-EP`、`CommOverlap` | 释放 FP8 训练、Bridge `TEFusedLoRALinear`（8 例）、`test_rmsnorm_residual_fusion`（6 例）、MoE `single_grouped_weight`（11+ 例），退役 `te.flash-attention.sbh3d-prepare` 与 `layernorm`/`softmax` 补丁 |
| **FA2 (`flash_attn` MUSA) / `muDNN` / `MATE`** | 1. **【优先】**修复 `muDNN v3500` / `flash-attn 2.8.3.post4` `dense_bwd` 在 `deterministic=True` 下 `dQ` 非确定性回退（2.9 / `muDNN v3110` 曾 bit-exact，详见第 4 节）<br>2. `muDNN` FA2 支持 `dropout_p > 0` 与 `pad_between_seqs=True`（或 `seqused_q/k`）与 paged KV `block_table`<br>3. `muDNN` 补齐 `FP64`（addmm/softmax/topk/sort/mean/where）、`bool sort`、`FP8 EQ`、`UE8M0 Fill/Cast`<br>4. `MATE` 补齐 learnable sink 反向与 DSv4 稀疏反向 `dQ/dKV/d_sink` | 恢复 `deterministic_mode=True` FA2 逐 bit 重放（`test_te_wrappers.py`）、释放剩余 CP 场景（`test_runtime_cp_attention` / `test_gtp_cp_overlap` / `test_pp_mhc_compatibility` 变长 CP）并退役 4 个 `cp-ring-*.te220` 补丁、去除大量 `torch_ops` CPU/fallback 补丁、解锁 DSv4 融合稀疏训练 |
| **`MCCL` / `torch_musa` 分布式** | 1. 修复 `MCCL 2.30.4dev` 跨流隐式保序（消除 15 个 `mccl-single-stream` 补丁）、`MCCLAllToAllvOffsets` / 多子组超时，以及长跑中偶发的 `ProcessGroupMCCL.cpp:4070 unhandled musa error`<br>2. 实现 `PREMUL_SUM`、`SymmetricMemory` MUSA 分配后端、对等 `nccl_allocator` / VMM 对称内存<br>3. 排查 `mfsdp_v1` / `fsdp_1f1b_overlap` / `dsa_native_parity` 的 `illegal memory access` / segfault | 释放 MFSDP v2 对称内存（4 文件）、GTP 对称内存与 `nccl_allocator`（2 文件）、`test_sequence_packing` / `test_model_swap` / MIMO 多模块流水线（6 文件） |
| **`torch_musa` 算子 / 编译器 / 生态扩展** | 1. **【优先】**修复空 MUSA 张量 `Reduce.cpp` `Mean`/`MeanDim`/`MeanOut` 返回 `0.0`（且 `out=` 未写）及 `torch_functional.py.patch` 注释 `_privateuse1_backend_name` 导致空 `.norm()` 泄漏旧显存值（详见第 4 节）<br>2. `Bucketize.mu` 补齐混合整型；`Inductor` 修复与 `torchada` 共存的多 GPU 断言<br>3. `triton_musa 3.2` 修复 GDN/GDP/Mamba 编译崩溃、`tl.range(flatten=...)`、FP32 TF32 控制<br>4. 提供 MUSA 版 Apex `fused_weight_gradient_mlp_cuda`、`mamba-ssm`/`causal-conv1d`、`flashinfer.sampling/rope`、`deep-ep` | 消除空张量静默算错与显存垃圾读回（退役 3 个 `empty-musa` 补丁）、释放 `gradient_accumulation_fusion`（Core 4 文件 + Bridge 7 文件 + MTP 34 例）、Mamba/Hybrid 生态（14 文件）、FlashInfer 推理采样（3 文件） |
| **`training-musa-adaptor`（适配层剩余小项）** | 1. `te.flash-attention.sbh3d-prepare`、`megatron.attention.cp-ring-*.te220`、`megatron.dsv4.native-backend-default`、`torch.ops.{norm,mean}.empty-*` 与 `triton.fla.fp32-chunk-ieee.torch29` 均已完成并通过 2026-12-05 全量 sweep（Bridge +1 PASS / Core +9 PASS / 5 超时解除 / 0 PASS→FAIL）<br>2. 如需继续收口 CP 变长场景，可专项核查 `test_pp_mhc_compatibility` 剩余 4 个 `cp_variable` 与 `test_runtime_cp_attention` / `test_gtp_cp_overlap` | 进一步压缩 Core CP 变长/运行时组切换的失败数 |

---

## 四、Vendor 优先提单与最小复现脚本（2026-12-04 实测）

以下 3 项已脱离上游框架，均提供在裸 MUSA 环境（不加载 `training-musa-adaptor`）可直接复现的最小脚本与实测对照，建议优先向 `muDNN` / `flash-attn` 与 `torch_musa` 团队提单。

### 4.1 【高优回退】`muDNN v3500` / `flash-attn 2.8.3.post4`：`deterministic=True` 下 `dQ` 非确定性

- **责任组件**：`muDNN v3500` / `flash-attn 2.8.3.post4`（`flash_attn/backends/musa.py:856-876` → `csrc/mudnn/mudnn_flash_attn_dense.cpp:MuDNNFlashBwd`）
- **影响**：Megatron-Core `0.20.1` `determinism/kernels/test_te_wrappers.py::test_te_dot_product_attention_replays[flash]` 失败；所有开启 `deterministic_mode=True` 的 FA2 训练无法保证逐 bit 重放。
- **版本对照（已实机验证，同一输入 shape 与 `deterministic=True`）**：
  - **2.9 栈（`torch_musa 2.9.0.post1` + `muDNN v3110`，`worker35021`）**：`(o, dq, dk, dv)` 全部 bit-exact（`[True, True, True, True]`，`max_diff = [0.0, 0.0, 0.0, 0.0]`）。
  - **2.13 栈（`torch_musa 2.13.0.post1+ea6d1ac` + `muDNN v3500` + `flash-attn 2.8.3.post4`，`worker35020`）**：`o / dk / dv` bit-exact，但 **`dq` 每次重放均漂移**（实测 `max_diff = 4.88e-4 ~ 9.77e-4`，与 `deterministic=False` 表现一致，疑似 `dense_bwd` 的 `dQ` atomicAdd / 确定性规约路径在 v3500 中未生效或回退）。
- **最小复现脚本**（在 2.13 栈关闭 adaptor：`TRAINING_MUSA_ADAPTOR_AUTOLOAD=off python3 -`）：

```python
import torch
from flash_attn import flash_attn_func

torch.manual_seed(0)
q = torch.randn(2, 4096, 16, 128, device="musa", dtype=torch.bfloat16)
k = torch.randn(2, 4096, 4, 128, device="musa", dtype=torch.bfloat16)
v = torch.randn(2, 4096, 4, 128, device="musa", dtype=torch.bfloat16)
do = torch.randn_like(q)

outs = []
for _ in range(3):
    q1, k1, v1 = (t.clone().requires_grad_(True) for t in (q, k, v))
    o = flash_attn_func(q1, k1, v1, causal=True, deterministic=True)
    dq, dk, dv = torch.autograd.grad(o, (q1, k1, v1), do)
    outs.append((o.detach(), dq.detach(), dk.detach(), dv.detach()))

print("bit-exact (o,dq,dk,dv):", [all(torch.equal(outs[0][i], outs[j][i]) for j in (1, 2)) for i in range(4)])
print("max_diff  (o,dq,dk,dv):", [(outs[0][i] - outs[1][i]).abs().max().item() for i in range(4)])
# 预期 (与 2.9/muDNN v3110 及 CUDA 一致): [True, True, True, True], [0.0, 0.0, 0.0, 0.0]
# 实测 (2.13/muDNN v3500):               [True, False, True, True], [0.0, 0.00048828125, 0.0, 0.0]
```

### 4.2 `torch_musa`：`Reduce.cpp` 空张量 `mean` 返回 `0.0` 且 `MeanOut` 不写 `out`

- **责任组件**：`torch_musa`（2.9.0.post1 与 2.13.0.post1+ea6d1ac 均复现）
- **底层源码位置**：
  - `torch_musa/csrc/aten/ops/Reduce.cpp:255-261`（`Reduction`）：`if (self.numel() == 0)` 仅对 `Mode::AND` 填 `1`，其余（含 `Mode::MEAN`）全部 `output.zero_()`，导致 `float32`/`float16`/`bfloat16`/`complex64` 空张量 `.mean()` 返回 `0.0` 而非 PyTorch ATen（`aten/src/ATen/native/ReduceOps.cpp:mean_out`）与 NumPy 规定的 `NaN`（复数 `nan+nanj`）。
  - `torch_musa/csrc/aten/ops/Reduce.cpp:200`（`ReduceCall`）与 `344-352`（`MeanOut`）：当 `self.numel() == 0` 时直接 `return`，既未按规约形状 resize `out`，也未向 `out` 写入 `NaN`，保留调用前旧内容。
- **影响**：Megatron-Core `0.20.1` `test_tensor_metrics.py::test_router_padding_metrics_reduce_uneven_populations_end_to_end[True]`（`LayerRouterDecisionEntropyMetric` 全 padding 场景，实测返回 `0.0` 而预期 `nan`）；当前由 `torch.ops.mean.empty-{musa,tensor-musa}` 临时兜底。

### 4.3 `torch_musa`：`torch.functional.norm` 空张量漏初始化导致读回旧显存垃圾值

- **责任组件**：`torch_musa`（2.9.0.post1 与 2.13.0.post1+ea6d1ac 均复现）
- **底层源码位置**：
  - `torch_musa/torch_patches/torch_functional.py.patch` 在 `torch/functional.py:1775` 注释掉了 `torch.utils.backend_registration._privateuse1_backend_name`，使 MUSA 张量的 `torch.norm` / `Tensor.norm` 绕过 `torch.linalg.vector_norm` 落入旧 `_VF.frobenius_norm` / `_VF.norm` 路径。
  - 在 0 元素 MUSA 张量上，旧路径未初始化输出缓冲，直接返回 caching allocator 复用块中的历史数值（例如前一个已释放张量里的 `1000.0`），形成静默数据污染；而直接调用 `torch.linalg.vector_norm` 在 MUSA 上可正确返回 `0.0`。
- **影响**：Megatron-Core `0.20.1` `test_tensor_metrics.py::test_router_padding_metrics_reduce_uneven_populations_end_to_end[True]`（`LayerRouterLogitsL2NormMetric` 读回前序 `masked_fill(..., 1000.0)` 的 `1000.0`）；当前由 `torch.ops.norm.empty-musa` 临时兜底。

### 4.4 空张量 `mean` / `norm` 联合最小复现脚本

```python
# 在裸 MUSA 环境运行（关闭 adaptor: TRAINING_MUSA_ADAPTOR_AUTOLOAD=off）
import torch
import torch_musa  # noqa: F401

e = torch.empty((0, 3), device="musa", dtype=torch.float32)

# Bug 1: 空张量 mean() 返回 0.0（预期 nan），mean(..., out=) 原样保留旧值（预期 [nan, nan, nan]）
print("empty mean():", e.mean().item(), "expected: nan")
out = torch.full((3,), 123.0, device="musa", dtype=torch.float32)
torch.mean(e, dim=0, out=out)
print("empty mean(dim=0, out):", out.tolist(), "expected: [nan, nan, nan]")

# Bug 2: 空张量 norm() 泄漏前一个已释放缓存块的显存脏值（预期 0.0）
junk = torch.full((1,), 1000.0, device="musa", dtype=torch.float32)
del junk
print("empty norm():", e.norm().item(), "expected: 0.0")
# 2.13.0.post1+ea6d1ac 实测输出:
#   empty mean(): 0.0 expected: nan
#   empty mean(dim=0, out): [123.0, 123.0, 123.0] expected: [nan, nan, nan]
#   empty norm(): 1000.0 expected: 0.0
```
