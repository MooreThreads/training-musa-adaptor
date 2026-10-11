# Patch 调用契约统一审计（2026-10-09）

Rebase 后新增包装的复核与修复见[后续审计](PATCH_CALL_CONTRACT_REBASE_AUDIT_2026-10-09.md)。以下保留原轮次结果。

## 范围与结论

按 AGENTS.md 第 3.2 节审计 `src/training_musa_adaptor/patches` 的所有可变位置/关键字参数定义，包含嵌套包装、类替换、Hook 安装的函数与内部辅助函数。扫描使用 AST，覆盖参数名不是 args/kwargs 的情况。

扫描初始 80 个可变参数定义，修复后剩余 32 个有明确理由的定义；涉及调用契约变更的 83 个 patch ID 见下表。

固定目标显式声明参数名称、顺序、位置/关键字种类和默认值；目标原有 `**kwargs` 保留。`functools.wraps` 继续复制注解/元数据，但测试直接检查真实声明，并对代表接口使用 `inspect.signature(..., follow_wrapped=False)` 和实际调用验证。

修复不修改版本门控、公共 ID、默认启用策略或数学公式。额外、重复、缺失及错误位置的参数在进入包装逻辑前拒绝；已核实的通用包装在进入有副作用的路径前绑定捕获的目标签名。合法调用可以按规范化位置/关键字形式委托，保持绑定值，不要求原始调用向量的排列完全相同。

关键变化：

- RMSNorm、projector、模型初始化/加载、位置编码、探针、DeepSpeed loader/scheduler 等移除多余可变参数；保留 `_initialize_weights(..., is_custom_code=False)` 和 FA2 探针的 `kernels_fallback_ok=False`。
- 八个 SDPA 包装明确 `scale`、`enable_gqa` 为仅限关键字参数，清除因显式签名而失去作用的参数解析分支。
- TELinear 与 TEGroupedLinear forward 分别保留 `(self, x)` / `(self, x, m_splits)`；构造器的真实跨版本差异仍通过绑定原接口处理。
- core17 MoE permute/unpermute 现在同时处理合法的位置参数和关键字 `fused`；保持 core17 的 `align_size=-1`、core18/19 的 `0`，默认值从原函数捕获。已有 dtype/device 回退条件不变。
- DeepSpeed fused Adam 桥接声明原生 C++ 调用的完整位置参数；Triton 保留任意内核实参，但恢复必需的仅限关键字 `grid`、`warmup`。
- 对保留的通用构造器/通信包装补充绑定，避免非法调用在参数验证前创建进程组、修改配置或分配参数。

## 源码依据与边界

优先读取本地相邻 checkout 与已安装 vendor 文件，不用版本号推断签名。相邻 checkout/报告不是本仓库运行依赖。

| 来源 | 核查内容 |
|---|---|
| Transformers 4.57.0–5.17.0 的本地稳定 tags（40 个） | RMSNorm 签名均为 `self, hidden_states`；不宣称未知未来版本已验证 |
| Transformers 5.4.0–5.17.0（29 个本地稳定 tags） | lazy loader 均为 `implementation, attention_wrapper=None, allow_all_kernels=False` |
| Transformers 5.9.0–5.17.0（17 个本地稳定 tags） | 七个公共位置构建器均逐 tag 比对，七参数契约不变 |
| Transformers 5.15.1、5.16.0、5.16.1、5.17.0 | 各模型目标逐函数签名比对；Qwen4 在 5.15.1 不存在。当前专用修复仍只启用原 gate 指定版本 |
| Transformers utils.import_utils 5.16.0、5.16.1、5.17.0 | 追溯 integration 导入的 FA2 探针，确认 `kernels_fallback_ok=False` |
| Megatron core_v0.13.0、0.16.0、0.17.0、0.18.0、0.19.0 | TELinear/TEGroupedLinear 构造和 forward、MoE、validate_args；构造器的 tp_group/pg_collection/name/gtp_remat_group 等变动说明保留通用构造包装的必要性 |
| DeepSpeed 0.17.2、0.18.9、0.19.6、0.19.7 的本地发行源码 | WarmupLR.__init__ 参数名/默认值一致；语义变化与原版本门控保持原审计结论 |
| 安装的 DeepSpeed 0.19.7 / Torch 2.7.1 / TE vendor 2.0 / Triton 3.2.0 | OpBuilder.load、GatheredParameters、fused Adam 调用顺序、SDPA 文档签名、jit.script、fp8_model_init、JITFunction.run |
| kernels 0.15.2–0.16.2 本地源码快照 | `_get_hf_api(user_agent=None)`；仍仅启用原 gate 的 0.16.2 |

关键 release commit：

| 仓库/tag | commit |
|---|---|
| transformers/v4.57.0 | `8ac2b916b042b1f78b75c9eb941c0f5d2cdd8e10` |
| transformers/v5.4.0 | `276f1402020831d949c2e1a80574a5603995de23` |
| transformers/v5.9.0 | `0a2757da521a7a49b8143d9e0c938f08747d682e` |
| transformers/v5.15.1 | `550d7b3834670483a4df436541272c055dc364bf` |
| transformers/v5.16.0 | `93d1bcfbd2af5798e2f66bf7955e31a537902b64` |
| transformers/v5.16.1 | `93c8b7b485963a10800c91f55304db6be211c2bd` |
| transformers/v5.17.0 | `856157a2f3e9594954310df18fdccc31ffddebe9` |
| Megatron-LM/core_v0.13.0 | `c550cf6c41c31cd3ec72e05c25ea0c979f2b6631` |
| Megatron-LM/core_v0.16.0 | `3bec9aa97dda898d16ff5a89bac0ed2b6682b172` |
| Megatron-LM/core_v0.17.0 | `9539a12e1b04a68423f57b3eb41d6125161dca24` |
| Megatron-LM/core_v0.18.0 | `ba7b5ebce12af60627a80985792a1449ce45f46c` |
| Megatron-LM/core_v0.19.0 | `5be9626709af2722333bf54797c954c09edeada3` |

DeepSpeed 历史发行文件哈希与来源见 [scheduler 审计](DEEPSPEED_ZERO_WARMUP_FIX_2026-10-08.md)；fused Adam/capability 源码边界见 [optimizer 审计](DEEPSPEED_MUSA_FUSED_ADAM_2026-10-08.md)。本轮签名核对不能替代这些历史记录中的设备验收，也不扩大版本范围。

## 逐 ID 变更映射

以下仅记录本轮调用契约相关变化；原数值修复与原门控见台账。通用包装仅加绑定的条目仍使用原有签名范围。

| ID | 工厂/入口 |
|---|---|
| `megatron.te.telinear.delayed-init` | `megatron.delayed_wgrad._delayed_init` |
| `megatron.te.telinear.delayed-forward` | `megatron.delayed_wgrad._delayed_forward` |
| `megatron.te.tegroupedlinear.delayed-init` | `megatron.delayed_wgrad._delayed_init` |
| `megatron.te.tegroupedlinear.delayed-forward` | `megatron.delayed_wgrad._delayed_forward` |
| `megatron.te.quantized-model-init.delayed-compat` | `transformer_engine._install_quantized_model_init` |
| `megatron.te.factory-shim.torchscript-compat` | `transformer_engine._install_jit_script_compat` |
| `megatron.te.layer-norm-linear.unfused` | `megatron.layer_norm._unfused_te_layer_norm_linear` |
| `megatron.te.norm.unfused-musa` | `megatron.layer_norm._te_norm_unfused` |
| `megatron.te.fused-mlp.unfused` | `megatron.layer_norm._unfused_te_fused_mlp` |
| `megatron.moe.permutation.unfused-musa.core17` | `megatron.moe._moe_permute_unfused_core17` |
| `megatron.moe.unpermutation.unfused-musa.core17` | `megatron.moe._moe_unpermute_unfused_core17` |
| `megatron.training.profile.pytorch` | `megatron.training._enable_pytorch_profile_validate_args` |
| `megatron.training.overlap-flags.noop` | `megatron.training._ignore_overlap_flags_validate_args` |
| `megatron.training.start-time.integer-microseconds` | `megatron.control_collectives._startup_torch` |
| `megatron.training.checkpoint.host-barrier-proxy` | `megatron.control_collectives._checkpoint_torch` |
| `megatron.training.checkpoint.host-barrier-context` | `megatron.control_collectives._checkpoint_save` |
| `torch.ops.sdpa.empty-additive-rows` | `torch_ops.replace_sdpa_empty_additive_rows` |
| `torch.ops.sdpa.fp32-bool-mask` | `torch_ops.replace_sdpa` |
| `torch.ops.sdpa.half-bool-mask` | `torch_ops.replace_half_sdpa` |
| `torch.ops.sdpa.short-value-pad` | `torch_ops.replace_sdpa_value_padding` |
| `torch.ops.sdpa.flash-small-head-pad` | `torch_ops.replace_flash_small_head` |
| `torch.ops.sdpa.materialize-broadcast-mask` | `torch_ops.replace_sdpa_broadcast_mask` |
| `torchada.multinomial.preserve-native-rng` | `torch_ops.replace_torchada_cpp_multinomial_loader` |
| `torch.ops.sdpa.unit-stride-operands` | `torch_ops.replace_sdpa_last_dim_layout` |
| `torch.ops.sdpa.odd-half-head-math` | `torch_ops.replace_sdpa_odd_half_head` |
| `triton.fla.fp32-chunk-ieee` | `triton_compat.replace_fla_fp32_dot_launch` |
| `transformers.flash-attn-2.probe.rebind-integration` | `transformers.flash_attention_probes.replace_fa2_probe` |
| `transformers.flash-attention.loader.failure-atomic` | `transformers.flash_attention_loader.replace_lazy_loader` |
| `transformers.hub-kernels.empty-user-agent` | `transformers.hub_kernels.replace_api_factory` |
| `transformers.ibert.quant.fixed-point-double-round` | `transformers.model_initialization.replace_fixed_point_double_round` |
| `transformers.oneformer.loss.contiguous-cross-entropy` | `transformers.model_initialization.replace_contrastive_cross_entropy_scope` |
| `transformers.oneformer.loss.double-exp` | `transformers.model_initialization.replace_double_exp_scope` |
| `transformers.bamba.initialize.log-arange-promotion` | `transformers.model_initialization.replace_log_arange_scope` |
| `transformers.falcon_h1.initialize.log-arange-promotion` | `transformers.model_initialization.replace_log_arange_scope` |
| `transformers.jamba.initialize.log-arange-promotion` | `transformers.model_initialization.replace_log_arange_scope` |
| `transformers.nemotron_h.initialize.log-arange-promotion` | `transformers.model_initialization.replace_log_arange_scope` |
| `transformers.zamba2.initialize.log-arange-promotion` | `transformers.model_initialization.replace_log_arange_scope` |
| `transformers.jamba.construct.log-arange-promotion` | `transformers.model_initialization.replace_log_arange_scope` |
| `transformers.glpn.silog.integer-target` | `transformers.model_initialization.replace_silog_target` |
| `transformers.gemma3n.initialize.half-constant-buffers` | `transformers.model_initialization.replace_half_constant_buffers` |
| `transformers.reformer.initialize.half-constant-buffers` | `transformers.model_initialization.replace_half_constant_buffers` |
| `transformers.loading.empty-no-split-balance` | `transformers.model_loading.replace_empty_no_split_balance` |
| `transformers.loading.offload-bfs-fallback` | `transformers.model_loading.replace_offload_fallback` |
| `transformers.loading.tied-disk-index` | `transformers.model_loading.replace_tied_disk_index` |
| `transformers.inkling.scale-plan.cpu-context` | `transformers.model_shapes.replace_scale_plan` |
| `transformers.granite_speech.projector.window-batch` | `transformers.model_shapes.replace_projector` |
| `transformers.granite_speech_plus.projector.window-batch` | `transformers.model_shapes.replace_projector` |
| `transformers.zaya.qk-norm.contiguous-operand` | `transformers.model_shapes.replace_zaya_qk_norm` |
| `transformers.qwen4-exp.qsa.cpu-scatter-indices` | `transformers.model_shapes.replace_qwen4_cpu_scatter` |
| `transformers.qwen4-exp.eager.masked-rows` | `transformers.model_shapes.replace_qwen4_eager_masked_rows` |
| `transformers.deepseek-v3.router.valid-topk-indices` | `transformers.model_shapes.replace_deepseek_router_topk` |
| `transformers.kimi-k25.position.weighted-bags` | `transformers.model_shapes.replace_kimi_position_embedding_bag` |
| `transformers.eomt.sdpa.fp32-additive-mask` | `transformers.model_shapes.replace_eomt_sdpa_mask_dtype` |
| `transformers.bark.flash.cache-head-layout` | `transformers.model_shapes.replace_bark_flash_cache_layout` |
| `transformers.moshi.eager.missing-causal-mask` | `transformers.model_shapes.replace_moshi_eager_missing_mask` |
| `transformers.deimv2.position-embedding.cpu-fp64` | `transformers.position_embeddings.replace_position_embedding` |
| `transformers.d_fine.position-embedding.cpu-fp64` | `transformers.position_embeddings.replace_position_embedding` |
| `transformers.pp_doclayout_v2.position-embedding.cpu-fp64` | `transformers.position_embeddings.replace_position_embedding` |
| `transformers.pp_doclayout_v3.position-embedding.cpu-fp64` | `transformers.position_embeddings.replace_position_embedding` |
| `transformers.rt_detr.position-embedding.cpu-fp64` | `transformers.position_embeddings.replace_position_embedding` |
| `transformers.rt_detr_v2.position-embedding.cpu-fp64` | `transformers.position_embeddings.replace_position_embedding` |
| `transformers.vit_mae.position-embedding.cpu-fp64` | `transformers.position_embeddings.replace_position_embedding` |
| `transformers.pp_doclayout_v2.relation-buffer.device` | `transformers.position_embeddings.replace_relation_initialization` |
| `transformers.diffusion-gemma.rope.linear-constants` | `transformers.position_embeddings.replace_diffusion_linear_rope_init` |
| `transformers.diffusion-gemma.rope.fp32-outer-product` | `transformers.position_embeddings.replace_diffusion_rope_outer_product` |
| `transformers.dtensor.strided-shard.classification` | `transformers.dtensor_compat.replace_shard_tensor` |
| `transformers.zero3.initialize.gather-parameters` | `transformers.zero_init.replace_initialize_weights` |
| `transformers.funnel.zero3.initialize-child-parameters` | `transformers.zero_init.replace_child_initializer` |
| `transformers.t5gemma.zero3.initialize-child-parameters` | `transformers.zero_init.replace_child_initializer` |
| `transformers.sew.zero3.initialize-nested-gather` | `transformers.zero_init.replace_model_owned_initializer` |
| `transformers.sew_d.zero3.initialize-nested-gather` | `transformers.zero_init.replace_model_owned_initializer` |
| `transformers.hubert.zero3.initialize-nested-gather` | `transformers.zero_init.replace_model_owned_initializer` |
| `transformers.patchtst.zero3.initialize-nested-gather` | `transformers.zero_init.replace_model_owned_initializer` |
| `transformers.siglip.zero3.initialize-child-parameters` | `transformers.zero_init.replace_siglip_initializer` |
| `transformers.d-fine.zero3.initialize-detector-children` | `transformers.zero_init.replace_detector_child_initializer` |
| `transformers.deformable-detr.zero3.initialize-detector-children` | `transformers.zero_init.replace_detector_child_initializer` |
| `transformers.pp-doclayout-v3.zero3.initialize-detector-children` | `transformers.zero_init.replace_detector_child_initializer` |
| `transformers.rt-detr.zero3.initialize-detector-children` | `transformers.zero_init.replace_detector_child_initializer` |
| `transformers.blt.zero3.initialize-child-projections` | `transformers.zero_init.replace_blt_child_initializer` |
| `transformers.qwen3-vl.text-rms-norm.fused-torch` | `transformers.rms_norm.replace_rms_norm` |
| `deepspeed.lr-scheduler.zero-warmup` | `deepspeed.replace_warmup_lr_init` |
| `deepspeed.accelerator.musa-fp16-capability` | `deepspeed.replace_fp16_supported` |
| `deepspeed.fused-adam.local-musa-apex` | `deepspeed.replace_fused_adam_load` |

## 保留可变参数的逐项理由

此表包括内部辅助函数，不能把定义数等同于 patch ID 数。具体源码位置由测试中的 `AUDITED_VARIADIC` 固定；新出现的未审计定义会触发测试失败。本轮同期新增的 `zero_init_shapes.initialize(self, module)` 无可变参数，已核对符合原则；该模块的其他验收见[独立记录](TRANSFORMERS_MUSA_ZERO_SHAPE_CHILDREN_2026-10-09.md)。

| 文件内定义 | 理由 |
|---|---|
| `distributed_backend.py:replace_group_creation.create` | 两个进程组构造器签名不同；先绑定目标再映射 backend |
| `megatron/control_collectives.py:_DistributedProxy.all_reduce` | 原生通信命名空间代理，保留枚举默认值和调用形式；控制操作前绑定 |
| `megatron/control_collectives.py:_DistributedProxy.barrier` | 原生通信命名空间代理，保留枚举默认值和调用形式；控制操作前绑定 |
| `megatron/control_collectives.py:_checkpoint_save.save_checkpoint` | 已核查 core 版本的 checkpoint 参数不同；创建进程组前绑定 |
| `megatron/delayed_wgrad.py:_delayed_init.init` | 两类构造器及跨版本选项不同；处理 config 前绑定 |
| `megatron/distributed.py:_SubgroupsDistributedProxy.new_subgroups_by_enumeration` | 透明 c10d 命名空间代理，转发已安装版本的选项 |
| `megatron/grouped_gemm.py:_te_grouped_wgrad.grouped` | 不同 TE 版本具有不同量化/workspace 参数；派发前绑定 |
| `megatron/layer_norm.py:_unfused_te_layer_norm_linear.TELayerNormColumnParallelLinear.__new__` | 兼容子类/deepcopy 构造及 stride/name 版本差异；__init__ 先绑定 |
| `megatron/layer_norm.py:_unfused_te_layer_norm_linear.TELayerNormColumnParallelLinear.__init__` | 兼容子类/deepcopy 构造及 stride/name 版本差异；__init__ 先绑定 |
| `megatron/layer_norm.py:_unfused_te_fused_mlp.TEFusedMLPUnfused.forward` | 较新 core 的上游 forward 增加 kwargs；按实际目标绑定 |
| `megatron/offloading.py:_preserve_offload_markers.prepare` | 上游 prepare_for_saving 本身接收任意数量 tensor |
| `megatron/rope.py:_warn_once` | 内部日志格式化辅助函数 |
| `torch_double.py:_DoubleBuiltin.__call__` | 多个重载 Torch 算子共享的 builtin 适配器 |
| `torch_double.py:_make_reduction.call` | 保留原生函数/方法归约重载的参数解析 |
| `torch_double.py:_make_where.call` | 保留标量、tensor 和单参数 where 的重载解析 |
| `torch_ops.py:_make_scatter.scatter` | 保留 value/src/reduce 的原生重载解析 |
| `torch_ops.py:_make_double_multinomial.multinomial` | 函数与 Tensor 方法共享适配逻辑；两者 out/input 契约不同，非法形式交给原生拒绝 |
| `transformer_engine.py:_install_safe_te_utils_module.musa_assert_dim_for_fp8_exec` | 上游 FP8 工具函数本身接收任意数量 tensor |
| `transformers/hub_kernels.py:replace_fla_cpu_fallback.factory.decorate_cpu.cpu_forward` | 两个 GDN 函数及其生成的 Func.forward 使用通用派发装饰器 |
| `transformers/hub_kernels.py:replace_fla_cpu_fallback.factory.decorate_cpu.cpu_function` | 两个 GDN 函数及其生成的 Func.forward 使用通用派发装饰器 |
| `transformers/local_flash_attention.py:_run_mate` | 内部辅助函数，转发 flash provider 的已核实选项 |
| `transformers/model_initialization.py:replace_log_arange_scope.initialize` | 五个初始化方法与 Jamba 构造器共享作用域；先绑定各自原始接口 |
| `transformers/model_shapes.py:replace_qwen4_eager_masked_rows.forward` | 上游本身声明 **kwargs |
| `transformers/model_shapes.py:replace_kimi_position_embedding_bag.forward` | 上游本身声明 **kwargs |
| `transformers/model_shapes.py:replace_eomt_sdpa_mask_dtype.forward` | 上游本身声明 **kwargs |
| `transformers/model_shapes.py:replace_bark_flash_cache_layout.CacheView.update` | 保留上游 forward 的 kwargs，以及 Cache 子类 update 的透明转发 |
| `transformers/model_shapes.py:replace_bark_flash_cache_layout.forward` | 保留上游 forward 的 kwargs，以及 Cache 子类 update 的透明转发 |
| `transformers/model_shapes.py:replace_moshi_eager_missing_mask.forward` | 上游本身声明 **kwargs |
| `transformers/model_shapes.py:replace_keypoint_matching_max_layout.matching` | LightGlue 函数和 SuperGlue 方法签名不同；进入共同作用域前精确绑定 |
| `transformers/zero_init.py:replace_nested_zero_config.from_config` | 上游 _from_config 本身声明 **kwargs |
| `transformers/zero_init.py:replace_detector_child_initializer.is_kind` | 内部 isinstance 辅助函数，接收多个候选类名 |
| `triton_compat.py:replace_fla_fp32_dot_launch.run` | 上游 run 的内核实参可变，同时保留必需的 grid/warmup 关键字参数 |

## 验证

环境：Python 3.10.12；MTT S5000；torch 2.7.1 / torch_musa 2.7.1+1569808、Transformers 5.16.1、DeepSpeed 0.19.7、TE 2.0.0+651a47b7、Megatron-Core 0.16.1、Triton 3.2.0。测试读取当前仓库 `src/training_musa_adaptor`；未升级任何依赖。

- 新增 `tests/test_patch_signatures.py`：53 个上游源码签名快照（修改前 52 个不匹配）、真实声明检查、SDPA/RMSNorm 非法参数拒绝、默认对象身份、保留项审计。
- 扩展 MoE 位置参数回归与版本默认值；旧模拟接口改成真实模型契约，保留原有数值、梯度、异常清理及所有权断言。
- 完整命令、JUnit 和中间失败日志存放在 `/tmp/tma-signature-audit/`。中间失败没有记为通过。

| 验证 | 最终结果 |
|---|---|
| 全量 CPU 选择：`MEGATRON_LM_PATH=../Megatron-LM python3 -m pytest tests -m 'not musa and not integration' -q --tb=short`（实际执行使用相邻 checkout 的绝对路径） | **1699 passed，4 skipped，77 deselected；退出码 0**，`cpu-rerun.log/xml` |
| 受影响 MUSA 用例（RMSNorm、模型/位置/缓存、SDPA、DeepSpeed 优化器与新进程恢复等） | 首轮 **25 passed / 6 failed**；6 项均为旧 smoke 桩签名或默认参数转发断言不符合真实接口；修正测试入口并保留全部数值/梯度断言后，**6 passed，退出码 0**。共 31 个选中用例最终通过；`musa-final.log/xml` 与 `musa-rerun.log/xml` |
| 全仓库质量门禁 `bash scripts/ci/lint.sh` | ruff、black、isort、mypy 全部通过；mypy 检查 55 个源码文件，退出码 0；`lint-final.log` |
| 差异检查 `git diff --check` | 通过 |

CPU 的 4 个 skip 为 3 个需要 torch_musa >=2.9 的 cuda-graph 用例，以及 1 个未启用 TMA_RUN_INTEGRATION 的 SSM 集成用例；77 个 deselected 是本次 CPU 选择排除的 musa/integration 节点，不能计为通过。MUSA 的 31 项是受影响用例的验证范围，不是整个训练套件全部设备节点。

中间全量 CPU 轮次遇到工作区同期新增 `zero_init_shapes` 的注册表预期/台账尚未同步；保留这些新增实现，台账同步完成并更新精确注册表预期后，最后一轮全量 CPU 已通过。未跳过、删除或放宽这些检查。

MUSA 首轮命令的文件范围为：`tests/integration/test_rms_norm_musa.py`、`tests/test_transformers_model_initialization.py`、`tests/test_transformers_model_shapes.py`、`tests/test_transformers_model_loading.py`、`tests/test_offload_fallback.py`、`tests/test_tied_disk_index.py`、`tests/test_diffusion_rope.py`、`tests/test_torch_ops.py`、`tests/test_musa_operator_repairs.py`、`tests/test_deepspeed.py`、`tests/test_moshi_mask.py`、`tests/test_fla_precision_launch.py`、`tests/test_transformers_position_embeddings.py`、`tests/test_zero_blt.py`、`tests/test_zero_frozen_bn.py`，执行 `python3 -m pytest <上述文件> -m musa -q --tb=short`。失败重跑精确选择对应 6 个节点；JUnit 中保留完整节点名称。

本轮未运行完整模型训练吞吐基准，不作性能提升承诺。其他版本、完整多 rank 训练/恢复与 compile 支持不因本次接口检查而新增承诺。


## gitlab/master rebase 补充核对（2026-10-09）

合入 `gitlab/master` 的 `7ebe294` 后，原本地清单还需覆盖远端新增的十个
可变参数定义。逐项读取实现及现有 attention、RoPE、Bridge、bool sort 测试后，
将以下定义加入精确清单；不修改生产接口、版本范围或审计集合相等断言。
这次记录的是转发机制核对，不扩大既有设备/版本验收声明。

| 文件内定义 | 保留理由 |
|---|---|
| `megatron/attention.py:_native_dpa_dispatch.forward` | TE 各版本选项由捕获的真实签名绑定；未知选项和不支持路径原样调用目标 |
| `megatron/attention.py:_native_dpa_dispatch.forward.call_original` | 内部派发回调；忽略内部占位实参，使用捕获的原始调用参数 |
| `megatron/rope.py:_dispatch_rope` | 内部共享实现；外层分别保持 core <0.19 与 0.19 的固定签名，extra 转发新版参数 |
| `megatron_bridge/energon.py:wrap_chatml_init.__init__` | Bridge 0.4.2 构造器透传；vision_root 是远端已公开的扩展，其他参数由原构造器解析 |
| `megatron_bridge/qwen3_vl_data.py:_warn_once` | 内部日志格式化辅助函数 |
| `megatron_bridge/qwen3_vl_model.py:wrap_attention_forward.forward` | Bridge 0.4.2 注意力透传；额外位置参数直接走原路径，关键字参数继续传给目标 |
| `megatron_bridge/qwen3_vl_model.py:qwen3_vl_forward` | 仅源代码摘要匹配的 Bridge 0.4.2 方法启用；kwargs 传给 language_model |
| `megatron_bridge/qwen3_vl_patch_embed.py:wrap_patch_embed_init.__init__` | 原构造器先解析全部调用参数，成功后才适配窗口投影 |
| `torch_sort.py:_argsort_via_uint8.argsort` | 保留 Torch 原生排序重载的参数解析 |
| `torch_sort.py:_sort_via_uint8.sort` | 保留 Torch 原生排序重载的参数解析 |

同时，`test_hooks_run_before_emerging_optimizers_executes` 的合成模块模拟
emerging-optimizers 0.2 的 Concatenate 用法，但原测试读取本机 0.1.0 元数据，
导致 Hook 被门控拒绝；在未修改的 `7ebe294` 上可复现同一失败。
仅给该合成测试提供 0.2.0 版本桩，其他包仍查真实元数据，保留生产门控和全部断言。

`test_core19_dispatcher_forwards_mla_rotary_interleaved` 在同一远端基线上也复现
类似问题：0.19 形状的合成 dispatcher 读取本机 0.16.1 元数据。
在 `_dispatcher_core19` 中仅模拟 megatron-core 0.19.0，保留旧/新变体状态断言。

本次验证：注册/激活/设备兼容/torch_ops/FA2/门控轮次首跑 225 passed、1 failed；
该失败为上述 Python 版本桩问题。修复后，Python 兼容、签名、attention、RoPE、
bool sort、Bridge 轮次 191 passed、1 failed、11 skipped；唯一失败为上述 RoPE
版本桩问题，随后 RoPE 文件复测 32 passed、2 skipped。两个原失败均已消除。
11 项跳过分别为 2 个未启用的 RoPE 集成测试、1 个未在该进程加载 MUSA 的排序测试、
8 个缺少可导入 Megatron-Bridge 的真实框架测试；不计为通过。
ruff/black/isort、mypy（66 个源码文件）及 git diff --check 通过。
日志保存在 `/tmp/tma-rebase-20261009-n8owgpoa/`；未执行全量训练或性能基准。
