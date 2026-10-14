# Transformers 5.19.0 版本门控扩展与契约核查（2026-10-14）

[文档导航](../README.md) · [补丁台账](../PATCH_LEDGER.md) · [能力边界](../compatibility.md)

本轮把在 `transformers 5.16.1` 上完成设备验证的补丁扩展到即将发布镜像的
`transformers 5.19.0`，同时处理该镜像的 `torch / torch_musa 2.7.1.post1`。
记录范围：**源码核对 + 单元/真实栈回归**；完整训练、多 rank 与上游测试全量
不在本轮范围内，未执行的部分在最后一节单列。

## 1 环境与版本标识

| 组件 | 版本 | 来源 / 路径 |
|---|---|---|
| transformers（运行时） | 5.19.0 | `/usr/local/lib/python3.10/dist-packages/transformers` |
| transformers（参考 checkout） | `v5.19.0` = `c4c4605f961877852b89b97478536bb3a26b6fd1` | `../../../transformers`（本地 tag） |
| 旧审计线 | `v5.16.1` = `93c8b7b485963a10800c91f55304db6be211c2bd` | 同上 |
| 中间版本 | `v5.16.0` = `93d1bcfbd2af5798e2f66bf7955e31a537902b64`、`v5.17.0` = `856157a2f3e9594954310df18fdccc31ffddebe9`、`v5.18.0` = `a906d3c4b65095f2308b6a6a193e934d03b8eb5d` | 同上 |
| torch / torch_musa | 2.7.1.post1 | 镜像 dist-packages |
| 设备 | 8 × MTT S5000（79.9 GiB） | `torch.musa.device_count()` |
| torchada | 镜像未安装；验证时从相邻 `.venv.tar.gz` 取出 0.1.86 置于 `PYTHONPATH` | 见第 6 节限制 |
| deepspeed | 0.19.3+3791c4da（MUSA fork，editable `/home/DeepSpeed`，commit 3791c4da） | 补丁原先门控 `==0.19.7` |
| huggingface_hub | 2.2.0 | 补丁原先门控 `==1.31.0` |
| kernels / mate / flash-attn-3 | 未安装 / 0.2.3 / 0.2.3 | 与补丁原先的 `0.16.2` / `0.2.6` / `0.2.6+musa` 门控不一致 |
| 其他已对齐 | accelerate 1.12.0、apex 0.1、gguf 0.19.0、peft 0.20.0、sglang 0.5.6.post2、triton 3.2.0、transformer-engine 2.0.0+b260a55d、emerging-optimizers 0.2.0 | 门控与安装版本一致 |
| 镜像中缺失 | megatron-core、megatron-bridge、torchada、kernels、av、fla-core、tilelang | 门控不阻塞（元数据缺失不由门控拒绝）；实际影响见第 6 节 |

## 2 逐补丁目标源码核对

对全部 136 个 `patches/transformers/` 补丁，在 5 个 tag 上解析目标属性
（解析器跟随 `from … import` 再导出与单继承基类），比较目标函数/类属性源码
文本与哈希：

| 分类 | 数量 | 处理 |
|---|---:|---|
| 目标源码五版逐字一致 | 106 | 门控放宽到 `transformers >=5.16.1,<5.20` |
| 仅中间版本变化（`glm5-next`，5.16.0 无此目标） | 1 | 同上，下界保持 5.16.1 |
| 目标源码在 5.17–5.19 有变化 | 20 | 逐个阅读差异，见第 3 节 |
| 目标是 accelerate/kernels 或纯 Hook | 9 | 不在本次 transformers 目标范围 |

对 106 个“目标一致”的补丁再做调用点核查：94 个的文件 diff 既不覆盖目标行也
不提及目标名；7 个目标文件在 5.19.0 与 5.16.1 逐字相同；剩余 5 个逐一人工确认
为同一类中相邻属性的改动或同名通用词命中（`mimo_v2_flash` 的
`_can_record_outputs`、`timm_wrapper` 继承自 `PreTrainedModel.device`、
`eomt`/`qwen4_exp`/`qwen3_vl` 的其它类），目标体本身未变。

## 3 目标契约变化与处理

| 补丁 | 变化 | 处理 |
|---|---|---|
| `transformers.fp8.dynamic/static/tensor-scale-musa` | 5.17.0 `finegrained_fp8_linear` 删除 `output_dtype` 形参（连同 `@deprecate_kwarg`） | 工厂按捕获目标是否声明 `output_dtype` 绑定两种包装签名，委派调用同步匹配；旧行保留该实参，新行不再传 |
| `transformers.moe.grouped-experts.deterministic-counts` | 5.18.0 sentinel 掩码/裁剪改为仅 `_is_expert_parallel` | 计数体按该属性分派（属性缺失即 5.16/5.17 行为）；去掉与新上游重复的尾掩码 |
| `transformers.flash-attention.loader.failure-atomic` | 5.19.0 新增 `_process_with_kvcache_kwargs_fn` 与第二返回值 | 作为可选字段一并回滚（存在才纳入），审计字段缺失仍显式报错 |
| `transformers.flash-attention.wide-value-head` | 5.19.0 `flash_attention_forward` 新增 `cache=` 与 paged 更新 | 包装声明 `cache=None`，仅当捕获目标声明该参数时转发 |
| `transformers.hub-kernels.fla-cpu-fallback` | 5.17.0 增加 `full_module_path` 二次解析与回退告警 | 包装只加 CPU 分派层，委托捕获装饰器，新解析/告警原样继承 |
| `transformers.flash-attn-2.probe.rebind-integration` | 5.18.0 起 MUSA 进入“仅版本”分支 | 门控 `>=5.16,<5.20`；能力检查在 5.19 上仍是必要修正 |
| `transformers.loading.empty-no-split-balance` | 5.18.0 预留量由“层均值”改为“最大叶子” | 仅清空缺失的 no-split 列表，预算启发式委托上游 |
| `transformers.images.integer-normalization-values` | 5.18.0 新增 `image_like_kwargs` | 该映射在 `validate_typed_dict` 之后合并，不触发严格校验，原样转发 |
| `transformers.jamba.construct.log-arange-promotion` | 5.18.0 `JambaMambaMixer.__init__` 增加弃用告警 | 作用域包装委托原构造器，告警保留 |
| `transformers.loading.single-device-map-*`、`transformers.timm-wrapper.*` | 目标经再导出/继承解析后未变 | 门控放宽 |
| `transformers.fp8.parallel-plan-defaults` | 5.17.0 `.get(impl)` → `.get(impl, {})` | 替换实现本身把 `None` 当恒等，语义不变 |
| `transformers.gguf.distribution-version` | 5.17.0 `_candidate_distribution_names` 直接命中真实发行名 | **收窄为 `>=5.16.1,<5.17`**：本地 5.19.0 探针返回 `(True, '0.19.0')`，原缺口已修复 |
| `transformers.pp_doclayout_v2.relation-buffer.device` | 5.17.0 `register_buffer` 改为 `initialization.copy_` | **收窄为 `>=5.16.1,<5.17`**：缓冲区对象与设备不再被替换 |
| `transformers.moshi.eager.missing-causal-mask` | 5.18.0 无条件调用 `create_causal_mask` | **收窄为 `>=5.16.1,<5.18`**；真实 smoke 改为按上游是否仍有 `attention_mask is not None` 守卫分支断言 |
| `transformers.diffusion-gemma.rope.fp32-outer-product` | 5.19.0 用逐元素 FP32 乘法取代 K=1 matmul | **收窄为 `>=5.16.1,<5.19`**；`linear-constants` 保持在 5.19 生效 |

## 4 门控形式

- `transformers`：旧 `==5.16.1` → `>=5.16.1,<5.20`；旧 `>=5.9,<5.18` →
  `>=5.9,<5.20`；旧 `>=5.14,<5.18` → `>=5.14,<5.20`；上游已修复的目标按第 3 节收窄。
- `torch` / `torch_musa`：`==2.7.1` → `>=2.7.1,<2.7.2`（2.7.1 发布线含 post 版本；
  镜像实际为 2.7.1.post1）。`dtensor` 既有的 `torch >=2.7,<2.8` 不变。
- 仍保持精确门控：`kernels ==0.16.2`、`accelerate ==1.12.0` 等依赖未在本轮扩展；
  `mate`、`flash-attn-3`、`deepspeed` 和 `huggingface_hub` 的全包门控复核见第 4b 节。
  镜像里缺失或版本不同者见第 6 节。

## 4b 全包版本门控复核（2026-10-14 续轮）

对仓库当前 287 个补丁的 580 条声明门控做了逐发行版核对（`check_version_gate`
逐条求值 + 目标静态解析），随后按包处理不一致项：

| 包 | 原门控 | 新门控 | 依据 |
|---|---|---|---|
| deepspeed（5 个补丁） | `==0.19.7` | `>=0.19.3,<0.20` | `OpBuilder.load` / `jit_load`、`WarmupLR.get_lr`、`CUDA_Accelerator.is_fp16_supported` 在 0.19.3/0.19.4/0.19.5/0.19.6/0.19.7 sdist 与已装 fork 中逐字一致；`WarmupLR.__init__` 的差异仅为 `_format_param` 绑定与默认 max-LR 列表，包装器委托调用不触碰 |
| deepspeed `zero.grad-norm.fp32` | `>=0.19,<0.20` | `>=0.19.6,<0.20` | `zero/utils.get_norm_dtype` 在 0.19.3/0.19.4/0.19.5 sdist 中不存在，0.19.6 起出现；已装 fork 无该符号但在归约内自行规避 fp64（`# FIXME (musa)`），故显式排除而不是让 `require_attr` 报符号漂移 |
| ZeRO 家族（26 个补丁 + platform 钩子） | `==0.19.7` | `>=0.19.3,<0.20` | 其 DeepSpeed 依赖为 `deepspeed.zero.GatheredParameters`、`partition_parameters.zero_init_context` / `top_level_context.local_device` / `set_zero3_state` 与 `deepspeed.runtime.zero.partition_parameters` 导入边界；这些在 fork 与 0.19.7 中同名同位置 |
| mate（7 个补丁） | `==0.2.6` | `>=0.2.3,<0.3` | 已装 0.2.3 的 `flash_attn_varlen_func` 保留 `softmax_scale/causal/window_size/softcap/deterministic/learnable_sink/return_softmax_lse`；`FlashAttnVarlenFunc.backward` 仍只返回 dq/dk/dv 且仅在 Q/K/V 需梯度时保存上下文，与 0.2.6 审计到的两个缺陷一致 |
| flash-attn-3（5 个补丁） | `==0.2.6+musa` | `>=0.2.3,<0.3` | 已装 0.2.3 的 `flash_attn_3.interface` 仍含审计用的 `from mate.mha_interface import (` 与 `learnable_sink=resolved_sink` 标记，`flash_attn_func` 仍接受 `softmax_scale`/`causal` |
| huggingface_hub（2 条门控） | `==1.31.0` | `>=1.31,<2.3` | `kernels 0.16.2` 在关闭 telemetry 时仍传空 user_agent；已装 hub 2.2.0 的 `_http_user_agent` 实测仍产生尾随 `"; "`，`api.user_agent == ""` 的修复前提不变；上界避开未审计的 2.3 线（`kernels` 缺失时该补丁保持 pending） |

**新增变体**：MUSA fork 通过 `get_accelerator().create_op_builder` 选择
`deepspeed.ops.op_builder.musa.*` 子类，平台中立的 `FusedAdamBuilder` 永不被选中。
新增 `deepspeed.fused-adam.musa-builder-apex`（目标
`deepspeed.ops.op_builder.musa.fused_adam:FusedAdamBuilder.load`，门控同基础补丁），
复用同一 Apex 实现，并按该子类自己的 `load(self, verbose=True)` 声明绑定包装；
`replace_fused_adam_load` 现在按捕获签名的 `verbose` 默认值生成两种声明（与 FP8
双签名同一模式）。CPUAdam 无此问题：fork 的 MUSA 子类继承 `MUSAOpBuilder`
（不做 CUDA 工具链探测），原有补丁继续只作用于上游类。

**本轮回归**：`tests/test_deepspeed.py` 49 项通过（含新进程 checkpoint 恢复，
该项在基线失败）；`tests/test_deepspeed_cpu_adam.py`、`tests/test_mate_sink.py`、
`tests/test_local_fa3_models.py`、`tests/test_flash_wide_value.py`、
`tests/test_transformers_local_flash_attention.py`、`tests/test_zero_*.py`、
`tests/test_diffusion_resize.py` 均通过。全量见第 5 节。

## 5 回归证据（本轮执行）

命令与结果（`PYTHONPATH` 只用于提供镜像缺失的 torchada 0.1.86）：

| 入口 | 结果 |
|---|---|
| `python -c "from transformers.integrations import finegrained_fp8"`（自动激活） | 退出码 0；59 applied / 220 pending / 7 skipped，skipped 原因均为门控（含 0.2.3 的 mate/flash-attn-3 与收窄后的 gguf） |
| `pytest tests/test_fp8_block.py` | 23 passed（含 3 个真实 MUSA smoke：dynamic/static/tensor + UE8M0） |
| `pytest tests/test_torch_double.py` | 59 passed（含真实 `double_ops_smoke.py`） |
| `pytest tests/test_moshi_mask.py` | 12 passed（真实 smoke 在 5.19.0 上断言上游已自带掩码） |
| `pytest tests/test_diffusion_rope.py tests/test_transformers_round_gates.py` | 64 passed |
| `pytest tests/test_transformers_moe_counts.py` | 7 passed（新增 EP 分派与无掩码分支） |
| `pytest tests/test_patch_signatures.py` | 112 passed（`_replace_linear.linear` 现在按上游两行分别声明） |
| 全量 `pytest tests -q`（transformers 轮，torchada 0.1.86 在 `PYTHONPATH`） | 30 failed / 2843 passed / 27 skipped |
| 全量 `pytest tests -q`（全包门控复核轮，同一 torchada） | **19 failed / 2954 passed / 27 skipped**（1454.7 s） |
| 全量 `pytest tests -q`（`HEAD` 基线，同一 torchada） | 57 failed / 2711 passed / 27 skipped（874.2 s） |
| 逐条对照 | 累计 38 项基线失败转通过，**0 项功能回归**；剩余 19 项全为环境/厂商缺口：缺 `megatron`（12）、`fla`（1）、`kernels`（1）、`tilelang`（1）、MATE 0.2.3 反向 LSE 形状缺陷（1，禁用补丁可复现）、已装 `flash_attn` MUSA 后端不支持 dense 不等 q/k（2）、既有 offload 预算差异（1） |

真实 smoke 覆盖到 torchada 设备层、FP8 dynamic/static/tensor 数值与梯度、
FP64 softmax/mean/where 边界以及 Moshi eager 掩码；未覆盖完整训练、
多 rank checkpoint 恢复与上游 transformers 测试全量。

## 6 镜像差异与未完成验收

1. **torchada 未安装**：镜像 dist-packages 无 torchada，设备层 Hook 会抛
   `MusaUnavailable`，几乎所有 `test_real_*` 子进程用例随之失败。本轮以
   `.venv.tar.gz` 中的 torchada 0.1.86 走 `PYTHONPATH` 完成验证；镜像是否应内置
   该包需要发布侧确认。
2. **kernels 未安装**：`kernels ==0.16.2` 只是版本门控（元数据缺失不阻塞），
   FP8 补丁自身不调用 Hub 内核；但 `transformers 5.19.0` 的
   `finegrained_fp8_linear` 在缺少 `kernels` 时按上游设计抛 ImportError，
   因此 FP8 路径在镜像内完全依赖本项目的分解实现。
3. **mate / flash-attn-3 为 0.2.3**：本轮已核对 0.2.3 的接口和源码标记，门控可以
   命中；但 MATE 0.2.3 的真实反向仍有第 8 项记录的 LSE 形状缺陷，因此不能把
   0.2.3 的门控命中写成完整硬件能力通过。
4. **无 kernels 的 Hub 路径**：`transformers.hub-kernels.*` 中依赖 0.16.2 的条目
   保持原门控。
5. **`tilelang` 未安装**：MATE 的 head_dim=256 反向走
   `mate/flash_attention/tilelang/...`，`torch.ops.sdpa.flash-head256-local-fa3`
   的前向可用但反向直接 `ModuleNotFoundError`；镜像另有相邻源码
   `/home/mount/mingyuan.wang/zhipu/tilelang_musa`（未安装）。该项保持失败并记录。
6. **torch_musa 未导出 `fused_adam`**：fork 的原生 MUSA `FUSAFusedAdam` 依赖
   `torch.ops.torch_musa.fused_adam`；本镜像无该算子，故由新增变体提供 Apex 实现
   （见 4b）。若后续 torch_musa 提供该算子，可按变体的 `remove_when` 退役。
7. **已装 `flash_attn` MUSA 后端不支持 dense 不等 q/k 长度**（解码形态 q=1/k=25
   报 NotImplementedError）：paged FA2 生成 smoke 因此失败；本地 MATE 桥只在
   安装包缺少 FA2 API 时接管，本镜像装的是完整 MUSA 构建，故走厂商实现。
8. **MATE 0.2.3 反向 LSE 形状缺陷**：`mha_interface.FlashAttnVarlenFunc.backward`
   的 `lse_varlen_to_padded` 以 `H, total_Q = lse_flat.shape` 解包 3 维 LSE 直接报错；
   禁用本包 mate 补丁（`TRAINING_MUSA_ADAPTOR_DISABLE=mate.attention.learnable-sink-gradient`）
   仍可复现，故记为厂商缺陷（`tests/test_transformers_local_flash_attention.py::test_real_mate_reduction_gradients`）。
9. 未执行：多 rank / DeepSpeed ZeRO 训练、checkpoint 新进程恢复、上游
   transformers 测试全量、`torch.compile`（按 AGENTS 第 9 节仍为 deferred）。

## 7 复现

```bash
cd /path/to/transformers            # v5.19.0 checkout
git rev-list -n1 v5.16.1 v5.17.0 v5.18.0 v5.19.0

cd /path/to/training-musa-adaptor
PYTHONPATH=/path/to/torchada/site-packages python -m pytest tests -q
```

逐补丁的版本/tag/SHA → 目标源码 → 契约变化 → 纳入/排除理由见本节表格与
[补丁台账](../PATCH_LEDGER.md)对应 ID 条目。
