# ms-swift-adapted 后续性能 patch 实施指导（2026-10-29）

本文仅保留后续仍需开发或完成验收的性能 patch，定义其开发目标、实现边界和验收方法。
各项当前状态以[补丁台账](../PATCH_LEDGER.md)为准。来源是
`../ms-swift-adapted` 相邻 checkout（阅读原始改动时需要）中基于 ms-swift v4.0.2 的
MUSA 改动，所有性能数字都只是待复测的线索。实施 agent 必须重新核对当前运行栈、上游源码、设备和调用链。
本批当前遗留问题、旧版路径对照和恢复顺序见[遗留问题审计](MS_SWIFT_ADAPTED_REMAINING_ISSUES_2026-10-30.md)。

开发约束统一遵循仓库根目录 AGENTS.md：普通适配使用 AttrPatch / HookPatch，保持
原始签名和非 MUSA 行为，执行前做能力检查，kernel/compiler 错误不重试，单元桩不代替
真实 MUSA 前反向、梯度、参数更新、checkpoint 和多 rank 验收。

## 开发队列

按以下顺序推进：

1. Qwen3-VL/Qwen3.5 VisionPatchEmbed 的 Conv3d→GEMM；
2. Qwen vision grid_thw metadata shape cache；
3. Accelerate DDP gradient_as_bucket_view；
4. GDN selective torch.compile。

前两项先完成算子和视觉塔路径，随后完成 DDP 训练框架接入，最后再做 GDN compile，避免
把多个高风险运行时改动混在一次验证中。

## 1. VisionPatchEmbed：Conv3d 改成等价 GEMM

### 1.1 原始优化

Qwen3-VL/Qwen3.5 VisionPatchEmbed 的 Conv3d 输入被整理为每行一个完整 patch window，且
卷积满足：

~~~
kernel_size == stride
padding == 0
dilation == 1
groups == 1
~~~

因此每个 patch 是一次线性投影：

~~~python
x = input.reshape(-1, in_features)
y = F.linear(x, weight.reshape(out_channels, in_features), bias)
y = y.reshape(batch, out_channels, 1, 1, 1)
~~~

ms-swift-adapted 的基准曾记录 MUSA Conv3d weight-gradient 约 110 ms/micro-batch，
GEMM 约快 50x；这个数字必须在当前 Torch/MUSA、模型、视频 grid、warmup 和前反向同步
方式下重测。

### 1.2 目标与 patch ID

新增模块：

~~~
src/training_musa_adaptor/patches/transformers/qwen_vl_patch_embed.py
~~~

建议 ID：

~~~
transformers.qwen3-vl.vision.patch-embed.linear
transformers.qwen3-vl-moe.vision.patch-embed.linear
transformers.qwen3_5.vision.patch-embed.linear
transformers.qwen3_5-moe.vision.patch-embed.linear
~~~

目标必须按实际 Transformers 版本核对，绑定 Qwen*VisionPatchEmbed.forward。
`proj` 是实例属性，不能将 `Qwen*VisionPatchEmbed.proj.forward` 当成可解析的类级
AttrPatch 目标。保留原 forward 内的 `self.proj(...)` 调用，通过局部运算拦截将满足条件的
Conv3d 转为 GEMM，确保模块 hook 仍执行；不能替换整个 VisionModel 或复制上游模块。

### 1.3 工厂契约

工厂和 wrapper 必须：

- 捕获传入的原始 Conv3d.forward 或原始 proj，不能从公开属性重新查找入口；
- 仅接受 plain nn.Conv3d，逐项检查 stride/kernel/padding/dilation/groups；
- 检查输入 rank、window shape、device、dtype、layout 和最后一维可 reshape 条件；
- 非 MUSA、非 window、非 contiguous 或未知布局调用原入口；
- 保留 bias、参数别名、state dict、module hook、autograd 和非法调用拒绝行为；
- GEMM 执行异常原样传播，不能捕获后重跑 Conv3d；
- version gate 按 Transformers/Torch-MUSA 固定源码确定，源码结构变化时主动拒绝。

### 1.4 验收

- Conv3d/GEMM 对独立 FP64 reference 的前向值；
- BF16/FP16/FP32 输入梯度、weight 梯度、bias 梯度；
- contiguous/non-contiguous、单 patch、多 patch、temporal patch；
- wrong stride/padding/groups 走原入口；
- state dict round-trip、模块 hook 和重复 install/uninstall；
- Qwen3-VL、Qwen3-VL-MoE、Qwen3.5、Qwen3.5-MoE tiny ViT 真实 MUSA 前反向；
- 固定视频 grid、warmup、同步和重复次数的 Conv3d/GEMM 前反向基准。

## 2. Qwen vision grid_thw metadata shape cache

### 2.1 目标

VisionModel 每步从 grid_thw 重建 bilinear interpolation index/weight、rotary position
id/frequency table、cu_seqlens 和 max_seqlen。这些值只依赖 (t,h,w)、device、dtype
和模型的 spatial merge 配置，重复视频 shape 可以复用。

新增模块：

~~~
src/training_musa_adaptor/patches/transformers/qwen_vision_shape_cache.py
~~~

建议 ID：

~~~
transformers.qwen3-vl.vision.shape-cache
transformers.qwen3-vl-moe.vision.shape-cache
transformers.qwen3_5.vision.shape-cache
transformers.qwen3_5-moe.vision.shape-cache
~~~

四个 VisionModel patch 会与同模块的 `.vision.shape-cache.rotary` companion patch
和 `.vision.shape-cache.attention` companion patch 一起注册；前者缓存当前 shape entry
生成的 rotary frequency table，后者只消除 eager attention 的 capture-time `.tolist()`，
均不改变 standalone 调用。

### 2.2 实现边界

第一次进入 forward 时允许一次受控 host read：

~~~python
grid_shape = tuple(
    tuple(int(v) for v in row)
    for row in grid_thw.detach().cpu().tolist()
)
~~~

之后以有界 cache 复用 shape metadata。cache key 至少包含：

~~~
(ordered (t,h,w) sequence, device, dtype, spatial_merge_size, grid configuration)
~~~

必须遵守：

- cache 不保存输入、输出、参数或带 autograd history 的 tensor；
- 不缓存依赖训练参数的 pos_embed lookup 结果；
- cache 有界，eviction 行为确定；
- shape 变化、混合 image/video、device/dtype 变化不能误命中；
- capture/compile 之前完成 warmup，capture 内不创建新的 host metadata；
- 不以 cache 命中为由删除上游对非法 grid 的检查；
- 无法安全插入时先 patch 单个 helper，不复制整个 VisionModel.forward。

当前 HF 5.16.1 的四类 VisionModel 已通过 `kwargs` 接收 `interp_indices`、
`interp_weights`、`position_ids`、`cu_seqlens` 和 `max_seqlen`。优先围绕各模型的
forward 复用这些预计算入口，将一次 grid host read 形成的 metadata 注入本次调用；
不要修改 `transformers.vision_utils` 的公共 helper 而意外改变其他视觉模型。
显式传入部分预计算值时保留原调用的消费和校验行为。

还须验证与现有 vision RoPE 补丁的同目标组合：RoPE 工厂只接受已核实的 HF decorator
closure，若 shape-cache wrapper 先写入同一 forward，会导致 RoPE 主动拒绝。
因此需要明确安排该目标上的应用顺序，并分别验证两项单独启用、同时启用、撤销与第三方
后写；不能把组合时的拒绝误当成已加速。

capture 使用的常量必须存活到图销毁，不能仅由可能淘汰的 LRU 持有。当前实现使用
`transformers.qwen-vision.shape-cache.graph-enter` / `.graph-exit` 两个局部生命周期
补丁把实际使用的常量交给 MUSAGraph 持有；验证范围必须包含淘汰和 uninstall 后的 replay，
以及成对启用、异常退出。直接 capture_begin 路径需要明确的 owner 方案或由调用方通过
原生预计算 kwargs 持有常量，不能把一次预热后捕获成功当成生命周期已安全。

### 2.3 测试和基准

- (1,14,14)、(2,14,14)、混合 (1,14,14)+(2,28,28)；
- 四个 Qwen vision dense/MoE 入口；
- cache hit/miss/eviction/device-dtype isolation；
- cache disabled 对照；
- 前向和所有视觉参数梯度；
- shape 改变后的 metadata 正确性；
- graph capture 前 warmup 和 capture 内不发生 host metadata allocation；
- 固定 shape 下减少 host work 的 microbenchmark，不能只测 kernel time。

## 3. DDP gradient_as_bucket_view

### 3.1 目标

通过 accelerate.DistributedDataParallelKwargs.to_kwargs() 传递：

~~~python
gradient_as_bucket_view=True
~~~

减少 DDP bucket 与 parameter gradient 的重复存储，目标是降低 full-parameter 多卡训练的
峰值显存。

建议 ID：

~~~
accelerate.ddp.gradient-as-bucket-view.musa
~~~

### 3.2 实现要求

仅在以下前提同时满足时生效：

- 当前参数/模型设备为 MUSA；
- Accelerate 版本和 DistributedDataParallelKwargs/DDP 构造签名已核对；
- 当前 ms-swift 调用链确实使用该 kwargs handler；
- 用户未显式设置冲突值；
- ordinary DDP/full-parameter 路径而非另一个 optimizer/distributed wrapper。

源码核查后的实现边界为 HF `Trainer._build_accelerator_args` 内唯一的 handler 构造调用：
在 `ddp_kwargs` 尚未包含 `gradient_as_bucket_view` 时，才为已在 MUSA 上的普通 full-parameter
DDP 补充 True。这样能区分显式 False，无需修改全局 to_kwargs 或 dataclass 默认值。
保持原方法其余控制流，直接使用 Accelerate、自定义 handler、冻结参数/LoRA、非 DDP、
DeepSpeed/FSDP/TP 都保留原行为。验证应通过真实 Accelerator.prepare_model 消费该 handler。

### 3.3 验收

- DDP 2/8 rank，full SFT、LoRA、gradient accumulation；
- no_sync、gradient checkpointing、optimizer step；
- 新进程 checkpoint save/load/resume；
- grad tensor、bucket tensor 和 optimizer 使用关系；
- 禁用/启用峰值显存和 iteration time；
- CPU/CUDA/非 DDP/显式 false 路径。

## 4. GDN selective torch.compile

### 4.1 目标与非目标

编译三个独立 region：

1. Q/K/V/Z/Beta/Alpha reshape、L2 norm、GQA head expansion；
2. g 和 beta pointwise 计算；
3. GDN 输出 gated RMSNorm。

2026-10-30 实测补充：HF 当前 Q/K L2 已在原 kernel 内执行，不能重复归一化。
三个语义区域可将相邻的 QKV 整理与 g/beta 放在同一次编译调用中，减少 Python 调度；
GDN 主 FLA/TileLang kernel 仍在编译边界外。mcore 当前开发实现将 Q/K 合并为一次
原生逐行 L2 调用，并通过内部 operator 边界保留 L2/softplus 前反向，再将其余
QKV/GQA/g/beta 整理合并为一次 fullgraph 调用；不能重新用数学近似替换这些原生边界。
这些 operator 首次相关调用时注册，按进程保留以服务编译缓存；后续修改须继续验证
Meta 契约、部分注册清理、第三方所有权及重复 install/uninstall。
初版及合并版本在 tiny HF GDN 上均出现性能回退。mcore 真实 Qwen3.5 长序列 warm
基准已显示稳定的局部收益，因此 mcore patch 已加入默认 `mcore_bridge` 套件，但仅在
CP=1、PP=1、EP=1 等 preflight 命中时应用；HF patch 仍不加入默认注册，继续性能与
mcore 路径验收，见
[GDN compile 记录](QWEN35_GDN_COMPILE_2026-10-30.md)。

chunk_gated_delta_rule 的 FLA/TileLang custom op 必须留在 compile graph 外。不能把整个
GDN forward 交给 Dynamo，以免把 Inductor graph cache、TileLang shape cache、custom
autograd、packed layout 和 EP 调用耦合。

初版只支持：

~~~
MUSA eager training、dense layout、cache_params=None、无 packed/THD/padding-free、
固定 audited dtype/shape、无 recurrent state decode
~~~

mcore-bridge 当前开发实现临时要求 `pipeline_model_parallel_size == 1` 和
`expert_model_parallel_size == 1`，PP/EP 委派上游。这是尚未解决的数值验收限制，
不是缩减本项开发目标；拒绝路径通过不能代替下述八卡实际 compile 验收，需解决
原生/编译状态差异并验证 helper 确实命中后再关闭该项。

不支持 inference/cache decode、dynamic sequence、CUDA/CPU、全模型 compile 或 graph capture。

### 4.2 文件、target 和 patch ID

新增：

~~~
src/training_musa_adaptor/ops/qwen35_gdn_compile.py
src/training_musa_adaptor/patches/transformers/qwen35_gdn_compile.py
src/training_musa_adaptor/patches/mcore_bridge/qwen35_gdn_compile.py
tests/test_qwen35_gdn_compile.py
tests/qwen35_gdn_compile_smoke.py
docs/archive/QWEN35_GDN_COMPILE_<date>.md
~~~

建议 ID：

~~~
transformers.qwen35.gdn.compile-helpers
transformers.qwen35-moe.gdn.compile-helpers
mcore_bridge.qwen35.gdn.compile-helpers
~~~

实际 target 必须从运行中的源码确定。若调用点是
mcore_bridge.model.modules.gated_delta_net:GatedDeltaNet.forward，与
mcore_bridge.model.mm_gpts.qwen3_5:Qwen3_5MoeGatedDeltaNet.forward 分成不同变体。

### 4.3 公共 helper

ops/qwen35_gdn_compile.py 只表达三块真实共享语义：

~~~python
prepare_qkv_for_gdn(...)
compute_g_and_beta(...)
apply_gated_rmsnorm(...)
~~~

每个 helper 都需独立 eager reference，并固定：

- [B,T,H,D] layout；
- num_v_heads // num_k_heads GQA expansion；
- L2 norm epsilon/累加 dtype/输出 dtype；
- A_log.float().exp() 和 F.softplus(a.float()+dt_bias) 精度；
- gated RMSNorm 的 weight、epsilon、SiLU gate、output cast。

模块顶层只使用标准库和轻量本包定义；torch/compiler 在 factory 安全边界导入。

### 4.4 compile callable 和错误策略

不要全局替换 torch.compile。factory 中：

1. 检查发行元数据、MUSA device、真实 torch.compile callable identity；
2. 如果运行栈通过安全边界保存了 real compile callable，使用该 callable；否则拒绝 apply；
3. architecture dimensions/epsilon 作为编译闭包常量，不作为动态 graph 输入；
4. compile 初始化失败在 apply 阶段暴露或明确 skipped；
5. 运行时 compiler/kernel 异常原样传播，不 catch 后 eager 重跑。

不要引入新的 SWIFT_GDN_COMPILE_* per-patch 配置旋钮，也不要复制 fallback/retry 策略。
开发模块尚未注册时，由定向测试显式应用；完成硬件验收与注册后，使用标准 patch
ONLY/DISABLE 选择。

### 4.5 helper 插入方式

#### 首选：已有 upstream helper seam

核对目标版本是否已有 _prepare_input_for_gated_delta_rule、_compute_g_and_beta 或独立
norm helper；若存在，分别对这些方法做 AttrPatch，保持原始签名。

#### 当前 monolithic forward：结构化 AST rewrite

参考 vision_rope.py 的结构化重写方式，不复制整个 forward：

~~~text
query/key/value split + reshape + GQA
    → _tma_prepare_qkv(...)

beta = b.sigmoid()
g = -A_log.float().exp() * softplus(...)
    → _tma_compute_g_beta(...)

core_attn_out = self.norm(core_attn_out, z)
    → _tma_apply_gated_norm(...)
~~~

要求：

- 保留 force_accelerate_hooks 等 decorator closure；
- version gate 控制主要范围，结构 probe 验证唯一 anchor；
- helper 通过 closure 注入，不写 upstream module globals；
- 只对 dense training branch 进入 compile helper；
- cache/decode/packed 分支保留 original；
- 重建后检查实际签名、decorator chain、__wrapped__ 和第三方所有权；
- anchor 数量不为 1 时 factory 返回 None。

如果 AST 替换必须复制主要 forward 逻辑，停止并拆成独立版本；不要提交整份 upstream class。

### 4.6 支持 preflight

执行前完成：

~~~text
device.type == musa
self.training and torch.is_grad_enabled()
cache_params is None
packed_seq_params is None / qkv_format != thd
padding_free == false
cu_seqlens is None
q/k/v/beta dtype == audited bf16
g/A_log/dt_bias precision == audited contract
head dimensions and GQA ratio pass helper contract
torch.compile callable/backend metadata available
~~~

未知条件保留 original 或返回 skipped。不得用运行中 .item()、.cpu() 或设备同步判断
支持；已有 metadata 足够时只读 metadata。

### 4.7 测试矩阵

#### helper 数值

- BF16/FP32 forward 对独立 FP64/eager reference；
- mixed K/V head GQA；
- sequence 64、128、非整 chunk；
- q/k normalization、g/beta、gated norm 输入/weight gradients；
- 相同 shape 不同 values 的重复调用；
- shape change 的 specialization 有界且不持有训练 tensor。

#### patch contract

- Transformers dense/MoE 和 MCore-Bridge target 独立应用/拒绝；
- CPU/CUDA/cache/decode/packed/padding-free 回原入口；
- compiler 缺失或 provider unknown 返回 None；
- original exception 和 compile exception 都不被静默吞掉；
- 实际 signature/decorator metadata、重复 install、uninstall、第三方后写检查。

#### 真实设备

- Qwen3.5 dense/MoE tiny BF16 1–2 step；
- compile disabled/enabled 前反向、参数更新、gradient accumulation；
- checkpoint recomputation 和新进程 resume；
- cold/warm compile 分开测量；
- packed/THD 负路径；
- 8 rank PP/EP GDN 运行，确认不重新触发 TileLang/EP MCCL 等待；
- 不把单步通过推广成长期收敛、graph capture 或未来版本支持。

### 4.8 性能记录

分别记录：

- 每个 helper 首次 compile 时间；
- warm forward/backward 时间；
- 含 compile/data 的完整 iteration 时间；
- 峰值显存、compiler cache、specialization count；
- compile 命中/未命中；
- GDN TileLang JIT 时间和 EP 通信重叠；
- 同栈、同数据、同 batch、同 precision、同 recompute、同 TP/PP/EP 的 enabled/disabled 对照。

## 5. 实施顺序和交付模板

实施顺序：

1. 完成 Transformers VisionPatchEmbed GEMM；
2. 完成 Transformers vision shape cache；
3. 完成 DDP bucket view；
4. mcore GDN compile 在真实长序列收益已确认后默认注册，覆盖当前已验证的 dense/MoE
   CP=1/PP=1/EP=1 training scope；继续完成 PP/EP 数值和 HF 性能验收，满足各自证据后
   再扩大范围。

每个 agent 交付：

~~~text
Patch ID 与实际 target：
上游版本/tag/SHA 与调用方源码：
适用 device/dtype/shape/layout：
保留的 forward/backward/RNG/cache/optimizer 契约：
拒绝路径和原因：
单元/签名/门控/撤销测试：
真实 MUSA 前反向、梯度和参数更新：
cold/warm JIT 或 provider warmup：
多 rank / PP / TP / EP / checkpoint resume：
前后性能（compile、forward、backward、iteration、显存）：
未验收范围和原因：
~~~

“import 成功”“进程未崩溃”“单次前向通过”不能替代梯度、参数更新、恢复和多 rank 验收。
