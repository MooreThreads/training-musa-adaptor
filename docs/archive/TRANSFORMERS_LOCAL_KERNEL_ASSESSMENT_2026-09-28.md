# Transformers MUSA：本地 attention 替换与剩余工作项评估

> 后续范围更新：标准paged FA2 read/write-index及预热推理graph已单独验收，见[2026-10-09记录](TRANSFORMERS_MUSA_PAGED_FA2_2026-10-09.md)。下文保留当时的未接入状态；融合KV更新仍未接入。

本记录接续 [上一轮开发记录](TRANSFORMERS_ADAPTATION_ROUND_2026-09-28.md) 和 [适配指导](TRANSFORMERS_MUSA_ADAPTATION_GUIDE_2026-09-28.md)。本轮起点为适配器 `23efac7`；不修改 Transformers 测试、安装包或原始 sweep，不升级软件栈，不处理 torch.compile/inductor。**eager Triton/TileLang JIT 仍属于适配范围。**

## 1. 结论与已实现内容

**可以用当前环境的本地 MATE 接入普通 FA2 调用，但不能把这些包当作等价的完整 FA2 实现。** 安装名、Python 导出、真实 kernel 和训练契约必须分别核对。

本轮实现五个独立补丁，均沿用现有 AttrPatch、版本门控、ONLY/DISABLE 和撤销机制：

| ID | 实现 | 边界 |
| --- | --- | --- |
| `transformers.flash-attention.fa2-local-mate` | 在 `_lazy_imports` 提供 MATE dense/真正紧凑 packed 适配，复用 HF pad/unpad | 普通显式 `flash_attention_2`；fp16/bf16；等宽 Q/K/V，head dim 为 4/8/16/32/64/128；非零 dropout、sink、辅助概率输出、全空输入和 capture 明确拒绝；paged、FA3、自定义 Hub 请求保留原路径 |
| `transformers.vit-mae.masking.fp64-noise-sort` | 仅把显式 MUSA fp64 noise 搬至 CPU，委托原 random_masking | 不降低排序精度，不搬 feature，不改变隐式随机数生成；原代码负责把整数索引搬回 feature device；capture 拒绝 |
| `torch.checkpoint.musa-live-initialization` | checkpoint 局部设备视图从 `musa.is_initialized()` 读取实时状态 | 不修改 torch_musa 全局标志；CPU/CUDA/meta 原样返回；解决两种 checkpoint 模式漏存 MUSA RNG |
| `transformers.glm5-next.topk-mask.int64-indices` | 在模型 mask 构造边界提升 int32 索引至 int64，委托原函数 | 保留 sentinel、重复索引和 SDPA/eager mask 语义；不替换全局 scatter_add_ |
| `triton.sglang.next-power-of-two.constexpr` | 解包 SGLang helper 收到的 `tl.constexpr`，保留原 host 函数；修复已证实的 `triton` 别名 | 不替换编译器，不改 FLA 算法，不在 kernel 执行失败后重试；限定当前 SGLang/Triton/MUSA 组合 |

局部算子与训练验收、原始节点复测分别记录；完整统计见本文验收记录与相邻证据归档。逐 ID 状态以 [PATCH_LEDGER](../PATCH_LEDGER.md) 为准。

## 2. 当前环境的真实 attention 供应关系

运行栈：MTT S5000；torch 2.7.1、torch_musa `2.7.1+1569808`；Transformers 5.16.1 / `93c8b7b485963a10800c91f55304db6be211c2bd`；TransformerEngine `2.0.0+651a47b7`；MATE 0.2.6。发行元数据和实际文件 SHA256 保存在 `development/20260928-local-kernels/packages.json`。

| 用户提到的库 / 入口 | 本机实际情况 | 本轮检查 | 采用意见 |
| --- | --- | --- | --- |
| `flash-attn` 2.6.3 的包根 `flash_attn` | 根 `__init__.py` 被 `mate-flash-attention` 0.1.2 共用；缺少 `flash_attn_func`。其 varlen shim 又向 MATE 传入不被接受的 `return_attn_probs` | 20/20 在进入有效 kernel 前发生 TypeError | 不通过补一个导出名假装修复整个 FA2 |
| `flash_attn.flash_attn_interface` 旧 FA2 直接入口 | 老 Python 文件和 MUSA 扩展仍在；绕过包根可导入 | 20 项中 8 通过、12 失败；非方形 causal/decode、causal varlen、window、softcap 数值不符，小 head 被拒绝 | 不重新打开 `ops/attention.py` 中已关闭的 `flash_attn` 槽；本轮少量 GQA 通过也不能推翻此前跨进程反向不稳定证据 |
| `flash-attn-3` `0.2.6+musa` | `flash_attn_interface` → `flash_attn_3.interface` → MATE | dense、causal、GQA、decode、varlen、window、softcap、deterministic 参数等 20 项前后向参考通过 | 是可用的 MATE API 包装，不是独立于 MATE 的另一套 kernel；其签名没有 dropout，不能直接作为 FA2 函数交给 HF introspection |
| `mate-flash-attention` 0.1.2 | 提供 `flash_attn` 命名兼容层；实际执行库是独立发行包 **`mate` 0.2.6** | shim 与实际 MATE 参数不一致 | 将 shim 版本与 MATE kernel 版本分开记录 |
| `mate.flash_attn_varlen_func` | 同时接受 BSHD dense 和真正紧凑 THD + cu_seqlens；前向由其内部合法分派，反向走 TileLang | 20 项原始 API 检查通过；新桥接另有 22 项输出、梯度、重复反向检查 | 本轮普通 FA2 桥接采用此入口；不调用有问题的 `flash_attn` shim |
| `torch-kernels` 0.1.0，checkout `afc9fe027866a6fab5c7d3d8b18ae82dcd25e084` | editable 项目；评估显式把其项目根加入 import path，以免外层同名目录被当作 namespace。dense 为 BHSD，varlen 为紧凑 THD | 6 项：4 通过，2 个 dense causal 被明确拒绝；源码还限定 dense backward 序列整块对齐、Q/K 长度相同、head 相同 | 不能作通用 FA2。未来只可添加具备明确布局转换与 metadata 条件的独立候选，不伪装缺失的 scale/dropout/window/softcap/GQA/KV cache |

原始 API 矩阵使用相同量化后的输入在 CPU fp64 计算参考，同时比较 Q/K/V 梯度。fp16 使用 `atol=rtol=0.005`，bf16 使用 `0.04`；这是**新算子验收的标准**，没有放宽原始 Transformers 断言。窗口、softcap、底部右对齐 causal 的参考独立实现。每一项错误和完整栈均保留，失败不计为 skip。

### 2.1 为什么不直接把 FA2 改为 FA3

HF `_lazy_define_process_function` 按函数签名决定传哪些参数。直接传入没有 `dropout_p` 的 FA3/MATE 函数，会让非零 dropout 在进入 kernel 前消失。

桥接的 dense/varlen 函数**显式声明** `dropout_p`、`window_size`、`softcap`、`deterministic`、`s_aux` 等参数：可支持的原样传递；非零 dropout、sink 等在执行前报清晰错误。没有修改模型的 `_attn_implementation`，没有把 FA3 注册为 FA2，也没有修改 `flash_attn` 的全局导出。

其他约束：

- 只接管准确的 `implementation == "flash_attention_2"` 且 `attention_wrapper is None`。自定义 repository、显式 revision/trust、paged wrapper 不被截获。
- 已具有三种完整函数导出的本地 FA2 包继续走原始 loader；依赖损坏、ABI 错误原样暴露。
- 小 head 的 Q/K/V 补零到 64，显式保留原 `1/sqrt(d)` 或用户 scale，输出再切回原宽度。没有调用失败后换实现。
- cu_seqlens 只做 dtype/device/rank/batch 元数据校验，不每步扫描其值；正确的 offset 内容仍是调用者责任。
- HF position_ids 路径提供的 max length 有时是 scalar tensor；转 Python int 是 MATE launch 所需同步，同一个对象复用一次结果。没有复制训练 Q/K/V 到 CPU。
- `None` KV-cache 返回值如实表示桥接没有提供该功能。普通 HF generation 的 DynamicCache 与 FA 的 paged KV-cache kernel 是不同契约。
- MATE 支持本轮测试的空成员序列、Q 比 K 长时全屏蔽 causal 行；桥接当前拒绝 **total Q/K/V 全空**。不要把“成员为空”与“整个 batch 为空”混淆。

额外的 MATE cache 探针已通过 fp16/bf16 × dense/paged 四项检查：独立参考输出、cache 内容、数据指针和非连续物理页映射均一致。它证明本地存在可用于后续接入的 cache kernel；尚未验证 HF continuous batching 的调度、rotary、prefix sharing、页回收、取消和并发协议，因此本轮仍不注册 paged 桥接。

### 2.2 TransformerEngine 的三个入口

根据用户补充，检查了 [ops/attention.py](../../src/training_musa_adaptor/ops/attention.py)、MT-TE 安装源码与设备执行，不能仅从 TE 类名推断能力。

| TE 实现 | 实际路径 / 证据 | 能否补足当前工作项 |
| --- | --- | --- |
| `FlashAttention` / MT-TE `DotProductAttention` | vendor `attention.py` 强制 `use_flash_attention=True`；`flash_attn_varlen_func_variance` 调用 `aten._scaled_dot_product_attention_flash_musa`。这个函数没有把 cu_seqlens、scale、window、softcap、deterministic 等完整传给底层 | 仍是既有 muDNN Flash 的入口，不能因为换了 TE 包装就宣称支持 dropout、任意 packed 或所有 head dimension |
| `FusedAttention` | 类和 extension 符号存在；MUSA `nvte_get_fused_attn_backend` 源码将选择主体注释，返回 No_Backend。本轮 d64/d128 × dropout0/0.1 的四次公开查询均返回 `NVTE_No_Backend` | 当前不能提供额外融合内核，不把 NVIDIA/cuDNN 文档支持矩阵当作本机结果 |
| `UnfusedDotProductAttention` | BMM → softmax → dropout → BMM，是真正独立数学路径，支持独立 QK/V 宽度与 GQA；TE mask True 表示屏蔽；返回 `[B,S,H*Dv]` | 18 项中 15 通过；float32/fp16/bf16 的单 K token、decode、dropout、所测 NaN K/Inf V 前后向均通过。3 个 arbitrary 全屏蔽行检查失败：输出非零，最大差约 1.05。因此有望局部修复 Math SDPA，但还不是完整等价替代 |

`ops/attention.py` 中的约束继续成立：`te_unfused` 是参考路径，不改变显式 force 的实现；TE padded THD 有**物理 padding offsets**，不能套用 HF 紧凑 packed 的支持结论；不能据本轮 HF 验收直接扩大 Megatron CP/TP、packed 或 TE 的 MATE capability window。

后续若实现 TE → SDPA 适配，必须单独处理：True=允许 / True=屏蔽的翻转；SDPA 上左 causal 与 FA2 右下 causal；flattened output 恢复；bool 与 additive mask、全屏蔽行、非有限值和梯度；dropout RNG；当前设备与输入设备不同；GQA 梯度归并；避免把显式 Flash 请求转为 unfused。先局部适配已捕获的单 token Math 输入，不增加全局“失败后用 TE 重跑”。

## 3. 两个进一步定位出的底层兼容问题

### 3.1 checkpoint：公开初始化标志是旧的布尔快照

`torch_musa.__init__` 使用 `from .core._lazy_init import _initialized`；实际初始化改动的是后者模块变量。设备已经初始化后，公开 `torch.musa._initialized` 仍可能为 False，而 `torch.musa.is_initialized()` 返回 True。

PyTorch 两种 checkpoint 实现都用公开 `_initialized` 判断是否捕获设备 RNG。独立复现用普通加法 + dropout，无需 attention，也会出现重算 RNG 向前多走一步、梯度不同。它不是 MATE backward 的数值问题。

补丁只替换 `torch.utils.checkpoint._get_device_module` 对 **MUSA 本模块**的返回值，提供只在 checkpoint 内使用的属性转发视图。其 `_initialized` 属性查询 live API，其余函数仍是原函数。没有设置全局 `_initialized=True`，没有提前初始化设备，也保留原先“forward 内首次初始化设备”的检测。

验收包括：reentrant/nonreentrant；3 步 Adam 参数和 loss；CPU 与 MUSA RNG；`preserve_rng_state=False` 仍产生不同轨迹。FA2 桥接另以 fp32 参数、半精度 attention、外围 dropout 做训练对照。早期仅半精度参数配默认 Adam epsilon 的无效 smoke 和修复前 RNG 差异均留在日志中，不计为通过。

### 3.2 FLA/KDA：SGLang 覆盖了 Triton helper

在 FLA 导入后的真实进程中，`triton.next_power_of_2.__code__` 来自 `/home/sglang/python/sglang/srt/utils/common.py`，而不是 Triton 包内同名函数。SGLang 的实现为 `1 << (n-1).bit_length()`，并有明确的 `setattr(triton, "next_power_of_2", next_power_of_2)`。

普通 host `next_power_of_2(48)` 返回 64，但最小的 `@triton.jit` kernel 在 `K: tl.constexpr` 上复现与 GLM5 Next 相同的 bit_length 异常。候选只将 `tl.constexpr` 解包为其 `.value`，同一 JIT 返回 64。生产补丁绑定 SGLang helper，并用引擎现有身份检查修复 `triton` 别名；未知版本不启用，第三方后写对象撤销时保留。

这项结论修正了原先过于笼统的“FLA/Triton 版本不兼容”归类。第一次全组复测的76条均越过该编译错误，随后共同失败于 GLM5 Next `build_attention_mask_from_topk` 的 int32 `scatter_add_` index。第二项窄补丁只在该模型方法入口转 int64，保留原始算法；独立 sentinel、重复索引、全空行、三种dtype的SDPA/eager mask检查六项通过。完整模型第二次复测单列，不能把编译通过等同于 recurrent state、gate、beta 或梯度正确。

MATE 的 `chunk_kda` 也存在，但不直接作为此次替代：本机 API 限定 Q/K/V width=128，gate/beta 约定、默认 l2norm、可选返回结构与 FLA 不同；目前看到的是预分配输出的 fused 调用，不能据函数名假定具备 FLA 的 autograd、initial/final-state 梯度、CP 或全部 gate 选项。需要另一项独立 kernel 适配验收。

## 4. 对尚未关闭工作项的逐项 patch 指导

下列数量使用**本轮开始时**的剩余清单：1,651 个范围内节点，包括 307 个最新失败、6 个 skip、1,338 个上轮未复测。不是本轮末尾失败数。不能把同组样例通过推及整个家族。精确节点及其证据在归档中的 JSON/节点清单。

### 4.1 Attention 与数值

| 工作项（轮初数） | 已定位边界 | 后续 patch 与最低验收 |
| --- | --- | --- |
| FA header/loader 家族 191+16 | 部分普通模型是本地 FA2 缺失；还包含 paged、FA3 Hub 请求。两个家族不是单一根因 | 本轮桥接覆盖普通支持窗口。未覆盖的不同 QK/V 宽度，应直接对 MATE 做独立混合 head 输出/梯度验证，再扩门控；不能截断 V 或改 scale。paged 单独适配 page/block table、cache update、seq-used、rotary、只读/原地契约和取消请求，不复用无 cache 的五元组假装完成 |
| Bark 新暴露的 generation cache 错误 | `BarkSelfAttention.forward` 在 DynamicCache.update 前传入 BSHD，缓存按 BHSD 的倒数第二维拼接，prefill 后 decode 在 4 与 1 的维度冲突 | 在 Bark 的局部 cache 边界统一 BHSD 存储，调用 FA 前后再转换；不能修改所有 DynamicCache 的拼接维。验收 no-cache/full-prefill/逐 token decode、batch>1、跨 attention 实现缓存，以及两种 Bark 子模型原节点 |
| Math SDPA 91（含4 skip） | 最新仍有59条 muDNN Math 错误，另一些已经转成模型数值/确定性问题；不能沿用旧534条统一解释 | 用现有捕获的 BLIP 单 token 输入确定 metadata 窗口；TE unfused 已给出可用基础，但补齐全屏蔽/NaN/Inf/反向后才加入局部 wrapper。保持用户 backend、scale、dropout、dtype、非连续输入和子类路径；禁用补丁对照必须仍复现 |
| 显式 Flash 100；Inkling 转出的20 | 上轮小 head 补零只解决其特定窗口；当前强制 Flash 还有不同 shape/mask/混合维度等约束 | 先记录失败输入的 Q/K/V shape、stride、dtype、mask、scale 和 backend flags。若接入 MATE，必须仍满足 Flash 实现要求且把 SDPA 上左 causal 显式转换，不能直接复用 HF 右下 causal。dropout 非零当前融合库均不能凭已有证据接管 |
| numeric_nonfinite 39；finite_mismatch 9；Math 转出的数值节点 | 包括 Parakeet/Nemotron ASR、PE AudioVideo、Qwen4Exp、DeepSeek V3、LightGlue；不能统一认定为 SDPA | 在第一处分歧处保存输入和中间值，区分 eager 参考本身 NaN、mask 全空、TF32、norm/softmax、模型随机性和 cache。TE 全屏蔽行反例已证明替换库也可能改变语义。不能 nan_to_num、关闭 determinism 或提高上游 tolerance |
| DeepSeek fp32 TF32 | 上轮捕获输入启用 TF32 时误差约2.10e-4，关闭时约1.97e-8 | 这是诊断，不是全局改精度的授权。若契约要求 fp32 参考精度，应给局部 kernel 明确计算模式并量化代价；整模型误差、generation 和 checkpoint 仍单独验收 |

桥接返回的 kernel 异常原样抛出。新的不支持提示表示能力边界已识别，不计为通过。FA3 继续走原路径也不意味着其所有训练功能已验收。

### 4.2 ZeRO、初始化和分布式

| 工作项（轮初数） | 根因 / patch 位置 | 开发要求 |
| --- | --- | --- |
| rendezvous_port 292 | 原 sweep 并发共享29500，是运行器问题 | 使用本轮已有端口租约与显式单/多 rank 模式复测，不在生产 c10d 随机换端口。本轮 Afmoe 样例通过，FalconH1 转为 integer-log，其他290条不自动关闭 |
| zero_batch_config 122 + zero_partition 转出的47 | HF `_from_config` 在嵌套模型中将只含 stage 的配置送入 `deepspeed.zero.Init`，后者构造完整 `DeepSpeedConfig` 并校验训练 batch | 先区分已有 ZeRO init 与单纯 HfDeepSpeedConfig 状态。已有 init 时避免重复嵌套；确需 init-only 时提出只解析 partition/dtype/offload 配置的局部兼容，不修改全局 DeepSpeedConfig 的训练校验、不补默认 batch=1、不把输入 config 就地改写。仍须证明 engine.initialize 对非法训练配置继续拒绝 |
| Funnel 两条空分片索引 | 父模块初始化 `module.word_embeddings.weight[padding_idx]`；上轮只 gather direct parameters，父模块没有 direct weight | 给 Funnel 初始化边界显式 gather 这个子参数，所有 rank 同一列表与协议；委托原初始化、广播后重新分片。不要为一个父模块改成全模型递归 gather。验证 padding row、dtype、RNG、两 rank、恢复 |
| T5Gemma 两条 0**负幂 | 父 head 读取 `out_proj.weight.shape[0]`，该子 weight 已分片为空 | 同样在 T5Gemma head 边界 gather 明确的 out_proj 参数；保留分类/LM 分支、tie_word_embeddings 和 scale 原公式。不要把空 shape 替换成任意1或跳过初始化 |
| Longformer/Albert 等4条 resize bias | 第二次 resize gather 回来后，weight 词表为109/42，但 bias 分片仍对应旧99/32 | 审查 `_tie_weights`/`_tie_or_clone_weights` 对 bias `.data` 的修改及 DS `ds_shape/ds_tensor`、父模块 bias 别名。按新参数正确重建/重新分片并恢复所有 tied references；不能把复制长度裁为 min 来掩盖状态不同步。验收连续扩容→pad_to_multiple→缩小，bias 值、两 rank 与 checkpoint |
| needs_triage 中 SEWD/RWKV/VideoMT/Autoformer/Mamba2 等 ZeRO 初始化 | 旧分片 shape 造成维度、fan-in/fan-out 等错误；部分可能已由上一轮 gather 修复 | 用当前快照重跑后再选择窄 target。仍失败时列出实际读取的直接/子参数，明确 gather 所有权与同步顺序；不按每个 rank 的 numel 或本地 initialized 标志分支 |
| FSDP 字符串断言2及其他 device 名称断言 | 预期写死 `cuda:0`，实际为 `musa:0` | 不改 Tensor/Device.__str__ 欺骗测试。保留原始失败；单独用后端无关的训练、分片、collective、checkpoint 验收支持状态。若交上游测试修正，作为独立测试适配变更，不混入生产补丁来计绿 |

针对 stage-only 家族，当前源码已给出更小的优先方案：测试外层确实使用 `with deepspeed.zero.Init():`；DS 的 `partition_parameters.zero_init_context` 是进入/退出时增减的计数器，而 HF `_from_config` 只检查自己的 `_is_ds_init_called`。可在 `PreTrainedModel._from_config` 的 classmethod 边界检查 **MUSA + DS计数>0 + HF标志为False**，借助已有 `set_zero3_state()` 委托原调用，让子模型复用外层初始化上下文：

```python
# 候选伪代码；尚未作为本轮生产补丁交付。
if musa_stack and ds_partition.zero_init_context > 0 and not hf._is_ds_init_called:
    with hf.set_zero3_state():
        return original_from_config(...)
return original_from_config(...)
```

HF原标志已经为True时直接委托，避免其context manager退出时把外层状态错误重置为False。实现前须对照相邻HF/DS版本的真实计数器、descriptor与初始化调用；验证外层DS上下文、无外层上下文、异常退出、嵌套多模态构造和两rank参数初始化。无外层初始化且训练配置缺batch的情况仍应按原规则处理。这个路径不需要给配置补任何batch值。

ZeRO 修复的最终验收仍需：真实两 rank、初始化值和广播、至少一次 optimizer update、保存后新进程恢复、与连续训练对比参数/optimizer/RNG。单 rank 构造通过不代表这些协议通过。

### 4.3 模型级纯算子/常量兼容

| 工作项（轮初数） | 可以采用的局部方案 | 不可省略的约束 |
| --- | --- | --- |
| ViTMAE Sort 25 | **本轮已实现并25/25通过**。`ViTMAEEmbeddings.random_masking` 只把显式 double noise 转 CPU | 近邻 double 值不能先转 float；原始 noise 不修改、随机流不改变；mask、ids_restore、feature 梯度精确对照已通过 |
| deterministic histc 77 | `integrations.moe.grouped_mm_experts_forward` 已将 expert IDs 排序，可用整数 `searchsorted` 在 `[0,num_experts]` 边界计算 offsets/count；也可评估整数计数 kernel | 先实测 MUSA 确定性 searchsorted。保留负值/EP sentinel 不计入、空 expert、重复路由、权重梯度和所有 mask；局部替换消费者，不关闭全局 determinism，不无条件把一般 histc 改成 bincount。若复制函数片段，保留 gate/bias/transposed 和 sentinel 前后遮罩 |
| integer_log 13 + ZeRO 转出的4 | Bamba/FalconH1/Jamba/NemotronH/Zamba2 初始化的 `arange` 在 log 前给正确浮点 dtype；针对各自 `_init_weights` 的窄分支 | 原 CPU torch.log(integer) 按默认浮点 dtype 提升，不能硬改所有 torch.log；全局包装上轮已造成 DeBERTa TorchScript 导入冲突。含随机 dt 初始化的整个分支不能随意移 CPU 改 RNG |
| GLPN integer log（包含于13） | `SiLogLoss.forward` 在 target 为整数时按 PyTorch promotion 规则转换有效 target；pred 梯度保持原公式 | 与“无梯度初始化常量”不同；单测整数/浮点 target、有效 mask、零/负深度、autocast、pred 梯度，不能拿初始化补丁泛化 |
| IBERT Round 18 | `FixedPointMul.forward` 显式把乘法与移位过程提升 double，MUSA Round 不支持；可先实现该 no_grad 定点计算的 CPU double 参考路径，返回原设备 | 不降 fp32：大整数乘积可能丢有效位。原 backward 是 STE，必须保留 `ctx.z_scaling_factor` 的原设备和 identity 分支；不能把整个 ctx 留成 CPU。比较整数边界/舍入偶数/饱和、两个输入的 STE 梯度、量化模型训练；记录每步 D2H/H2D 代价，长期应提供整数 kernel |
| timm EVA meta.item 12 | EVA.__init__ 的 drop-path 日程 `linspace(...).item()` 是配置常量，应该在 CPU/Python 生成 | 保持模型 parameters/meta context。优先回移成独立日程 helper 并 AttrPatch；若当前版本没有 helper，评估严格限定该配置 factory 的局部拦截，不把整个 EVA 构造器置于 CPU、不改所有 torch.linspace |

### 4.4 剩余23条其他 kernel 失败

本轮对相应模型/家族代表节点逐一复测，原问题仍出现。下面是开发入口，不把尚未做的数值验收写成支持。

| 子类 | 具体下一步 |
| --- | --- |
| FLA/GDN 调用的 CPU pointer，8条 | 在 Qwen3Next/Qwen3.5/OlmoHybrid/Qwen4Exp 的真实 launch 边界记录所有 tensor 参数，特别是 offsets、cache state、index 与 offload 参数。只有按该 API 必须同设备的**小型元数据**才可在局部 wrapper 搬迁；不能把真正 CPU-offloaded 训练权重每步盲目 `.to(musa)`。不同模型的 recurrent state 和 gate 语义必须独立保留 |
| Zaya masked_fill，6条 | 捕获 bool mask 的广播、stride、value 与目标dtype；若 vendor 限制的是广播/非连续布局，局部将 mask 规范化后调用原操作。保留原地/别名与梯度，不用减小mask值回避异常。checkpoint 先使用本轮 RNG 修复重跑，再区分是否仍是 FillOp |
| OneFormer Exp，4条 | 先确认失败 tensor 是否 fp64、整数、非连续或溢出范围；仅常量/统计可考虑 CPU，不自动搬 loss 训练张量。若是缺少双精度训练算子，必须按 loss 梯度语义实现并核对参考；不能默默降精度 |
| SynthID logits softmax，3条 | 记录 dtype/shape/stride/inf mask，建立 CPU 精确参考；metadata 能确定的 contiguous/cast promotion 才包装。区分整数 logits 的提升与真实浮点 overflow，保持 watermark 选择和输出分布 |
| PatchTST BatchNorm backward，2条 | 捕获 batch/通道/时序布局、training/running_stats、epsilon、affine 与 retain_grad。必要时仅局部 norm 用基础公式实现，检查 running mean/variance 的更新和 unbiased correction、所有梯度；不能改 eval 或移除梯度检查 |

### 4.5 环境、构建与版本契约

| 工作项（轮初数） | 评估与开发要求 |
| --- | --- |
| timm fastvit_mci3 117 | timm1.0.16 缺的是模型架构。不能别名到另一个 FastViT 型号或虚构权重键。可维护精确架构的独立回移植及 pretrained 配置/键映射，或在单独环境变更中安装已验证构建；两者均需架构/权重/输出验收，本轮不升级包 |
| PNG/JPEG 131 | torchvision 构建缺 libPNG/libjpeg。首选修复构建；若做 Transformers 图像解码局部后备，必须对 decode_image 的 RGB/RGBA/灰度/16bit、EXIF orientation、dtype/CHW、批处理、错误行为逐项对照，不做全局 PIL 替换。只处理 CPU 编码字节不意味着天然等价 |
| FLA/KDA 76 | **本轮新增 SGLang constexpr 修复**；新的前后向结果单独记录。不得归入 compile/inductor 暂缓。MATE KDA 需要另一份状态/梯度契约，不能和 FlashAttention 混用 |
| DS fused_adam 18，另有 CPU-offload nvcc 错误 | 社区 DS0.19.7 的 CUDA builder 使用 mp_31 当作 NVIDIA3.1，或读取不存在的旧.so。需要独立的 MUSA builder/源转换和 ABI/cache 身份，完整支持 multi_tensor Adam/AdamW、bias correction、step、master weights 与 offload。不能伪造 CUDA arch、软链接 mcc 为 nvcc，或把要求 fused_adam 的节点换 torch Adam 计为通过 |
| DS fp16 capability18 | `CUDA_Accelerator.is_fp16_supported` 使用 NVIDIA major>=7 判断，MUSA3.1 被错误拒绝。可以在明确的 MUSA-only 栈替换这个能力查询，保留真正 CUDA/CPU 行为；随后真实 mixed precision loss scaling、overflow/skip step、optimizer/checkpoint 验收。能力查询放行不等于 fused optimizer 已支持 |
| DS warmup=0，5条 | DS0.19.7 构造器拒绝0；原正数路径还使用 max(2, n)。若兼容 HF 的0表示无warmup，需对 WarmupLR/WarmupDecayLR 的零分支给出明确数学曲线和 state_dict/resume 契约；不能把0改1或2后声称语义不变。正数输入完全委托原路径 |
| FP8 collection，1文件 | `testing_utils.get_device_properties()` 返回 CUDA标签却没有 NVIDIA major/minor，测试对None比较。应报告真实 MUSA设备类型和独立能力；不能假造SM89/SM90骗过能力筛选。修正收集只让测试能执行，不代表FP8/DeepGEMM可用 |
| GGUF collection，1文件 | `is_gguf_available` 将安装版本`N/A`送入 packaging.Version。先修包身份/元数据；若做能力探针必须对真实 GGUF API/格式版本建契约，不能把未知版本猜成足够新；相关CPU格式测试独立验证 |
| environment_other9 | 7个gated模型、1个W&B无凭证、1个URL timeout；不是MUSA算子patch。复用用户已有授权缓存/凭证，保留访问失败与超时证据，不改trust检查、超时断言或伪造返回 |

### 4.6 不再把 needs_triage 的164条当成一个工作项

按现有异常和调用场景拆分以下开发队列；逐节点映射由归档提供。只有重新捕获第一处差异后才能批准其生产补丁。

1. **加载/offload/device_map**：整模型落盘拒绝16、空max15、缺hf_device_map、meta-copy、缺lm_head键等。分别检查 tied参数/模块大小计算、device_map计划、dispatch时机和加载后状态。先固定输入配置做CPU与MUSA差分；不能删除dispatch安全校验或给model塞一个假的hf_device_map。
2. **ZeRO构造/形状**：SEWD、RWKV、VideoMT、Autoformer、Mamba2、Whisper、CSM。先复用当前独立端口和gather补丁复测；按父模块读取子参数的问题处理，Whisper缺channels与CSM bool-callable须另查构造包装签名。
3. **checkpoint**：SwitchTransformers的metadata mismatch3已在本轮修复后全部通过。其他重算差异仍应记录forward/recompute路径中路由tensor的shape、dtype、device与随机状态，不能关闭checkpoint的determinism_check。
4. **NVIDIA专用量化/DeepGEMM**：Float8_e8m0fnu、Float8_e4m3fn IndexPut、SM100、MXFP4/NVFP4白名单与警告断言。CPU schema/mock断言与真实kernel分开；不把MUSA宣称为Blackwell，不用dequantize来冒充量化kernel成功。
5. **其余模型数值/生成**：Gemma3n save-load/half overflow，LongT5 cache，Parakeet NaN，SeamlessM4T固定token/波形，Pix2Struct、LightGlue/SuperGlue、pipeline浮点/排名输出。首处分歧分层归因，区分随机、mask、精度与算法；不按最终文本差异直接更改采样器。
6. **RoPE设备5条**：longrope因子和动态reset后的inv_freq初始buffer device不一致。局部在创建/恢复buffer时保持目标device，保留`original_inv_freq`的数值/alias/cache语义；不把所有tensor工厂默认移至MUSA。
7. **attention能力/接口**：GQA fused配置4、FA4未安装、复合Sam3LiteText拒绝FA3、Mamba2缺cuda_kernels_forward2。按真实实现能力和模型支持声明处理；不能只改supports标志或提供不存在的kernel名称。
8. **测试/外部依赖/处理器API**：硬编码cuda设备名、CUDA量化假设、警告缓存/HEAD次数、torchcodec/phonemizer/quanto/sacrebleu缺失、Hub strict schema、视频THWC/TCHW、ASR输入raw键、tokenizer offset。分别归还给依赖构建、数据schema或测试环境；只有证实产品API行为错误才做对应局部patch。
9. **导出 NameError 等**：不因文件名含export一律归入compile暂缓。若具体节点确依赖不支持的torch.export/Inductor能力，给明确归类依据；普通Python的undefined device等应记录为上游/测试前置缺陷，不能伪造export成功。

还有3个原始无JUnit文件（granitemoehybrid、pipeline image_text_to_text、test_pipeline_mixin）。它们是覆盖缺口，不在1,651个逐节点剩余集合内。应先用带collection/phase事件的运行器重做收集、分组与超时回收；没有JUnit不等于0失败。

## 5. 源码门控和验收入口

源码审计见 [TRANSFORMERS_LOCAL_KERNEL_SOURCE_AUDIT_2026-09-28.json](TRANSFORMERS_LOCAL_KERNEL_SOURCE_AUDIT_2026-09-28.json)。

- HF `_lazy_imports`、kwargs introspection/处理器、普通/paged caller、pad/unpad：v5.15.1、v5.16.0、v5.16.1、v5.17.0。5.17新增自定义kernel入口检测；当前标准FA2调用形状一致。生产仍只启用设备已测5.16.1及MATE0.2.6、torch_musa2.7.1。
- ViTMAE random_masking及caller在上述四个tag逐函数内容一致；生产保持既有model_shapes的5.16.1/torch_musa2.7.1窄门控。
- GLM5 Next在v5.15.1/v5.16.0没有该模型；5.16.1与5.17.0的mask builder及forward caller内容一致。生产限定设备已测5.16.1。
- checkpoint对照官方torch2.6.0/2.7.1/2.8.0的helper、RNG get/set、两种重算调用者；生产限定torch/torch_musa2.7.1。vendor binary身份与官方tag不是同一件事，实际安装源码另记摘要。
- SGLang v0.5.5/v0.5.6.post2/v0.5.7的helper和覆盖语句一致；本机editable checkout `dff165e17615dcb60440e1dd063af859cb234ae8`，发行0.5.6.post2。生产pin该发行、Triton3.2.0和MUSA2.7.1，不宣称全部相邻组合已测。

从适配器仓库根目录执行独立硬件验收（选择空闲卡）：

```bash
MUSA_VISIBLE_DEVICES=7 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  python3 tests/transformers_local_flash_smoke.py
MUSA_VISIBLE_DEVICES=7 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  python3 tests/transformers_masking_smoke.py
MUSA_VISIBLE_DEVICES=7 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  python3 tests/torch_checkpoint_musa_smoke.py
```

使用相邻Transformers checkout时显式设置`PYTHONPATH=src:../transformers/src`。原始节点回归使用报告目录的`run_selected.py`，每次输出到新目录；普通、单rank ZeRO、真实分布式分别调度。查询 `tma.report()` 确认实际补丁状态，不把发行号门控命中当作已绑定证明。

后续开发顺序建议：先消化本轮复测的新根因和未覆盖shape → init-only ZeRO与明确子参数gather → 确定性整数计数/模型局部整数log → TE Math SDPA完整mask与非有限契约 → codec/FusedAdam构建及paged注意力。每项先独立源码审计、回归和设备验收，再扩大版本/shape窗口。

## 6. 代价和明确未覆盖范围

MATE/TileLang有首次JIT成本，日志中的冷启动时间不能当稳态吞吐。小head补零在d=4时将临时Q/K/V宽度扩大16倍，并有输出连续化成本。没有本轮模型吞吐基准，不声称训练提速。

ViTMAE explicit fp64 noise 每次需要D2H排序输入；这通常是测试/显式确定排序输入路径。隐式`noise=None`保持原设备随机生成，不新增CPU同步。checkpoint设备视图只查询初始化状态，不存训练tensor、不执行collective、不改变算法或dropout参数。

本轮不覆盖FA2 nonzero dropout、paged KV cache、CP/TP、多机attention、任意head/mixed维度、一般fp64训练算子或torch.compile/inductor。对于这些输入保留可诊断失败和独立开发项，不以自动切math、静默丢参数或skip来关闭。


## 7. 最终验收记录与下一轮输入

本轮新增复测 **308 个不同的原始失败节点**，最新结果为 **255 passed / 42 failed / 10 skipped / 1 timeout**。其中5个KDA训练节点的最后失败仍来自索引修复前的快照；它们没有在最终索引修复后执行到，清单以`post_fix_status`明确标注，不把旧scatter错误当成尚未修复的新根因。

| 验证批次 | 结果 | 解释 |
| --- | --- | --- |
| 普通 FA2 原节点177 | **156通过、11失败、10跳过** | 10个跳过均为上游发现该模型不返回past_key_values，没有增加skip/xfail；BERT的原FA2节点属于这个skip集合，不算功能通过 |
| ViTMAE排序25 | **25通过** | 原测试未改；另有近邻double排序、梯度、RNG与输入不变检查 |
| GLM5 Next / KDA76 | **70通过；6个训练/梯度节点未关闭** | 第一次76条转为index错误；修复index后，整组在首个训练节点的backward编译600s超时，无JUnit；独立重跑70个非训练节点全部通过。其余5条训练节点尚未执行到 |
| SwitchTransformers checkpoint3 | **3通过** | 是原始失败节点，非新建简化smoke |
| ZeRO代表7 | **1通过、6失败** | Afmoe端口家族样例通过；其余保留integer log、nested batch、子参数初始化、resize bias等实际错误 |
| 其他代表22 | **22失败（当时快照）** | 与后续ViTMAE、KDA节点有重叠，最终按最新节点结果去重，不能直接把各行相加 |
| 先前通过的BERT8 | **8通过** | 模型、训练、两种checkpoint及保存加载回归；独立于原失败节点统计 |
| 仓库完整pre-push | **964通过、13跳过** | ruff、black、isort、mypy全通过；13项为已有集成前提/graph版本条件，不计为通过 |

累计范围内关闭节点由1,498增至**1,753**，剩余清单由1,651降至**1,396**；其中1,036未复测，343为各自最后一次失败、16 skip、1明确timeout。仍是多个有源码快照的定点轮次合并，**不是同一最终快照的全量sweep**。477个compile/inductor节点继续暂缓，3个原无JUnit文件另列覆盖缺口。

FA2剩余11条的下一步已明确拆分：

- **4条能力窗口拒绝**：AXK1、DeepSeek V3、Kimi K2.5、LongcatFlash。先记录实际QK/V宽度；独立验证MATE mixed维度或补零到已验证宽度的数学等价性、原始scale和V输出宽度后，才扩大桥接窗口。
- **3条显式FA3 Hub依赖**：GraniteSWA、GraniteMoeSWA、GPT-OSS实际加载`kernels-community/vllm-flash-attn3`。普通FA2桥接没有截获；sink/window/paged等契约要单独验证后再接本地实现。
- **2条Bark cache布局**：Semantic/Coarse，见前文BHSD缓存边界方案。
- **1条NemotronH histc确定性**：已经进入模型计算，按整数expert计数方案处理。
- **1条Kosmos2.5数值差异**：cached continue与完整前向对照仍失败；保存这两路进入attention的Q/K/V、mask和cache位置，先用独立参考确定第一处分歧。单算子矩阵通过不能证明该模型已正确，不提高容差。

KDA反向的精确后续入口：`fla.ops.kda.chunk_bwd.chunk_kda_bwd_wy_dqkg_fused` → `chunk_kda_bwd_kernel_wy_dqkg_fused` → autotuner → `MUSABackend.make_mubin` → `mtgpu.translate_llvmir_to_mubin`。只读进程栈和pytest超时栈均保留。下一步在独立进程分别导出该输入/配置的IR和候选autotune配置，逐配置设置编译超时，定位导致长编译的BK/BV/warps/stages组合；有正确性与性能证据后再做MUSA专用候选集补丁或编译器修复。不能把整个反向替换为前向kernel、禁用梯度，或归入torch.compile暂缓。

证据入口：[本轮归档](../../../transformers-musa-report/development/20260928-local-kernels/ARTIFACTS.md)、[可复算统计](../../../transformers-musa-report/development/20260928-local-kernels/summary.json)、[逐节点剩余开发队列](../../../transformers-musa-report/development/20260928-local-kernels/remaining-work-items.jsonl)、[剩余nodeids](../../../transformers-musa-report/development/20260928-local-kernels/remaining.nodes)。

## 2026-09-29 续轮：MLA 混合 head-width 实验结论

对报告中 AXK1/DeepSeekV3 的剩余 FA2 节点，使用当前 MATE 0.2.6 在真实 MUSA 上独立测试了 `Q/K=192, V=128`：

- 非 causal、`fp16/bf16` 小输入可以完成前向和反向，但与 CPU 参考存在约 `6e-4` 前向、约 `1e-3` 梯度最大误差，尚未形成模型级接受窗口；
- **2026-10-08 更正**：此前 causal 且 `seq_q < seq_k` 的 decode 对照误差约为 `3`，不能作为 MATE 不支持的证据。该实验混用了 SDPA 上左 causal 与 FA2 右下 causal，后续手工 mask 的允许/屏蔽极性也未正确对齐；撤回据此给出的 kernel 不兼容结论。
- 当前仍不扩大 `transformers.flash-attention.fa2-local-mate` 的等宽窗口：缺少有效模型输入和一致参考的验收，不代表已证明 kernel 不支持。下一步先记录四个节点的实际 Q/K/V 宽度与 cache offset，再用 `key_index <= query_index + seq_k - seq_q` 的允许 mask、全屏蔽行处理和独立 CPU float64 参考比较输出及梯度。不能把 `(192,128)` 实验输入当成四个节点的真实输入，也不能从 Megatron 的已验证窗口直接推广。
