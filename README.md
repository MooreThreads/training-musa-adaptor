# training-musa-adaptor

[English](README.en.md) · [贡献指南](CONTRIBUTING.md) · [Agent 开发规范](AGENTS.md) · [支持与验收台账](docs/PATCH_LEDGER.md)

`training-musa-adaptor` 为摩尔线程 MUSA 训练环境提供运行时适配与算子选择。
目标是在**经过验证的软件栈和训练场景内**，让 transformers、deepspeed、megatron 及其上层训练框架
沿用原始源码、入口和训练配置，在 MUSA 上正确运行，并使用适用的计算实现。

本库通过 PyTorch 的自动加载入口注册补丁，在相关框架模块加载时生效。该自动通道**默认关闭**：
安装后不会改变任何进程，需在启动前设置 `TRAINING_MUSA_ADAPTOR_AUTOLOAD=1`，
或在训练入口显式调用 `training_musa_adaptor.install()`。
补丁集中维护在本库，不需要把修改散落到上游源码或 `site-packages` 中。
本库不提供 MUSA 驱动、完整训练框架或模型训练配置，也不自动安装、升级厂商计算栈。

当前处于 **pre-alpha**。补丁实现、版本门控命中、单元测试通过和完整训练验证是不同状态；
实际支持范围以[逐 ID 台账](docs/PATCH_LEDGER.md)为准。

2026-09-28 的 Transformers eager 增量适配包含位置常量、SDPA mask/维度、ZeRO 初始化、DTensor/backend 与模型局部 shape 修复；范围、验证及剩余缺口见 [开发记录](docs/TRANSFORMERS_ADAPTATION_ROUND_2026-09-28.md)。当前 torch_musa 2.7.1 的 torch.compile/inductor 不在支持目标内。

同日续轮提供有明确输入边界的本地 MATE → 普通 FA2 桥接、ViTMAE fp64 noise 排序、checkpoint MUSA RNG、SGLang/Triton constexpr 与 GLM5 Next 索引修复。包含 TransformerEngine 实测和剩余各项 patch 方案的[评估文档](docs/TRANSFORMERS_LOCAL_KERNEL_ASSESSMENT_2026-09-28.md)区分普通 attention、paged cache、dropout 和各库实际能力；本地桥接不提供缺失的 Hub 构建。

FA2 本地桥接已补充 12/48 维 head：独立算子及训练重算验证通过，AXK1/Longcat 原失败节点通过；DeepSeek/Kimi 的续写 logits 差异已由[局部 router topk 修复](docs/TRANSFORMERS_MUSA_ROUTER_TOPK_2026-10-08.md)解决并通过三个固定种子复验。详见[本轮验证与后续计划](docs/TRANSFORMERS_MUSA_FA2_WIDTHS_2026-10-08.md)。

Kimi 半精度视觉位置插值的[加权 bag 修复](docs/TRANSFORMERS_MUSA_KIMI_POSITION_2026-10-08.md)也已通过原 static-cache 节点及独立前后向验证；文档包含展开张量的显存成本。

EOMT 的[FP32 加性 mask 适配](docs/TRANSFORMERS_MUSA_EOMT_MASK_2026-10-08.md)已关闭 16 个原始 SDPA 失败；只在允许 Math 时提升 Q/K/V，显式 Flash-only 请求保持原路径。

SDPA 的[广播 mask/stride 修复](docs/TRANSFORMERS_MUSA_SDPA_BROADCAST_2026-10-08.md)已使 BLIP-2、Pix2Struct、T5 家族等 50 个历史失败中的 47 个通过；其余 3 个缓存生成问题已由[采样 RNG 修复](docs/TRANSFORMERS_MUSA_SAMPLING_RNG_2026-10-08.md)关闭，最终 50 个节点全部通过。该修复也补齐 FP64 公共采样 API，保留设备 RNG，说明了首次加载和主机选择的边界。

续轮的[SDPA 布局与奇数 head 修复](docs/TRANSFORMERS_MUSA_SDPA_LAYOUT_2026-10-09.md)已使剩余 115 个 MuDNN SDPA 历史失败全部通过；其中 96 个由本轮新增补丁关闭。强制 Flash-only 请求保持原路径。

[SDPA 全屏蔽行修复](docs/TRANSFORMERS_MUSA_EMPTY_MASK_ROWS_2026-10-09.md)使 Parakeet/Nemotron ASR 的 36 个原始失败通过，181 个相关回归通过；共享设备竞争下的性能验收仍待完成。

[加载规划空集合修复](docs/TRANSFORMERS_MUSA_EMPTY_NO_SPLIT_2026-10-09.md)使 DepthPro、SAM/SAM-HQ 的 12 个 CPU/disk offload 原始失败通过，保留真实不可拆分约束和内存预算。

[Half 常量初始化修复](docs/TRANSFORMERS_MUSA_HALF_CONSTANT_BUFFERS_2026-10-09.md)使 Gemma3n/Reformer 的3个原始dtype加载失败通过，保留FP32初始化后转Half的常量语义及已加载buffer保护。

[FA2/MATE reduction梯度修复](docs/TRANSFORMERS_MUSA_MATE_REDUCTION_2026-10-09.md)支持既有宽度的广播梯度反向；未扩大256维或强制Efficient后端支持范围。

[Timm offload执行设备修复](docs/TRANSFORMERS_MUSA_TIMM_OFFLOAD_2026-10-09.md)关闭 PE AudioVideo 的3个meta输入拷贝失败，保留原权重offload与预算。

[Bark FA2缓存布局修复](docs/TRANSFORMERS_MUSA_BARK_CACHE_2026-10-09.md)关闭Semantic/Coarse两个续写失败，保留标准缓存存储、长度与梯度。

[磁盘 tied-weight索引修复](docs/TRANSFORMERS_MUSA_TIED_DISK_INDEX_2026-10-09.md)关闭GLM4V-MoE的bin offload失败，别名复用真实canonical文件，不复制权重或改变预算。

[Paged FA2接入](docs/TRANSFORMERS_MUSA_PAGED_FA2_2026-10-09.md)支持标准read/write-index缓存路径和已预热的推理graph（head64/128），两个原始CB用例、动态offset重放及实际前缀共享生成对照通过；不提供融合KV更新。

[Moshi eager掩码修复](docs/TRANSFORMERS_MUSA_MOSHI_MASK_2026-10-09.md)关闭packed输入的原始数值失败，并通过独立完整模型梯度、序列隔离及缓存续写验证；Gemma4的后续修复见下文。

[Gemma4 PLE标量修复](docs/TRANSFORMERS_MUSA_GEMMA4_REPRO_2026-10-09.md)保留系数的FP32中间精度及BF16输出，原始packed节点和冻结反例通过，未改专家路由或容差。

[DiffusionGemma RoPE修复](docs/TRANSFORMERS_MUSA_DIFFUSION_ROPE_2026-10-09.md)统一线性频率常量并保证FP32外积精度，原始缩放用例和27项相关回归通过；五个上游参考设备问题仍保留。
[FX设备常量修复](docs/TRANSFORMERS_MUSA_FX_DEVICE_2026-10-09.md)使两个原始缓存导出节点通过；多次导出节点仍缺少有界动态提示API支持。
[关键点匹配修复](docs/TRANSFORMERS_MUSA_KEYPOINT_MAX_2026-10-09.md)修复单批次分数切片的MUSA max布局错误；LightGlue/SuperGlue原始批量等价用例通过，并验证值、索引和梯度。
[FP8 padding修复](docs/TRANSFORMERS_MUSA_FP8_PADDING_2026-10-09.md)通过字节视图保留量化payload，修复原始DeepGEMM路由用例；不代表其CUDA kernel已支持MUSA。
[检测模型ZeRO初始化修复](docs/TRANSFORMERS_MUSA_ZERO_DETECTORS_2026-10-09.md)覆盖BN冻结转换及特殊子参数初始化；四个原始节点和两rank参数/前向检查通过，完整训练恢复仍未验收。
[BLT ZeRO初始化修复](docs/TRANSFORMERS_MUSA_ZERO_BLT_2026-10-09.md)使两个原始resize节点通过；两rank参数与CPU/MUSA RNG均与原初始化器逐位一致。
[T5Gemma2/Whisper/Siglip2 ZeRO修复](docs/TRANSFORMERS_MUSA_ZERO_SHAPE_CHILDREN_2026-10-09.md)恢复父初始化器需要的子参数形状；五个原始节点与两rank值/RNG验证通过。
[音频ZeRO初始化修复](docs/TRANSFORMERS_MUSA_ZERO_AUDIO_2026-10-09.md)覆盖参数化卷积及明确的子投影；四个原始节点、两rank有效权重/梯度/RNG检查通过。
[Mamba ZeRO初始化修复](docs/TRANSFORMERS_MUSA_ZERO_MAMBA_2026-10-09.md)覆盖状态与父投影的两个入口；两个原始节点、两rank公式/RNG/参数标志验证通过。
[OmDetTurbo ZeRO修复](docs/TRANSFORMERS_MUSA_ZERO_OMDET_2026-10-09.md)恢复父初始化器所需子参数形状，原始节点及两rank参数/RNG验收通过。
[GroundingDino/MMGroundingDino ZeRO修复](docs/TRANSFORMERS_MUSA_ZERO_GROUNDING_2026-10-09.md)覆盖父初始化器的有限子参数；两个原始节点、两rank值/RNG及条件分支检查通过。
[MaskFormer ZeRO修复](docs/TRANSFORMERS_MUSA_ZERO_MASKFORMER_2026-10-09.md)分别覆盖两个父初始化入口；原始节点、两rank参数/buffer/RNG验证通过。
[DiffusionGemma ZeRO resize修复](docs/TRANSFORMERS_MUSA_DIFFUSION_RESIZE_2026-10-09.md)防止扩容后绑定回旧词表；原始节点及两rank扩缩容、冻结参数、RNG和权重绑定恢复验证通过。
[端口批次与DETR-family修复](docs/TRANSFORMERS_MUSA_ZERO_LAUNCHER_DETR_2026-10-09.md)复测297个历史节点，目前286通过、11个初始化问题仍开放；三个DETR变体新增局部ZeRO修复。
[ChineseCLIP ZeRO修复](docs/TRANSFORMERS_MUSA_ZERO_CHINESE_CLIP_2026-10-09.md)修复父初始化器访问空子embedding的问题；两个原始节点和两rank参数/buffer/RNG验证通过。
[UniSpeech/WavLM ZeRO修复](docs/TRANSFORMERS_MUSA_ZERO_UNISPEECH_WAVLM_2026-10-09.md)使两个原始节点通过，并扩展两rank值/梯度/RNG回归至五个音频模型。
[FalconMamba ZeRO修复](docs/TRANSFORMERS_MUSA_ZERO_FALCON_MAMBA_2026-10-09.md)使两个原始节点通过，保留其专有norm buffer与原初始化/RNG。
[TableTransformer ZeRO修复](docs/TRANSFORMERS_MUSA_ZERO_TABLE_2026-10-09.md)覆盖BN冻结及可选learned position；原始节点和两rank值/RNG验证通过。
[RTDetrV2 ZeRO修复](docs/TRANSFORMERS_MUSA_ZERO_RTDETRV2_2026-10-09.md)覆盖BN与父初始化，原始节点及五模型两rank采样/参数验证通过。
[LwDetr ZeRO修复](docs/TRANSFORMERS_MUSA_ZERO_LWDETR_2026-10-09.md)恢复父初始化所需子参数，原始节点及两rank采样/head/RNG验证通过。
[Mask2Former ZeRO修复](docs/TRANSFORMERS_MUSA_ZERO_MASK2FORMER_2026-10-09.md)恢复网格/子投影初始化与逻辑rank选择；原始节点和两rank值/RNG验证通过。
[OneFormer ZeRO修复](docs/TRANSFORMERS_MUSA_ZERO_ONEFORMER_2026-10-09.md)覆盖父初始化及空分片deepcopy；原始节点、两rank值/RNG和克隆独立性验证通过。

SynthID 的[FP64 算子适配](docs/TRANSFORMERS_MUSA_DOUBLE_OPS_2026-10-09.md)已关闭三个统计失败，整份 logits processor 文件46项通过；保持 double 精度及 MUSA 设备，主机复制成本和 API 边界有明确记录。

Qwen4 的[预算内 offload 后备分配](docs/TRANSFORMERS_MUSA_OFFLOAD_FALLBACK_2026-10-09.md)已通过三个原始 CPU/disk 节点，保留显式 sequential 策略；同轮修复了 FP64 算子包装器的 TorchScript 导入回归。


下一轮优先级与逐项 patch 规划见 [2026-09-29 计划](docs/TRANSFORMERS_NEXT_ROUND_PLAN_2026-09-29.md)。

随后完成外层 ZeRO 复用、Funnel/T5Gemma 子参数初始化、SSM/GLPN 整数提升和确定性 MoE 计数；[本轮开发与验证记录](docs/TRANSFORMERS_MODEL_ZERO_ROUND_2026-09-28.md)列出版本边界、真实两 rank 训练恢复和剩余节点。

## 能做什么

| 功能 | 用途与边界 |
|---|---|
| 设备接口适配 | 在框架导入边界接入 torchada，并补偿已知设备接口差异 |
| 局部框架兼容 | 针对 norm、RoPE、MoE、GEMM、训练初始化等具体调用点安装小型补丁 |
| Attention 实现选择 | 通过配置选择 MuDNN、mate、TE unfused 等已接入路径；按输入能力决定是否可用 |
| GDN 接入 | 为 Megatron 和 mcore-bridge 的独立调用点复用 GDN 分发逻辑 |
| 训练系统适配 | 包含 checkpoint、控制通信、offload 等局部适配；各场景单独验收 |
| 诊断与开关 | 按 patch ID 启停，查看有效配置、应用状态、跳过或失败原因 |

单个补丁通常就是目标路径、替换函数和维护说明；需要新增适配时，见
[CONTRIBUTING.md](CONTRIBUTING.md)。

## 快速上手

### 1. 准备环境并安装

需要 Python **3.10+**，以及已安装并相互匹配的 MUSA 驱动、`torch`、`torch_musa`、
`torchada` 和目标训练框架。TE、mate、torch-kernels 等由所选功能决定，不要求全部安装。
确认各 worker 使用相同的软件环境和适配配置。

以下在本仓库根目录执行，使用训练任务所用的 Python：

```bash
# --no-deps 使用已有环境，不让安装命令解析或替换依赖。
# 请预先准备 pyproject.toml 声明的 packaging，以及 Python 3.10 所需的 tomli。
python3 -m pip install --no-deps .

python3 -m training_musa_adaptor list
python3 -m training_musa_adaptor config
```

开发时将安装命令换成 `python3 -m pip install --no-deps -e .`。
只设置 `PYTHONPATH` 不能替代安装：自动加载依赖安装后的 `torch.backends` entry point。
不要在同一进程同时激活改写相同目标的其他适配引擎。

### 2. 做一次小规模检查

已安装 transformers 的 MUSA 环境可以执行下面的例子。它只构造一个 RMSNorm，
不下载模型，也不需要 Megatron；用于确认自动激活和一次前向/反向，而非完整训练验收。
请在新进程中执行，并先打开自动通道：

```bash
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=1
```

```python
import torch
import torch_musa
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRMSNorm

import training_musa_adaptor as tma

assert torch.musa.is_available(), "请先确认 MUSA 环境和设备可见性"
patch_id = "transformers.qwen3-vl.text-rms-norm.fused-torch"
assert tma.is_applied(patch_id), tma.report()

norm = Qwen3VLTextRMSNorm(128).to(device="musa", dtype=torch.bfloat16)
x = torch.randn(2, 8, 128, device="musa", dtype=torch.bfloat16, requires_grad=True)
y = norm(x)
y.float().square().mean().backward()
assert torch.isfinite(y).all().item()
assert torch.isfinite(x.grad).all().item()
print("MUSA RMSNorm forward/backward OK")
```

例子使用 torch-first 导入顺序。若版本缺少该模型类，先按台账选择已有验证的组合，
不要据此升级整个计算栈。更完整的数值对照见
[硬件 RMSNorm 测试](tests/integration/test_rms_norm_musa.py)。

### 3. 启动原训练任务

通常无需增加适配 import。安装本库后，在启动命令前设置 `TRAINING_MUSA_ADAPTOR_AUTOLOAD=1`，
再在同一环境运行已有训练脚本，PyTorch 自动入口会在每个 worker 内分别注册补丁；
未设置时本库不生效。以下是命令结构，路径、卡数和
省略的训练参数必须替换成你已有的配置；它不是一份完整训练配方：

```bash
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=1
# 默认 attention 为 auto；也可以在启动前指定偏好。
export TRAINING_MUSA_ADAPTOR_ATTN_POLICY=prefer
export TRAINING_MUSA_ADAPTOR_ATTN_IMPLS=mate,mudnn
# torchrun --nproc_per_node=2 /path/to/Megatron-LM/pretrain_gpt.py <原有训练参数>
```

默认使用环境内已验证的路径，不要求先设置 attention 选项。`prefer` 不是强制成功；
若要检验某个实现是否覆盖你的输入，使用下面的 `force` 策略。

## 配置

优先级为 **内置默认值 < 显式 TOML < 环境变量**。同一来源内，patch 专项配置覆盖
通用 attention 项；更高来源仍优先。列表整体替换，不合并。

自动激活在第一个相关模块执行边界解析并冻结配置；显式 `install()` 立即冻结。
请在启动 worker 前完成配置，变更配置后使用新进程。DEBUG 日志级别也随配置冻结。
没有当前目录或 HOME 下的隐式配置搜索。
完整带注释的配置样例见
[`examples/configs/training-musa-adaptor.toml`](examples/configs/training-musa-adaptor.toml)：
包含全部字段、策略约束与常见取值，复制后按需修改。

### 环境变量

| 变量 | 默认值 | 用途 |
|---|---|---|
| `TRAINING_MUSA_ADAPTOR_ENABLED` | `1` | 总开关；`0` 同时关闭自动与显式激活 |
| `TRAINING_MUSA_ADAPTOR_AUTOLOAD` | `0` | 自动通道开关；`1` 时 `import torch` 自动激活；关闭时显式 API 仍可使用 |
| `TRAINING_MUSA_ADAPTOR_CONFIG` | 未设置 | 指定一个 TOML 文件 |
| `TRAINING_MUSA_ADAPTOR_ONLY` | 空 | 逗号分隔的 patch ID 白名单 |
| `TRAINING_MUSA_ADAPTOR_DISABLE` | 空 | 逗号分隔的 patch ID 禁用列表 |
| `TRAINING_MUSA_ADAPTOR_ATTN_POLICY` | `auto` | `auto / prefer / force / upstream` |
| `TRAINING_MUSA_ADAPTOR_ATTN_IMPLS` | 空 | 有序实现名，如 `mate,mudnn` |
| `TRAINING_MUSA_ADAPTOR_ATTN_FALLBACK` | `reference` | `reference / upstream / error` |
| `TRAINING_MUSA_ADAPTOR_DEBUG` | `0` | 将补丁状态日志提升到 INFO；需应用的日志配置输出该级别 |

布尔值接受 `0/1/true/false`，忽略大小写。列表使用逗号分隔，不使用 JSON 数组；
未知 ID、实现名、配置字段、重复项和中间空项会报错。列表条目也可以是**套件名**，
展开为该套件下全部补丁 ID：`megatron`（patches/megatron/ 全部适配，含其中
TE/torch 目标补丁）、`transformer_engine`、`transformers`、`mcore_bridge`、
`torch_ops`、`peft`、`deepspeed`、`platform`、`python_compat`（CPython 3.10 缺少的 typing 名称回填）、`megatron_bridge`（Megatron-Bridge）。例如把 Megatron 适配整体交给另一套实现时：

```bash
export TRAINING_MUSA_ADAPTOR_DISABLE=megatron
```

**ONLY 非空时忽略 DISABLE**，但两者中的 ID 都会校验；ONLY 为空时使用默认集合减去 DISABLE。
ONLY 也会过滤设备 Hook 和前置补丁，不会自动补齐依赖。仅排除一个补丁时优先用 DISABLE：

```bash
export TRAINING_MUSA_ADAPTOR_DISABLE=transformers.qwen3-vl.text-rms-norm.fused-torch
```

DeepSpeed zero-warmup 构造补丁依赖 `deepspeed.lr-scheduler.zero-warmup-initial-lr`。
手工设置 ONLY 时需同时包含它和 `deepspeed.lr-scheduler.zero-warmup`，或选用 deepspeed 套件；
默认配置会包含两者。版本和恢复/退出边界见[验收记录](docs/DEEPSPEED_ZERO_WARMUP_FIX_2026-10-08.md)。

DeepSpeed FusedAdam 可复用本栈已安装的 Apex MUSA `amp_C` 算子；Apex 的通用版本号
`0.1` 不足以证明兼容，补丁还检查 provider 的 fp32 moment 源码契约。版本、checkpoint
及未关闭项见[optimizer 验收](docs/DEEPSPEED_MUSA_FUSED_ADAM_2026-10-08.md)。

Qwen4-exp 左 padding 和 cached/full 精度问题已有局部修复。TF32 关闭时，经过版本门控的 FLA BT=64/fp32 kernels 使用 IEEE 编译选项；显式 Triton 精度设置保留。性能成本与验收见[记录](docs/TRANSFORMERS_MUSA_GDN_PRECISION_2026-10-08.md)。

单设备 `from_pretrained` 加载会保留实际解析的 `hf_device_map`，不会为满足混合 offload 断言改变预算或放置；导入边界与验证范围见[映射记录](docs/TRANSFORMERS_MUSA_OFFLOAD_ANALYSIS_2026-10-08.md)。

PatchTST 的 MUSA fp32 BatchNorm 非连续布局已有局部修复；半精度 BatchNorm 仍未验证。
详情见[PatchTST BN 记录](docs/TRANSFORMERS_MUSA_PATCHTST_BN_2026-10-08.md)。

### Attention 策略

| 策略 | implementations | 行为 |
|---|---|---|
| `auto` | 空 | 按当前内置候选顺序选择，全部拒绝后按 fallback |
| `prefer` | 非空有序列表 | 先尝试指定项，再尝试其余默认候选，最后按 fallback |
| `force` | 恰好一个名字 | MUSA 输入必须由该实现执行，不适用就报错，不降级 |
| `upstream` | 空 | 原参数交回捕获的原函数，不保证该路径可在 MUSA 上工作 |

已声明实现名为 `mudnn`、`mate`、`te_unfused`、`flash_attn`、`torch_sdpa_math`。
名字有效不代表依赖已安装或任意输入可用。当前默认加速候选顺序是 `mudnn → mate`，
这是当前实现的选择顺序，不是面向所有设备的性能排名。

`reference` 只使用调用点明确接入的参考路径；`fallback=upstream` 仍需确认原路径能力；
`error` 表示无候选就失败。fallback 只用于 auto/prefer，force/upstream 会归一化为 `error`。
CPU/CUDA 输入保留原函数行为。kernel 开始执行后的异常直接传播，不换实现重跑。

```bash
export TRAINING_MUSA_ADAPTOR_ATTN_POLICY=force
export TRAINING_MUSA_ADAPTOR_ATTN_IMPLS=mate
```

`upstream` 仅控制这个 attention 调用点，不撤销设备层或其他补丁。
需要比较完全关闭本库的行为时，在新进程设置 `TRAINING_MUSA_ADAPTOR_ENABLED=0`。

### TOML 文件

保存为 `training-musa-adaptor.toml`：

```toml
[patches]
only = []
disable = []

[attention]
policy = "prefer"
implementations = ["mate", "mudnn"]
fallback = "reference"

# 只有需要覆盖通用 attention 配置时才添加此段。
[patch_options."megatron.te.attention.capability-dispatch"]
policy = "force"
implementations = ["mate"]
```

```bash
export TRAINING_MUSA_ADAPTOR_CONFIG=/absolute/path/training-musa-adaptor.toml
python3 -m training_musa_adaptor config
```

`patch_options` 目前仅支持已声明的 attention 字段，不是任意属性配置。
ENABLED/AUTOLOAD 等启动开关使用环境变量；TOML 没有 `[runtime]` 表。

## 确认补丁是否生效

```bash
training-musa-adaptor list           # 声明的 ID 与目标
training-musa-adaptor config         # 此进程的有效配置、来源及归一化说明
training-musa-adaptor report --json  # 此 CLI 进程的状态
```

CLI 不连接正在训练的 worker。查看训练状态，应在该 worker 的调试入口调用：

```python
import json
import training_musa_adaptor as tma

print(json.dumps(tma.report(), indent=2, default=str))
```

| 状态 | 含义 |
|---|---|
| `pending` | 已登记，相关路径尚未触发 |
| `applied` | 属性已替换或 Hook 已完成；不等于某次输入一定使用加速 kernel |
| `skipped` | 被配置、版本、依赖或工厂条件排除；看 `detail` |
| `failed` | 导入、应用或清理失败；看异常及 `detail` |
| `reverted` | 本包拥有的可逆绑定已撤销 |

`last_attention_dispatch` 若存在，记录各调用点最后一次成功 dispatcher 调用的实现、
入口和拒绝原因；直接 passthrough 不更新，不是每个 batch 的执行轨迹。
`bootstrap_errors`、`cleanup_pending` 和 `restart_required` 分别帮助识别初始化错误、
未完成的清理和不可逆 Hook 效果。report 本身不触发适配、设备初始化或通信。

### 显式 API

自定义接入和诊断可以在导入目标框架前显式安装：

```python
import training_musa_adaptor as tma

tma.install()  # 可传 config_path="/absolute/path/config.toml"
# 随后导入并使用目标框架。
# 诊断时可主动导入指定目标；apply() 不接受省略 ID 的全量导入。
# tma.apply(patch_ids=("transformers.qwen3-vl.text-rms-norm.fused-torch",))
# 仅在训练结束或隔离测试边界清理：
# tma.uninstall()
```

`install(config_path=...)` 指定的文件优先于 `TRAINING_MUSA_ADAPTOR_CONFIG`，
但文件内容仍会被环境变量覆盖。单独 `import training_musa_adaptor` 不安装补丁。
显式 install 会处理允许晚应用的已加载属性，
但不能修复所有已有实例、缓存或错过时机的 Hook。uninstall 只恢复本包仍拥有的绑定，
不会覆盖第三方后写对象，也不能完全撤销 torchada、扩展注册或编译缓存。切换实验请用新进程。

## 常见问题与已知边界

| 现象 | 检查方向 |
|---|---|
| 安装后没有生效 | 自动通道默认关闭：确认启动环境设置了 `TRAINING_MUSA_ADAPTOR_AUTOLOAD=1`（或入口调用了 `install()`）；再确认安装到了训练解释器，检查 ENABLED 和 PyTorch 的 `TORCH_DEVICE_BACKEND_AUTOLOAD` |
| `pending` 或 `phase_missed` | 检查实际导入路径和顺序；已错过导入前 Hook 的进程应重新启动 |
| `version gate` 跳过 | 核对发行包版本与实际厂商源码；不要把放宽 gate 当作兼容修复 |
| `force` 报不支持 | 查看实现拒绝原因，核对 dtype、布局、mask、head dim、反向和依赖能力 |
| 清理失败 | 保留异常，排除原因后重试 uninstall；未完成前不重装 |
| 引擎冲突 | 新进程中只激活一套引擎，检查遗留 editable 安装与启动变量 |

RoPE 的可选 apex/扩展缺失可以保留上游路径；已安装扩展的 ABI 或内部依赖损坏会报错，
不会按“未安装”处理。

当前台账仍记录 TE 原生 DPA 未实现、部分 modeling-first 顺序错过属性补丁、
完整 ms-swift/mcore-bridge 入口与恢复语义待验收，以及当前验证栈上的 CUDA graph 限制。
版本门控中更宽的源码核对范围不等于硬件验证范围。不能据单算子或 smoke 结果
推断所有模型的兼容性与吞吐。

## 参与开发

[CONTRIBUTING.md](CONTRIBUTING.md) 解释生效原理、开发示例、测试与提交检查；
[AGENTS.md](AGENTS.md) 约束 Coding agent 的工作流程；
[设计入口](docs/design.md) 说明本项目的架构约束与文档分工。许可证见 [LICENSE](LICENSE)。

Trainer ZeRO 的原生 CPUAdam 构建与 offload 验收见 [2026-10-10 记录](docs/TRANSFORMERS_MUSA_CPU_ADAM_2026-10-10.md)。

Pix2Struct 缓存生成的 FP32 单 token SDPA 数值修复见 [2026-10-10 验收记录](docs/TRANSFORMERS_MUSA_SDPA_DECODE_2026-10-10.md)。

Wav2Vec2 预训练 perplexity 的 FP32 归约修复见 [2026-10-10 验收记录](docs/TRANSFORMERS_MUSA_WAV2VEC2_PERPLEXITY_2026-10-10.md)。

本地 MATE 可学习 attention sink 的梯度修复使用独立 `mate` 套件，见 [2026-10-10 验收与限制](docs/MATE_SINK_GRADIENT_2026-10-10.md)。

三模型本地 FA3 策略及 BF16 训练边界见[接入记录](docs/TRANSFORMERS_MUSA_LOCAL_FA3_MODELS_2026-10-10.md)；显式 Hub/FA4 请求保留。

MiMo 的本地 FA3 路由与公共接口宽 V 通道修复见[2026-10-10 验收记录](docs/TRANSFORMERS_MUSA_MIMO_FA3_2026-10-10.md)；两个补丁位于独立模块，显式 FA4 请求保留。

GLM5 Next 的 CPU KDA 与局部索引路径已补齐，见 [KDA 验证记录](docs/TRANSFORMERS_MUSA_KDA_CPU_2026-10-10.md)。

[KDA FP32 精度修复](docs/TRANSFORMERS_MUSA_KDA_PRECISION_2026-10-10.md)补齐局部 IEEE 内核规则，GLM5 Next 原 MUSA 续算节点与独立状态/梯度对照通过；保留用户显式 TF32 策略。

FSDP1/2 的双 rank 启动环境一致性用例通过上游正式 MUSA 设备规范接口完成验收，范围与复现见 [设备规范验收](docs/TRANSFORMERS_MUSA_FSDP_DEVICE_SPEC_2026-10-10.md)。

视频音频自动后端可在 TorchCodec 缺失时使用现有 PyAV；两个 Omni 原失败节点及无损信号对照通过。激活顺序与边界见 [PyAV 音频验收](docs/TRANSFORMERS_MUSA_PYAV_AUDIO_2026-10-10.md)。

UE8M0 尺度编码、解码及 FP32 复制已补齐，四项原始量化准备测试通过；这不包含 DeepGEMM 计算核支持。详见 [UE8M0 验收记录](docs/TRANSFORMERS_MUSA_UE8M0_2026-10-10.md)。

剩余原始测试的[环境复验记录](docs/TRANSFORMERS_MUSA_REMAINING_ENV_2026-10-10.md)包含隔离的 sacrebleu/Quanto 测试依赖、真实权限阻碍和测试预期表缺口；可选依赖清单位于 scripts/ci/transformers-test-extras.txt。

GGUF 的真实发行版本恢复已修复 N/A 收集错误，原文件可收集 65 项；小文件加载与版本下界检查通过，范围见 [GGUF 验收记录](docs/TRANSFORMERS_MUSA_GGUF_METADATA_2026-10-10.md)。

动态 block FP8 的 MUSA 组合实现已通过两个原始线性层用例；保留激活量化、bias-only 梯度与 provider 错误，范围和成本见 [FP8 block 验收](docs/TRANSFORMERS_MUSA_FP8_BLOCK_2026-10-10.md)。

静态校准尺度的 block FP8 已通过饱和、数值、bias 梯度和图回放检查，详见 [静态 FP8 验收](docs/TRANSFORMERS_MUSA_FP8_STATIC_2026-10-10.md)。

per-tensor 权重尺度的 FP8 路径已补齐，原始线性层节点与独立数值/图回放验证通过，见 [tensor-scale FP8 validation](docs/TRANSFORMERS_MUSA_FP8_TENSOR_2026-10-10.md).

FP8 专家 grouped/batched 候选补丁因 provider 错误处理与梯度边界不满足要求，已撤回；这两条路径继续调用上游实现，尚未完成 MUSA 适配。见 [专家补丁复审](docs/TRANSFORMERS_MUSA_FP8_EXPERT_2026-10-10.md)。

MUSA BF16 非原地 SiLU 已增加 FP32 中间计算补丁，保留原生梯度并验证普通图回放；精度边界、原地调用范围和性能成本见 [SiLU 验收](docs/TORCH_MUSA_SILU_2026-10-11.md)。
