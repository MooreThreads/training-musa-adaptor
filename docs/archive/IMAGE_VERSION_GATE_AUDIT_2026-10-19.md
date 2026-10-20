# 新镜像版本门控核查（2026-10-19）

[补丁台账](../PATCH_LEDGER.md) · [证据归档](README.md)

## 结论与范围

本轮逐 ID 清点原有 **289** 个补丁：扩展 **151** 个补丁的底层栈门控，新增 **1** 个
精确匹配 SGLang 厂商开发快照的变体，其余 **138** 个保留。最终注册 **290** 个补丁。
扩展依据为目标和调用方源码、原生反例及相关契约回归；**不等于整个镜像通过训练验收**。
完整逐 ID 决策列于第 7 节；未覆盖的模型数值、并行、编译和依赖问题列于第 5 节。

Torch/MUSA 的已扩展条目采用 `>=2.7.1,<2.9.1,!=2.8.*`；原先从 2.7 起适用的
bool sort 和 RandomSampler 保留下界 2.7。保留旧 2.7.1/post1 支持，同时纳入
2.9.0/post1；所列 Torch/MUSA 门控显式排除没有核查的 2.8 版本线。`<2.9.1` 是保守核查边界，**不是已知
2.9.1 不兼容的结论**。任何区间中的未实测构建均不自动取得硬件验收状态。

Transformers 原有逐项范围保持不变，包括 GGUF/PPDocLayout `<5.17`、Moshi `<5.18`、
DiffusionGemma outer-product `<5.19`；Qwen3.5 TileLang 专用绑定仍为 `>=5.19`。
本轮没有删除上界、扩大 TE 2.0 修复到 2.13，或安装/升级厂商依赖来消除失败。

## 1. 实际环境

任务开始时 Transformers 是 4.57.0，用户随后更新到 **5.16.1**，最终 HF 审查与
验证以 5.16.1 为准。初始 4.57.0 的 FP8 expert smoke 因缺少
`use_experts_implementation` 失败；更新后重跑通过，不把初始失败误归为底层门控回归。

| 组件 | 当前发行版本 | 源码 / 构建 |
|---|---|---|
| torch | 2.9.0.post1 | `0fabc3ba44823f257e70ce397d989c8de5e362c1` |
| torch_musa | 2.9.0.post1 | 模块版本 `2.9.0.post1+08d66e7`；`08d66e77dc367bbeeec38878624310e200d90b13` |
| MATE | 0.2.4 | 安装的 `mha_interface.py` 与公开 v0.2.4 逐字一致 |
| TransformerEngine | 2.13.0+213a232e | `213a232e768165fc65923f888f36ba53681361b4` |
| torchada | 0.1.97 | PyPI wheel 与安装源码复核；见第 2 节 |
| flash-attn-3 | 0.2.4+musa | `flash_attn_3/interface.py` 委派 MATE |
| DeepSpeed | 0.19.3+d9080f7f | `d9080f7ff9d8eeb562a81856858ba699abd7caa6`，editable `/home/DeepSpeed` |
| SGLang | 0.0.0.dev13011+gfba6600cd.d20261017 | `fba6600cdcfef10488e9cc77baec81936ecb7a81`，editable `/home/sglang/python` |
| Transformers | 5.16.1 | tag `fb405cdf1bb6fa7b85ac8871b5d8a8b1376f5a3c` |
| 其他 | Accelerate 1.12.0 / Triton 3.2.0 / Apex 0.1 | 当前发行元数据 |

实际 torch/torch_musa/TE/MATE Python 模块来自 `/usr/local/lib/python3.10/dist-packages`。
设备可见 8 张 MTT S5000；单设备抽查使用设备 0，ZeRO smoke 使用 2 rank。
镜像清单位于 `/home/version_info.json` 与 `/opt/wheel_manifests/`。
`/home` 参考 checkout 存在预先修改项，不能把其所有文件一概视为原始 commit；本轮用
安装源码确认目标、用 git 固定版本对照，并未修改这些参考目录。

开始时未安装 adaptor，本轮执行 `python -m pip install --no-deps -e .`，使本地
源码的自动入口可被真实子进程验证；未升级 torch、MATE、TE、torchada 等依赖。
`megatron-core`、`fla-core` 发行元数据缺失，不能据 Megatron 导入/训练或 FLA kernel
未运行宣称它们通过。TileLang 路径可被 MATE 找到，但其 TVM 导入损坏，见第 5 节。

## 2. 源码对照与边界依据

### Torch / MUSA

对照 PyTorch v2.7.1 (`e2d141dbde55c2a4370fac5165b0561b6af4798b`)、v2.8.0
相关文件与当前安装 2.9.0.post1；MUSA 对照 v2.7.1
(`5ee0a6470c70733f999a00cb262b43f86cfe888b`)、2.7.1.post1
(`15bf95a487ccd9b25ec66c1518631bb20db839b5`)、v2.9.0 和当前构建。
参考 [PyTorch 源码](https://github.com/pytorch/pytorch/tree/v2.9.0/torch)
与 [torch_musa 版本记录](https://github.com/MooreThreads/torch_musa/releases)。

- `torch/utils/checkpoint.py::_get_device_module` 与 v2.7.1 AST 一致，两种 checkpoint
  调用方仍读 `_initialized`；当前 `torch.musa._initialized=False` 而
  `is_initialized()=True`。保留局部 view，扩展后两种模式参数/loss/RNG 完全一致。
- double softmax/where/topk 仍报 muDNN 不支持；mean 虽能执行，却在已知 FP64 输入上
  与 CPU 相差 `1.1920928955078125e-07`。`SoftMax.cpp`、`Reduce.cpp`、
  `Multinomial.cpp` 等与 2.7.1.post1 的相关源码无变更；保留精度、梯度、out 和 RNG 契约。
- UE8M0 原始字节传输可用，但设备 dtype-only 编码、float/copy_ 解码、contiguous、cat、
  stack 仍触发 `SetMUTensorDType Unsupported tensor dtype: Float8_e8m0fnu`；扩展七项。
- bool sort 仍报 `SortCall MUDNN failed`。RandomSampler 类与 v2.7.1 AST 一致；
  对 CPU 索引生成器的局部转换保留原有 seed/epoch 语义。
- `torch/fx/graph.py::_is_from_torch` 与 v2.7.1 AST 一致，仍读取缓存的 device builtin；
  仅在原生构造器与公开代理确实不同时生效，保留对象所有权判断。
- c10d 构造器包装按原函数 signature.bind 后只改 backend；2.9 的 `device_id`
  类型扩展继续原样透传。**DeviceMesh 不共享该扩展**：其 `_init_process_groups`
  新增 `backend_override`，存储由 `_dim_group_infos` 改为 `_dim_group_names`。
- MUSA `attention/mudnn/SDP.cpp` 相比 2.7.1.post1 仅增加特定 query 维 mask 扩展；
  单例非标准 layout、其他广播、half 全屏蔽 additive rows、FP32 decode 等反例仍失败。
  已有包装在相同参考下通过，故分别扩展；没有据某一个 mask 通过推广整个 SDPA。
- 原生 int32 scatter/scatter_add 已可执行，布尔全屏蔽 SDPA 的抽查返回零，
  `Dim.DYNAMIC` 已可调用，位置常量抽查可运行；相应旧修复保留旧 gate。
  replicate padding 的 **Long 输入仍失败**，与可运行的浮点输入区分，因此 Long 修复扩展。

### Transformers / DeepSpeed

本轮对 **130 条 HF 目标声明对应的源文件**逐字比较当前安装与 v5.16.1 tag，全部一致；
这包括目标所在模块中的调用方，不仅是签名。已保留的 HF 跨版本依据见
[前次逐版本源码审查](TRANSFORMERS_MUSA_VERSION_GATE_EXTENSION_2026-10-14.md)，本轮不
扩大 Transformers 区间。目标文件逐项对应第 7 节，不重新推断旧版本适用性。

DeepSpeed 对照此前厂商 `3791c4da` 与当前 `d9080f7f`：`op_builder/builder.py`、
`op_builder/musa/fused_adam.py`、`runtime/lr_schedules.py`、`ops/adam/fused_adam.py`、
`accelerator/cuda_accelerator.py`、`runtime/zero/partition_parameters.py` 无源码差异。
上游 0.19.3–0.19.7 目标比较沿用前次记录；DeepSpeed gate 本身无需扩大。
当前仍没有 `torch.ops.torch_musa.fused_adam`，Apex 适配仍必要。
`get_norm_dtype` 仍从 0.19.6 才存在，不下放到当前 0.19.3 厂商分支。

- HF 加载设备元数据、预算队列、输入字典、图像参数、GGUF/Hub 元数据等修复的缺口
  属于相同 HF/Accelerate 源码。公开 tensor/module 操作可用，保留原参数与异常路径。
- ZeRO gather/resize 的 HF 目标和 DS 分区契约未变；本轮扩展 52 个初始化绑定及 3 个
  resize 绑定。所有 rank 同步进入 gather 的协议未变；两 rank Bert resize/Adam/
  新进程 checkpoint 已执行，但其他模型仍仅有源码/单元证据。
- FP8 block/expert 继续通过局部 dtype、shape、ownership 条件分发；不将原生 MUSA
  架构号当作 NVIDIA SM。Accelerate 1.12 的 NumPy offloader 与 bool 1/8-byte 估算
  未变，字节桥接和实际 bool 存储计数仍适用。
- `_StridedShard.is_shard()` 在 2.9 仍为 True，HF 分片读取仍用它选择连续/交错路径，
  因而仅分类包装扩展。旧 Shard 方法补齐 hook 不扩展：HF5.16.1 会把 2.9 已有的
  `_local_shard_size_and_offset` 自行别名为公共方法，且旧 helper 已变更。
- IBERT double round、OneFormer double exp 仍有原生反例；IBERT residual-gradient
  slot 是 HF 源码缺陷。整数 log 原生 2.9 可用，**torchada 0.1.97 的 C++ 覆盖仍以
  `at::isFloatingType` 拒绝整数**，因此七个 HF 局部 log/promotion 绑定也扩展。
- 其余涉及新 muDNN 数值、layout、reduction 的条目不据源码符号未变直接扩展，见第 5 节。

### TransformerEngine 2.13

对照旧厂商 2.0 源码与当前 `213a232e` 安装实现及消费路径：

| 旧补丁组 | 新实现事实 | 决策 |
|---|---|---|
| delayed-init/forward/backward，6 项 | Linear/GroupedLinear 已有 `delay_wgrad_compute`、WeightGradStore 和 backward_dw | 保留 TE `<2.1`；不让旧 TP=1 回退覆盖原生能力 |
| native/Megatron norm-linear、MLP、TENorm，7 项 | 模块初始化、量化/normalization、prepare_forward 和前反向路径均重构 | 保留 TE `<2.1`；不能按旧类内部状态直接扩展 |
| native attention，1 项 | 原 `transformer_engine.musa.pytorch.attention` 硬编码 flash 路径已不存在；forward 路径变化 | 保留 TE `<2.1` |
| saved-tensors，1 项 | 目标移动到 `pytorch/quantized_tensor.py`，普通 tensor 直接保存，Parameter 身份不再丢失 | 保留 TE `<2.1`；真实对象身份检查通过 |
| grouped GEMM wgrad，1 项 | `common/gemm/mudnn_gemm.cpp` 增加 `no_fp8_grad_bias` 独立计算 | 保留 TE `<2.1`；未宣称全 grouped GEMM 数值验收 |
| 既有 signature/source-probe hooks | cpu_offload 现为 9 参数，五参数 shim 自行拒绝；旧 musa 目录探针为 false | 保持门控和探针，不新增 version 伪装 |

后续 Trainer 导入复核补充：旧 `musa/` 目录消失**不代表 factory 包装消失**；
TE2.13 将同样的七个包装迁到了根模块。仅 TE 导入通过不足以证明下游 TorchScript 能
编译。`megatron.te.factory-shim.torchscript-compat` 已按两种布局补齐源码和闭包识别，
真实 SFT 导入、`get_half_lse` MUSA 值与梯度验证见[台账补充](../PATCH_LEDGER.md#2026-10-19-te213-factory-布局与-trainer-torchscript-修复)。

真实 `import transformer_engine.pytorch` 成功；构造参数和保存对象身份检查成功。
这不是 TE2.13 的完整数值、FP8、TP/SP 或 delayed-wgrad 训练验证。

### MATE / FA3 / torchada / SGLang

MATE 公开 v0.2.3 (`df7e50c1f6499100f5868adc50c535cfc5b9581f`)、v0.2.4
(`fa657bada34d8ee22234d758d8f3359f4a2a9d96`)、v0.2.5
(`e3e10c32545931024565efb80ef5712ed9d1e0c8`) 的 `flash_attn_varlen_func`
参数声明一致；当前文件 SHA256 为
`b010bdac27afc97e9619677fa69a8bc065e5b1bcd9e43c2a5f529eb76334c19c`，与
[公开 v0.2.4](https://github.com/MooreThreads/mate/blob/v0.2.4/mate/mha_interface.py) 一致。
Q/K/V-only 保存条件与缺失 sink 导数仍存在。FA3 shim 继续委派相同接口。
两包的原有 `>=0.2.3,<0.3` 已含 0.2.4，无需扩大；只调整相关 Torch/MUSA 门控。

torchada 对照 SHA256 校验后的 0.1.86–0.1.97 **全部 12 个 wheel** 中
`_cpp_ops.py`、根调用方、`csrc/ops.h` 和 `csrc/musa_ops.mu`：
`load_cpp_ops(force_reload=False)`、环境禁用开关与 `clock64()/counter` 采样均保留。
0.1.89 改版本比较，0.1.95 增加 flock/JIT loader；都未改变包装的调用和配置契约。
扩展为 `>=0.1.86,<0.1.98`，不包括未知 0.1.98。实际安装后 36 个原生及 12 个
修复 double 采样案例保持输出和 RNG state。

SGLang `dff165e` 与当前 `fba6600cd` 的 `utils/common.py::next_power_of_2`
及 `setattr(triton, ...)` 调用保持相同公式，仍不接受 `constexpr`。开发版本号不等价于
0.5.12.post1，故新增独立 exact gate；旧 `==0.5.6.post2` 保留。新变体在缺少发行元数据时
主动拒绝，避免未知开发快照因缺 metadata 被应用。真实 SGLang 导入及 alias/constexpr 检查通过。

## 3. 验证方法

所有日志/临时源码在 `/tmp/tma-image-audit/`，未纳入源码提交。关键命令：

```bash
python -m pip install --no-deps -e .
# 单元检查均关闭自动激活，通过测试内的显式版本桩验证门控。
TRAINING_MUSA_ADAPTOR_AUTOLOAD=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=src \
  python -m pytest tests/test_image_version_gates.py tests/test_version_gates.py -q
# 真实两 rank：独立 save / resume 进程，未修改脚本断言或数值容差。
TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 PYTHONPATH=src \
  python -m torch.distributed.run --standalone --nproc_per_node=2 \
  tests/transformers_zero_smoke.py --mode save --output /tmp/tma-image-audit/zero-checkpoint
TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 PYTHONPATH=src \
  python -m torch.distributed.run --standalone --nproc_per_node=2 \
  tests/transformers_zero_smoke.py --mode resume --output /tmp/tma-image-audit/zero-checkpoint
```

本轮只运行受影响的 gate、binding、算子、HF/DS 契约测试及针对性设备检查，没有运行
仓库全量测试、全量 HF 模型集或大模型训练。早期旧上界断言按新边界调整；仍在 2.7
门控内的旧 CPU scatter/half overflow 单元检查改用明确的旧契约桩或原始异常，避免依赖
2.9 主机已经改变的错误行为。未增加 host-version skip，未放宽数值容差。

## 4. 实际结果

| 检查 | 实际结果 | 证据与边界 |
|---|---|---|
| 受影响单元/契约/注册表（最终合并轮） | **1894 passed / 1 skipped / 57 deselected，0 failed**；退出码 0 | `/tmp/tma-image-audit/final-unit.xml`；覆盖 151 个扩展 ID 的旧/新/排除边界、post/local 后缀、新 SGLang 变体和拒绝路径；非仓库全量 |
| 旧 Half overflow 作用域测试最终复核 | **1 passed**；退出码 0 | `legacy-overflow.xml`；在显式旧 parser 桩下保留“未命名 tensor 的错误不可吞掉”的原断言 |
| checkpoint | 两种 reentrant 模式通过 | 参数、loss、CPU+MUSA RNG 完全一致，preserve_rng_state=False 仍有效 |
| double / UE8M0 | 5 个独立脚本通过 | 严格 FP64 前后向/out/RNG；UE8M0 编解码全 256 模式、copy/布局/alias、contiguous 和 join 图重放 |
| SDPA | broadcast / layout / empty-additive 三个工厂脚本通过；decode 18 组前后向/RNG + 6 组委派通过 | 将前 3 个脚本的局部 wrapper 改为 native 的临时对照均失败；没有改仓库参考值/容差 |
| torchada RNG | 36 个 native + 12 个 repaired-double 案例通过 | `sampling-hf516.log`；在最终 HF5.16.1 环境复跑；真实加载 C++ 扩展后样本及 generator state 相等 |
| FX | CPU/MUSA 图、梯度、pickle、非 strict export 通过 | `patched-fx_device_smoke.py.log`；不等于完整 torch.compile 验收 |
| FP8 block | 真实数值/梯度、bias gradient、guard/error、图重放通过 | `fp8-block-hf516.log`；HF5.16.1 / torch2.9 |
| FP8 offload | 五种 dtype 的所有 payload bits、late alias、两个 expert mode、meta 恢复通过 | `fp8-offload-hf516.log`；初始 HF4.57 的不适用失败已明确归类后在最终环境重跑 |
| DeepSpeed optimizer / scheduler | **2 passed**；退出码 0 | `deepspeed-hardware.xml`；zero-warmup 的 reference/save/state/constructor 与 FusedAdam full/resume/contracts，独立进程验证 |
| 两 rank HF ZeRO | save、resume 两次启动均退出 0；两个 rank 均报告 passed | `zero-save.log` / `zero-resume.log`；Bert 初始化、resize、Adam 更新及 checkpoint 后继续，不推广到所有 52 个模型绑定 |
| SGLang | 真实导入、constexpr、alias、新 ID applied / 旧 ID skipped 通过 | `sglang-final.log`；非完整推理服务或 FLA/KDA 训练 |
| TE2.13 | 真实导入、delayed 参数/方法存在、保存 Parameter 身份通过 | 保留旧 TE gate；没有 TE 完整训练声明 |
| MATE sink-only | dense / packed 两组参考梯度及 3 个委派场景通过 | `mate-sink-only.log`；从原 smoke 只选择这两组，完整 dense Q/K/V backward 失败仍保留 |
| MATE dense / FA3 head256 后向 | **2 个设备 smoke 失败** | 原生 MATE dense 回退限制 / `tvm.tir` 导入错误；详见第 5 节 |
| 静态与文档 | 全量 Ruff、改动文件 Black/isort、文档本地链接/示例、`git diff --check` 通过 | 全仓 quick-check 因 13 个未修改基线文件的 Black 格式要求退出 1，详见下文；未提交或推送 |

基础 Torch 检查开始于 HF4.57.0 环境；上述 FP8、ZeRO、SGLang、RNG 的最终结果均在
用户更新后的 HF5.16.1 下确认。不会将早期运行全部标记成最终软件组合的完整验收。
单元轮的一个 skip 来自关闭 backend autoload 时收集的真实 bool-sort 用例，不能算设备通过；
其独立设备复核 **1 passed**，退出码 0，记录在 `bool-sort-device.xml`。所有长日志、下载源码与临时对照脚本保留在
任务临时目录，发行文档只保存这里的关键事实。

当前 Black 23.12.1 的全仓检查要求重排 13 个未修改基线文件：
`tests/test_activation.py`、`tests/integration/test_rms_norm_musa.py`、
`tests/transformers_eager_smoke.py`、`tests/integration/test_attention_musa.py`、
`tests/test_image_numeric.py`、`patches/megatron/grouped_gemm.py`、
`patches/megatron_bridge/qwen3_vl_data.py`、`tests/test_torch_sort.py`、
`tests/test_te_layer_norm.py`、`patches/megatron_bridge/qwen3_vl_model.py`、
`tests/test_transformer_engine.py`、`tests/test_megatron_bridge.py`、`tests/test_torch_cuda.py`。
其中 `patches/` 路径相对 `src/training_musa_adaptor/`。这些文件与 HEAD 一致，本轮不做
无关格式重排；不能把 quick-check 退出 1 写成全仓质量门禁通过。

## 5. 保留项与镜像问题

- **MATE dense Q/K/V backward**：已有完整 sink smoke 在 head_dim=64 失败于
  `ValueError: DNN fallback backward currently supports varlen only`。
  包装委派原生 Q/K/V backward，不隐藏此错误。单独运行 dense/packed sink-only 两组，
  CPU double 参考、梯度和原生前向一致性通过；不能以此替代完整 Q/K/V 梯度验收。
- **FA3 head_dim=256 backward**：失败于 MATE 导入
  `flash_attention/tilelang/_flash_attention_bwd_common.py` 的
  `ImportError: cannot import name 'tir' from 'tvm'`。本轮没有修复或替换 TVM/TileLang。
  FA3 gate 可按源码扩展，当前后向依赖仍不具备验收条件。
- **旧数值/layout 修复**：SiLU BF16/FP16、小 head flash backward、OneFormer CE、
  Zaya norm、PatchTST BN、DeepSeek topk、Kimi weighted embedding_bag、EOMT mask dtype、
  Gemma4 scalar、Light/SuperGlue reduction、Wav2Vec2 perplexity，以及 DiffusionGemma
  两项 RoPE 保留旧 MUSA gate。它们需在新 muDNN 上比较原生与修复后的独立数值/梯度
  反例，不能据其他算子通过推断。逐 ID 已标记“待专项数值复核”，没有宣称其在 2.9 已修复。
- **原生有改善的旧修复**：int32 scatter、部分 bool SDPA、半精度常量填充、2D 位置常量、
  export 动态维提示保留旧 gate；抽查通过不等于全面退役验收，旧 2.7 支持继续保留。
- **DeviceMesh**：旧 CPU Gloo 包装不能直接用于新增参数和字段的 2.9 方法，保留旧 gate。
  c10d 两个构造器独立扩展；两 rank ZeRO 通过不等于 CPU DeviceMesh 已完成适配。
- **FLA / Qwen3.5 TileLang**：当前缺 fla-core 发行元数据；原 precision patch 不扩展。
  Qwen3.5 新绑定要求 HF>=5.19，当前 5.16.1 不在该绑定的已审范围，未下调 HF 下界。
- 未运行全部模型、TE2.13 TP/SP/FP8 训练、CPUAdam 完整 JIT/offload、完整 FLA/KDA，
  或 torch.compile/Inductor。2.9 的 compile 不能沿用旧 2.7.1 的 deferred_compile 结论；
  本轮状态是**未验证**。未测性能。

## 6. 发行源码校验记录

torchada wheel SHA256（来源为 PyPI 各版本 JSON 中的 wheel，下载后本地校验）：

```text
0.1.86 c93054d591a901a1b40d69c068f1741d2039fb18c488c319f38dd1add87cc22a
0.1.87 31a6337ff6d62e43e177ae6bd04afa14a09a20a2ec8cd86dfc306cbf3c68d5f8
0.1.88 76725d24ca58ff31a3dbc428e015adfd5798d51f8f965e5176db5ab9cb344737
0.1.89 9dbd0e0ea2fb50a37b807f90e2163369221d3bff90355e6936f3f7c1452b8f21
0.1.90 01dc3cea4dfc48cd5005e34ee786fe9a8c39ff1ddcafd2207a4fc9fea6a12127
0.1.91 903dc281a82422d1a18fcb0b438b826069b2274283bcfa6bf6e5a4fa2a6ae2e6
0.1.92 dea69abe9dcb6e906e86777c0f06fec8318f0658209c3cbd6e970c646c3ad751
0.1.93 64f731e7fed79183973b27c4b52460fe1509581cbd9caf2f443561672ed1fe2f
0.1.94 3699c5ea067adc59efa302ddaacfb78cbea9d41760fb84581daad701bc5bdfbe
0.1.95 5194efc558bd95a09244359144f277b6002a39d0f661351cf12b349c05180a89
0.1.96 199266f1c2a54f0f3baeb9408c26fb02e4ec5c2e4c001be2a2d2fab383f20161
0.1.97 953ff605124c4a0f5bcab2f778cc940aa87fe852bf7241cff11c593605cf31d5
```

## 7. 全部补丁逐 ID 决策

“保留”表示本轮未改变门控；不表示在新镜像已通过运行。原有字段、模型门控、依赖缺失及硬件限制仍有效。

### platform

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `torch.cuda.compat-layer` | `megatron.core` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `torch.cuda.compat-layer.megatron-late-boundary` | `megatron.core.parallel_state` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `torch.cuda.compat-layer.transformers` | `transformers` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `torch.cuda.compat-layer.transformers-late-boundary` | `transformers.modeling_utils` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `torch.cuda.compat-layer.transformers-utils-boundary` | `transformers.configuration_utils` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `torch.cuda.compat-layer.deepspeed` | `deepspeed` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `torch.cuda.compat-layer.deepspeed-late-boundary` | `deepspeed.accelerator.real_accelerator` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |

### torch.sort

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `torch.sort.bool-keys` | `megatron.core` | 扩展：`torch-musa >=2.7,<2.9.1,!=2.8.*`；2026-10-21 放宽为 `>=2.7,<2.10`（release/2.9.1 `Sort.cpp` 与 2.9.0 一致，2.9.1 未实测） |
| `torch.sort.bool-keys.megatron-late-boundary` | `megatron.core.parallel_state` | 扩展：`torch-musa >=2.7,<2.9.1,!=2.8.*`；2026-10-21 同上放宽为 `>=2.7,<2.10` |

### python_compat

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `python.typing.override.backport` | `emerging_optimizers` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `python.typing.override.backport.megatron-training` | `megatron.training` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `python.typing.concatenate.ellipsis` | `emerging_optimizers` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### megatron.delayed_wgrad

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `megatron.te.telinear.delayed-init` | `megatron.core.extensions.transformer_engine:TELinear.__init__` | 保留 TE2.0 门控；新实现已改变/补齐旧缺口，见 TE 分项对照 |
| `megatron.te.telinear.delayed-forward` | `megatron.core.extensions.transformer_engine:TELinear.forward` | 保留 TE2.0 门控；新实现已改变/补齐旧缺口，见 TE 分项对照 |
| `megatron.te.telinear.delayed-backward` | `megatron.core.extensions.transformer_engine:TELinear.backward_dw` | 保留 TE2.0 门控；新实现已改变/补齐旧缺口，见 TE 分项对照 |
| `megatron.te.tegroupedlinear.delayed-init` | `megatron.core.extensions.transformer_engine:TEGroupedLinear.__init__` | 保留 TE2.0 门控；新实现已改变/补齐旧缺口，见 TE 分项对照 |
| `megatron.te.tegroupedlinear.delayed-forward` | `megatron.core.extensions.transformer_engine:TEGroupedLinear.forward` | 保留 TE2.0 门控；新实现已改变/补齐旧缺口，见 TE 分项对照 |
| `megatron.te.tegroupedlinear.delayed-backward` | `megatron.core.extensions.transformer_engine:TEGroupedLinear.backward_dw` | 保留 TE2.0 门控；新实现已改变/补齐旧缺口，见 TE 分项对照 |

### megatron.device_arch

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `torch.cuda.device-capability.nvidia-scale` | `megatron.core.parallel_state` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.training.get-device-arch-version.nvidia-scale` | `megatron.training.utils:get_device_arch_version` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### megatron.distributed

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `torch.distributed.clean-teardown` | `megatron.core.parallel_state` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.fsdp.premul-sum.device-prescale` | `megatron.core.distributed.fsdp.src.megatron_fsdp.param_and_grad_buffer:gradient_reduce_preprocessing` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.bridge-communicator.subgroups-backend` | `megatron.core.pipeline_parallel.bridge_communicator:dist` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.hyper-comm-grid.subgroups-backend` | `megatron.core.hyper_comm_grid:dist` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.mimo-colocated-communicator.subgroups-backend` | `megatron.core.models.mimo.comm.colocated_communicator:dist` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### transformer_engine

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `megatron.te.quantized-model-init.delayed-compat` | `megatron.core.parallel_state` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.te.cpu-offload-context.signature-dispatch` | `megatron.core.extensions.transformer_engine:get_cpu_offload_context` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.te.cpu-offload-context.signature-dispatch.core17` | `megatron.core.extensions.transformer_engine:get_cpu_offload_context` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.te.grouped-linear.mem-monitor-compat` | `megatron.core.parallel_state` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.te.factory-shim.torchscript-compat` | `transformer_engine` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.te.utils-module.safe-seed` | `transformer_engine` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### megatron.cuda_graphs

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `megatron.te.make-weak-ref.graph-compat` | `megatron.core.parallel_state` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### megatron.attention

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `megatron.te.attention.capability-dispatch` | `megatron.core.extensions.transformer_engine:TEDotProductAttention.forward` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `transformer_engine.dot-product-attention.capability-dispatch` | `transformer_engine.pytorch.attention:DotProductAttention.forward` | 保留 TE2.0 门控；新实现已改变/补齐旧缺口，见 TE 分项对照 |

### megatron.layer_norm

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformer_engine.layer-norm-linear.native-unfused` | `transformer_engine.pytorch.module.layernorm_linear:LayerNormLinear` | 保留 TE2.0 门控；新实现已改变/补齐旧缺口，见 TE 分项对照 |
| `transformer_engine.layer-norm-mlp.native-unfused` | `transformer_engine.pytorch.module.layernorm_mlp:LayerNormMLP` | 保留 TE2.0 门控；新实现已改变/补齐旧缺口，见 TE 分项对照 |
| `megatron.te.layer-norm-linear.unfused` | `megatron.core.extensions.transformer_engine:TELayerNormColumnParallelLinear` | 保留 TE2.0 门控；新实现已改变/补齐旧缺口，见 TE 分项对照 |
| `megatron.fusions.fused-layer-norm.pure-torch` | `megatron.core.fusions.fused_layer_norm:FusedLayerNorm` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.fusions.fused-layer-norm.have-apex-flag` | `megatron.core.fusions.fused_layer_norm:HAVE_FUSED_LAYER_NORM` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.fusions.persist-layer-norm.disable` | `megatron.core.fusions.fused_layer_norm:HAVE_PERSIST_LAYER_NORM` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.transformer-block.layer-norm.impl-local` | `megatron.core.transformer.transformer_block:LayerNormImpl` | 保留 TE2.0 门控；新实现已改变/补齐旧缺口，见 TE 分项对照 |
| `megatron.te.norm.unfused-musa` | `megatron.core.extensions.transformer_engine:TENorm` | 保留 TE2.0 门控；新实现已改变/补齐旧缺口，见 TE 分项对照 |
| `megatron.te.norm.unfused-musa.core17` | `megatron.core.extensions.transformer_engine:TENorm` | 保留 TE2.0 门控；新实现已改变/补齐旧缺口，见 TE 分项对照 |
| `megatron.te.fused-mlp.unfused` | `megatron.core.extensions.transformer_engine:TEFusedMLP` | 保留 TE2.0 门控；新实现已改变/补齐旧缺口，见 TE 分项对照 |

### megatron.moe

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `megatron.moe.router-gating.fp64-host` | `megatron.core.transformer.moe.moe_utils:router_gating_linear` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.moe.topk.fp64-reference` | `megatron.core.transformer.moe.moe_utils:torch` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.moe.permutation.unfused-musa` | `megatron.core.transformer.moe.moe_utils:permute` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.moe.unpermutation.unfused-musa` | `megatron.core.transformer.moe.moe_utils:unpermute` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.moe.permutation.unfused-musa.core17` | `megatron.core.transformer.moe.moe_utils:permute` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.moe.unpermutation.unfused-musa.core17` | `megatron.core.transformer.moe.moe_utils:unpermute` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.moe.fused-router.topk-with-score-function` | `megatron.core.extensions.transformer_engine:fused_topk_with_score_function` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.moe.fused-router.moe-aux-loss` | `megatron.core.extensions.transformer_engine:fused_moe_aux_loss` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.moe.fused-router.score-for-aux-loss` | `megatron.core.extensions.transformer_engine:fused_compute_score_for_moe_aux_loss` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### megatron.offloading

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformer_engine.saved-tensors.offload-markers` | `transformer_engine.pytorch.tensor.quantized_tensor:prepare_for_saving` | 保留 TE2.0 门控；新实现已改变/补齐旧缺口，见 TE 分项对照 |
| `megatron.offloading.resident-parameters` | `megatron.core.pipeline_parallel.fine_grained_activation_offload:ChunkOffloadHandler.tensor_need_offloading_checker` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### megatron.grouped_gemm

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformer_engine.grouped-gemm.wgrad-reference` | `transformer_engine.pytorch.cpp_extensions.gemm:general_grouped_gemm` | 保留 TE2.0 门控；新实现已改变/补齐旧缺口，见 TE 分项对照 |
| `megatron.moe.grouped-gemm.torch-ops` | `megatron.core.transformer.moe.grouped_gemm_util:ops` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.moe.grouped-gemm.available-flag` | `megatron.core.transformer.moe.grouped_gemm_util:grouped_gemm_is_available` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.moe.grouped-gemm.assert-noop` | `megatron.core.transformer.moe.grouped_gemm_util:assert_grouped_gemm_is_available` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### megatron.rope

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `megatron.embeddings.fused-rope.aten` | `megatron.core.models.common.embeddings.rope_utils:fused_apply_rotary_pos_emb` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.embeddings.fused-rope.apex` | `megatron.core.models.common.embeddings.rope_utils:fused_apply_rotary_pos_emb` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.embeddings.fused-rope-thd.apex` | `megatron.core.models.common.embeddings.rope_utils:fused_apply_rotary_pos_emb_thd` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.embeddings.fused-rope-thd.apex.core17` | `megatron.core.models.common.embeddings.rope_utils:fused_apply_rotary_pos_emb_thd` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.embeddings.rope-fusion.unfused-fallback` | `megatron.core.models.common.embeddings.rope_utils:apply_rotary_pos_emb` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.embeddings.rope-fusion.unfused-fallback.core19` | `megatron.core.models.common.embeddings.rope_utils:apply_rotary_pos_emb` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### megatron.softmax

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `megatron.softmax.kernel-availability.musa` | `megatron.core.fusions.fused_softmax:FusedScaleMaskSoftmax.is_kernel_available` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### megatron.training

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `megatron.training.profile.pytorch` | `megatron.training.arguments:validate_args` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.legacy.fused-kernels.load.noop` | `megatron.legacy.fused_kernels:load` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.training.set-jit-fusion-options.noop` | `megatron.training.training:set_jit_fusion_options` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.training.initialize.set-jit-fusion-options.noop` | `megatron.training.initialize:set_jit_fusion_options` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.training.set-jit-fusion-options.noop.core19` | `megatron.training.training:set_jit_fusion_options` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.training.initialize.set-jit-fusion-options.noop.core19` | `megatron.training.initialize:set_jit_fusion_options` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.training.overlap-flags.noop` | `megatron.training.arguments:validate_args` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### megatron.checkpointing

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `megatron.dist-ckpt.musa-cpu-staging` | `megatron.core.parallel_state` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.dist-ckpt.no-fork-writer` | `megatron.core.dist_checkpointing.strategies.filesystem_async:FileSystemWriterAsync.write_preloaded_data_multiproc` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### megatron.control_collectives

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `megatron.training.start-time.integer-microseconds` | `megatron.training.training:torch` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.training.checkpoint.host-barrier-proxy` | `megatron.training.checkpointing:torch` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.training.checkpoint.host-barrier-context` | `megatron.training.checkpointing:save_checkpoint` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.serialization.signal-member-globals` | `megatron.core.safe_globals:SAFE_GLOBALS` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### megatron.ssm

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `megatron.ssm.gated-delta-rule.tilelang` | `megatron.core.ssm.gated_delta_net:chunk_gated_delta_rule` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### mcore_bridge.ssm

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `mcore_bridge.ssm.gated-delta-rule.tilelang` | `mcore_bridge.model.modules.gated_delta_net:chunk_gated_delta_rule` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### megatron_bridge.qwen3_vl_model

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `megatron.bridge.qwen3-vl.vision-recompute.bounded-chunks` | `megatron.bridge.models.qwen_vl.modelling_qwen3_vl.transformer_block:Qwen3VLVisionTransformerBlock._checkpointed_forward` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.bridge.qwen3-vl.deepstack.index-add` | `megatron.bridge.models.qwen_vl.modelling_qwen3_vl.transformer_block:Qwen3VLTransformerBlock._deepstack_process` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.bridge.qwen3-vl.attention.padding-mask` | `megatron.bridge.models.qwen_vl.modelling_qwen3_vl.attention:Qwen3VLSelfAttention.forward` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.bridge.qwen3-vl.model.forward.index-injection` | `megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model:Qwen3VLModel.forward` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### megatron_bridge.qwen3_vl_vision

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `megatron.bridge.qwen3-vl.vision.fast-pos-embed-interpolate.shape-cache` | `megatron.bridge.models.qwen_vl.modelling_qwen3_vl.vision_model:Qwen3VLVisionModel.fast_pos_embed_interpolate` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.bridge.qwen3-vl.vision.rot-pos-emb.shape-cache` | `megatron.bridge.models.qwen_vl.modelling_qwen3_vl.vision_model:Qwen3VLVisionModel.rot_pos_emb` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.bridge.qwen3-vl.vision.build-packed-seq-params.shape-cache` | `megatron.bridge.models.qwen_vl.modelling_qwen3_vl.vision_model:Qwen3VLVisionModel.build_packed_seq_params` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.bridge.qwen3-vl.vision.forward.shape-cache` | `megatron.bridge.models.qwen_vl.modelling_qwen3_vl.vision_model:Qwen3VLVisionModel.forward` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### megatron_bridge.qwen3_vl_step

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `megatron.bridge.qwen3-vl.step.get-batch.first-stage-pixels` | `megatron.bridge.models.qwen_vl.qwen3_vl_step:get_batch_from_iterator` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.bridge.qwen3-vl.step.pack-or-pad.no-host-sync` | `megatron.bridge.models.qwen_vl.qwen3_vl_step:pack_or_pad_batch_sequences` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.bridge.qwen3-vl.step.forward-step.batch-positions` | `megatron.bridge.models.qwen_vl.qwen3_vl_step:forward_step` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### megatron_bridge.qwen3_vl_data

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `megatron.bridge.padding.position-ids.mrope-3d` | `megatron.bridge.training.utils.padding_utils:pad_or_truncate_pos_to_len` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.bridge.qwen3-vl.task-encoder.mrope-batch` | `megatron.bridge.recipes.qwen_vl.data.energon.task_encoder:QwenVLTaskEncoder.batch` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.bridge.qwen3-vl.task-encoder.visual-inputs` | `megatron.bridge.recipes.qwen_vl.data.energon.task_encoder:QwenVLTaskEncoder.encode_batch` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### megatron_bridge.qwen3_vl_rope

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `megatron.bridge.qwen3-vl.rope.musa-fused` | `megatron.bridge.models.qwen_vl.modelling_qwen3_vl.rope:apply_rotary_pos_emb_absolute` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### megatron_bridge.qwen3_vl_patch_embed

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `megatron.bridge.qwen3-vl.vision.patch-embed.linear` | `megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils:Qwen3VLVisionPatchEmbed.__init__` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### megatron_bridge.energon

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `megatron.bridge.energon.provider.optional-test-loader` | `megatron.bridge.data.energon.energon_provider:EnergonProvider` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.bridge.energon.chatml.path-payloads` | `megatron.bridge.data.energon.task_encoder_utils:videohandler` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `megatron.bridge.energon.chatml.vision-root` | `megatron.bridge.data.energon.task_encoder_utils:ChatMLWebdataset.__init__` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### megatron_bridge.training

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `megatron.bridge.run-plugins.profiler.collect-shapes` | `megatron.bridge.recipes.run_plugins:_default_pytorch_profiler_converter` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### torch.checkpoint

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `torch.checkpoint.musa-live-initialization` | `torch.utils.checkpoint:_get_device_module` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |

### torch.double

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `torch.ops.softmax.double-cpu` | `torch.functional:torch.softmax` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `torch.ops.softmax.double-tensor-cpu` | `torch._tensor:Tensor.softmax` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `torch.ops.mean.double-cpu` | `torch.functional:torch.mean` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `torch.ops.mean.double-tensor-cpu` | `torch._tensor:Tensor.mean` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `torch.ops.where.double-cpu` | `torch.functional:torch.where` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `torch.ops.where.double-tensor-cpu` | `torch._tensor:Tensor.where` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `torch.ops.double.torchscript-builtins` | `torch.jit._builtins:_find_builtin` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |

### torch.export

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `torch.export.dynamic-dim-hint` | `torch.export.dynamic_shapes:Dim.DYNAMIC` | 保留旧栈；原生抽查改善，未向新栈叠加旧修复；非全面退役结论 |

### torch.ue8m0

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `torch.ops.ue8m0.to-cpu-conversion` | `torch._tensor:Tensor.to` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `torch.ops.ue8m0.float-cpu-conversion` | `torch._tensor:Tensor.float` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `torch.ops.ue8m0.copy-fp32-conversion` | `torch._tensor:Tensor.copy_` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `torch.ops.ue8m0.to-fp32-conversion` | `torch._tensor:Tensor.to` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `torch.ops.ue8m0.contiguous-bytes` | `torch._tensor:Tensor.contiguous` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `torch.ops.ue8m0.stack-bytes` | `torch._torch_docs:torch.stack` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `torch.ops.ue8m0.cat-bytes` | `torch._torch_docs:torch.cat` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |

### torch.silu

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `torch.ops.silu.bf16-fp32-intermediates` | `torch.nn.functional:silu` | 保留旧栈；待专项数值/梯度反例复核（第 5 节） |
| `torch.ops.silu.fp16-fp32-intermediates` | `torch.nn.functional:silu` | 保留旧栈；待专项数值/梯度反例复核（第 5 节） |

### torch.fx

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `torch.fx.device-literal-binding` | `torch.fx.graph:_is_from_torch` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |

### torch.ops

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `torch.ops.sdpa.empty-additive-rows` | `torch.nn.functional:scaled_dot_product_attention` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `torch.ops.sdpa.fp32-bool-mask` | `torch.nn.functional:scaled_dot_product_attention` | 保留旧栈；原生抽查改善，未向新栈叠加旧修复；非全面退役结论 |
| `torch.ops.scatter.int32-index` | `torch._tensor:Tensor.scatter` | 保留旧栈；原生抽查改善，未向新栈叠加旧修复；非全面退役结论 |
| `torch.ops.scatter.int32-index-inplace` | `torch._tensor:Tensor.scatter_` | 保留旧栈；原生抽查改善，未向新栈叠加旧修复；非全面退役结论 |
| `torch.random-sampler.musa-cpu-generator` | `torch.utils.data.sampler:RandomSampler.__iter__` | 扩展：`torch_musa >=2.7,<2.9.1,!=2.8.*` |
| `torch.ops.sdpa.half-bool-mask` | `torch.nn.functional:scaled_dot_product_attention` | 保留旧栈；原生抽查改善，未向新栈叠加旧修复；非全面退役结论 |
| `torch.ops.sdpa.short-value-pad` | `torch.nn.functional:scaled_dot_product_attention` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `torch.ops.pad.long-right-replicate` | `torch.nn.functional:pad` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `torch.ops.sdpa.flash-small-head-pad` | `torch.nn.functional:scaled_dot_product_attention` | 保留旧栈；待专项数值/梯度反例复核（第 5 节） |
| `torch.ops.sdpa.materialize-broadcast-mask` | `torch.nn.functional:scaled_dot_product_attention` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `torchada.multinomial.preserve-native-rng` | `torchada._cpp_ops:load_cpp_ops` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；`torchada >=0.1.86,<0.1.98` |
| `torch.ops.multinomial.double-selection` | `torch.functional:torch.multinomial` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `torch.ops.multinomial.double-tensor-selection` | `torch._tensor:Tensor.multinomial` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `torch.ops.sdpa.unit-stride-operands` | `torch.nn.functional:scaled_dot_product_attention` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `torch.ops.sdpa.odd-half-head-math` | `torch.nn.functional:scaled_dot_product_attention` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `torch.ops.sdpa.fp32-single-query-math` | `torch.nn.functional:scaled_dot_product_attention` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |

### torch.sdpa_flash

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `torch.ops.sdpa.flash-head256-local-fa3` | `torch.nn.functional:scaled_dot_product_attention` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；后向限制见第 5 节 |

### torch.triton

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `triton.sglang.next-power-of-two.constexpr` | `sglang.srt.utils.common:next_power_of_2` | 保留旧构建；SGLang 已有独立新变体，FLA 缺少当前设备证据 |
| `triton.sglang.next-power-of-two.constexpr.vendor-20261017` | `sglang.srt.utils.common:next_power_of_2` | 新增精确厂商快照变体；SGLang 真实导入及 constexpr/alias 通过（第 2 节） |
| `triton.fla.fp32-chunk-ieee` | `triton.runtime.jit:JITFunction.run` | 保留旧构建；SGLang 已有独立新变体，FLA 缺少当前设备证据 |

### torch.distributed

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `torch.distributed.init_process_group.musa-backend` | `torch.distributed.distributed_c10d:init_process_group` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `torch.distributed.new_group.musa-backend` | `torch.distributed.distributed_c10d:new_group` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `torch.distributed.device-mesh.cpu-gloo` | `torch.distributed.device_mesh:DeviceMesh._init_process_groups` | 保留；2.9 方法参数和字段改变，需独立变体 |

### transformers.flash_attention_probes

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.flash-attn-2.probe.rebind-integration` | `transformers.modeling_flash_attention_utils:is_flash_attn_2_available` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### transformers.flash_attention_loader

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.flash-attention.loader.failure-atomic` | `transformers.modeling_flash_attention_utils:lazy_import_flash_attention` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |

### transformers.fp8_block

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.fp8.dynamic-block-musa` | `transformers.integrations.finegrained_fp8:finegrained_fp8_linear` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.fp8.static-block-musa` | `transformers.integrations.finegrained_fp8:finegrained_fp8_linear` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.fp8.tensor-scale-musa` | `transformers.integrations.finegrained_fp8:finegrained_fp8_linear` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.fp8.experts-block-musa` | `transformers.integrations.finegrained_fp8:FP8ExpertsInterface.__getitem__` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |

### transformers.fp8_loading

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.fp8.explicit-musa-environment` | `transformers.quantizers.quantizer_finegrained_fp8:FineGrainedFP8HfQuantizer.validate_environment` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.fp8.parallel-plan-defaults` | `transformers.quantizers.quantizer_finegrained_fp8:FineGrainedFP8HfQuantizer.update_tp_plan` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |

### transformers.fp8_offload

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.fp8.offload-read-bytes` | `accelerate.utils.offload:load_offloaded_weight` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.fp8.offload-write-bytes` | `accelerate.utils.offload:offload_weight` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |

### transformers.gguf_metadata

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.gguf.distribution-version` | `transformers.utils.import_utils:_is_package_available` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |

### transformers.image_numeric

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.images.integer-normalization-values` | `transformers.image_processing_utils:BaseImageProcessor.preprocess` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |

### transformers.hub_kernels

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.hub-kernels.empty-user-agent` | `kernels.utils:_get_hf_api` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.hub-kernels.causal-conv1d-mapping` | `transformers.integrations.hub_kernels:_HUB_KERNEL_MAPPING` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.hub-kernels.fla-cpu-fallback` | `transformers.integrations.hub_kernels:use_kernel_func_from_hub_with_fallback` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.deepgemm.fp8-padding-bytes` | `transformers.integrations.deepgemm:_pad_for_deepgemm` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |

### transformers.local_flash_attention

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.flash-attention.fa2-local-mate` | `transformers.modeling_flash_attention_utils:_lazy_imports` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.granite-swa.local-fa3-compatibility` | `transformers.models.granite_swa.modeling_granite_swa:GraniteSWAPreTrainedModel._compatible_flash_implementations` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.granitemoe-swa.local-fa3-compatibility` | `transformers.models.granitemoe_swa.modeling_granitemoe_swa:GraniteMoeSWAPreTrainedModel._compatible_flash_implementations` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.gpt-oss.local-fa3-compatibility` | `transformers.models.gpt_oss.modeling_gpt_oss:GptOssPreTrainedModel._compatible_flash_implementations` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |

### transformers.mamba2

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.mamba2.musa-kernel-method-fallback` | `transformers.models.mamba2.modeling_mamba2:Mamba2Mixer.__init__` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |

### transformers.mimo_flash_attention

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.flash-attention.wide-value-head` | `transformers.integrations.flash_attention:flash_attention_forward` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.mimo-v2-flash.local-fa3-compatibility` | `transformers.models.mimo_v2_flash.modeling_mimo_v2_flash:MiMoV2FlashPreTrainedModel._compatible_flash_implementations` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |

### transformers.model_initialization

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.ibert.quant.fixed-point-double-round` | `transformers.models.ibert.quant_modules:FixedPointMul.forward` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.ibert.quant.residual-gradient-slot` | `transformers.models.ibert.quant_modules:FixedPointMul.backward` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.oneformer.loss.contiguous-cross-entropy` | `transformers.models.oneformer.modeling_oneformer:OneFormerLoss.loss_contrastive` | 保留旧栈；待专项数值/梯度反例复核（第 5 节） |
| `transformers.oneformer.loss.double-exp` | `transformers.models.oneformer.modeling_oneformer:OneFormerLoss.loss_contrastive` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.bamba.initialize.log-arange-promotion` | `transformers.models.bamba.modeling_bamba:BambaPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.falcon_h1.initialize.log-arange-promotion` | `transformers.models.falcon_h1.modeling_falcon_h1:FalconH1PreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.jamba.initialize.log-arange-promotion` | `transformers.models.jamba.modeling_jamba:JambaPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.nemotron_h.initialize.log-arange-promotion` | `transformers.models.nemotron_h.modeling_nemotron_h:NemotronHPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.zamba2.initialize.log-arange-promotion` | `transformers.models.zamba2.modeling_zamba2:Zamba2PreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.jamba.construct.log-arange-promotion` | `transformers.models.jamba.modeling_jamba:JambaMambaMixer.__init__` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.glpn.silog.integer-target` | `transformers.models.glpn.modeling_glpn:SiLogLoss.forward` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.gemma3n.initialize.half-constant-buffers` | `transformers.models.gemma3n.modeling_gemma3n:Gemma3nPreTrainedModel._init_weights` | 保留旧栈；原生抽查改善，未向新栈叠加旧修复；非全面退役结论 |
| `transformers.reformer.initialize.half-constant-buffers` | `transformers.models.reformer.modeling_reformer:ReformerPreTrainedModel._init_weights` | 保留旧栈；原生抽查改善，未向新栈叠加旧修复；非全面退役结论 |

### transformers.model_loading

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.loading.empty-no-split-balance` | `transformers.integrations.accelerate:get_balanced_memory` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.loading.single-device-map-metadata` | `transformers.modeling_utils:PreTrainedModel._finalize_model_loading` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.loading.single-device-map-qwen4-boundary` | `transformers.models.qwen4_exp.modeling_qwen4_exp:PreTrainedModel._finalize_model_loading` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.loading.single-device-map-layers-boundary` | `transformers.modeling_layers:PreTrainedModel._finalize_model_loading` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.loading.offload-bfs-fallback` | `transformers.integrations.accelerate:_get_device_map` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.timm-wrapper.offload-execution-device` | `transformers.models.timm_wrapper.modeling_timm_wrapper:TimmWrapperPreTrainedModel.device` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.loading.tied-disk-index` | `transformers.integrations.accelerate:accelerate_dispatch` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |

### transformers.model_shapes

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.inkling.scale-plan.cpu-context` | `transformers.models.inkling.modeling_inkling:plan_out_scales` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.granite_speech.projector.window-batch` | `transformers.models.granite_speech.modeling_granite_speech:GraniteSpeechEncoderProjector.forward` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.granite_speech_plus.projector.window-batch` | `transformers.models.granite_speech_plus.modeling_granite_speech_plus:GraniteSpeechPlusEncoderProjector.forward` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.vit-mae.masking.fp64-noise-sort` | `transformers.models.vit_mae.modeling_vit_mae:ViTMAEEmbeddings.random_masking` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.glm5-next.topk-mask.int64-indices` | `transformers.models.glm5_next.modeling_glm5_next:Glm5NextTextAttention.build_attention_mask_from_topk` | 保留旧栈；原生抽查改善，未向新栈叠加旧修复；非全面退役结论 |
| `transformers.zaya.qk-norm.contiguous-operand` | `transformers.models.zaya.modeling_zaya:ZayaQKNorm.forward` | 保留旧栈；待专项数值/梯度反例复核（第 5 节） |
| `transformers.qwen4-exp.qsa.cpu-scatter-indices` | `transformers.models.qwen4_exp.modeling_qwen4_exp:Qwen4ExpTextQSAIndexer.forward` | 保留旧栈；原生抽查改善，未向新栈叠加旧修复；非全面退役结论 |
| `transformers.qwen4-exp.eager.masked-rows` | `transformers.models.qwen4_exp.modeling_qwen4_exp:eager_attention_forward` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.patchtst.batchnorm.contiguous-input` | `transformers.models.patchtst.modeling_patchtst:PatchTSTBatchNorm.forward` | 保留旧栈；待专项数值/梯度反例复核（第 5 节） |
| `transformers.deepseek-v3.router.valid-topk-indices` | `transformers.models.deepseek_v3.modeling_deepseek_v3:DeepseekV3TopkRouter.forward` | 保留旧栈；待专项数值/梯度反例复核（第 5 节） |
| `transformers.kimi-k25.position.weighted-bags` | `transformers.models.kimi_k25.modeling_kimi_k25:Kimi_K25VisionPositionEmbeddings.forward` | 保留旧栈；待专项数值/梯度反例复核（第 5 节） |
| `transformers.eomt.sdpa.fp32-additive-mask` | `transformers.models.eomt.modeling_eomt:EomtAttention.forward` | 保留旧栈；待专项数值/梯度反例复核（第 5 节） |
| `transformers.bark.flash.cache-head-layout` | `transformers.models.bark.modeling_bark:BarkSelfFlashAttention2.forward` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.moshi.eager.missing-causal-mask` | `transformers.models.moshi.modeling_moshi:MoshiModel.forward` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.gemma4.ple.scalar-opmath` | `transformers.models.gemma4.modeling_gemma4:Gemma4TextModel.project_per_layer_inputs` | 保留旧栈；待专项数值/梯度反例复核（第 5 节） |
| `transformers.lightglue.matching.max-layout` | `transformers.models.lightglue.modeling_lightglue:get_matches_from_scores` | 保留旧栈；待专项数值/梯度反例复核（第 5 节） |
| `transformers.superglue.matching.max-layout` | `transformers.models.superglue.modeling_superglue:SuperGlueForKeypointMatching._match_image_pair` | 保留旧栈；待专项数值/梯度反例复核（第 5 节） |

### transformers.moe_counts

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.moe.grouped-experts.deterministic-counts` | `transformers.integrations.moe:grouped_mm_experts_forward` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.moe.grouped-experts.registry-binding` | `transformers.integrations.moe:ExpertsInterface.get_interface` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |

### transformers.position_embeddings

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.deimv2.position-embedding.cpu-fp64` | `transformers.models.deimv2.modeling_deimv2:build_2d_sinusoidal_position_embedding` | 保留旧栈；原生抽查改善，未向新栈叠加旧修复；非全面退役结论 |
| `transformers.d_fine.position-embedding.cpu-fp64` | `transformers.models.d_fine.modeling_d_fine:build_2d_sinusoidal_position_embedding` | 保留旧栈；原生抽查改善，未向新栈叠加旧修复；非全面退役结论 |
| `transformers.pp_doclayout_v2.position-embedding.cpu-fp64` | `transformers.models.pp_doclayout_v2.modeling_pp_doclayout_v2:build_2d_sinusoidal_position_embedding` | 保留旧栈；原生抽查改善，未向新栈叠加旧修复；非全面退役结论 |
| `transformers.pp_doclayout_v3.position-embedding.cpu-fp64` | `transformers.models.pp_doclayout_v3.modeling_pp_doclayout_v3:build_2d_sinusoidal_position_embedding` | 保留旧栈；原生抽查改善，未向新栈叠加旧修复；非全面退役结论 |
| `transformers.rt_detr.position-embedding.cpu-fp64` | `transformers.models.rt_detr.modeling_rt_detr:build_2d_sinusoidal_position_embedding` | 保留旧栈；原生抽查改善，未向新栈叠加旧修复；非全面退役结论 |
| `transformers.rt_detr_v2.position-embedding.cpu-fp64` | `transformers.models.rt_detr_v2.modeling_rt_detr_v2:build_2d_sinusoidal_position_embedding` | 保留旧栈；原生抽查改善，未向新栈叠加旧修复；非全面退役结论 |
| `transformers.vit_mae.position-embedding.cpu-fp64` | `transformers.models.vit_mae.modeling_vit_mae:build_2d_sinusoidal_position_embedding` | 保留旧栈；原生抽查改善，未向新栈叠加旧修复；非全面退役结论 |
| `transformers.pp_doclayout_v2.relation-buffer.device` | `transformers.models.pp_doclayout_v2.modeling_pp_doclayout_v2:PPDocLayoutV2PreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.diffusion-gemma.rope.linear-constants` | `transformers.models.diffusion_gemma.modeling_diffusion_gemma:DiffusionGemmaTextRotaryEmbedding.__init__` | 保留旧栈；待专项数值/梯度反例复核（第 5 节） |
| `transformers.diffusion-gemma.rope.fp32-outer-product` | `transformers.models.diffusion_gemma.modeling_diffusion_gemma:DiffusionGemmaTextRotaryEmbedding.forward` | 保留旧栈；待专项数值/梯度反例复核（第 5 节） |

### transformers.qwen35

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.qwen3_5.gated-delta-rule.tilelang` | `transformers.models.qwen3_5.modeling_qwen3_5:torch_chunk_gated_delta_rule` | 保留；本绑定要求 HF>=5.19；当前5.16.1与缺失的可选 provider 不构成下调依据 |
| `transformers.qwen3_5_moe.gated-delta-rule.tilelang` | `transformers.models.qwen3_5_moe.modeling_qwen3_5_moe:torch_chunk_gated_delta_rule` | 保留；本绑定要求 HF>=5.19；当前5.16.1与缺失的可选 provider 不构成下调依据 |

### transformers.resize_embeddings

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.zero3.resize.tied-bias-shape` | `transformers.modeling_utils:PreTrainedModel._copy_lm_head_original_to_resized` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.zero3.resize.partitioner-boundary` | `deepspeed.runtime.zero.partition_parameters` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.diffusion-gemma.zero3.resize-tied-embeddings` | `transformers.models.diffusion_gemma.modeling_diffusion_gemma:DiffusionGemmaPreTrainedModel._get_resized_embeddings` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |

### transformers.dtensor_compat

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.dtensor.shard-size-offset` | `transformers.distributed.sharding_utils` | 保留；2.9 方法已存在，HF 自行别名；旧 helper 不适用 |
| `transformers.dtensor.strided-shard.classification` | `transformers.distributed.sharding_utils:DtensorShardOperation.shard_tensor` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |

### transformers.zero_init

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.zero3.initialize.gather-parameters` | `transformers.modeling_utils:PreTrainedModel._initialize_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.zero3.initialize.partitioner-boundary` | `deepspeed.runtime.zero.partition_parameters` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.zero3.from-config.reuse-outer-init` | `transformers.modeling_utils:PreTrainedModel._from_config` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.zero3.from-config.partitioner-boundary` | `deepspeed.runtime.zero.partition_parameters` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.funnel.zero3.initialize-child-parameters` | `transformers.models.funnel.modeling_funnel:FunnelPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.t5gemma.zero3.initialize-child-parameters` | `transformers.models.t5gemma.modeling_t5gemma:T5GemmaPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.sew.zero3.initialize-nested-gather` | `transformers.models.sew.modeling_sew:SEWPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.sew_d.zero3.initialize-nested-gather` | `transformers.models.sew_d.modeling_sew_d:SEWDPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.hubert.zero3.initialize-nested-gather` | `transformers.models.hubert.modeling_hubert:HubertPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.patchtst.zero3.initialize-nested-gather` | `transformers.models.patchtst.modeling_patchtst:PatchTSTPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.siglip.zero3.initialize-child-parameters` | `transformers.models.siglip.modeling_siglip:SiglipPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.d-fine.zero3.frozen-batch-norm` | `transformers.models.d_fine.modeling_d_fine:replace_batch_norm` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.deformable-detr.zero3.frozen-batch-norm` | `transformers.models.deformable_detr.modeling_deformable_detr:replace_batch_norm` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.pp-doclayout-v3.zero3.frozen-batch-norm` | `transformers.models.pp_doclayout_v3.modeling_pp_doclayout_v3:replace_batch_norm` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.rt-detr.zero3.frozen-batch-norm` | `transformers.models.rt_detr.modeling_rt_detr:replace_batch_norm` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.d-fine.zero3.initialize-detector-children` | `transformers.models.d_fine.modeling_d_fine:DFinePreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.deformable-detr.zero3.initialize-detector-children` | `transformers.models.deformable_detr.modeling_deformable_detr:DeformableDetrPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.pp-doclayout-v3.zero3.initialize-detector-children` | `transformers.models.pp_doclayout_v3.modeling_pp_doclayout_v3:PPDocLayoutV3PreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.rt-detr.zero3.initialize-detector-children` | `transformers.models.rt_detr.modeling_rt_detr:RTDetrPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.blt.zero3.initialize-child-projections` | `transformers.models.blt.modeling_blt:BltPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.detr.zero3.frozen-batch-norm` | `transformers.models.detr.modeling_detr:replace_batch_norm` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.conditional-detr.zero3.frozen-batch-norm` | `transformers.models.conditional_detr.modeling_conditional_detr:replace_batch_norm` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.dab-detr.zero3.frozen-batch-norm` | `transformers.models.dab_detr.modeling_dab_detr:replace_batch_norm` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.table-transformer.zero3.frozen-batch-norm` | `transformers.models.table_transformer.modeling_table_transformer:replace_batch_norm` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.rt-detr-v2.zero3.frozen-batch-norm` | `transformers.models.rt_detr_v2.modeling_rt_detr_v2:replace_batch_norm` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.rt-detr-v2.zero3.initialize-detector-children` | `transformers.models.rt_detr_v2.modeling_rt_detr_v2:RTDetrV2PreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |

### transformers.zero_init_shapes

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.t5gemma2.zero3.initialize-shape-children` | `transformers.models.t5gemma2.modeling_t5gemma2:T5Gemma2PreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.whisper.zero3.initialize-shape-children` | `transformers.models.whisper.modeling_whisper:WhisperPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.siglip2.zero3.initialize-shape-children` | `transformers.models.siglip2.modeling_siglip2:Siglip2PreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.unispeech-sat.zero3.initialize-audio-children` | `transformers.models.unispeech_sat.modeling_unispeech_sat:UniSpeechSatPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.wav2vec2.zero3.initialize-audio-children` | `transformers.models.wav2vec2.modeling_wav2vec2:Wav2Vec2PreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.wav2vec2-conformer.zero3.initialize-audio-children` | `transformers.models.wav2vec2_conformer.modeling_wav2vec2_conformer:Wav2Vec2ConformerPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.mamba.zero3.initialize-state-parameters` | `transformers.models.mamba.modeling_mamba:MambaMixer.init_mamba_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.mamba.zero3.initialize-parent-projections` | `transformers.models.mamba.modeling_mamba:MambaPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.omdet-turbo.zero3.initialize-child-parameters` | `transformers.models.omdet_turbo.modeling_omdet_turbo:OmDetTurboPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.grounding-dino.zero3.initialize-child-parameters` | `transformers.models.grounding_dino.modeling_grounding_dino:GroundingDinoPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.mm-grounding-dino.zero3.initialize-child-parameters` | `transformers.models.mm_grounding_dino.modeling_mm_grounding_dino:MMGroundingDinoPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.maskformer.zero3.initialize-detr-children` | `transformers.models.maskformer.modeling_maskformer:MaskFormerDetrPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.maskformer.zero3.initialize-main-children` | `transformers.models.maskformer.modeling_maskformer:MaskFormerPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.detr.zero3.initialize-child-parameters` | `transformers.models.detr.modeling_detr:DetrPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.conditional-detr.zero3.initialize-child-parameters` | `transformers.models.conditional_detr.modeling_conditional_detr:ConditionalDetrPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.dab-detr.zero3.initialize-child-parameters` | `transformers.models.dab_detr.modeling_dab_detr:DabDetrPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.chinese-clip.zero3.initialize-child-parameters` | `transformers.models.chinese_clip.modeling_chinese_clip:ChineseCLIPPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.unispeech.zero3.initialize-audio-children` | `transformers.models.unispeech.modeling_unispeech:UniSpeechPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.wavlm.zero3.initialize-audio-children` | `transformers.models.wavlm.modeling_wavlm:WavLMPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.falcon-mamba.zero3.initialize-state-parameters` | `transformers.models.falcon_mamba.modeling_falcon_mamba:FalconMambaMixer.init_falcon_mamba_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.falcon-mamba.zero3.initialize-parent-projections` | `transformers.models.falcon_mamba.modeling_falcon_mamba:FalconMambaPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.table-transformer.zero3.initialize-position-children` | `transformers.models.table_transformer.modeling_table_transformer:TableTransformerPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.lw-detr.zero3.initialize-child-parameters` | `transformers.models.lw_detr.modeling_lw_detr:LwDetrPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.mask2former.zero3.initialize-child-parameters` | `transformers.models.mask2former.modeling_mask2former:Mask2FormerPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.oneformer.zero3.initialize-child-parameters` | `transformers.models.oneformer.modeling_oneformer:OneFormerPreTrainedModel._init_weights` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |
| `transformers.oneformer.zero3.clone-query-parameters` | `transformers.models.oneformer.modeling_oneformer:_get_clones` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF/DS 初始化协议不变；模型级设备覆盖有限 |

### transformers.asr_inputs

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.asr.preserve-input-dict` | `transformers.pipelines.automatic_speech_recognition:AutomaticSpeechRecognitionPipeline.preprocess` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |

### transformers.audio_decode

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.audio.video-pyav-auto` | `transformers.audio_utils:load_audio` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |

### transformers.audio_quantization

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.wav2vec2.perplexity-contiguous-reduction` | `transformers.models.wav2vec2.modeling_wav2vec2:Wav2Vec2GumbelVectorQuantizer._compute_perplexity` | 保留旧栈；待专项数值/梯度反例复核（第 5 节） |

### transformers.buffer_planning

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.loading.nested-buffer-work-queue` | `transformers.integrations.accelerate:_init_infer_auto_device_map` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.loading.accelerate-buffer-work-queue` | `accelerate.utils.modeling:_init_infer_auto_device_map` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |
| `transformers.loading.accelerate-bool-storage-size` | `accelerate.utils.modeling:dtype_byte_size` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；HF5.16.1 目标源码一致，按第 2 节分别核对底层契约 |

### transformers.rms_norm

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `transformers.qwen3-vl.text-rms-norm.fused-torch` | `transformers.models.qwen3_vl.modeling_qwen3_vl:Qwen3VLTextRMSNorm.forward` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### peft

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `peft.lora.torchao-probe.version-compat` | `peft.import_utils:is_torchao_available` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |

### deepspeed

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `deepspeed.cpu-adam.musa-cpu-jit` | `deepspeed.ops.op_builder.cpu_adam:CPUAdamBuilder.jit_load` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `deepspeed.lr-scheduler.zero-warmup-initial-lr` | `deepspeed.runtime.lr_schedules:WarmupLR.get_lr` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `deepspeed.lr-scheduler.zero-warmup` | `deepspeed.runtime.lr_schedules:WarmupLR.__init__` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `deepspeed.accelerator.musa-fp16-capability` | `deepspeed.accelerator.cuda_accelerator:CUDA_Accelerator.is_fp16_supported` | 扩展：`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `deepspeed.zero.grad-norm.fp32` | `deepspeed.runtime.zero.utils:get_norm_dtype` | 保留；无本次升级组件的排除门控，仍遵守原框架门控/工厂探针；未另行宣称设备验收 |
| `deepspeed.fused-adam.local-musa-apex` | `deepspeed.ops.op_builder.fused_adam:FusedAdamBuilder.load` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |
| `deepspeed.fused-adam.musa-builder-apex` | `deepspeed.ops.op_builder.musa.fused_adam:FusedAdamBuilder.load` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*` |

### mate

| 补丁 ID | 目标 / 导入边界 | 本轮决策与依据 |
|---|---|---|
| `mate.attention.learnable-sink-gradient` | `mate.mha_interface:flash_attn_varlen_func` | 扩展：`torch >=2.7.1,<2.9.1,!=2.8.*`；`torch_musa >=2.7.1,<2.9.1,!=2.8.*`；后向限制见第 5 节 |
