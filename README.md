# training-musa-adaptor

[English](README.en.md) · [文档导航](docs/README.md) · [贡献指南](CONTRIBUTING.md)

让上游训练框架在摩尔线程 MUSA GPU 上运行的 Python 运行时适配库。它在框架导入时，
为指定函数、方法和初始化边界应用兼容性修复，并在已接入的调用点选择适用的计算实现。
你继续使用原有模型、训练入口和配置，无需维护一份修改过的上游源码。

适配范围包括 PyTorch 设备接口与算子、Transformers、Megatron-Core、Transformer Engine、
DeepSpeed、PEFT，以及 Megatron-Bridge / mcore-bridge 的指定调用点。
**支持以具体补丁、软件栈和负载为单位**：参见[能力与兼容性](docs/compatibility.md)和
[逐 ID 验证台账](docs/PATCH_LEDGER.md)。安装本库并不代表所有模型或训练模式都已验证。

RC5 的选定非 FP8 补丁使用经过核查的版本范围；独立 Core/Bridge 导入、接口修复及仍开放的 graph / MATE 配套问题见[本轮 UT 记录](docs/archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)。

## 功能与工作方式

| 需求 | 本库提供的机制 |
|---|---|
| 原有代码使用 CUDA 风格设备接口 | 通过 torchada 接入 MUSA，补齐经过验证的设备接口契约 |
| 框架或算子在 MUSA 上存在特定缺口 | 按版本、设备和输入条件应用局部补丁，保留其他输入的原路径 |
| 同一调用点有多个计算实现 | 在执行前检查能力，按配置选择 attention 实现；执行错误原样传播 |
| 排查或逐项验证适配行为 | 按 suite / 补丁 ID 选择，查询状态、原因和有效配置 |
| 开发、测试和维护补丁 | 显式注册、延迟加载、目标所有权保护与有边界的撤销 |

安装后，PyTorch 可以通过 `torch.backends` entry point 激活适配器。
**自动加载默认按白名单识别 ms-swift / Megatron-Bridge；也可用 `TRAINING_MUSA_ADAPTOR_AUTOLOAD=1` 强制开启或 `0` 关闭。
激活后，引擎监听相关模块的真实导入边界：导入前运行准备 Hook，导入后替换目标属性。
普通框架模块若在自身导入过程中首次加载 torch，已声明的属性补丁也会在该导入完成前交付。
自定义导入 spec 和已错过的导入前 Hook 仍需提前显式安装。仅 `import training_musa_adaptor`
不会安装补丁。详见[架构与生命周期](docs/design.md)。

**Miles 自动激活排除：** 若 `MILES_MUSA_PATCH_AT_STARTUP` 为 `1/true/yes/miles`，
或激活前已有 `miles` / `miles.*` 模块进入导入链，则自动通道保持未激活，即使 Miles
间接导入 Bridge 或设置了 `AUTOLOAD=1`。只安装 Miles 不触发排除；包本身仍可导入。
显式 `tma.install()` 保留为手动入口；已经激活后再导入 Miles 不会自动撤销补丁。
使用 Miles 启动标记应在 Python / Ray worker 启动前设置，详见[配置说明](docs/configuration.md#启动与冻结)。

## 快速上手

### 1. 准备环境并安装

使用 Python **3.10+**，在训练所用解释器中预先安装相互匹配的 MUSA 驱动、`torch`、
`torch_musa`、`torchada` 和目标框架。可选加速库由实际路径决定。
本库不代为安装或升级厂商软件栈；轻量依赖为 `packaging`，Python 3.10 另需 `tomli`。

在本仓库根目录执行：

```bash
python3 -m pip install --no-deps .
python3 -m training_musa_adaptor list --suites
python3 -m training_musa_adaptor config
```

开发安装用 `--no-deps -e .`。单独设置 `PYTHONPATH` 不会安装自动加载 entry point。
各 worker 应使用一致的软件栈和配置。

### 2. 在新进程中检查一个真实调用点

下面的示例需要包含 Qwen3-VL 的适用 Transformers 版本，不下载模型，也不需要 Megatron。
它检查自动激活及一次前反向；完整数值比较见 [RMSNorm 测试](tests/integration/test_rms_norm_musa.py)。

```bash
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=1
python3 - <<'PY'
import torch
import torch_musa
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRMSNorm
import training_musa_adaptor as tma

assert torch.musa.is_available(), "请检查 MUSA 运行时和可见设备"
patch_id = "transformers.qwen3-vl.text-rms-norm.fused-torch"
assert tma.is_applied(patch_id), tma.report()
norm = Qwen3VLTextRMSNorm(128).to(device="musa", dtype=torch.bfloat16)
x = torch.randn(2, 8, 128, device="musa", dtype=torch.bfloat16, requires_grad=True)
y = norm(x)
y.float().square().mean().backward()
assert torch.isfinite(y).all().item()
assert torch.isfinite(x.grad).all().item()
print("MUSA RMSNorm forward/backward OK")
PY
```

### 3. 启动原有训练任务

保持 `TRAINING_MUSA_ADAPTOR_AUTOLOAD=1`，在同一环境执行原有 `python` 或 `torchrun`
命令；每个 worker 独立激活。也可以在自定义入口中、导入目标框架之前显式安装：

```python
import training_musa_adaptor as tma

tma.install()  # 自动加载关闭时也可用
# 随后导入并使用目标框架。
```

Megatron-Bridge Qwen3-VL 示例支持 **0.4.2 和 0.6.2**，预检分别使用 [0.4.2 SOP](docs/archive/MEGATRON_BRIDGE_QWEN_SOP_2026-10-26.md) 和 [0.6.2 SOP](docs/archive/MEGATRON_BRIDGE_QWEN_SOP_2026-11-03.md)。

[Qwen3 文本 SFT 示例](examples/megatron_bridge/qwen3_sft/README.md)使用原始 Bridge **0.6.2**，
提供 Qwen3-30B-A3B 的 Adam/Muon 配置、Tulu 3 清洗、单机/多机启动及权重 roundtrip 脚本。

框架接入和训练边界见[Transformers 指南](docs/guides/transformers.md)及
[Megatron-Bridge Qwen3-VL 示例](examples/megatron_bridge/qwen3_vl/README.md)及
[Qwen3.5 系列专用训练示例](examples/megatron_bridge/qwen35_vl/README.md)。
Qwen3.5 示例提供独立 Python / bash 入口，默认 Qwen3.5-4B、8 卡 TP=2 / PP=1，
并记录 Qwen3.8-27B 与 Qwen3.5-35B-A3B 的启动配置和历史 1000 步压测结果。
ms-swift 的视频 SFT、文本 CPT / DPO 见 [快速开始](examples/ms_swift/README.md)。使用依赖已配齐的更新版镜像，核对预装包后直接运行，不再执行 pip 安装或 constraints 补依赖。
RC5 更新版预装镜像的环境预检与拉起步骤见 [环境 SOP](docs/archive/MEGATRON_BRIDGE_QWEN_SOP_2026-10-26.md)；RC5 旧版镜像（2026-10-16）的记录见 [RC5 旧版 SOP](docs/archive/MEGATRON_BRIDGE_RC5_QWEN_EXAMPLE_2026-10-19.md) 与 [10-19 验证记录](docs/archive/RC5_ENV_VALIDATION_2026-10-19.md)。

FP8 专家 `batched_mm` / `grouped_mm` 提供限定的 MUSA 动态 block 组合路径；适用条件、梯度边界与性能成本见[验收记录](docs/archive/TRANSFORMERS_MUSA_FP8_EXPERT_BLOCK_2026-10-11.md)。

## 配置

配置优先级为 **默认值 < 显式 TOML < 环境变量**；首次相关执行边界冻结配置，显式
`install()` 立即冻结。变更配置后使用新进程。无需配置文件也可以使用默认集合。

| 常用变量 | 默认值 | 用途 |
|---|---|---|
| `TRAINING_MUSA_ADAPTOR_ENABLED` | `1` | 总开关；`0` 同时关闭自动和显式激活 |
| `TRAINING_MUSA_ADAPTOR_AUTOLOAD` | `auto` | 自动识别 ms-swift / Megatron-Bridge；`0` 关闭，`1` 强制开启；Miles 排除优先于自动激活 |
| `TRAINING_MUSA_ADAPTOR_CONFIG` | 未设置 | 指定 TOML 文件，无隐式文件搜索 |
| `TRAINING_MUSA_ADAPTOR_DISABLE` | 空 | 排除补丁 ID 或 suite |
| `TRAINING_MUSA_ADAPTOR_ONLY` | 空 | 白名单；非空时忽略 DISABLE，不自动启用依赖 |
| `TRAINING_MUSA_ADAPTOR_DEBUG` | `0` | 以 INFO 记录补丁状态，应用需配置日志输出 |

例如，排除一个补丁或查看 Torch 计算适配集合：

```bash
export TRAINING_MUSA_ADAPTOR_DISABLE=transformers.qwen3-vl.text-rms-norm.fused-torch
python3 -m training_musa_adaptor list --suite torch_ops
```

完整字段、suite 边界、attention 策略和优先级示例见[配置参考](docs/configuration.md)。
`ms_swift` 管理 Swift 的 host 控制同步，`flash_attn` 管理已核实 vendor 版本的 dense GQA
梯度修复；它们与框架训练功能分开选择。逐版本与设备验收见[补丁台账](docs/PATCH_LEDGER.md)。
可直接复制[带注释的 TOML 样例](examples/configs/training-musa-adaptor.toml)。

## 诊断与验证

```bash
python3 -m training_musa_adaptor list             # 所有注册补丁及目标
python3 -m training_musa_adaptor list --suites    # 可配置的 suite 与补丁数
python3 -m training_musa_adaptor config          # 当前环境的有效配置
python3 -m training_musa_adaptor report --json   # 当前 CLI 进程的状态
```

CLI 无法读取另一个训练进程的状态。要确认训练中的行为，在实际 worker 内调用：

```python
import json
import training_musa_adaptor as tma

print(json.dumps(tma.report(), indent=2, default=str))
```

`applied` 表示目标绑定或 Hook 已安装，不代表每个输入都使用加速 kernel。
`pending / skipped / failed` 的区别、导入顺序、版本门控和撤销限制见
[诊断与排障](docs/troubleshooting.md)。

Accelerate 1.12 在设备探针报告 MUSA、实际索引工厂仍为 CPU 且未提供 generator 时，
由 `accelerate` 套件在 `SeedableRandomSampler` 边界创建 CPU generator，保留 seed/epoch。
真实 MUSA 工厂保留 MUSA generator；Torch 2.9 的已有 RandomSampler 适配也按工厂区分。
已有 generator 和非 MUSA 默认设备保持原行为；门控限定 Torch-MUSA 2.9.0 线。
具体源码与设备验证范围见[补丁台账](docs/PATCH_LEDGER.md)。

## 开发与验证范围

当前 Zaya Q/K norm 的 2.9 变体保留输出 dtype/布局，以 FP64 中间计算修复小范数梯度
误差。普通一阶训练使用融合设备 kernel，高阶梯度与函数变换使用设备端可微规则。
算子级已验证 MUSA eager 和 Inductor；整模型仍遵循上游编译/静态缓存限制。调试用 `torch.compile(..., backend="eager")` 会执行
vendor FP64 ATen 的 CPU 回退，不属于全设备路径。其他 compiler backend 未作同等承诺。

在已审查的 MUSA-only 2.9 构建上，`torch.compiler.cudagraph_mark_step_begin()` 会推进
原生 MUSA graph 的迭代计数器，使同一逻辑迭代内的多个 compiled 调用可以共享状态。
它保留原生迭代边界语义，不自动保留跨迭代输出；请在创建 compiled 函数前启用 adaptor。
CUDA/HIP 构建和第三方公共 marker 保留原入口。

已审查的 torch_musa 2.9.0 FusedAdamW 变体会将新建的 step 标量明确分配在 CPU，
因此 local/global MUSA 默认设备不会改变其主机计数器位置；动量仍跟随参数。
补丁核对源码、字节码与调用契约；每组更新内核前检查计数器必须为 CPU float32
单元素 strided tensor，不合约状态明确报错。独立 `cpu-step-restore` 变体使原生旧格式
计数器转换在 MUSA 默认设备下仍创建 CPU tensor，保留 `super()`、hooks 和子类行为。
不修改安装文件或默认设备，不为 tensor 格式 checkpoint 自动迁移设备；跨优化器
状态互换和优化器图捕获仍未承诺支持。源码未知时不应用。

针对已审查的 MUSA `flash-attn 2.8.3.post2`（该版本已原生支持宽度为 8 的倍数的不等长 dense
causal，但仍拒绝 4/12 等其他宽度），FA2 不等长 dense Q/K 适配保持原生 flash
kernel：单 token causal 解码使用 packed noncausal，多 query causal 通过对齐 Q 恢复
右下 causal 语义。后者在 Q 短于 K 时会增加计算，可能接近 K² 工作量；没有吞吐提升承诺。
该变体只覆盖明确验证的 dtype/head width 和普通全窗口请求，不扩展 softcap、dropout、
辅助返回值。已验证这些 dense unequal 路线预热后的原生图捕获及输入/上游梯度变化后的
输出与 Q/K/V 梯度重放；不代表任意 packed、编译或 KV-cache 捕获支持。精确门控与验证范围见[实施记录](docs/archive/HF29_PATCH_IMPLEMENTATION_2026-10-19.md)。

独立的 `transformers.flash-attention.fa2-features.musa` 为已核对的 native FA2 provider
补充 dense softcap/window 和 packed causal/softcap/window。它使用 MTGPU Triton
分块在线 softmax 与无 atomic 的 GQA 后向，不物化完整注意力矩阵；未知 provider、
非目标设备/dtype、dropout、辅助返回值、ALiBi 和 paged block table 仍交原入口。
packed offsets 与最大长度须满足原生 FA2 数据契约。HF 必须能够加载本地 FA2；
单独 ONLY 此 ID 不会自动启用通用 CUDA-to-MUSA 接口兼容，也不隐式启用其他 patch。

Torch/MUSA 2.9 的 `triton.fla.fp32-chunk-ieee.torch29` 仅在 `mudnn.allow_tf32=False`
时，为已审计的八个 FLA GDN/common FP32、BT=64 kernel 使用 IEEE 编译选项，
修复 Qwen3-Next 单 token 与 chunk 缓存续算的精度差异。显式 Triton 精度选择保留，
旧2.7变体和 KDA 专用范围不变；首次前后向可能需要数分钟 JIT 编译。



在已审查的 Torch 2.9.0.post1（`0fabc3ba`）/torch_musa 2.9.0.post1 构建上，
graph tree 的 TLS 修复会在首次相关导入时编译并缓存一个小型主机 C++ 扩展，
需要可用的 C++ 编译器和 Ninja，不安装或升级这些工具。扩展源文件随 wheel 提供，
不修改已安装的 Torch；必须在 graph 模块导入前启用。其验证边界见
[2.9 实施记录](docs/archive/HF29_PATCH_IMPLEMENTATION_2026-10-19.md)。

针对缺少 PNG/JPEG codec 的 `torchvision 0.22.1+6b25dcc` 构建，HF 图片及检测标注
别名可使用受限 CPU 解码兼容：需要已有 Pillow 的 JPEG/zlib 支持；16-bit 彩色或
灰度-alpha PNG 还需要已有 OpenCV，且仅该分支导入它。不会安装/升级这些依赖。
支持 JPEG/PNG 的 RGB、UNCHANGED 模式，保留位深和显式 EXIF 策略；其他格式/模式
及 Pillow 宽松截断策略交回原入口。torchvision 的公开函数不替换。验证边界见
[2.9 实施记录](docs/archive/HF29_PATCH_IMPLEMENTATION_2026-10-19.md)。

从[贡献指南](CONTRIBUTING.md)了解代码布局、补丁作者接口和检查入口。
commit / push 的 CI 子进程在 Linux 上默认预留 4 个物理核及其超线程，使用其余允许的 CPU、单线程数学库和
2 个编译 / Black worker，并降低 CPU 调度优先级。可通过 `TMA_CI_RESERVED_CORES`、`TMA_CI_MAX_CPUS`、
`TMA_CI_NUM_THREADS` 调整；说明见 [CI 资源限制](docs/testing.md#ci-资源限制)。
具体环境下的验证状态由[台账](docs/PATCH_LEDGER.md)维护；历史实验和 review 保存在
[证据归档](docs/archive/README.md)，不是新用户的必读材料。

数值、梯度、RNG、通信、恢复、offload 和 graph 需要各自验证；本库未承诺运行中热切换。
部分回退包含主机复制或同步开销。当前维护栈的 compile/inductor 范围和其他缺口见
[兼容性说明](docs/compatibility.md)。许可证见 [LICENSE](LICENSE)，源码归属见 [NOTICE](NOTICE)。

FP8 线性适配保留安装前已设置的自定义公共 loader，验证范围见[所有权记录](docs/archive/TRANSFORMERS_MUSA_FP8_LOADER_OWNERSHIP_2026-10-11.md)。

FP16 SiLU 另有独立精度 ID，并补齐 HF SiLUActivation 的专家接入；精度边界与成本见[验证记录](docs/archive/TORCH_MUSA_SILU_FP16_2026-10-11.md)。

显式 `device_map={"": "musa:0"}` 的本地 FP8 在线量化及新进程恢复已完成小模型验证，适用范围见 [checkpoint 记录](docs/archive/TRANSFORMERS_MUSA_FP8_CHECKPOINT_2026-10-11.md)。

FP8 自动映射及实际 MUSA CUDA 别名也已通过小模型量化和新进程恢复；设备识别条件见 [checkpoint 记录](docs/archive/TRANSFORMERS_MUSA_FP8_CHECKPOINT_2026-10-11.md)。

Accelerate 的 FP8 `.dat` 卸载增加了成对字节写入/读取补丁，适用范围见[验证记录](docs/archive/TRANSFORMERS_MUSA_FP8_DAT_2026-10-11.md)。

UE8M0 的同步 dtype-only `Tensor.to(torch.float32)` 已有独立解码补丁，具体重载与同步成本见[验证记录](docs/archive/TRANSFORMERS_MUSA_UE8M0_TO_FP32_2026-10-11.md)。

动态 block FP8 线性层与专家计算支持 UE8M0 scale 的设备端解码；MiniMax 的本地 UE8M0 checkpoint 保存与新进程恢复已通过布局补丁验证，见[验证与边界](docs/archive/TRANSFORMERS_MUSA_UE8M0_LAYOUT_2026-10-12.md)。

ASR 预处理会保留普通音频输入字典，支持重复调用；不复制音频数据、不改变原生生成策略。见[验证与边界](docs/archive/TRANSFORMERS_MUSA_ASR_INPUT_2026-10-12.md)。

显式 Flash-only、head_dim=256 的 MUSA SDPA 已有本地 FA3 路径，覆盖限定 GQA/AMP 前反向及预热后图重放；无 mask/dropout、仅默认或正 scale，见[验收边界](docs/archive/TRANSFORMERS_MUSA_SDPA_FUSED_ASSESSMENT_2026-10-12.md)。

原生图像处理器支持常见的整数 image_mean/image_std 参数，保留严格校验及调用方容器；见[验证范围](docs/archive/TRANSFORMERS_MUSA_IMAGE_NUMERIC_2026-10-12.md)。

Bridge 0.6.2 的 Python Self、checkpoint 交叉校验和 layer-wise Muon patch 已纳入
`megatron_bridge` suite；源码与安装版本必须一致。配置字段、源码门控和验证边界见
[Bridge Muon](docs/BRIDGE_MUON.md)。

`torch_ops` suite 包含 checkpoint shard/plan 向量化元数据校验，替代训练入口的外部
`hook`。当前精确门控 torch / torch_musa 2.9.0.post1，支持按 ID 禁用及撤销；
源码核查、语义边界与验证见 [checkpoint 校验](docs/CHECKPOINT_VALIDATION.md)。
