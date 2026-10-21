# 未提交改动 review 与重构记录（2026-10-21）

本轮修复了三类可复现问题：FlashAttention 补丁组合使 HF provider 识别失效，
148 个 MUSA gate 偏离既有逐项审计，以及 SGLang 厂商变体缺失。
同时收敛 Dynamo 缓存包装和 FP64 分发中的重复逻辑，修正类型声明及验收文档。
修改保留在工作区；没有提交，也没有修改原有 index。

## 范围与环境

开始时 HEAD 为 `255f324`，暂存、未暂存及未跟踪文件合计 202 个，其中源码 71 个。
审查覆盖这些改动的入口、注册、版本边界、引擎导入生命周期、Torch/Transformers
适配及 ms-swift/NeXTVideo 修复；运行验证按具体风险选择，不代表全部 202 个文件均有
本轮硬件验收。既有长训练证据只核对记录，本轮没有重跑 12 个完整训练脚本。

运行环境：Python 3.10.12，Torch/Torch-MUSA 2.9.0.post1，Transformers 5.16.1，
flash-attn 2.8.3.post1，MATE 0.2.4，Triton 3.2.0，
SGLang `0.0.0.dev13011+gfba6600cd.d20261017`；设备检查使用 MTT S5000。
硬件子进程通过 `tests.conftest.integration_env()` 启用默认补丁组合。

原始状态、逐文件 SHA256、副本、index/worktree diff、复现及验证日志保存在本机：
`/home/mount/sam.chen/runs/adaptor-review-20261021/`。这些产物不随仓库发布。

## 已修复的 review 发现

### 1. HF FlashAttention 拒绝本项目已包装的原生 provider

**严重性：高。** 默认安装同时启用公共 FlashAttention 补丁与 HF FA2 补丁。
[fa2_unequal.py](../../src/training_musa_adaptor/patches/transformers/fa2_unequal.py)
原先只识别自身的 wrapper；公共
[flash_attn.py](../../src/training_musa_adaptor/patches/flash_attn.py) 包装之后，
函数的 `__globals__` 来自 adaptor，provider 检查找不到原生 `flash_attn_musa`。
这会使已经声明应用的 HF unequal/feature 补丁拒绝实际 provider，组合测试不能只调用工厂。

修复前真实环境记录为 wrapped provider=False、raw provider=True。
修复后，校验只沿本项目已知 wrapper 的代码对象与 globals 身份解包；从已加载模块读取
公共工厂，不主动导入兄弟补丁，不依赖安装私有状态。增加循环保护，拒绝伪装名称的第三方
wrapper。解包只用于识别，实际调用仍经过捕获的完整包装链。

设备 smoke 增加真实 `lazy_import_flash_attention` 返回函数的组合路径，保留原有
两种工厂顺序、CPU FP64 参考及值/梯度比较，不放宽容差。
本轮不改 D256→MATE、D128→原生 SDK 的训练路由。

证据：`fa2-composition-before.log`、`fa2-before-corrected.log`、
`fa2-composition.xml`、`fa2-default-device.log`。

### 2. 148 个 MUSA gate 超出已有审计范围

**严重性：高。** 32 个源码文件中，148 个 ID 的 MUSA gate 为 `>=2.7.1,<2.10`，
但[逐 ID 审计](IMAGE_VERSION_GATE_AUDIT_2026-10-19.md)声明
`>=2.7.1,<2.9.1,!=2.8.*`。单独检查 Torch gate 会掩盖 MUSA gate 的过宽问题；
修复前 FP64 gate 回归已有 7 项失败。

逐 ID 对照原审计行后，将这 148 项恢复到记录中的边界；其余 3 项本来正确，保持不变。
不是重新推断跨版本能力，也没有改动各项 Transformers/DeepSpeed 等依赖范围。
2.9.1 是原审计采用的保守核查边界，不宣称已证明该版本不兼容。

[test_image_version_gates.py](../../tests/test_image_version_gates.py) 分别变动
Torch 与 Torch-MUSA 版本，另一依赖固定为当前合法栈，避免一项 gate 替另一项拒绝。
保留旧版本、当前 post 版本、2.8 排除、2.9.1 上界及未来版本的独立预期。

证据：`audited-gates-before.json`、`gate-restoration.json`（148 项 before/after
及审计出处）、`image-gates-before.log`、`refactor-final.xml`。

### 3. SGLang 变体注册与源码、台账、测试不一致

**严重性：高。** 已记录的 `triton.sglang.next-power-of-two.constexpr.vendor-20261017`
在当前注册表缺失；旧变体也丢失 `sglang ==0.5.6.post2` 限制。
前者让当前厂商快照得不到 constexpr 修复，后者在旧 MUSA 栈上可能匹配未审计 SGLang。
已有实现记录曾将此项保留为并行改动遗留失败，本轮 review 将其纳入修复。

重新比较本地 `dff165e17615dcb60440e1dd063af859cb234ae8` 与
`fba6600cdcfef10488e9cc77baec81936ecb7a81`：`next_power_of_2` 及
`setattr(triton, ...)` 调用的 AST 均一致，仍用不接受 constexpr 的 `int.bit_length`。
按原审计恢复旧精确 gate 和独立厂商 ID，厂商变体限定 SGLang 精确快照、
Triton 3.2.0、MUSA 2.9.0.post1；元数据缺失时工厂主动拒绝。
复用原包装及按身份修复别名的机制，不扩大 FLA/KDA 能力声明。

证据：`sglang-source.json`、`sglang-before.log`、`contracts.xml`、
`sglang-device.log`。真实 SGLang-first 导入检查确认旧变体 skipped、新变体 applied，
整数/constexpr 边界正确，公共 helper 与 Triton alias 为同一对象。

## 重构与维护改进

| 位置 | 修改与保持的契约 |
|---|---|
| [Torch Dynamo](../../src/training_musa_adaptor/patches/torch/dynamo.py) | 四处缓存包装合并为本模块私有 `_cached_lookup`。延迟读取原 lookup；保留原规则、返回容器种类，清理自己的缓存后继续清理捕获的原缓存，不读回被替换的公开入口。 |
| [Torch FP64](../../src/training_musa_adaptor/patches/torch/double.py) | 删除 reduction/where 已经验证过的重复绑定和 dtype/device 检查。保留非 MUSA/非 FP64 早期透传、非法调用、同设备要求、out、标量提升和梯度路径。 |
| [compiled 输出](../../src/training_musa_adaptor/patches/transformers/generation_outputs.py) | 对原方法返回的不可调用对象原样透传，避免 `_compiled_call=None` 的身份匹配误构造 wrapper；扩展已有透传回归。 |
| 动态类型边界 | 对 AttrPatch/HookPatch tuple、FrameType、可选 MUSA namespace、第三方类方法替换和 gather depth 作局部注解或 cast；没有添加全局 mypy 豁免。 |
| 导入格式 | 整理原未提交集合内 17 个文件的 isort 问题；对 TLS、TE、Tensor.type 和 BMM 的刻意导入顺序加局部保护。四份顺序验收脚本与本轮开始副本的 AST 完全一致，防止格式工具消除测试场景。显式补丁注册表顺序保持。 |
| 训练文档 | 按 `FINAL_VALIDATION.json` 修正 35B final run 名称、32B/27B SFT 视觉更新以及已完成的 CPT 状态。视频 SFT 的语言/视觉/merger 抽样参数更新；文本 CPT/DPO 视觉冻结。历史失败过程保留。 |
| [AGENTS.md](../../AGENTS.md) | 区分 2.7.1 历史 compile 延期范围与已进入实施的 2.9 定向修复，避免后续 agent 将 2.9 用例一概延期。 |

本轮没有新增通用补丁协议、跨框架抽象或运行时开关，没有改变训练精度、过滤 NaN 或在
kernel 报错后重试另一实现。重构收益是减少重复实现；未做吞吐基准，不宣称训练提速。

## 验证结果与复现

以下为独立轮次，节点可能重叠，不将数量相加作为去重覆盖率。

| 验证 | 结果 | 本机证据 |
|---|---|---|
| FA2 provider/组合契约 | 71 passed，0 failed/skip，退出 0 | `fa2-composition.xml` |
| 引擎、生命周期、in-flight、激活、版本、签名、台账、配置及 SGLang | 882 passed，0 failed/skip，退出 0 | `contracts.xml` |
| 最终门控、FP64、Dynamo、cache streams、compiled 输出、TE probes、SGLang | 242 passed，0 failed/skip，退出 0 | `refactor-final.xml`；包含定向真实 MUSA/编译子进程 |
| Inductor addmm、Flex template、ZeRO gather depth、timm meta | 59 passed，0 failed/skip，退出 0 | `runtime-types-final.xml`；局部类型边界修改后的契约回归 |
| FA2 默认安装设备路径 | 3 种组合 × 8 个输入场景的值/梯度检查及执行异常不重试检查通过，退出 0 | `fa2-default-device.log` |
| SGLang 实际导入与别名 | 通过，退出 0 | `sglang-device.log`；不等于完整推理服务验收 |

核心回归命令：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=2 python3 -m pytest \
  tests/test_engine.py tests/test_engine_lifecycle.py tests/test_inflight_imports.py \
  tests/test_activation.py tests/test_version_gates.py tests/test_patch_signatures.py \
  tests/test_ledger.py tests/test_config_suites.py tests/test_config_sample.py \
  tests/test_image_version_gates.py tests/test_triton_compat.py \
  tests/test_generation_outputs.py -q

TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=2 python3 -m pytest \
  tests/test_image_version_gates.py tests/test_torch_double.py tests/test_torch_dynamo.py \
  tests/test_cache_streams.py tests/test_generation_outputs.py \
  tests/test_te_runtime_probes.py tests/test_triton_compat.py -q
```

质量检查结果与已有基线问题分别登记：

- 全量 Ruff/isort 及本轮修改的 Python 文件 Black 通过；文档检查通过，覆盖 137 个文件的本地链接及 16 个示例。
- 全量 mypy 从 10 个文件的 55 项报错降至 1 个文件的 15 项；剩余全部在本轮开始时
  没有未提交修改的 `backends/torch_cuda.py`，未扩大为该模块的重构任务。
- 全量 Black 的 12 个基线格式问题也均在本轮原始未提交集合之外，未批量重排这些文件。
- 原始 index 的审计 Markdown 有一个 EOF 空行问题；工作区已修正，index 保持原样，
  因此单独检查旧暂存 diff 仍会报告它。工作区最终 diff 的空白检查通过。

全仓质量门禁不能据此称为全绿。详细类型/格式结果见 `mypy-before.log`、
`mypy-final.log`、`black-before.log`；本轮没有跑全部上游模型测试或重新验收长程训练。
