# 配置参考

[文档导航](README.md) · [诊断与排查](troubleshooting.md) · [完整 TOML 样例](../examples/configs/training-musa-adaptor.toml)

使用 Megatron-Bridge、ms-swift 或 LLaMA-Factory 的常规训练入口时，默认无需配置。
如需调整，**在启动 Python 前设置环境变量**。多卡任务的各个 worker 应使用相同的 TMA 配置，修改后重启任务。

| 想做什么 | 如何设置 |
|---|---|
| 直接运行 Megatron-Core、DeepSpeed 或 Transformers 等其他入口 | `export TRAINING_MUSA_ADAPTOR_AUTOLOAD=1` |
| 做一次关闭自动适配的对照 | `export TRAINING_MUSA_ADAPTOR_AUTOLOAD=0` |
| 只禁用多模态异构并行补丁 | `export TRAINING_MUSA_ADAPTOR_DISABLE=multi_modal_hetero` |
| [指定 attention 实现](#attention-实现选择)或[只启用部分补丁](#按-suite-或-id-选择) | [使用 TOML 文件](#toml-示例) |

运行 `python3 -m training_musa_adaptor config` 查看当前环境的有效配置、字段来源（`sources`）
和归一化说明（`notes`）。检查实际训练进程中应用了哪些补丁，见[诊断与排查](troubleshooting.md)。

## 环境变量

| 变量 | 默认值 | 取值 |
|---|---|---|
| `TRAINING_MUSA_ADAPTOR_AUTOLOAD` | `on-framework` | `on-framework`、`force`（或 `1`）、`off`（或 `0`） |
| `TRAINING_MUSA_ADAPTOR_CONFIG` | 未设置 | 用户 TOML 路径，建议用绝对路径。TMA 不搜索当前目录 |
| `TRAINING_MUSA_ADAPTOR_DISABLE` | 空 | 用逗号分隔的补丁 ID 或套件名，空字符串清空排除列表 |

仅支持以上三个 `TRAINING_MUSA_ADAPTOR_*` 变量。未知名称（例如 `TRAINING_MUSA_ADAPTOR_ONLY`）、
非法模式（例如 `true` 或 `false`）、未知字段、无效 ID、列表重复项或空项会触发 `ConfigError`。

## 启动与冻结

1. **Python 启动时**，安装包中的 `.pth` 文件根据自动加载模式[翻译环境变量](#cuda-与-nccl-环境变量映射)。
2. **导入 PyTorch 时**，PyTorch 通过 `torch.backends` 入口读取启动配置，按下表决定何时激活 TMA。
3. **激活后首次处理相关模块时**，TMA 解析并冻结完整配置。显式调用 `training_musa_adaptor.install()`
   会立即冻结配置。单独导入 `training_musa_adaptor` 不会安装补丁。

| `[activation]` 中的 `autoload` | 何时自动激活 |
|---|---|
| `"on-framework"` | 检测到 `frameworks` 中任一框架的实际导入时。列表为空等效 `"off"` |
| `"force"` | 在 `import torch` 结束时，无需等待框架导入 |
| `"off"` | 关闭自动激活与启动时的环境变量映射。仍可调用显式安装 API |

`[activation]` 的 `frameworks` 仅在 TOML 中设置。允许的名称为 `"ms-swift"`、`"megatron-bridge"`、
`"llamafactory"`，分别检测 `swift`、`megatron.bridge`、`llamafactory` 及其子模块。
该列表决定何时激活。要限制激活后可用的补丁，请使用 [`only` / `disable`](#按-suite-或-id-选择)。

PyTorch 自身的 `TORCH_DEVICE_BACKEND_AUTOLOAD=0` 会关闭所有设备后端的自动入口，包括 TMA。
它不影响更早执行的 `.pth`。只想关闭 TMA 的自动加载时，请用 `TRAINING_MUSA_ADAPTOR_AUTOLOAD=0`。

### CUDA 与 NCCL 环境变量映射

wheel 和 editable 安装都会在 Python 启动时执行[环境引导](../src/training_musa_adaptor/_site_bootstrap.py)。
默认模式下，即使尚未导入训练框架，以下映射也已生效。仅设置 `PYTHONPATH` 不会安装这个启动文件。

| shell 中导出的变量 | Python 进程中补齐的变量 |
|---|---|
| `CUDA_VISIBLE_DEVICES` | `MUSA_VISIBLE_DEVICES` |
| `CUDA_LAUNCH_BLOCKING` | `MUSA_LAUNCH_BLOCKING` |
| `PYTORCH_CUDA_ALLOC_CONF` | `PYTORCH_MUSA_ALLOC_CONF` |
| `NCCL_ALGO` | `MCCL_ALGO` |
| `NCCL_PROTO` | `MCCL_PROTO` |
| `NCCL_BUFFSIZE` | `MCCL_BUFFSIZE` |
| `NCCL_CHECK_POINTERS` | `MCCL_CHECK_POINTERS` |

只有源变量存在且目标变量未设置时才原样复制，具体取值由 MUSA 或 MCCL 解析。
显式空串也会保留，例如 `CUDA_VISIBLE_DEVICES=` 表示不暴露设备。TMA 不修改父 shell 的环境。

另外，若 `/usr/local/musa` 目录存在，TMA 会用它补齐未设置的 `MUSA_HOME`。
`TORCHADA_FORCE_CUDA_AVAILABLE` 默认补为 `1`，使 torchada 的 `torch.cuda.is_available()`
反映 MUSA 设备可见性。显式设为 `0` 可保留 torchada 原有行为。

## TOML 示例

只需填写想更改的字段。例如，将以下内容保存为 `tma.toml`，只在导入 ms-swift 时自动激活，
并优先使用 MATE 处理接入分派的 attention 调用。

```toml
[activation]
frameworks = ["ms-swift"]

[attention]
policy = "prefer"
implementations = ["mate"]
```

```bash
export TRAINING_MUSA_ADAPTOR_CONFIG="$PWD/tma.toml"
python3 -m training_musa_adaptor config
```

配置按 **内置默认值 < [包内配置](../src/training_musa_adaptor/config.toml) < 用户 TOML < 环境变量**
逐字段覆盖，列表整体替换。上例继承包内的 `autoload = "on-framework"` 和 `fallback = "reference"`。
如之前导出过 `TRAINING_MUSA_ADAPTOR_AUTOLOAD`，可用 `unset TRAINING_MUSA_ADAPTOR_AUTOLOAD` 恢复文件设置。
显式安装时，`install(config_path=...)` 指定的文件优先于 `TRAINING_MUSA_ADAPTOR_CONFIG`。
此时解释器已启动，环境变量映射不会重新执行。

## 按 suite 或 ID 选择

套件（suite）将同一领域的补丁分组。以下命令列出套件及数量、查看其中的补丁，或单独排除一个 ID。

```bash
python3 -m training_musa_adaptor list --suites
python3 -m training_musa_adaptor list --suite torch_ops
export TRAINING_MUSA_ADAPTOR_DISABLE=transformers.qwen3-vl.text-rms-norm.fused-torch
```

在 TOML 的 `[patches]` 中，`only` 与 `disable` 都接受补丁 ID 或套件名。
`only` 只能写在文件中。**非空的 `only` 会忽略 `disable`，两个列表仍会校验。**
环境变量 `TRAINING_MUSA_ADAPTOR_DISABLE` 整体替换文件中的 `disable`。

`only` 也会筛选设备 Hook 和前置补丁，依赖不会自动补齐。例如只检查 DeepSpeed 的
零预热学习率修复时，应同时选中前置补丁和使用它的补丁。只选后者会得到 `skipped` 和前置缺失原因。

```toml
[patches]
only = [
    "deepspeed.lr-scheduler.zero-warmup-initial-lr",
    "deepspeed.lr-scheduler.zero-warmup",
]
```

套件归属见[注册表](../src/training_musa_adaptor/patches/__init__.py)。
例如 `torch.distributed.clean-teardown` 属于 `megatron`，按补丁 ID 前缀推断归属可能选错套件。

| 套件名 | 主要适配内容 |
|---|---|
| `platform` | torchada 设备兼容入口和早期布尔排序 Hook |
| `torch_ops` | PyTorch 算子、checkpoint、分布式后端、编译与 Triton 接入 |
| `transformers` | 模型、加载、初始化、量化与后端探测 |
| `llamafactory` | 版本和参数检查、偏好训练、FP8、上下文并行和 RNG 恢复 |
| `ms_swift` | 主机同步、进程组清理、Megatron 参数检查和 GaLore SVD |
| `megatron_bridge` | Megatron-Bridge 训练、Qwen3-VL、Wan、Muon 和 PEFT |
| `mcore_bridge` | mcore-bridge 的 GDN 和 Qwen3.5 MLP |
| `megatron` | Megatron-Core 及其依赖的部分 Transformer Engine 和 PyTorch 调用点 |
| `multi_modal_hetero` | [多模态异构并行](../examples/multi_modal_hetero/README.md)和 Qwen3-VL 空图同步 |
| `automodel` | NeMo AutoModel 的设备、分布式、模型算子与训练流程 |
| `deepspeed` | 设备选择、优化器、ZeRO、调度器及扩展构建 |
| `accelerate` | 随机采样器与 DDP 配置 |
| `peft` | LoRA 的 torchao 可用性探测 |
| `transformer_engine` | 独立的 Transformer Engine 补丁 |
| `flash_attn` | MUSA FlashAttention 的 GQA 梯度与单序列变长输入 |
| `mate` | MATE 可学习 attention sink 的梯度修复 |

## Attention 实现选择

`[attention]` 控制已接入[共享分派器](../src/training_musa_adaptor/ops/attention.py)的
Megatron 和 Transformer Engine 调用点。Transformers 模型和 PyTorch SDPA 仍按各自接口和补丁选择实现。

| `policy` | `implementations` | 进入分派器后的行为 |
|---|---|---|
| `auto`（默认） | 空列表 | 依次检查 `mudnn`、`mate`，均不适用时按 `fallback` 处理 |
| `prefer` | 非空有序列表 | 先检查指定项，再检查其余默认候选，最后按 `fallback` 处理 |
| `force` | 恰好一个 | 只允许指定实现，不适用即报错 |
| `upstream` | 空列表 | 原样传参给上游实现 |

`fallback` 可选 `reference`（默认，检查参考实现 `te_unfused`）、`upstream`（原路径仍需适用）
或 `error`（报错）。`force` 和 `upstream` 会把 `fallback` 归一化为 `error`。
`flash_attn` 和 `torch_sdpa_math` 是合法配置名，但当前共享分派器会拒绝这两项。
非 MUSA 输入保留原路径。内核开始执行后若报错，会直接抛出异常，不改用其他实现重试。

要覆盖通用策略，可在同一文件中增加以下配置。当前只有这个补丁 ID 接受 `patch_options`，
可设置的字段与 `[attention]` 相同。复用这项配置的 Core 0.20 与 TE 变体也会读取覆盖值。

```toml
[patch_options."megatron.te.attention.capability-dispatch"]
policy = "force"
implementations = ["mate"]
```

Core 0.20 的[分页预填充和解码](../src/training_musa_adaptor/patches/megatron/inference.py)
直接读取通用 `[attention]` 的 `force` 和 `upstream`，不读取上述覆盖值。分页路径仅接入 `mate`。

## 外部适配

### Megatron 补丁提供方

`[activation]` 的 `megatron_patches` 默认为 `"adaptor"`，由 TMA 应用 `megatron` 套件。
若环境已配置外部项目 `megatron-musa-titan`，可在 TOML 中设为 `"megatron-musa-titan"`。

- 进程启动前须将外部项目加入 `PYTHONPATH`。TMA 检查是否存在包含 `titan` 的非空路径项。
  缺失时，自动入口会记录配置错误并停止后续激活。
- 即使 `autoload = "off"`，PyTorch 调用 TMA 自动入口时也会将尚未设置的 `PRETRAIN_MUSA_PATCH_AT_STARTUP` 补为 `1`。
- TMA 的 `megatron` 套件补丁会标记为 `skipped`，该规则优先于 `only` 和 `disable`。

### AutoModel 外部补丁

[NeMo AutoModel 训练](../examples/automodel/README.md)可直接使用内置补丁。
下游若需维护自己的模型绑定，可在每个新 worker 内、导入 `nemo_automodel` 之前调用
`training_musa_adaptor.patches.automodel.install(config_path=None, *, external_patches=(), patch_suites=None)`。

- `external_patches` 接受由 `tma.AttrPatch` 或 `tma.HookPatch` 组成的可迭代对象。
  ID 必须唯一，重复时抛出 `ValueError`，声明类型错误时抛出 `TypeError`。
- `patch_suites` 可将外部补丁 ID 映射到套件名。未设置时，按 ID 选择外部补丁。
- 用 `only` 时须包含 `automodel.import-boundary.device-compat` 及选中补丁需要的所有前置。
  安装前会预检配置和依赖，外部补丁同样遵守[版本门控与撤销规则](design.md)。
- 引擎已安装、配置已冻结或已导入 AutoModel 时，安装会抛出 `RuntimeError`。
  预检通过后若激活失败，进程中可能已登记外部 ID 并冻结配置，请在新 worker 中重试。

完整的调用顺序和配置见 [MoE 训练入口](../examples/automodel/moe_worker.py)和
[安装前检查](../src/training_musa_adaptor/patches/automodel/_install.py)。
日常训练直接使用[示例启动脚本](../examples/automodel/README.md)，由脚本处理每个 worker 的激活。
