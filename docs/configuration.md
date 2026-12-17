# 配置参考

[文档导航](README.md) · [逐 ID 台账](PATCH_LEDGER.md)

本页逐字段说明配置取值、优先级与冻结语义；常见用法见 [README](../README.md)。

配置来自内置默认值、包内置 `config.toml`、用户 TOML 文件和 `AUTOLOAD` / `DISABLE`
环境变量，按此顺序覆盖；用户文件整体替换包内置配置，不做逐字段合并。同一来源内，
单补丁配置优先于通用 attention 配置；更高来源的通用字段仍覆盖更低来源的单补丁字段。
列表整体替换，不合并。完整样例见
[training-musa-adaptor.toml](../examples/configs/training-musa-adaptor.toml)。

## 启动与冻结

自动加载默认（包内置配置）为 `on-framework`：按 `frameworks` 白名单侦测
ms-swift / Megatron-Bridge / LLaMA-Factory，任一真实导入即激活，等效 `AUTOLOAD=1`；
白名单为空时等效 `off`。`[activation] autoload` 三值：`force` 在
`import torch` 末尾立即激活，`off` 关闭自动通道，`on-framework` 即上述侦测。
`TRAINING_MUSA_ADAPTOR_AUTOLOAD=1`（force）/ `=0`（off）覆盖文件值。
`TORCH_DEVICE_BACKEND_AUTOLOAD=0` 会关闭 PyTorch 整个设备后端自动加载通道，包括本库。
不再有统一总开关：不安装本库或 `AUTOLOAD=0` 即保持原路径。

Megatron 补丁 provider（`[activation] megatron_patches`，仅文件层生效）：

- 默认 `adaptor`：本库 `megatron` 套件按正常门控适配。
- `megatron-musa-titan`：该套件让渡给外部 provider——相关补丁一律记 `skipped`
  （让渡优先于 `only` / `disable` 门控），并在 `import torch` 时布防 provider
  自己的启动开关（`PRETRAIN_MUSA_PATCH_AT_STARTUP`，仅在该开关未设置时写入 `1`）。
- provider 须自进程启动起位于 `PYTHONPATH`（以包含 `titan` 的非空路径条目识别），
  否则按配置错误处理：自动通道记录错误并跳过后续模式处理。
- 该选择与 autoload 模式正交：通道 `off` 时同样布防。

启动阶段只用标准库 tomllib 读取所选文件的 `[activation]`，另读 `AUTOLOAD` 环境变量；
完整配置在首次相关执行边界解析并冻结。所有 rank 应在
启动前得到相同配置；后续实验使用新进程。

### AutoModel 外部补丁

下游项目可以自行维护随模型版本演进的绑定。例如，musa-frontier 的 Kimi
`torch_basic` 路线使用 TMA 提供的纯 Torch KDA 计算，并在 Frontier 中声明
`frontier.kimi-k31.basic.*` 系列补丁，把这些实现绑定到 AutoModel 的 Kimi 模型。
TOML 的 `only` 通过 ID 或 suite 选择补丁，具体替换函数由这些声明提供。
每个训练 worker 在配置冻结前登记项目声明，选择本次需要的内置和外部 ID，再安装并导入目标。
Frontier 在同一 worker 中逐 ID 核对状态，将结果写入逐 rank 回执。
原生后端能直接提供全部所需实现时，可直接安装内置补丁。[Kimi 绑定](https://sh-code.mthreads.com/ai/musa-frontier/-/blob/master/src/musa_frontier/models/kimi_k31/patches.py)

外部声明遵循引擎的版本门控和依赖检查。`AttrPatch.requires` 只支持同一模块中作用于不同属性的前置
`AttrPatch`。按白名单选择时须同时列入所需前置。`report()` 和 `is_applied()` 可核对绑定状态，
训练结果仍需单独验证。卸载遵循引擎的所有权与撤销规则，缺少撤销函数的 hook 会记录为需要重启。

`training_musa_adaptor.patches.automodel.install(config_path=None, *, external_patches=(), patch_suites=None)`
在每个 worker 内检查配置、登记项目补丁并安装监听器，再由调用方导入目标模块。
仅使用内置补丁时省略 `external_patches`。配置预检通过后，如果激活失败，启动新 worker 再试。此时全局引擎可能保留已登记的外部 ID 与冻结配置，安装异常的 `__cause__` 保留底层错误（撤销成功时）。

- `external_patches` 接受由 `tma.AttrPatch` 或 `tma.HookPatch` 组成的可迭代对象。登记只校验并记录声明，目标模块在后续导入时才触发补丁。
- 可选的 `patch_suites` 是 **补丁 ID → suite 名称** 的映射。设置后可在 TOML 中按 suite 或 ID 选择；省略映射时按 ID 选择。
- ID 须在内置和已登记的补丁中唯一。重复 ID 抛出 `ValueError`，不支持的声明类型抛出 `TypeError`。在引擎已安装或配置已冻结后登记会抛出 `RuntimeError`。显式控制顺序时，在启动进程前关闭自动加载。

下例在空目录中创建一个项目模块和配置文件。该项目选择用自己的补丁覆盖模块的默认日志间隔。

```bash
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=0
printf 'LOG_INTERVAL = 10\n' > example_job.py
printf '[patches]\nonly = ["automodel.import-boundary.device-compat", "example_job"]\n' > selection.toml

python3 - <<'PYTHON'
import sys
import training_musa_adaptor as tma
from training_musa_adaptor.patches import automodel

patch = tma.AttrPatch(
    id="example_job.log-interval",
    target="example_job:LOG_INTERVAL",
    replace=lambda original: 5,
)
automodel.install("selection.toml", external_patches=[patch], patch_suites={patch.id: "example_job"})
assert "example_job" not in sys.modules
import example_job

assert tma.is_applied(patch.id) and example_job.LOG_INTERVAL == 5
tma.uninstall()
assert example_job.LOG_INTERVAL == 10
PYTHON
```

## 环境变量

| 变量 | 默认值 | 取值与含义 |
|---|---|---|
| `TRAINING_MUSA_ADAPTOR_AUTOLOAD` | `on-framework` | 自动通道模式：`force` 在 `import torch` 立即激活，`off` 关闭，`on-framework` 按白名单侦测（空白名单等效 `off`）；`1` / `0` 分别为 `force` / `off` 别名 |
| `TRAINING_MUSA_ADAPTOR_CONFIG` | 未设置 | 用户 TOML 文件路径，整体替换包内置 `config.toml`，不搜索默认位置 |
| `TRAINING_MUSA_ADAPTOR_DISABLE` | 空 | 逗号分隔补丁 ID / suite 排除列表 |

只有上表三个环境变量；其他 `TRAINING_MUSA_ADAPTOR_*` 名称（包括已退役的
`ENABLED` / `ONLY` / `DEBUG` / `ATTN_*`）一律报 `ConfigError`，防止拼写错误静默失效。
`AUTOLOAD` 只接受三种模式名与 0/1 别名，其余取值（含 `true` / `false`）报错；
`megatron_patches` / `frameworks` / `only` 仅文件层可设。
列表使用逗号，不使用 JSON 数组。
未知字段、ID、实现名、重复项或列表中的空项同样报错。

## 按 suite 或 ID 选择

**`only` 非空时忽略 `disable`，但两个列表仍会校验。** `only` 只能在 TOML 文件
`[patches]` 中设置；它同时筛选设备 Hook 和前置补丁，不会自动补齐依赖。`disable`
在文件与环境变量中均可设置。只排除局部功能时优先用 `disable`。

```bash
python3 -m training_musa_adaptor list --suites
python3 -m training_musa_adaptor list --suite torch_ops
export TRAINING_MUSA_ADAPTOR_DISABLE=megatron
```

| Suite | 所有权范围 |
|---|---|
| `automodel` | 通过包版本与调用接口检查的 NeMo AutoModel 原生 recipe、设备与分布式补丁 |
| `platform` | 与 torchada 硬绑定的设备兼容入口（缺失或过旧报 `MusaUnavailable`，无原生 fallback）、早期 bool 排序 Hook |
| `torch_ops` | `patches/torch/` 中的算子、checkpoint、FX、分布式后端与 Triton 接入；排序 Hook 除外 |
| `transformers` | Transformers 探针、模型、加载、初始化与量化调用点 |
| `megatron` | Megatron 适配目录的调用点，包括其中的 TE / torch 目标 |
| `transformer_engine` | 独立 TE 接入模块的补丁 |
| `llamafactory` | LLaMA-Factory 0.9.5 的版本与参数适配、TRL 偏好训练入口、FP8 及 v1 上下文并行和 RNG 恢复 |
| `ms_swift` | Swift 主机 I/O 的分布式控制同步；不替换训练 tensor collective |
| `flash_attn` | MUSA FlashAttention 的 dense GQA 梯度与匹配栈的单序列 varlen 兼容；不改变模型参数或 attention mask |
| `deepspeed` | 优化器、ZeRO 及调度器相关适配 |
| `accelerate` | Accelerate 数据加载、采样器和分布式数据迭代适配 |
| `peft` | PEFT 指定调用点 |
| `mate` | MATE attention sink 梯度与限定版本的 TileLang backward 接口修复 |
| `mcore_bridge` | mcore-bridge 的 SSM 调用点 |
| `megatron_bridge` | Megatron-Bridge 训练与 Qwen3-VL 调用点 |
| `multi_modal_hetero` | Colocated MIMO 多模态异构并行（WinPlan + ViT-in-PP-Bubble + Offload）与 Qwen3-VL 空图同步补丁（默认开启） |

Suite 表示适配职责，不从补丁 ID 前缀或被替换的库名推导。比如 `torch.distributed.clean-teardown`
属于 `megatron`，而早期排序准备属于 `platform`。保留 `torch_ops` 这个配置名及现有成员关系，
使目录重组不改变已有 only / disable 的含义。权威注册在
[`patches/__init__.py`](../src/training_musa_adaptor/patches/__init__.py)。

前置示例：`deepspeed.lr-scheduler.zero-warmup` 需要
`deepspeed.lr-scheduler.zero-warmup-initial-lr`。用 `only` 手工选择时应包含二者或整个
`deepspeed` suite。只选消费者会得到 `skipped` 和具体前置原因。

## Attention 实现选择

该配置作用于已接入共享 dispatcher 的调用点，目前为
`megatron.te.attention.capability-dispatch`。Core 0.20 的分页预填充补丁也遵守 `upstream` 和
`force`；该页表调用点接入的实现为 `mate`。该配置不是所有 Transformers attention 或 PyTorch
SDPA 的全局选择开关。Transformers 侧继续通过模型配置和公开接口选择 attention，本库只在
已审查的模型、provider 和输入条件内接入本地实现；Torch SDPA 补丁按各自 ID 和输入条件生效。

| Policy | implementations | 行为 |
|---|---|---|
| `auto` | 必须为空 | 内置候选，再按 fallback 处理 |
| `prefer` | 非空有序列表 | 指定候选、其余内置候选、fallback |
| `force` | 恰好一个 | MUSA 输入不适用即报错，不降级 |
| `upstream` | 必须为空 | 原参数交给捕获的原函数 |

合法实现名为 `mudnn`、`mate`、`te_unfused`、`flash_attn`、`torch_sdpa_math`。
名字合法不代表后端已安装或支持当前输入。默认加速候选顺序为 `mudnn → mate`，
并非面向所有硬件与负载的性能排名。

`reference` 使用已接入的参考路径；`upstream` 回退仍要求原路径适用；`error` 直接报错。
force / upstream 将 fallback 归一化为 error，并记录在配置 notes 中。
非 MUSA 输入保留原路径；kernel 开始执行后的异常传播，不换实现重跑。

## TOML 示例

```toml
[activation]
autoload = "on-framework"
frameworks = ["ms-swift", "megatron-bridge", "llamafactory"]
megatron_patches = "adaptor"

[patches]
only = []
disable = []

[attention]
policy = "prefer"
implementations = ["mate", "mudnn"]
fallback = "reference"

[patch_options."megatron.te.attention.capability-dispatch"]
policy = "force"
implementations = ["mate"]
```

```bash
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=1
export TRAINING_MUSA_ADAPTOR_CONFIG=/absolute/path/config.toml
python3 -m training_musa_adaptor config
```

TOML 没有 `[runtime]` 表。启动开关在 `[activation]` 中：`autoload` 取
`force / off / on-framework`（`AUTOLOAD` 环境变量覆盖，含 0/1 别名）；
`frameworks` 为 on-framework 白名单（空表等效 `off`）；`megatron_patches` 取
`adaptor / megatron-musa-titan`。三者中只有 `autoload` 有环境变量覆盖。
`patch_options` 仅接受补丁明确声明的选项；当前只有上述 attention 调用点。
配置输出包含字段来源、suite 展开结果和归一化原因，只冻结当前诊断进程。
