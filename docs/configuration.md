# 配置参考

[文档导航](README.md) · [逐 ID 台账](PATCH_LEDGER.md)

配置来自默认值、显式 TOML 和环境变量，按此顺序覆盖。同一来源内，单补丁配置优先于
通用 attention 配置；更高来源的通用字段仍覆盖更低来源的单补丁字段。列表整体替换，
不合并。完整样例见 [training-musa-adaptor.toml](../examples/configs/training-musa-adaptor.toml)。

## 启动与冻结

自动加载默认按白名单侦测 ms-swift / Megatron-Bridge。
`TRAINING_MUSA_ADAPTOR_AUTOLOAD=1` 跳过侦测并强制打开，`=0` 关闭；
`TORCH_DEVICE_BACKEND_AUTOLOAD=0` 会关闭 PyTorch 整个设备后端自动加载通道，包括本库。
显式 `tma.install()` 不依赖自动通道。总开关 `TRAINING_MUSA_ADAPTOR_ENABLED=0` 阻止两种
入口激活；它不会在训练运行中自动撤销已经安装的对象。

Miles 自动激活排除优先于白名单和 `AUTOLOAD=1`：

- `MILES_MUSA_PATCH_AT_STARTUP` 为 `1/true/yes/miles`（忽略大小写和两侧空格），
  或当前已有 `miles` / `miles.*` 模块处于导入链时，自动入口不注册或安装补丁引擎。
- 仅安装 Miles，或只导入 `miles_plugins`，不构成排除条件；检测不主动导入 Miles，
  也不查询其包元数据。Miles 间接导入 Bridge 时，仍优先按 Miles 排除。
- Torch 已安装的框架检测器会在实际激活边界再次检查 Miles，命中时移除检测器。
  包本身仍可被 import，具体补丁不因这一操作应用。
- 这是自动通道策略，显式 `tma.install()` 仍按原契约执行。
  已安装引擎后再出现 Miles 不会自动回滚已有补丁；需要从启动起排除时，必须在 Python
  启动前设置启动标记，并将其传入 Ray 的 `runtime_env.env_vars`。

启动阶段只读 ENABLED / AUTOLOAD 和上述 Miles 运行信号；完整配置在首次相关执行边界解析并冻结。
显式 `install()` 立即冻结，DEBUG 也随之固定。所有 rank 应在启动前得到相同配置；
后续实验使用新进程。

## 环境变量

| 变量 | 默认值 | 取值与含义 |
|---|---|---|
| `TRAINING_MUSA_ADAPTOR_ENABLED` | `1` | 总开关 |
| `TRAINING_MUSA_ADAPTOR_AUTOLOAD` | `auto` | 白名单自动侦测；`0` 关闭，`1` 强制激活；Miles 排除优先于此自动通道 |
| `MILES_MUSA_PATCH_AT_STARTUP` | 未设置 | Miles 现有启动标记；`1/true/yes/miles` 阻止 adaptor 自动激活，不影响显式 install |
| `TRAINING_MUSA_ADAPTOR_CONFIG` | 未设置 | TOML 文件路径，不搜索默认位置 |
| `TRAINING_MUSA_ADAPTOR_ONLY` | 空 | 补丁 ID / suite 白名单 |
| `TRAINING_MUSA_ADAPTOR_DISABLE` | 空 | 补丁 ID / suite 排除列表 |
| `TRAINING_MUSA_ADAPTOR_ATTN_POLICY` | `auto` | `auto / prefer / force / upstream` |
| `TRAINING_MUSA_ADAPTOR_ATTN_IMPLS` | 空 | 逗号分隔、有顺序的实现名 |
| `TRAINING_MUSA_ADAPTOR_ATTN_FALLBACK` | `reference` | `reference / upstream / error` |
| `TRAINING_MUSA_ADAPTOR_DEBUG` | `0` | 以 INFO 记录补丁状态，应用需配置 logger |

布尔值接受 `0/1/true/false`，列表使用逗号，不使用 JSON 数组。
未知变量、字段、ID、实现名、重复项或列表中的空项报错。
`install(config_path="/absolute/path/config.toml")` 在选择文件时优先于 CONFIG 环境变量；
环境变量仍覆盖该文件内的字段。

## 按 suite 或 ID 选择

**ONLY 非空时忽略 DISABLE，但两个列表仍会校验。** ONLY 同时筛选设备 Hook 和前置补丁，
不会自动补齐依赖。只排除局部功能时优先用 DISABLE。

```bash
python3 -m training_musa_adaptor list --suites
python3 -m training_musa_adaptor list --suite torch_ops
export TRAINING_MUSA_ADAPTOR_DISABLE=megatron
```

| Suite | 所有权范围 |
|---|---|
| `platform` | torchada（若安装）或原生 Python fallback 的设备兼容入口、早期 bool 排序 Hook |
| `torch_ops` | `patches/torch/` 中的算子、checkpoint、FX、分布式后端与 Triton 接入；排序 Hook 除外 |
| `transformers` | Transformers 探针、模型、加载、初始化与量化调用点 |
| `megatron` | Megatron 适配目录的调用点，包括其中的 TE / torch 目标 |
| `transformer_engine` | 独立 TE 接入模块的补丁 |
| `ms_swift` | Swift 主机 I/O 的分布式控制同步；不替换训练 tensor collective |
| `flash_attn` | MUSA FlashAttention 的 dense GQA 梯度与匹配栈的单序列 varlen 兼容；不改变模型参数或 attention mask |
| `deepspeed` | 优化器、ZeRO 及调度器相关适配 |
| `accelerate` | Accelerate 数据加载、采样器和分布式数据迭代适配 |
| `peft` | PEFT 指定调用点 |
| `mate` | MATE attention sink 梯度与限定版本的 TileLang backward 接口修复 |
| `mcore_bridge` | mcore-bridge 的 SSM 调用点 |
| `megatron_bridge` | Megatron-Bridge 训练与 Qwen3-VL 调用点 |

Suite 表示适配职责，不从补丁 ID 前缀或被替换的库名推导。比如 `torch.distributed.clean-teardown`
属于 `megatron`，而早期排序准备属于 `platform`。保留 `torch_ops` 这个配置名及现有成员关系，
使目录重组不改变已有 ONLY / DISABLE 的含义。权威注册在
[`patches/__init__.py`](../src/training_musa_adaptor/patches/__init__.py)。

前置示例：`deepspeed.lr-scheduler.zero-warmup` 需要
`deepspeed.lr-scheduler.zero-warmup-initial-lr`。用 ONLY 手工选择时应包含二者或整个
`deepspeed` suite。只选消费者会得到 `skipped` 和具体前置原因。

## Attention 实现选择

该配置作用于已接入共享 dispatcher 的调用点，目前为
`megatron.te.attention.capability-dispatch`；它不是所有 Transformers attention 或 PyTorch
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

TOML 没有 `[runtime]` 表，也没有 ENABLED / AUTOLOAD / DEBUG 字段。
`patch_options` 仅接受补丁明确声明的选项；当前只有上述 attention 调用点。
配置输出包含字段来源、suite 展开结果和归一化原因，只冻结当前诊断进程。
