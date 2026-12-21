# Checkpoint 元数据向量化校验

[文档导航](README.md) · [兼容性说明](compatibility.md) · [Qwen3 训练与恢复示例](../examples/megatron_bridge/qwen3_sft/README.md)

这两项补丁在 CPU 上用 NumPy 分块检查分片重叠与保存计划，适用于 `torch_musa >=2.9.0,<2.10.0`。
它们只处理 checkpoint 元数据。训练恢复还需在新进程比对模型、优化器和 RNG 状态。

[实现](../src/training_musa_adaptor/patches/torch/checkpoint_validation.py)属于 `torch_ops` 套件。
可用[配置](configuration.md#按-suite-或-id-选择)按 ID 禁用，并在[训练进程中查看状态](troubleshooting.md#查看配置与补丁状态)。

| Patch ID | 目标 |
|---|---|
| `torch.checkpoint.fast-shard-validation` | `torch.distributed._shard.sharding_spec._internals:validate_non_overlapping_shards_metadata` |
| `torch.checkpoint.fast-plan-validation` | `torch.distributed.checkpoint.default_planner:_validate_global_plan` |

分片校验的两个已知调用方 `sharding_spec.api`、`sharded_tensor.api` 导入了函数别名；
通过最小 `rebind_prefixes` 修复已有别名，后续导入直接获取替换函数。重复安装不叠加，
撤销恢复仍归 adaptor 所有的绑定，保留第三方后写对象。

## 契约与版本

向量化只处理正尺寸、非负且端点可由 int64 表示的元数据。NumPy 在工厂内延迟导入；
镜像已有该依赖，缺失时主动拒绝补丁，不自动安装。只操作 CPU 元数据，不搬运 tensor、
不初始化设备、不改变 checkpoint 格式或分布式通信。

- shard 校验保留上游一维排序路径。零尺寸、标量、异常尺寸及重叠输入调用捕获的原函数，
  保留原始异常文本；正常多维分片采用 1024 行分块的重叠比较。
- plan 校验保留 bytes/标量跳过规则，以及仅 `len(global_plan)>1` 检查填充体积的规则。
  空 chunks、越界、重叠等交给原函数处理，保留日志与返回值。体积采用 Python 整数，
  避免旧 hook 的 NumPy int64 乘积溢出。
- 比较复杂度仍是 O(N²)，以 NumPy 批量运算减少 Python 循环开销；临时矩阵为
  O(min(N,1024)×N)，不宣称常量内存。

源码核查（2026-11-11）：

| 上游 tag / commit | 目标与调用方核查 | 门控结论 |
|---|---|---|
| v2.8.0 / `ba56102387ef21a3b04b357e5b183d48f0afefc7` | [shard 校验](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/distributed/_shard/sharding_spec/_internals.py)已有一维排序和零尺寸规则；[plan 校验](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/distributed/checkpoint/default_planner.py)无条件检查填充体积；两个 shard API 调用方仍导入同名函数 | 排除；plan 契约不同 |
| v2.9.0 / `0fabc3ba44823f257e70ce397d989c8de5e362c1` | [plan 校验及 `_create_global_plan` 调用方](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/distributed/checkpoint/default_planner.py)增加多 plan 条件；[sharding_spec API](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/distributed/_shard/sharding_spec/api.py)、[sharded_tensor API](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/distributed/_shard/sharded_tensor/api.py)的调用和别名已核对 | 以此契约实现；gate 为 2.9 发行线，工厂核对位置参数与 plan 的布尔返回契约 |
| v2.9.1 / `d38164a545b4a4e4e0cf73ce67173f70574890b6` | [shard](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/distributed/_shard/sharding_spec/_internals.py)与 [plan](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/distributed/checkpoint/default_planner.py)相关契约和调用方式保留 | 契约保留；该 MUSA 栈未验证，窗口内仍需核对目标契约，并非已证实不兼容 |
| 容器 torch / torch_musa `2.9.0.post1` | torch git version 为 `0fabc3ba44823f257e70ce397d989c8de5e362c1`；实际目标和调用方与上述 2.9 契约一致 | 窗口内纳入，允许本地版本后缀；具体构建用于记录复现环境 |

历史源码核查的两个摘要分别为
`82f72bec78f4488d60b5315cb146ae937215e899f4b6f4aa016cd137486d9634`（shard）和
`b2b25f563e58a1946419054a75618158085a4d21aea78f20d00065b05754c27e`（plan）。
不对其他 build、未知源码或后续版本作兼容承诺。原 SFT 工作区的 `hook/ckpt_fast_validation.py` 没有这些门控，且在单 plan、
空 chunks、零尺寸 shard 和大体积上存在语义偏差；迁移以原始 PyTorch 为参考修正。

## 验证

以下为 2026-11-11 的历史验证记录。环境为 `yl_megatron_bridge_sft`，Python 3.12.13，torch / torch_musa 2.9.0.post1，
NumPy 为镜像自带版本；测试使用 CPU 元数据和 CPU tensor。

复现时请安装 TMA、匹配的 Megatron-Bridge 和 Core，确认未禁用自动加载。
以下命令在仓库根目录运行。使用 Core 源码时，先将其根目录加入 `PYTHONPATH`。

```bash
python3 -m pytest tests/test_checkpoint_validation.py -q
export NVTE_FRAMEWORK=musa OMP_NUM_THREADS=1
python3 tests/checkpoint_validation_smoke.py --order torch-first --benchmark
python3 tests/checkpoint_validation_smoke.py --order bridge-first
TRAINING_MUSA_ADAPTOR_DISABLE=torch.checkpoint.fast-shard-validation,torch.checkpoint.fast-plan-validation \
  python3 tests/checkpoint_validation_smoke.py --order torch-first --disabled
```

单元覆盖空输入、标量、零尺寸、越界、重叠、单/多 plan、int64 边界、体积溢出、
120 组随机元数据、分块边界、真实签名、源码漂移、缺少 NumPy、版本门控和别名所有权。
独立进程 smoke 检查真实 Bridge 自动激活、禁用、CPU DCP 保存/读取及撤销。
CPU roundtrip 包含模型 tensor、嵌套 optimizer 状态、标量、空 tensor 和 iteration。

当时定向测试 59 项通过；torch-first、Bridge-first、按两个 ID 禁用的三个
新进程 smoke 均通过。联合 Bridge Muon、suite 和 ledger 回归为 763 passed、1 failed；
唯一失败是既有 8 个无关补丁缺少台账记录，本次两个 ID 均已登记。
变更文件 Ruff、Black、isort 与文档检查通过。

1600 个二维格点 box，预热一次、重复三次取中位数，单位秒：

| 校验 | 原始 PyTorch | adaptor |
|---|---:|---:|
| shard | 0.431584 | 0.018862 |
| plan | 0.328325 | 0.024101 |

这是元数据函数微基准，不代表训练吞吐或多卡 checkpoint 保存耗时。
该轮未启动训练，也未验证这两个补丁在多 rank 保存及新进程续训中的行为。
