# Checkpoint 元数据向量化校验

原 SFT 工作区 `hook/ckpt_fast_validation.py` 已迁入
[`patches/torch/checkpoint_validation.py`](../src/training_musa_adaptor/patches/torch/checkpoint_validation.py)。
两个 AttrPatch 属于 `torch_ops` suite，沿用 adaptor 自动激活、only/disable、report 和 uninstall。
训练入口不再导入外部 `hook`，无需修改 PyTorch 文件。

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
| v2.9.0 / `0fabc3ba44823f257e70ce397d989c8de5e362c1` | [plan 校验及 `_create_global_plan` 调用方](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/distributed/checkpoint/default_planner.py)增加多 plan 条件；[sharding_spec API](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/distributed/_shard/sharding_spec/api.py)、[sharded_tensor API](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/distributed/_shard/sharded_tensor/api.py)的调用和别名已核对 | 以此契约实现；gate 为 2.9 发行线，精确构建交由源码 SHA256 探针 |
| v2.9.1 / `d38164a545b4a4e4e0cf73ce67173f70574890b6` | [shard](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/distributed/_shard/sharding_spec/_internals.py)与 [plan](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/distributed/checkpoint/default_planner.py)相关契约和调用方式保留 | 契约保留；该 MUSA 栈未验证，窗口内逐 build 由源码 SHA256 探针裁决，并非已证实不兼容 |
| 容器 torch / torch_musa `2.9.0.post1` | torch git version 为 `0fabc3ba44823f257e70ce397d989c8de5e362c1`；实际目标和调用方与上述 2.9 契约一致 | 窗口内纳入，允许本地版本后缀；精确构建由目标源码 SHA256 核对 |

两个源码摘要分别为
`82f72bec78f4488d60b5315cb146ae937215e899f4b6f4aa016cd137486d9634`（shard）和
`b2b25f563e58a1946419054a75618158085a4d21aea78f20d00065b05754c27e`（plan）。
不对其他 build、未知源码或后续版本作兼容承诺。旧 hook 没有这些门控，且在单 plan、
空 chunks、零尺寸 shard 和大体积上存在语义偏差；迁移以原始 PyTorch 为参考修正。

## 验证

环境：`yl_megatron_bridge_sft`，Python 3.12.13，torch / torch_musa 2.9.0.post1，
NumPy 为镜像自带版本；测试使用 CPU 元数据和 CPU tensor。

```bash
python3 -m pytest tests/test_checkpoint_validation.py -q
PYTHONPATH=/home/Megatron-LM NVTE_FRAMEWORK=musa OMP_NUM_THREADS=1 \
python3 tests/checkpoint_validation_smoke.py --order torch-first --benchmark
PYTHONPATH=/home/Megatron-LM NVTE_FRAMEWORK=musa OMP_NUM_THREADS=1 \
python3 tests/checkpoint_validation_smoke.py --order bridge-first
```

单元覆盖空输入、标量、零尺寸、越界、重叠、单/多 plan、int64 边界、体积溢出、
120 组随机元数据、分块边界、真实签名、源码漂移、缺少 NumPy、版本门控和别名所有权。
独立进程 smoke 检查真实 Bridge 自动激活、禁用、CPU DCP 保存/读取及撤销。
CPU roundtrip 包含模型 tensor、嵌套 optimizer 状态、标量、空 tensor 和 iteration。

本轮结果：定向测试 59 项通过；torch-first、Bridge-first、按两个 ID 禁用的三个
新进程 smoke 均通过。联合 Bridge Muon、suite 和 ledger 回归为 763 passed、1 failed；
唯一失败是既有 8 个无关补丁缺少台账记录，本次两个 ID 均已登记。
变更文件 Ruff、Black、isort 与文档检查通过。

1600 个二维格点 box，预热一次、重复三次取中位数，单位秒：

| 校验 | 原始 PyTorch | adaptor |
|---|---:|---:|
| shard | 0.431584 | 0.018862 |
| plan | 0.328325 | 0.024101 |

这是元数据函数微基准，不代表训练吞吐或多卡 checkpoint 保存耗时。
未启动训练，尚未验证本次迁移后的多 rank 保存及新进程续训。
