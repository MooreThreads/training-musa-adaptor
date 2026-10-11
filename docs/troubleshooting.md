# 诊断与排障

[文档导航](README.md) · [配置参考](configuration.md) · [兼容性](compatibility.md)

## 先确认实际进程

诊断命令读取它自己的进程，不能查询另一个 worker。`list` 和 `config` 不导入训练框架、
不安装补丁；新启动的 `report` 可能没有补丁记录。训练状态应在实际 worker 中取得：

```python
import json
import training_musa_adaptor as tma

print(tma.__file__)
print(json.dumps(tma.report(), indent=2, default=str))
```

同时记录上游发行版本、实际 import 路径、源码 revision / vendor build、设备和触发输入。
这些信息用于区分安装副本错误、配置错误和运行时缺口。

## 状态怎么读

| 状态 / 字段 | 含义及下一步 |
|---|---|
| `pending` | 尚未到达目标执行边界；未使用框架通常无需处理 |
| `applied` | replacement 或 Hook 已安装；是否走加速路径由实际输入决定 |
| `skipped` | 配置禁用、版本门控、前置缺失、工厂拒绝或边界错过；读取 `detail` |
| `failed` | 导入、构造、绑定或清理失败；保留原异常和完整 cause |
| `reverted` | 已撤销本库拥有的绑定，不代表所有外部副作用都消失 |
| `bootstrap_errors` | 自动入口保存的初始化错误；watcher 可用时将在相关边界抛出 |
| `cleanup_pending` | 有清理失败，需先重试 `uninstall()`，不能直接重装 |
| `restart_required` | 无 undo 的 Hook 等不可逆效果，需要新进程 |
| `last_attention_dispatch` | 若存在，为各接入点最近一次成功调度；直接透传不更新 |

## 常见问题

| 现象 | 检查方法 |
|---|---|
| 安装后没有生效 | 确认训练解释器中已安装；AUTOLOAD 默认为 0；显式调用 install 也是一种入口 |
| 设置 AUTOLOAD 仍无效 | 检查 ENABLED 和 PyTorch 的 TORCH_DEVICE_BACKEND_AUTOLOAD；只设 PYTHONPATH 没有 entry point |
| Hook 显示 `phase_missed` | 在新进程中提前激活；已经错过的导入前边界不能补跑 |
| `version gate` 拒绝 | 对照实际发行版本、源码和台账；不要直接删除门控或扩大范围 |
| `requires applied companion` | ONLY 不隐式启用前置；补齐 ID 或选用包含它们的 suite |
| force attention 不适用 | 核对安装后端、dtype、布局、mask、dropout 和反向要求；force 明确禁止降级 |
| 已安装扩展出现 ABI / JIT 错误 | 修复对应 vendor 栈，保留原异常；本库不会把损坏扩展当作未安装 |
| 配置已冻结 | 在新的 worker 进程修改配置；运行中修改环境变量不会重建补丁 |
| 与其他适配器冲突 | 在新进程关闭另一套修改相同目标的引擎，避免叠加写入 |

某些 modeling-first / testing-first 导入顺序会在 PyTorch 激活之前执行部分框架模块。
设备兼容层有经过审查的较晚边界，但这不能补齐所有 AttrPatch；
排查时优先在框架导入前显式 `install()`，再复现真实自动导入顺序。

## 做一次受控对照

要完全关闭本库，在新进程启动前设置：

```bash
export TRAINING_MUSA_ADAPTOR_ENABLED=0
```

只排除某项行为，设置 DISABLE 为其 ID 或 suite。`ATTN_POLICY=upstream` 只影响接入该配置的
attention 调用点，不撤销设备兼容或其他补丁。

需要定位目标导入时，可使用：

```python
import training_musa_adaptor as tma

tma.apply(patch_ids=("transformers.qwen3-vl.text-rms-norm.fused-torch",))
```

`apply` 要求具体 ID，主动导入它们的目标；目标及其依赖导入仍受正常配置调度，
所以它不是临时 ONLY 白名单，也不提供全量框架导入。

## 撤销边界

`uninstall()` 只恢复仍由本库拥有的对象；第三方后写对象不会被覆盖。
已有实例、闭包、扩展注册和编译缓存可能保留效果，无 undo 的 Hook 会报告不可逆项。
只在训练前后或隔离测试边界清理，不在训练进行中切换。

发生清理失败时保留报告，修复原因后重试清理；配置、导入顺序和性能对照都优先使用新进程。
机制细节见[架构与生命周期](design.md)。
