# MUSA graph capture 中的新显存分配（2026-10-20）

补丁 ID：`torch.musa-graph.relaxed-capture-allocation`，实现见
[patches/torch/graph_capture.py](../../src/training_musa_adaptor/patches/torch/graph_capture.py)，
归入 `torch_ops` 套件。逐 ID 状态见[补丁台账](../PATCH_LEDGER.md)。

## 问题与根因

只要 capture 期间需要从 caching allocator 申请新显存，`torch.musa.graph` 的默认
`global` 模式（以及 `thread_local`）就会失败：首个 capture 内 `musaMalloc` 使 capture 失效，
随后的 kernel 报 `operation failed due to a previous error during capture`，接着出现
`beginAllocateToPool: already recording to mempool_id`、`captures_underway.empty()` 等连锁错误。

PyTorch 在 `cudaMallocMaybeCapturing` 中只对这一次 malloc 临时切换到 relaxed 模式。
torch_musa 对应的 `musaMallocMaybeCapturing` 中这一行被注释掉：

```cpp
// TODO(MUSA): unsupported API
/* at::musa::MUSAStreamCaptureModeGuard g{musaStreamCaptureModeRelaxed}; */
return C10_MUSA_ERROR_HANDLED(musaMalloc(p, size));
```

`libmusart.so.4.3.8` 与驱动 `libmusa.so` 都没有导出 `ThreadExchangeStreamCaptureMode`，
因此 adapter 无法只放开分配这一步，可用的控制点只有 `capture_begin` 的 capture mode。

## 原生最小复现

每个组合一个新进程，`TORCH_DEVICE_BACKEND_AUTOLOAD=0`，不加载 adapter，单卡 S5000：

| capture mode | 原地运算 `x.add_(1)` | `x.float()`、`x + 1`、新开 256 MiB 段 |
|---|---|---|
| 默认 / `global` / `thread_local` | 通过 | 失败：`previous error during capture` |
| `relaxed` | 通过 | 通过 |

torch_musa 2.7.1.post1+b7862e1（tmux 0 旧栈）与 2.9.0.post1+08d66e7（RC5）结果完全相同；
两者的 MUSA SDK 均为 4.3.8（同一 commit `96b5734f`），Python 层 `graphs.py` 也一致。
因此这不是 RC5 引入的回归：此前登记为“RC5 待商榷”的 graph 用例在旧栈上同样失败。

## 修复与保留的契约

包装 `MUSAGraph.capture_begin`：请求 `global` 或 `thread_local` 时以 `relaxed` 开始 capture；
`pool`、`relaxed` 与未知模式原样传给原生实现，未知模式仍由原生校验拒绝。
`torch.musa.graph` / `torch.cuda.graph`、`make_graphed_callables` 都经过这一入口。
包装函数与原生签名一致（`self, pool=None, capture_error_mode="global"`），不改 allocator、
graph pool 与 replay。工厂在源码探针未找到该签名时拒绝。

代价：relaxed 模式下 capture 期间其他“可能不安全”的 API 调用不再被运行时拒绝；
在 capture 流上本来非法的操作（如同步）仍然报错。PyTorch 对 capture 内 malloc 使用相同模式，
只是范围仅限那一次分配。

## version_gates 源码核查

门控 `torch_musa >=2.7.1,<2.9.1`，核查来源为容器内 `/home/torch_musa` 参考 checkout：

| 发布线 / tag | commit | `capture_begin` 签名 | allocator relaxed guard | 结论 |
|---|---|---|---|---|
| release/2.7.1、tag `2.7.1.post1` | `b7862e1c`、`15bf95a4` | 一致 | 注释掉 | 纳入；参考 checkout 中最早的发布线，作为下界 |
| release/2.9.0、tag `2.9.0.post1-rc4` | `08d66e77`、`b0660141` | 一致 | 注释掉 | 纳入 |
| release/2.9.1、tag `2.9.1.post1` | `01a53e62`、`4c646b65` | 一致 | `REAL_MUSA_VERSION >= 5010` 时启用 | 排除：上游已修复 |

参考 checkout 没有 2.8 发布线。2.9.1 以低于 MUSA 5.1 的 SDK 构建时 guard 仍被编译掉，
但该组合未做运行验证，暂不纳入；早于 2.7.1 的版本未核查。

## 验证（RC5：torch/torch_musa 2.9.0.post1、MUSA SDK 4.3.8、Python 3.10.12）

| 项目 | 结果 |
|---|---|
| 进程内状态 | `applied (trigger=already-imported)`；默认模式 capture `x.float()` 后 replay 与 eager 一致 |
| `test_graph_capture.py` | 模式映射、透传、非法调用、拒绝、门控边界（2.7.0/2.9.1rc1/2.9.1/2.9.1.post1 拒绝，2.7.1/2.7.1.post1/2.9.0.post1 应用）及设备 smoke（4 种模式 × 3 种分配，改写静态输入后 replay 与 eager 逐位一致） |
| 原先 skip 的 graph 用例 | gemma4 PLE、SiLU bf16/fp16、paged FA2 graph replay、FA2 生成对照、flash256 全部通过 |
| 旧栈（torch_musa 2.7.1） | gemma4 PLE、SiLU×2、paged FA2 graph replay 通过；FA2 生成对照因该环境仍是旧 flash-attn（拒绝 q≠k）失败，与本补丁无关 |
| 全量 pre-push（`bash scripts/ci/pre-push.sh`，2 卡） | lint 通过；**2906 passed、32 skipped、0 failed**，退出码 0 |

隔离运行的三个设备测试原先不会加载本补丁：`test_silu` 与 `test_real_flash256` 的 `ONLY`
各自只含被测补丁，gemma4 PLE smoke 不安装 adapter。现把本补丁 ID 加入 `ONLY`，
gemma4 smoke 在 `ONLY` 限定下显式 `install()`；被测补丁之外的其他补丁仍保持关闭。

## 剩余限制

- 2.9.1 以 MUSA < 5.1 构建的组合与早于 2.7.1 的版本未覆盖。
- 本补丁不处理 capture 失败后的 pool 清理；在关闭本补丁或范围外版本上仍会出现上述连锁错误。
- 退役条件：交付的 torch_musa 在 `musaMallocMaybeCapturing` 中启用 relaxed guard 后，
  禁用本补丁重跑原生复现与上述设备用例。
