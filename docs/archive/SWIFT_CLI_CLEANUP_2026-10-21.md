# ms-swift Trainer CLI 的 MUSA/MCCL 正常退出清理

[补丁台账](../PATCH_LEDGER.md) · [训练示例](../../examples/ms_swift/README.md)

将原 9B SFT/CPT/DPO 启动入口中的正常退出清理移至 adaptor。三个脚本现通过
`torch.distributed.run --module swift.cli.sft/rlhf` 执行官方 CLI，不再生成 `entry.py`。
CPT 保留原来的 SFT pipeline、`use_chat_template=false` 与 `loss_scale=all`，没有改为 PT 参数类。
独立 PT CLI 也有对应补丁。Megatron 已有清理逻辑，不在本次目标中。

## 行为与所有权

[cli_cleanup.py](../../src/training_musa_adaptor/patches/ms_swift/cli_cleanup.py) 的三个 AttrPatch
包装原入口，保持 `args=None` 签名、返回对象和异常。仅在直接调用方满足以下条件时进入退出管理：

- 调用位于当前安装的 `swift/cli/sft.py`、`pt.py` 或 `rlhf.py` 模块体，匹配代码路径与 `__file__`；
- 该调用方正在作为进程的 `__main__` 执行，其 globals 就是当前 `sys.modules['__main__'].__dict__`；
- 原入口执行前没有已初始化的进程组，正常返回后存在 MCCL world，且 MUSA 可用。

满足条件后执行原示例已使用的 `torch.musa.synchronize()` → `destroy_process_group()`。
所有 rank 都执行；不新增 barrier，不在 `finally` / `atexit` 中销毁，不捕获或重试训练、同步及销毁异常。
同步步骤沿用原退出序列，本轮未证明它在所有负载下都不可省略，也未宣称性能改善。
调用前已经存在的 WORLD 归调用方管理；普通 Python API、间接函数调用、非 MCCL 后端不被清理。
发行元数据缺失或函数身份不符合已审计入口时，工厂拒绝应用。
补丁卸载只恢复绑定，不执行跨 rank 集体清理。

## 版本与源码

门控：`ms-swift >=4.5.0,<4.5.4`，Torch/Torch-MUSA `>=2.9.0,<2.9.1`。
下界采用本项目当前核验的 4.5 / Torch 2.9 栈；相邻旧版本入口虽相同，不据此扩大硬件范围。
上界为尚未核验的版本边界，不是已证实不兼容点。

| ms-swift tag | commit |
|---|---|
| v4.4.0 | `0bf4560c321fea823c147461085d8a20a9cd762b` |
| v4.4.3 | `e1287928be4451b9ed5e2fb00a24ad3c8f61287b` |
| v4.5.0 | `074cacc1b8a0a5f5816913bc2e42ab295754cf83` |
| v4.5.1 | `7aebb021eac6659d9ae5a8b216e204afde18342c` |
| v4.5.2 | `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` |
| v4.5.3 | `faed594ce0edabdd82a50a3d4111b0f0ffd9487a` |

核对了 `swift/cli/{main,sft,pt,rlhf}.py` 与 `swift/pipelines/train/{sft,pretrain,rlhf}.py`
的入口函数：上述版本的相应 CLI 模块和入口函数 AST 各自一致。外层 launcher 通过子进程
执行 CLI 文件；各 CLI 直接调用相应 pipeline 入口，后者只构造 pipeline 并返回 `.main()`。
`swift.utils.torch_utils.init_process_group` 会保留已有 WORLD，因此本补丁也拒绝接管它。
Megatron pipeline 在正常返回后已有 `destroy_process_group`，并明确避免放进 `finally`。

PyTorch 2.9 建议在每个 trainer 进程不再需要通信时主动销毁进程组，
参见[官方 shutdown 说明](https://docs.pytorch.org/docs/2.9/distributed.html#shutdown)。
本轮限定厂商 Torch/MUSA 2.9.0.post1 的实际执行，未将 NCCL 文档当作 MCCL 完整行为证明。

## 验证与限制

环境：ms-swift 4.5.3、Torch/Torch-MUSA 2.9.0.post1，双 MUSA rank。测试入口：

```bash
python3 -m pytest tests/test_ms_swift_cli_cleanup.py -v
```

单元契约覆盖三个入口、非 CLI/嵌入式/间接调用、外部 WORLD、无 WORLD、非 MCCL、MUSA
不可用、训练/同步/销毁异常、原返回值、未知元数据、门控和卸载。
双 rank 测试执行真实 ms-swift CLI，测试期间用小 Linear/SGD pipeline 替换模型加载与大模型训练：
包含 MCCL 梯度 all-reduce、Gloo 子组 barrier、参数更新与每 rank 保存，检查正常清理、API/CLI
返回后外部 WORLD 仍可继续通信、训练异常后由测试调用方清理。
另验证仅 rank 0 抛错时 torchrun 在超时上限内以非零状态结束，并保留原始异常。
这是入口生命周期与小模型设备验证，不是实际 9B/32B 模型的完整 SFT、CPT、DPO 或精确恢复验收。

当前三个脚本的训练参数保持不变，定向 dry-run 检查官方 CLI 命令和数据转换。
本轮不复跑全量单测及历史 12 脚本训练矩阵；未来上游提供相同所有权边界的清理时可退役此补丁。


本轮结果：相关契约、签名与台账回归 **731 passed / 3 deselected**；随后补充精确后端名拒绝
用例，最终本补丁单元测试 **29 passed / 4 deselected**。双 rank 四个场景均通过：
正常返回、外部 WORLD、所有 rank 抛错、仅 rank 0 抛错；最后一项以预期的非零子进程状态判定。
SFT/PT/RLHF 三种 framework-first CLI 均在进入真实训练前观察到补丁绑定；三个 9B 脚本 dry-run 通过。
静态检查及 mypy（116 个源码文件）通过。原始 JUnit、冷启动检查和 dry-run 日志位于
`/tmp/tma-swift-cli-cleanup-njpd3n4b/`；该临时路径不随仓库分发。
