# DeepSpeed zero-warmup 与恢复契约修复（2026-10-08）

本轮修正现有候选把 `last_batch_iteration` 无条件设为 0 的问题。现在零预热可以使用最大 LR 开始，同时保留 DeepSpeed 的计步及 optimizer 恢复约定。修改位于 [deepspeed.py](../../src/training_musa_adaptor/patches/deepspeed.py)。

## 实现

| 补丁 ID | 目标与行为 |
| --- | --- |
| `deepspeed.lr-scheduler.zero-warmup-initial-lr` | 新增 `WarmupLR.get_lr` 局部包装。在 MUSA 进程、warmup_num_steps=0、尚未开始时返回 max_lrs；其余情形调用原函数。WarmupDecayLR 继承此方法，保留自身衰减公式。 |
| `deepspeed.lr-scheduler.zero-warmup` | 构造包装仅接受精确整数 0，经原构造器验证 optimizer/参数组并初始化，再恢复零预热。保留传入 last_batch_iteration，不改原 step/state_dict/load_state_dict。 |

具体约定：

- 新构造器的 last_batch_iteration 保持 **-1**，optimizer 初始 LR 为 max_lr，第一次 step 到 **0**。旧候选的“构造即 step 0”断言被删除，因为它会跳过原生计数位置。
- 显式 last_batch_iteration 恢复值保持原样，构造器不覆盖 optimizer 现有 LR，也不凭空创建 `_last_lr`；与原实现一致，恢复构造后的 get_last_lr 需先调用 step。
- WarmupDecayLR 使用原 `max(0, (total_steps - last_iteration) / max(1, total_steps))` 系数（此处 warmup=0），包括非零 min_lr；不复制调度公式到补丁中。
- 正预热、0.0/False/负数、错误参数组长度等仍通过原验证。非 MUSA 进程委托原行为。默认 max_lr 保留每个 optimizer 参数组自己的 LR。
- 继续训练应按 DeepSpeed 约定同时恢复 optimizer 和 scheduler；load_state_dict 本身仍只恢复计数，不扩张成重写 optimizer 的 API。

构造补丁显式 requires 初始 LR 补丁。同模块依赖由现有引擎处理；不新增特殊配置逻辑。默认配置和 deepspeed 套件会包含两者。如果手工使用 ONLY，需同时包含这两个 ID，或选用整个 deepspeed 套件；仅列构造 ID 会按依赖不满足拒绝，不隐式打开前置。禁用初始 LR 补丁也会阻止构造补丁应用。

## 版本审计

两个 ID 均从此前未经充分验证的宽范围收紧到 **deepspeed ==0.19.7、torch_musa ==2.7.1**。

| 核查版本 | 实際源码差异 | 本轮启用 |
| --- | --- | --- |
| 0.17.2、0.18.9 | 不显式拒绝 0，但将 warmup 步数提升为至少 2；默认 max_lr 从首个参数组取得 | 否，不能将其当作真正 zero-warmup 支持 |
| 0.19.6、0.19.7 | 两版 WarmupLR 相同：严格拒绝非正整数；默认 max_lr 按各参数组取得。WarmupDecayLR 与前两版相同 | 仅设备测试的 0.19.7 |

发行来源为本地官方 sdist，以及从 [PyPI 0.19.6 发布元数据](https://pypi.org/pypi/deepspeed/0.19.6/json) 获取并验证 SHA256 的 sdist。GitHub raw 获取失败没有记成源码核查成功。逐 archive/类 SHA256 保存在 `source-audit.json`；源码快照位于 audit/。本机安装的 lr_schedules.py 与 0.19.7 sdist 字节完全一致。这里采用发行包哈希标识，不虚构未取得的 git commit。

核查范围和设备范围分别记录；邻近发行被排除是保守验证边界，不代表已证实不兼容。门控测试验证 0.19.6、0.19.7rc1、0.19.8、torch_musa 2.7.0/2.7.2 均在执行工厂和修改目标前拒绝。

## 验证与退出限制

环境：MTT S5000、torch/torch_musa 2.7.1、DeepSpeed 0.19.7、Transformers 5.16.1。证据在[本轮目录](../../../transformers-musa-report/development/20261008-scheduler)（需相邻 report checkout）。

| 验收 | 结果 |
| --- | --- |
| 独立 LR 序列 | 常量/线性衰减、两参数组、初始 -1、恢复 2、显式 step、默认 max_lr 和非法参数通过 |
| 新进程 checkpoint | WarmupLR/WarmupDecayLR 均分别执行 reference、save、state 恢复、构造参数恢复四个进程；MUSA 参数、SGD momentum、optimizer LR、scheduler 计数及后续 LR 序列与不间断训练**完全相同** |
| 局部测试 | `unit-r2.log/xml`：31 passed，退出码 0；四进程数值结果归档于 checkpoint-acceptance/ |
| 静态检查 | `quick-check-r2.log`：ruff/black/isort 通过；`mypy-r1.log`：51 个源码文件通过 |
| 原始五个节点，默认 runner | 测试断言 5 passed、无 skip/error，但进程退出码 **-6**，见 original-r1/。不能记为完整正常退出 |
| 相同冻结源码与五节点，显式清理 harness | 5 passed、退出码 **0**，见 original-explicit-cleanup/；两个 ID 的 events 状态均为 applied |

五个原节点是 ZeRO-2/3 BF16 HF optimizer + DS scheduler 的训练恢复、optimizer/scheduler 组合、ZeRO-2/3 HF optimizer CPU offload。它们使用测试自身的单 rank 环境，不是多 rank 验收。新进程 checkpoint smoke 是 **MUSA SGD 参数 + 原 DeepSpeed scheduler**，不等于 ZeRO 分片 checkpoint 的新进程验收。

默认 runner 在全部断言通过后，MCCL watchdog 于 interpreter shutdown 报 MUSA initialization error 并 abort。独立 `single_rank_cleanup.py` harness 在 sessionfinish 明确验证 world_size=1，然后调用公开 destroy_process_group；同一冻结源码与节点正常退出。没有屏蔽异常、改测试断言、关闭 watchdog 或强制退出码为 0，也没有在 adaptor 中加入全局 atexit 行为。

**限制仍在**：未显式清理进程组的默认退出路径还需单独处理。上述结果证明本轮 scheduler 及原测试行为通过，不能声称默认 runner 生命周期缺陷已经由生产 patch 修复。多 rank 的 group 销毁顺序必须另行验证，不能把单 rank harness 直接套用。

## 复现

在 adaptor 仓库根目录：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=src \
  python -m pytest tests/test_deepspeed.py -q
bash scripts/ci/quick-check.sh
mypy
```

原始节点的冻结源码、命令、原始非零退出日志和显式清理命令都在证据目录。`run_clean_exit.py` 保存了修改后 command.json，并复用了 original-r1/source；它只用于这五个单 rank 节点的诊断验收。

后续更新：fp16 capability 的实际 accelerator 边界及 fused Adam 桥接已在[optimizer 续轮](DEEPSPEED_MUSA_FUSED_ADAM_2026-10-08.md)处理；SynthID double、未清理 MCCL 的退出生命周期及 MLA/cache/eager JIT 队列仍开放。torch.compile/inductor 不在当前 torch_musa 2.7.1 修复范围。本轮没有重跑全量报告或宣称全量目标完成。
