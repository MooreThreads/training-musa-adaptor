# 122B 首个 backward：EP 长等待与 autotune 同步（2026-10-29）

关联 ID：`megatron.moe.ep-host-ready`、`triton.musa.autotune-current-stream`；
关联分派：`megatron.ssm.gated-delta-rule.tilelang`。
本记录更新 [10-28 的未定位现象](QWEN35_122B_PP2_WORLD8_2026-10-28.md)，
验收状态集中于 [补丁台账](../PATCH_LEDGER.md)。

## 本轮证据

**仅修复 Triton benchmark 不足以解决冷缓存问题。** 预热缓存的 1 步通过后，
独立空缓存仍挂起。最终全部 rank 栈显示：rank0–3 等主机 pipeline shape 交换，
rank4–7 均在 MoE `_maybe_dtoh_and_synchronize` 的事件等待。GDN JIT 已完成，
同样的现象可在不含模型或 GDN 的 EP 计数通信小程序中重现：

- 8 ranks、两个独立 EP=4 子组，先完成一轮 int64[256] all-gather 与侧 stream D2H；
  第二轮只让 rank6 在主机等待 210 秒。rank0–3 正常完成全部三轮；rank4–7 在
  rank6 加入后仍不能完成第二轮，外部 480 秒超时退出 124。
- 同一实验只在每轮 all-gather 前加入对应 EP 子组的 Gloo barrier：210 秒结束后
  完成三轮，全部 rank 的 all-gather 结果符合 CPU 参考，退出 0。

驱动在失败轮次生成的 `.mudmp` 进一步确认了失效位置：

```text
MUSA_ERROR_LAUNCH_TIMEOUT
ExceptionType: ContextSwitchTimeout
kernel name: _Z43mcclKernel_AllGather_RING_SIMPLE_Sum_int8_t12mcclWorkElem
```

完整 122B 冷缓存失败和无 GDN 的 EP 最小失败各有四份转储，kernel 名一致。
最小复现中早到的 rank 约在 203 秒后产生转储，晚到的 rank 在其后也超时；主机
等待事件没有及时把该错误传播到训练日志。原始 int64 计数由 MCCL 以字节流进行
AllGather，因此转储中的 int8_t 不代表本项目改了计数 dtype。
所有转储已移到 `/tmp/gdn-122b-20261029/device-dumps/`，未混入源码目录。

这将问题定位到当前栈中 EP AllGather 长时间等待触发的设备超时；GDN 首次编译
约 195 秒、后续新 kernel 编译再叠加几十秒会触发它。这里没有修改驱动的超时和
错误传播实现，不能推断所有后端或版本均如此。单算子能够执行、无 EP 脚本正常，
与这组证据一致。

单卡 GDN（B=1、S=8192、H=64、DK=DV=128，BF16 q/k/v/beta、FP32 g）
逐 kernel launch 后同步，两轮前反向均完成。另测 S=1357、g=-rand*0.001 的弱衰减
及非整 chunk 分支，两轮均完成。`k2_fused_guard_kernel` 首次 TVM/Z3 编译约 195 秒，
native 栈显示它在做证明和向量化；不能将这一段的 0% GPU 利用率认定为死锁。
这些完成性实验没有独立数值参考，不宣称补齐全部 GDN 数值覆盖。

8 卡原配置中，捕获了更具体的阻塞：

```text
rank0 autograd:
  FLA causal_conv1d_bwd
  -> CachedAutotuner / Autotuner._bench
  -> triton.testing.do_bench:159
  -> torch.musa.synchronize -> musaDeviceSynchronize -> muCtxSynchronize
rank4 main:
  MoE token_dispatch -> _maybe_dtoh_and_synchronize
  -> muEventSynchronize
```

此时 GDN backward 已执行到后续 convolution；不能把全部等待归于 TileLang kernel
或并发写编译缓存。全设备 fence 会等待其他 stream 上的通信；pipeline 对端推进还需要
被 fence 阻塞的主机线程。这一依赖环由以下两 rank 实验独立验证：

1. 先初始化 MCCL collective 和 P2P 通信器，预热 benchmark 的内存分配。
2. rank0 发起 `irecv`，然后 benchmark 当前 stream 上的 `x.add_(1)`。
3. rank1 等主机 Gloo barrier，只有 rank0 benchmark 返回后才发送数据。
4. 原版打印 `BENCH_ENTER` 后不返回，rank1 的 Gloo 45 秒超时，launcher 退出 1；
   修复版打印 `BENCH_DONE`，两 rank 完成且退出 0。

首个最小实验未预热 P2P 通信器，阻塞在 irecv 初次初始化，未进入 benchmark，
已排除该轮作为 benchmark 证据。

## 修改与契约

主要修复是 [moe_host_ready.py](../../src/training_musa_adaptor/patches/megatron/moe_host_ready.py)：
在原生 `MoEAlltoAllTokenDispatcher.preprocess` 前增加 EP 子组 Gloo rendezvous。
只覆盖 eager、expert TP=1、EP>1、非容量填充、MUSA/MCCL 路径；不使用 WORLD barrier，
因此 PP 两个 stage 可以独立推进。按 WORLD/native group identity 缓存控制组并继承
原 group 的超时；局部同步的 group 创建只要求子组成员参与。额外 group 由 distributed
teardown 销毁，撤销 Python 补丁不主动做跨 rank 销毁操作。

每次 preprocess 增加一次主机 barrier，有额外主机通信开销；不增加训练 tensor 的 CPU
搬运或设备同步。原生 counts、splits、激活/梯度 collectives、返回值、重算与异常保持。
容量填充、expert TP>1、graph、EP=1 及非 MUSA/MCCL 保留原实现。

[实现](../../src/training_musa_adaptor/patches/torch/triton_bench.py) 是普通 AttrPatch，
替换 `triton.testing.do_bench`。仅 native MUSA driver 改用当前 stream 的同步和显式
event.record(stream)，保留 5 次估时、warmup/rep、L2 清空、grad_to_none、quantiles、
return_mode 和异常传播；非 MUSA driver 调用捕获的原函数。保留厂商实际签名，
包括未使用的 `device_type=None`。不修改 Torch/MUSA、TileLang 或算子扩展安装源码。

benchmark callback 应在调用者当前 stream 上提交被计时工作；这不提供跨多个无依赖
stream 的整体计时。补丁不改变 GDN 算法、并行计划、dropout、精度或训练配置。
应在 FLA 构造 Autotuner 前激活；已有实例可能持有旧 benchmark 句柄，需新进程验证。

## 版本与源码审计

| 版本/固定提交 | 目标与调用方 | 契约与取舍 |
|---|---|---|
| Triton v3.1.0 / `cf34004b8a67d290a962da166f5aa2fc66751326` | `python/triton/testing.py`、`runtime/autotuner.py` | 有 fast_flush/device_type 参数；Autotuner 直接按模块导入 benchmark；不匹配本变体，排除 |
| v3.2.0 / `9641643da6c52000c807b5eeed05edaec4402a67` | 同上 | driver 提供 benchmark/cache；3 次全设备同步，保留计时统计；官方 do_bench 无 device_type，厂商变体仍保留它 |
| v3.3.0 / `819e9c8c29ad2ae96cbd93a1d3b8a3a0f4c8f09c` | 同上 | 改用 driver.clear_cache 与 Python statistics；排除，不能直接复用本变体 |
| 本机 vendor Triton 3.2.0 | `testing.py`、`runtime/autotuner.py`、`backends/mtgpu/driver.py`，FLA `ops/utils/cache.py` 与 `modules/conv/triton/ops.py` | MUSA driver 的 get_benchmarker 延迟导入 testing.do_bench；默认与 legacy warmup 路径均使用它；支持自定义 benchmark 的路径不改 |

固定提交源码来自
[3.1](https://github.com/triton-lang/triton/tree/cf34004b8a67d290a962da166f5aa2fc66751326/python/triton)、
[3.2](https://github.com/triton-lang/triton/tree/9641643da6c52000c807b5eeed05edaec4402a67/python/triton)、
[3.3](https://github.com/triton-lang/triton/tree/819e9c8c29ad2ae96cbd93a1d3b8a3a0f4c8f09c/python/triton)。
本地核查副本在 `/tmp/gdn-122b-20261029/upstream/`。

门控为 `triton ==3.2.0` 和 `torch_musa ==2.9.0.post1`，另检查发行元数据存在、
原函数模块与实际签名。不是宣称其他版本已证实有/无死锁；仅纳入本轮厂商栈。
测试覆盖 3.1 / 3.2rc / 3.2 / 3.2+musa / 3.3，以及 MUSA 2.7.1 / 2.9.0 /
2.9.0.post1 / 2.9.1；源码核查范围与设备验证范围不同。

EP 补丁另核对以下固定源码的 `MoEAlltoAllTokenDispatcher` 构造、preprocess、D2H
同步和 MoELayer 调用方（`transformer/moe/token_dispatcher.py`、`moe_layer.py`）：

| Megatron tag | SHA | 对照 |
|---|---|---|
| core_v0.18.0 | `ba7b5ebce12af60627a80985792a1449ce45f46c` | 同样先 gather counts 再侧 stream D2H；`preprocess(self, routing_map)` 契约一致 |
| core_v0.19.0 | `5be9626709af2722333bf54797c954c09edeada3` | 与本机源码两文件逐字节相同；其他 dispatcher 新增 HybridEP/NCCL-EP 路径，本补丁不覆盖 |
| core_v0.19.2 | `4b4acac9a1d28ea6829c8d4f566d75698a21249d` | 上述两文件与 0.19.0 相同；本机发行元数据是 0.19.2 |

运行门控保守地仅启用 `megatron-core ==0.19.2` / `torch_musa ==2.9.0.post1`，
并核对模块、实际签名与元数据存在。其他已核查 tag 的排除是本轮验收范围选择，
不是已证明不兼容；0.19.3 及后续未核查。测试覆盖更早版本、预发布、厂商后缀及下一版。

本机 Triton wheel SHA256：
`e24cb4a7ae0d484048785b0c3cd6de8aabfb583e047bcf5702956511865e1da1`。
安装源码 SHA256：

- testing.py：`3c0f9f821711d471214786bb298b9de26e7e4215c7cceef0a11a4b91fec93e31`
- runtime/autotuner.py：`9a8da56c9d7243a4ee89497c7ce2822459de9d31953fd07c0be0f20f9dc47cfa`
- backends/mtgpu/driver.py：`47d94f383772ddb8ef257aab32c5691860a44770a81cd559cd33c97277d5ca8f`

## 环境与运行结果

- 8 × MTT S5000 80 GiB，driver 3.3.5-server；Python 3.12.13。
- Torch / torch_musa 2.9.0.post1，Torch `0fabc3ba`，镜像记录 MUSA `f021653d`；
  实际 import 在 `/usr/local/lib/python3.12/site-packages/`。
- tilelang_musa 0.1.12+musa.4，build 2026-10-10，commit
  `d6fcb203ca038b82410a64bc83a1714ab451460d`。
- torch_musa_op_extension 0.1.0 editable `/home/torch_musa_op_extension`，
  commit `bbc7be6e0a94739e10cb2ae0dd00e7350089ef5b`，源码未改。
- Megatron-Core 0.19.2、mcore-bridge 1.6.5、ms-swift 4.5.3、TE 2.13.0+4d33acc2。
- adaptor 通过 `PYTHONPATH=/home/training-musa-adaptor/src` 使用本工作区；
  未指定 PYTHONPATH 的单元命令最初读到已安装 wheel，收集失败，改正来源后重跑。
- 122B-A10B，TP=1 / PP=2 / EP=4 / DP=4 / CP=1，BF16、seq cap 8192、
  global batch 64、micro batch 1、LoRA r8、full recompute，脚本的随机初始化模式。
  数据为历史同一 NeXTVideo JSONL，仅将临时副本中的旧 `/home/mount/` 挂载路径换成
  当前 `/mnt/his_test/`，未改变样本。原路径首轮 FileNotFoundError 退出 1，不计验收。

| 轮次 | 结果 | 证据（任务临时目录） |
|---|---|---|
| 原配置启用 TileLang，未修复 | 捕获上述 autotune/MCCL 等待，人工终止本轮进程 | `train-warm.log`、`train-stack0.txt`、`train-stack4-hang.txt` |
| 修复首轮 | 20 分钟超时退出 124；JIT 后仍未完成，未捕获最终 native 栈，不能按成功登记 | `train-fixed.log` |
| 修复后预热缓存复验 | 1/1 步，退出 0；loss 12.9044857、grad_norm 19.66918564、46.78 GiB、297.264832 s/it；checkpoint-1 保存完成 | `train-fixed2.log`、`train-fixed2/v0-20261029-142621/logging.jsonl`、定时 native 栈 |
| 仅 benchmark 修复，独立空 TileLang 缓存 | JIT 完成后 EP 事件等待仍挂起，终止本轮；全 rank 栈已保存 | `train-cold.log`、`train-cold-all-*.txt` |
| 不含 GDN 的 EP=4 / 210 秒偏斜 | 原版 480 秒超时退出 124；主机 rendezvous 版三轮全通过、退出 0 | `ep-probe.log`、`ep-probe-1.log` |
| 两项修复，新的独立空 TileLang 缓存 | 原训练脚本完成 1/1 步及 checkpoint-1 保存；loss 12.9044857、grad_norm 19.66889572、46.27 GiB、720.603395 s/it（含全部首次 JIT） | `train-ep-fixed-cold.log`、`train-ep-fixed-cold/v0-20261029-151112/logging.jsonl` |
| 两项修复，预热缓存与固定运行器 | 1/1 步，退出 0；loss 12.9044857、grad_norm 19.66882896、46.10 GiB、169.658706 s/it；checkpoint-1 保存 | `train-ep-fixed-warm.log`、对应 `.exit` |
| 两项修复，固定运行器最终空缓存复验 | 1/1 步，退出 0；loss 12.9044857、grad_norm 19.66862297、46.33 GiB、705.915051 s/it（含全部首次 JIT）；checkpoint-1 保存 | `train-final-cold.log`、对应 `.exit`、`train-final-cold/v0-20261029-153249/logging.jsonl` |

冷缓存完整修复轮次的临时外层运行器被本轮编辑后，bash 在内层训练正常返回后读取了
错误的文件偏移，额外执行了 `-fixed-cold.log`，外层退出 127。这是诊断运行器错误，
不能把整条外层命令记成退出 0；内层脚本已打印最终训练摘要和正常保存完成，且在
`set -e` 下继续到了后面的错误命令。随后使用不再编辑的独立运行器复验并显式落盘退出码。

所有证据根目录：`/tmp/gdn-122b-20261029/`。时长包含 autotune、数据处理等；
预热复验期间另有单卡非整 chunk 诊断，不作为独立吞吐基准。没有性能提升结论。
上述并发诊断指仅 benchmark 修复的 `train-fixed2` 轮次；最终双补丁预热轮次
`train-ep-fixed-warm` 单独运行。169.7 秒是单步观测，不是新增主机 barrier 的独立开销
测量，也不能与含不同 JIT/缓存状态的历史轮次计算吞吐提升比例。

最终复验入口（从仓库根目录执行；临时 JSONL 仅修正挂载路径）：

```bash
TRAIN_DATA=/tmp/gdn-122b-20261029/train.jsonl \
OUTPUT_DIR=/tmp/gdn-122b-20261029/train-final-cold \
TILELANG_CACHE_DIR=/tmp/gdn-122b-20261029/final-cold-cache \
TRAIN_ITERS=1 bash examples/v20260826/06_qwen3.5_122b.musa.sh
```

该轮开始前 `final-cold-cache` 不存在；未设置 GDN DISABLE 条目。复跑时换新的任务目录，
不要删除共享 kernel cache。预热轮次使用前一轮已填充的 `ep-fixed-cold-cache`。

最小设备入口：

```bash
PYTHONPATH=src TMA_RUN_INTEGRATION=1 \
  python3 -m pytest tests/test_triton_bench.py -q
```

本轮检查（均显式使用本工作区 src）：

- `python3 -m pytest tests/test_moe_host_ready.py tests/test_triton_bench.py tests/test_triton_compat.py tests/test_ssm.py tests/test_patch_signatures.py tests/test_config_suites.py tests/test_cli.py -q --disable-warnings`：
  退出 0，224 passed / 3 skipped；skip 是未开启 integration 的三个硬件入口。
- 上述最小设备入口另跑：退出 0，12 passed，无 skip；设备 worker 检查接收数据为 2。
- `TMA_RUN_INTEGRATION=1 python3 -m pytest tests/test_moe_host_ready.py -q --disable-warnings`：
  退出 0，18 passed，无 skip，240.63 秒（含 210 秒主机延迟）；
  真正的 MoEAlltoAllTokenDispatcher 原生 preprocess / D2H 与独立 CPU 路由参考对照。
  随后新增的元数据/签名/原异常拒绝单元也在上述 224 passed 中通过，硬件实现未变。
- Ruff 0.16.8 全仓 src/tests/check_docs.py：退出 0；isort 5.13.2 同范围：退出 0；
  Black 26.5.1 本轮 Python 文件：退出 0；`git diff --check`：退出 0。
- `quick-check.sh` 未全绿：Black 26.5.1 要求重排 21 个本轮未改文件；
  单独执行 `check_docs.py` 退出 1，唯一错误是已有
  `examples/v20260826/05_qwen3.5_35b.musa-validation-20261022.md` 的
  `../training-musa-adaptor/docs/archive/FROZEN_LINEAR_SINGLETON_GRAD_2026-10-22.md`
  链接不存在。本轮文档无新增链接/示例错误，未改动用户 examples 来消除基线失败。
  mypy 2.4.1 的两个新增模块检查退出 0；全 src 检查退出 1，仅余未修改的
  `patches/torch/optimizer.py:26,51` 的 AST 类型错误（119 个源文件）。工具安装在
  任务临时目录，未升级训练栈。未跑完整 pre-push 全 tests。

122B 复验保持 GDN 分派启用，使用原脚本与临时产物目录；参数记录见对应 bench_meta.json。
未执行 30 步长跑、预训练权重加载、新进程 checkpoint 恢复、多机或 graph/compile 验收。
单步 loss/grad_norm 的显示精度一致不等于所有参数梯度或长期训练完全等价。
