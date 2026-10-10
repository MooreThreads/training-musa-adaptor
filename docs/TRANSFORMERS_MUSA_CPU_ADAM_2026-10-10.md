# Trainer ZeRO CPUAdam 适配与验收（2026-10-10）

## 问题与修复

对 09-29 清单中尚缺当前验收的 43 个 `TestTrainerIntegrationDeepSpeed`
节点进行冻结源码复测：38 passed、2 failed、3 skipped。失败仅为 ZeRO-2/3
使用 DeepSpeed 原生 CPUAdam 的 optimizer offload；HF optimizer offload 已通过。
三个 early-get-last-lr 节点由上游测试主动 skip，不计为通过。

`CPUAdamBuilder` 继承 CUDA 构建器。torchada 的 CUDA 可用性接口在 MUSA 上返回
真，通用 JIT 因而请求 `/usr/local/musa/bin/nvcc`，在编译 CPU 源码之前失败。
新增 `deepspeed.cpu-adam.musa-cpu-jit`，目标为
`deepspeed.ops.op_builder.cpu_adam:CPUAdamBuilder.jit_load`：

- 仅在 MUSA 可用时采用原始 CPUAdam 的两个 C++ 文件与 includes；使用原生
  CPU architecture、SIMD、OpenMP 参数，明确 `with_cuda=False` 和禁用 CUDA 宏。
- 保留 `load()` 的预编译库和缓存优先级；成功后写入原生 `_loaded_ops` 缓存。
  保留兼容性检查及构建异常，不重试其他优化器。
- 不替换 Adam 算法、状态格式、offload 配置，不改全局设备可用性和 arch 环境变量。
  非 MUSA 委托原方法；工厂不写目标，实际包装签名仍为 `(self, verbose=True)`。

依赖仍是 DeepSpeed 原生 C++ 构建依赖：C++ 编译器、Ninja、OpenMP。
首次使用会编译并缓存动态库；未进行吞吐或编译性能基准。

## 源码与门控

读取并按 SHA256 校验 PyPI 原始 sdist：

| 版本 | sdist SHA256 |
| --- | --- |
| 0.19.0 | `3934044178af8161be6c13475da8c49fd7185cbb0563a4ba43486dc178e7f70b` |
| 0.19.6 | `31593acffbe4794c74446094122b1bc29d8c73a137e37aff899ca4a6480df2d8` |
| 0.19.7 | `c6640ecbda08ec6b4b6c72521155351719f145f48d850687b7332f503992921c` |

三版 CPUAdamBuilder、OpBuilder.load/jit_load、TorchCPUOpBuilder 的 CPU flags
一致；DeepSpeedCPUAdam 初始化的差异为文档说明，step 契约一致。
仅开启设备验收版本 `deepspeed ==0.19.7`、`torch_musa ==2.7.1`；邻近版本及
预发行版本拒绝是未验收边界，不能据源码相同宣称跨版本支持。

## 验证与复现

环境：MTT S5000，torch 2.7.1、torch_musa 2.7.1、torchada 1.86、
DeepSpeed 0.19.7、Transformers 5.16.1（源码
`93c8b7b485963a10800c91f55304db6be211c2bd`）。

证据位于相邻报告仓库 `transformers-musa-report/development/20261010-trainer-zero/`
（需要相邻 checkout）；`current/` 保存原始 43 项复测，`offload-fixed/` 保存修复后
四种 optimizer offload 配置：**4 passed，0 failed，0 skipped**。
每个目录包含冻结源码、manifest、命令、事件与 JUnit。

原生 CPUAdam 独立数值测试使用 FP32 CPU master parameters，两个参数组，
shape 257 与 3×5，非默认 betas/eps/weight decay，逐步与 torch.optim.Adam/AdamW
对照参数、两项动量和 step；第 3 步保存，第 7 步对比，新进程从第 3 步继续。
Adam/AdamW 数值与两个新进程恢复场景均通过（`numerics.log`）。
不据此宣称所有低精度 CPU master/state 组合均验收。

```bash
# 在 adaptor 根目录执行；安装补丁由脚本显式完成。
MUSA_VISIBLE_DEVICES=0 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  PYTHONPATH=src python tests/cpu_adam_smoke.py
PYTHONPATH=src python -m pytest tests/test_deepspeed_cpu_adam.py tests/test_deepspeed.py -q
```

维护回归发现旧 `deepspeed_fused_adam_smoke.py` 依赖默认自动激活；默认已关闭时，
它未安装补丁并产生错误数值。脚本现显式 `adaptor.install()`；保留失败日志，不改
数值断言。本轮 CPUAdam smoke 同样显式安装。

双卡测试的 `TRANSFORMERS_TEST_DEVICE=musa` 被上游未知设备数量回退为 1，
尽管实际 `torch.musa.device_count()==2`。使用既有 CUDA 兼容接口
`TRANSFORMERS_TEST_DEVICE=cuda`、`MUSA_VISIBLE_DEVICES=0,1`、`RUN_SLOW=1`
执行真实 MUSA 双卡用例；不修改上游测试工具的设备表或跳过条件。
早期 slow gate 与设备数量导致的 skip 证据保留，均不算验收通过。

维护回归最终为 **56 passed**（含修正激活入口后的 FusedAdam 新进程恢复），
台账检查 **356 passed**，quick-check 通过，mypy **66 个源文件通过**。
早期回归失败和复核日志保留于 `unit.log`、`fused-recheck.log`；最终结果为
`unit-final.log`。

本轮原始 43 节点合并观察结果为 **40 passed、3 个上游 skip**；其中 38 项来自
`current/`，两个 CPUAdam 失败在 `offload-fixed/` 中关闭，非同一最终源码全量重跑。
全清单跨快照观察索引现为 **884 passed、71 failed、64 not-observed、3 skipped**。
该索引不是当前源码的完整验收，整体适配仍未完成；compile/Inductor 继续延期。

双卡最终结果：`distributed-compat/` **3 passed、0 failed、0 skipped**（166.71s），
覆盖 ZeRO-2 optimizer offload、ZeRO-3 optimizer offload，以及 ZeRO-3 同时
offload optimizer/parameters。此处训练验收不等价于所有多 rank checkpoint 恢复
配置验收。单卡和双卡冻结快照中的补丁源码与最终工作区 SHA256 一致，见
`final-evidence.json`。
