# DeepSpeed MUSA fused Adam 桥接与验收（2026-10-08）

本轮用当前环境已安装的 Apex MUSA 小算子替代 DeepSpeed FusedAdam 的 CUDA JIT 加载，保持原 optimizer 类、状态及配置。新增 `deepspeed.fused-adam.local-musa-apex`，并收窄已有 fp16 capability 补丁的设备判断。实现位于 [deepspeed.py](../../src/training_musa_adaptor/patches/deepspeed.py)。

## 原因与实现选择

修正 capability 后，原始 `test_basic_training_zero2_fp16` 明确失败于 `Unknown CUDA arch (3.1+PTX)`；其他同组节点此前报缺失的 fused_adam.so。当前安装的 amp_C 已链接 libmusa_python/libmusart，并导出同签名 multi_tensor_adam，支持 Adam/AdamW 和 bias_correction 开关。

torch_musa.optim 也包含 fused Adam，但 optimizer 构造、step 和状态接口与 DeepSpeed 不同。直接替换整个 optimizer 容易改变 checkpoint 和 bias correction 语义。本轮只包装 `FusedAdamBuilder.load`，向原 `FusedAdam.__init__/step` 提供 multi_tensor_adam 入口。DeepSpeed 继续负责 parameter groups、整数 step、closure、zero_grad、稀疏梯度拒绝、AMSGrad 拒绝及 checkpoint。

Apex MUSA kernel 与原 DeepSpeed kernel 的一个关键差异是 **moment 指针类型**：本机 Apex 的 m/v 必须为 float32，DeepSpeed 按参数 dtype 存储 m/v。因此不能直接把半精度 state 指针交给 Apex。

桥接对 fp16/bf16 state 创建临时 fp32 moment，调用 native kernel 后写回原 dtype/原 tensor；fp32 state 直接复用。其效果对应 DeepSpeed kernel 内部 float 计算后按 state dtype 写回，原 checkpoint 格式不变。参数、梯度、moment、设备、连续布局及列表长度在 dispatch 前检查；未知布局/子类不隐式展开。内核异常原样传播，不在失败后重试其他实现。

fp16 capability 仅在 CUDA 兼容接口可用、accelerator 当前设备经 torch.device 解析为 MUSA 时返回 True。MUSA 设备存在不再自动改写其他 accelerator 的结果；额外参数及 CPU/CUDA 路径委托原方法。

## 版本、provider 与配置边界

- kernel 桥接：torch **2.7.1**、torch_musa **2.7.1**、DeepSpeed **0.19.7**、Apex **0.1**。
- capability 修复：DeepSpeed **0.19.7**、torch_musa **2.7.1**，实际设备为 MTT S5000。
- Apex 0.1 被多个 build 使用，版本号本身不是兼容证明。工厂还核对其 FusedAdam Python 源码明确将 exp_avg/exp_avg_sq 初始化为 float32；未知源码或缺失 torch/DeepSpeed/torch_musa/Apex 发行元数据时拒绝应用。
- amp_C 在选中 MUSA 后才导入。已选中 provider 的 import/ABI/kernel 错误直接暴露。补丁使用已有 provider，不在运行时安装包或构建 CUDA 扩展。
- 正常 ZeRO 路径使用 fp32 master parameters，故不会为这些 state 增加半精度转换。直接使用半精度 FusedAdam 时承担下面记录的临时存储成本。

普通配置默认包含该补丁；如需对照原始加载路径，可通过既有 DISABLE 配置排除 `deepspeed.fused-adam.local-musa-apex`。禁用后本栈仍会遇到原 CUDA JIT 问题，不能据此认为 fused Adam 原生交付已修好。

源码审计覆盖 DeepSpeed 0.17.2、0.18.9、0.19.6、0.19.7 的 CUDA_Accelerator.is_fp16_supported/current_device_name、FusedAdam.__init__/step、FusedAdamBuilder.__init__/sources；这些目标在四版一致。只有上述当前栈启用，其他版本是未验证边界。Apex 使用本机 vendor 源码及二进制核查，没有把上游同版本号的其他构建列为已验证。

## 验证结果

证据位于[本轮目录](../../../transformers-musa-report/development/20261008-optimizer)（需相邻 report checkout）：deepspeed-audit.json 保存逐目标哈希；apex-provider.json 保存实际 amp_C 二进制、Python provider 和 CUDA/MUSA 源码哈希。原始节点 runner 保留冻结源码、manifest、events、JUnit 和退出码。

| 验收 | 结果 |
| --- | --- |
| 原始单节点基线 | baseline-r1：zero2 fp16 因 CUDA arch 3.1+PTX 失败，证明原加载阻塞仍存在 |
| native provider 数值 | probe-apex.log：三种 dtype × Adam/AdamW × bias correction，共 12 组合通过 CPU 独立公式对照 |
| 完整 optimizer 多步 | fp32/fp16/bf16 三参数组、两种 decay 模式、bias correction 开/关、5 次更新；参数和 m/v 按 PyTorch dtype 默认容差对照独立 CPU 公式，保留 dtype、storage 和整数 step |
| 新进程 checkpoint | 在第 2 步保存，另一个进程继续到第 5 步；参数、m/v、step 与不间断训练逐项完全一致，见 checkpoint/full.json、resume.json |
| 边界与异常 | 非连续/不一致输入在 native kernel 前拒绝；注入的底层异常对象原样传播且只调用一次；CPU builder、其他 accelerator 和未知 provider 路径已测 |
| 第一轮原始 36 节点 | original-r1：32 passed、3 上游 skip、1 failed（ZeRO-3 fp16 梯度累积 NaN），退出码 1 |
| 失败节点独立进程 | grad-accum-r1：1 passed，退出码 0 |
| 第二轮原始 36 节点 | original-r2：33 passed、3 上游 skip、无 failed/error，退出码 0；capability 与 kernel 桥接均实际 applied |

三个 skip 来自上游 test_early_get_last_lr 的既有判断（zero3/fp16 或 bf16），没有修改或绕过。首次 NaN 的原因尚未确定，独立及第二次整组通过只能说明未再次复现，**不能宣布该数值问题稳定关闭**。这些原始节点为测试自身的单 rank ZeRO-2/3 训练、累积、保存和恢复，不是多 rank 验收。

最终局部回归 **47 passed、退出码 0**，见 unit-final.log/xml；ruff/black/isort 通过，见 quick-check-r4.log；mypy **51 个源码文件通过**，见 mypy-final.log。早期 unit-r2 为 45 passed，新增 torch ABI 边界后的 boundaries-r3 为 31 passed（16 deselected），最终完整回归已覆盖全部 47 项。

## 成本与复现

262,144 元素、10 次预热、100 次重复，同步计时包含 Python 调用、检查和 native 更新，单位 µs/次：

| 参数 dtype | 桥接 | 直接 provider（fp32 moment） | 桥接新增 moment 临时存储 |
| --- | ---: | ---: | ---: |
| fp32 | 163.2 | 162.2 | 0 |
| fp16 | 163.8 | 151.7 | 2 MiB |
| bf16 | 164.9 | 151.0 | 2 MiB |

直接 provider 的半精度参数使用持久 fp32 moment；该列是调用成本参考，不是 DeepSpeed 低精度 checkpoint 语义的替代。低精度临时空间为每个 tensor-list 调用 `8 * 参数元素总数` 字节，并有两份 moment 的 dtype 转换/写回。没有主机 tensor 传输，也没有宣称整模型吞吐提升。未验收 graph capture、跨设备同一 list、完整多 rank ZeRO 恢复或所有动态 loss-scaling 边界。

在已有相同 MUSA/Apex 环境中，从 adaptor 根目录执行：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=src \
  python -m pytest tests/test_deepspeed.py -q
```

设备测试会在独立子进程打开自动激活，分别执行连续训练、恢复和异常契约验收。长日志/权重保存在任务目录，不写入源码提交。

## 后续开发

1. 保留完整 36 节点顺序定位首次 ZeRO-3 fp16 NaN：记录首次非有限值出现在哪个参数、梯度、moment、step、loss scale；先区分进入 kernel 前已非有限与更新后产生。不能通过放宽累积等价性断言或降低精度消除失败。
2. 验收多 rank ZeRO 与新进程分片 checkpoint，特别是 overflow/skip 与不同 subgroup 的 step；本补丁原样保留 DeepSpeed 计数，不以标量 optimizer smoke 代替这项。
3. 前轮发现的未清理 MCCL 退出问题仍单独开放，见 [zero-warmup 记录](DEEPSPEED_ZERO_WARMUP_FIX_2026-10-08.md)。本轮正常退出不证明已修复该生命周期问题。
4. SynthID double、小算子/MLA/cache/eager JIT 其余队列继续处理。全量报告尚未重跑；torch.compile/inductor 保持排除范围。
