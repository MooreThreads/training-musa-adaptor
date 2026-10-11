# Transformers MUSA 训练契约续轮修复（2026-10-08）

本轮继续处理 `REPORT_2026-09-29.md` 的 eager 失败及上一轮发现的梯度缺陷。新增两个局部补丁：IBERT residual 梯度返回槽位修复、Zaya Q/K norm 非连续布局修复。Zaya 六个原始失败节点全部通过；IBERT 加入新 backward 后十八个原始节点通过。本轮未宣称全量报告已关闭，compile/inductor 仍按 AGENTS.md 的当前栈范围排除。

## IBERT residual 梯度

补丁：`transformers.ibert.quant.residual-gradient-slot`，实现于 [model_initialization.py](../../src/training_musa_adaptor/patches/transformers/model_initialization.py)。目标是 `FixedPointMul.backward`，与前轮 `fixed-point-double-round` 的 forward 修复独立。

上游 forward 有六个输入：`pre_act, pre_act_scaling_factor, bit_num, z_scaling_factor, identity, identity_scaling_factor`。backward 却返回七项，把 `identity_grad` 放在第六项，identity 的第五项返回 None。真实 apply 已证实：CPU 原版与原 MUSA 版均丢失 residual 梯度；scale 若需要梯度，还可能接收到错误梯度。

新补丁调用捕获的原 backward，保留其 STE 数值计算，只将该梯度放回 identity 槽位，返回六项。触发范围是 plain MUSA `grad_output` 且 ctx.identity 非空；CPU、tensor subclass、无 residual 分支委托原实现。保留 staticmethod descriptor、异常和 scale 的 None 梯度，不新增同步、host transfer 或梯度公式。

验收采用真实 `torch.autograd.Function.apply`，以 `incoming_gradient / z_scaling_factor` 为独立 STE 参考，覆盖：

- 普通 residual 和 `(1,1,D)` 广播 residual；广播梯度按 batch/sequence 求和。
- 两次 backward 的累积，以及 x/residual 两组参数的 SGD 更新。
- 三个 scale 张量均设置 requires_grad=True，确认它们不接收错误梯度。
- forward 与原 CPU 量化结果零容差；上述梯度和更新也为零容差。

这不是用离散 round 的有限差分替代 STE 契约。未验收完整 IBERT 量化模型的跨进程 checkpoint 训练恢复。

## Zaya NormBackward1 布局

补丁：`transformers.zaya.qk-norm.contiguous-operand`，实现于 [model_shapes.py](../../src/training_musa_adaptor/patches/transformers/model_shapes.py)，目标为 `ZayaQKNorm.forward`。

原始训练节点的 anomaly 栈定位到 `key_states.norm(p=2, dim=-1, keepdim=True)` 的 `NormBackward1`。实际 Q/K shape 为 `(13,7,2,16)`，stride 为 `(224,1,112,7)`，来自 CCA 卷积输出的转置。独立最小例确认：连续 norm 输入反向通过；同值非连续布局触发 `FillOp ... RunMask`，提示 `ref 16, src 2`。前轮围绕 router where/masked_fill 的尝试没有触及这个根因。

补丁在捕获的 QKNorm 调用域内，通过临时 TorchFunctionMode 只连续化实际 norm 的输入。范围限定为 plain、4D、非连续 MUSA fp32/fp16/bf16，以及精确的 `p=2, dim=-1, keepdim=True` 调用。原 Q/K 继续参与归一化乘法，因此保留输入及输出布局；原 norm 内核、dtype、epsilon、clamp、温度参数与 autograd 全部保留。不引入新的 sum/sqrt 近似、全局 norm 包装或 CPU 回退。

数值验收对照原 CPU QKNorm，覆盖上述真实布局、fp32/fp16/bf16、零向量、小于 epsilon 的 norm，以及非零可学习 per-head temperature。输出、Q/K 梯度和温度梯度按 PyTorch 各 dtype 默认容差通过；没有改变上游模型断言。六个原始节点含普通训练、保留梯度、输入梯度开关及 reentrant/non-reentrant checkpoint。

成本：Q/K 两个 norm 操作各增加至多一份同 dtype 的设备连续副本，规模为 `B*S*(Hq+Hkv)*D*sizeof(dtype)`。实测 shape 的 fp32 拷贝总量为 **23,296 字节（22.75 KiB）/调用**。10 次预热、100 次同步重复，前向+反向平均耗时：原函数在已连续输入上约 **1,919 µs**，补丁在实际非连续输入上约 **2,284 µs**。这比较的是两个可执行布局的端到端成本，不是对原失败路径的吞吐加速；未测整模型吞吐、峰值显存或大输入成本。

## 源码审计、门控与验证

两个补丁均限定 `transformers ==5.16.1`、`torch_musa ==2.7.1`。核查版本和 commit 延用[前轮精度记录](TRANSFORMERS_MUSA_PRECISION_FIXES_2026-10-08.md#源码核查与版本门控)：v5.15.1、v5.16.0、v5.16.1、v5.17.0。

IBERT 的 FixedPointMul.forward/backward、batch_frexp、调用者 QuantAct.forward 在四版一致。Zaya 的 QKNorm.__init__/forward、调用者 ZayaAttention.forward 也在四版一致。`ibert-audit.json`、`zaya-audit.json` 保存逐目标 commit/SHA256；没有把源码一致扩展为跨版本设备支持。门控回归覆盖当前版本、local 后缀和相邻拒绝版本，并核对拒绝时不修改目标、不执行工厂。

环境为 MTT S5000、torch 2.7.1、torch_musa 2.7.1、Transformers 5.16.1，本仓库源码及相邻 Transformers checkout。真实节点使用 `run_selected.py` 冻结源码，保存 manifest、events、JUnit 和退出码。原始事件中可定位到两个新 ID 的激活。

| 检查 | 结果 | 证据 |
| --- | --- | --- |
| 精度/训练契约 smoke | 通过，含上一轮 IBERT Round、OneFormer loss/梯度及本轮 residual、Zaya 三种 dtype | `precision-residual-zaya-r1.log` |
| Zaya 原始失败节点 | 6 passed，0 failed/error/skipped，退出码 0 | `zaya-r1/summary.json` |
| IBERT 原始节点回归 | 18 passed，0 failed/error/skipped，退出码 0 | `ibert-r1/summary.json` |
| 局部单元与设备回归 | 87 passed，退出码 0 | `targeted-r1.log/xml` |
| ruff/black/isort | 通过 | `quick-check-r1.log` |
| mypy | 51 个源文件通过，退出码 0 | `mypy-r1.log` |

以上证据在[本轮目录](../../../transformers-musa-report/development/20261008-training-contracts)（需要相邻 report checkout）。保留 `zaya-anomaly.log`、norm 最小例及失败日志，便于 vendor 回归。没有把诊断进程中的临时替换当成生产补丁验收。

复现局部验收，在 adaptor 仓库根目录执行：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=src:../transformers/src \
  python tests/transformers_double_precision_smoke.py

TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=src:../transformers/src python - <<'PY'
import torch_musa  # 首次 autograd 之前注册设备，避免已知 ready queue 初始化问题
import pytest
raise SystemExit(pytest.main([
    "tests/test_transformers_model_initialization.py",
    "tests/test_transformers_model_shapes.py",
    "tests/test_transformers_model_zero_gates.py",
    "tests/test_torch_ops.py", "-q",
]))
PY
```

## 下一轮仍需开发的事项

完整目标仍是报告中的非 compile 适配，不能用本轮 24 个节点替代全量验收。当前明确的后续任务：

1. **SynthID float64**：从 softmax、更新分布、重复上下文 where 到原始 bias 测试的外部 softmax 分开复现。保留 double 与有限值语义；前轮失败的降精度实验已撤回，尚无已验收替代。
2. **DeepSpeed zero-warmup 后续更新**：恢复计数重置已修复；常量/衰减 LR、多参数组与新进程 SGD 恢复验收通过。五个原始节点需显式单 rank process-group 清理才能正常退出，默认 MCCL 退出缺陷仍待处理。详见[zero-warmup 续轮记录](DEEPSPEED_ZERO_WARMUP_FIX_2026-10-08.md)。
3. **MATE/MLA、Bark cache、KDA eager JIT**：继续按已有指导捕获原始实际输入和调用栈。MATE causal 的错误参考结论已撤回；没有证据前不扩大桥接窗口。KDA eager 编译仍在任务范围内，不能归入 torch.compile 排除项。
4. **ZeRO/DeepSpeed 的其他候选**：并发 gather 所有权、fp16 capability 的实际 accelerator 边界以及新进程 checkpoint 恢复仍需验收。本轮没有修改或确认这些候选的完整训练行为。

本轮未重跑全量 1,058 个文件，因此不报告新的全量失败总数。工作区仍包含前轮改动，未自动 commit/push。
