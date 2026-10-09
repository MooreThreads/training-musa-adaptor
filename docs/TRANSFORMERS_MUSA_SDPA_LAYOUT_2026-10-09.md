# SDPA 奇数 head 与 feature stride 修复（2026-10-09）

## 当前结果

对 09-29 清单中尚未复验的 115 个 eager MuDNN SDPA 失败，先用前轮补丁建立新基线：
19 passed / 96 failed。新增两个算子 patch 后，最终冻结源码复验为
**115 passed / 0 failed / 0 skipped**。其中本轮新关闭 96 个，LightGlue 19 个在本轮基线已通过。

| 模型/文件 | 最终通过数 |
| --- | ---: |
| Inkling | 20 |
| LightGlue | 19 |
| SAM | 16 |
| SAM-HQ | 16 |
| SeamlessM4T | 16 |
| SeamlessM4T v2 | 16 |
| PP-FormulaNet | 8 |
| token-classification pipeline | 2 |
| zero-shot pipeline | 2 |

这不是全量报告重新运行的结果，其他失败类型仍待处理。

## 两个独立触发条件

### 奇数半精度 head

真实 SAM 输入 `[7,4,196,9]`，FP16，含同 dtype 的位置 bias；厂商日志明确报告
`Flash Attention 2 Not Support HeadDim Odd`。
SeamlessM4T 为 `[7,2,4,3]`，PP-FormulaNet 为 Q `[7,16,1,3]`、K/V `[7,16,144,3]`。
这些调用均允许 Math，不是强制 Flash。

新 ID `torch.ops.sdpa.odd-half-head-math`：对同设备、同 dtype、同 batch/head 的 plain
四维 FP16/BF16 Q/K/V，QK 或 V 宽度为奇数且 dropout=0、Math 允许时，临时以 FP32 Q/K/V
和浮点 mask 调用原生 SDPA，再还原输出 dtype。bool mask、scale、causal 等参数保留。
局部禁用 autocast，防止提升后的输入在 native 调用前又被转回半精度；外层 autocast 不变。
Math 被禁用或非零 dropout 时保持原调用，不通过修改后端开关或异常重试替换强制 Flash。

先尝试过保留原 scale 的 Flash pad-to-64：真实 SAM 前向通过，但 Q/K/V 梯度没有通过
独立 CPU double 默认容差（一次最大绝对误差约 9.16e-5）。该候选没有注册，未提高容差。
同一真实输入的 FP32 Math 前后向通过。

原生 Math 在无 mask 的短输入上对 1–17 维都能执行，故不能笼统声称“所有奇数 Math 都不支持”。
这里修复的是不合适的 Flash 选择及实际组合下的数值契约，不是取消所有半精度 SDPA。

### 非单位 feature stride

Inkling 的 K/V shape `[3,2,50,16]`，stride `[1600,800,1,50]`；
厂商报告 `Validate k stride`。输入值正确，但 feature 维不是 unit stride。

新 ID `torch.ops.sdpa.unit-stride-operands`：仅在 Math 允许且四维 plain MUSA Q/K/V
存在非单位 feature stride 时规范化存储。FP32 只复制需要修复的操作数；
零 dropout 的半精度调用使用连续 FP32 Q/K/V 与浮点 mask，然后还原输出 dtype。

仅做半精度 clone 的中间候选已使 18/20 个 Inkling 节点通过，但两个 BF16 左 padding
节点出现 NaN。保留原有限 mask 值、使用允许的 FP32 Math 后 20/20 通过。
mask 不改为 bool、不把有限最小值替换为 -inf，不扫描 mask 内容决定策略。
显式 Flash-only 保持原调用；非零 dropout 仅做布局复制，不宣称新的精度/RNG 验收范围。

两个 patch 均不改输入 shape、scale 或数值内容，不重写 attention 公式，不做 CPU 数据回退。
输出 dtype 保持原输入 dtype；梯度经原生 cast/clone 回传。

## 源码范围与门控

运行 gate 均为 `torch ==2.7.1` / `torch_musa ==2.7.1`。
实际硬件 MTT S5000，厂商日志 muDNN v3107；Transformers 5.16.1 checkout
`93c8b7b485963a10800c91f55304db6be211c2bd`。

已核对本地 PyTorch v2.7.1 的 SDPA 签名、输出和 Math 中间精度契约；
厂商 `SDPUtils.h`、`SDP.cpp` 在 kuae-release-v2.1.4 / v2.1.5 / v2.1.6-rc1 的 selector、
head/dtype 与 mask 传递接口分别审计。实际 odd-head/stride 限制由上面的设备日志证明，
不将 selector 的版本检查等同于全部 MuDNN kernel 已支持。
相关 commit 记录沿用[广播修复审计](TRANSFORMERS_MUSA_SDPA_BROADCAST_2026-10-08.md)，
本轮文件 hash 与关键行保存在 `source-audit.json`。
未获取的其他 PyTorch 版本没有记为已核实；运行 gate 不扩大，其他版本不宣称硬件兼容。

## 验证与性能

- 17 组 CPU FP64 独立参考：FP32 非连续布局；FP16/BF16 宽度 1/3/9/16/17/129；
  Q/K/V 与可学习 mask 梯度；非方形 causal；奇数/偶数布局场景的 MUSA autocast。
  使用 dtype 默认容差，未放宽断言。
- dropout=0 不消耗 RNG；显式 Flash-only、非零 dropout 的奇数-head请求透传；CPU 调用不变。
- 相关算子回归 39 passed；新增 ID 纳入版本边界后，门控专项 21 passed / 32 deselected。
- 原始115节点最终全部通过；阶段中间结果和失败候选均保留，不混作最终证据。
- quick-check、mypy 52 源文件、diff whitespace 检查通过。

真实捕获形状、可学习 mask、5 次预热后 20 次同步前后向计时：

| 输入 | 前后向 µs | 额外 allocator 峰值 bytes |
| --- | ---: | ---: |
| SAM `[7,4,196,9]` | 1184.23 | 12042752（约11.5 MiB） |
| Inkling `[3,2,50,16]` | 1048.33 | 278528 |

这是修复后的绝对成本，不是与失败路径的性能提升比较。FP32 副本、mask 和 Math 工作区
会增加显存，Math 允许时不会承诺仍使用 Flash。dropout、强制 Flash 奇数宽度、
分布式及完整模型训练不由这些 inference 节点宣称通过。

## 复现和证据

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_torch_ops.py -q
MUSA_VISIBLE_DEVICES=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  PYTHONPATH="$PWD/src" python tests/sdpa_layout_smoke.py
```

需相邻报告 checkout：`../transformers-musa-report/development/20261009-sdpa-remaining/`。
`current/` 为 19/96 基线，`fixed/` 为 94/2 中间结果，`inkling-final/` 为20节点局部复验，
**`final/` 为115节点最终冻结源码、manifest、JUnit和返回码**。
另有真实 `sam/`、`inkling/`、`seamless_m4t/`、`pp_formulanet/` 输入快照，
`sam-flash-pad.log` 失败候选、`sam-math-fp32.log`、`unit.log`、`gates.log`、
`benchmark.py` / `.log` 及源码审计。

后续应从当前失败清单的其他 eager 类型继续，不重跑这些已关闭节点寻找同一根因。
厂商修复后需分别禁用对应 ID，复验原始布局/奇数宽度的前后向、autocast、后端约束和模型节点，
再退役补丁。compile/inductor 继续按 Agent 文档既定范围排除。
