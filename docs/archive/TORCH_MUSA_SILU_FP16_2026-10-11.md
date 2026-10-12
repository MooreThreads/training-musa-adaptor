# MUSA FP16 SiLU 精度与 HF 激活接入修复

[逐 ID 台账](../PATCH_LEDGER.md) · [BF16 SiLU](TORCH_MUSA_SILU_2026-10-11.md) · [FP8 专家](TRANSFORMERS_MUSA_FP8_EXPERT_BLOCK_2026-10-11.md)

## 修改

新增 `torch.ops.silu.fp16-fp32-intermediates`，精确限制 torch/torch_musa2.7.1。与 BF16 ID 共用无状态工厂，分别匹配各自 dtype，不依赖另一个 ID。对 plain dense MUSA FP16 非原地调用，先转 FP32、调用捕获的原生 SiLU、再转回 FP16，保留原生 autograd；不捕获执行错误或进行 CPU 搬运。原地、其它 dtype/device、子类和其它布局委托原函数。BF16 ID 的范围不变。

同时补齐 `transformers.fp8.experts-block-musa` 的激活类型遗漏：HF 的 `ACT2FN["silu"]` 实际是 `transformers.activations.SiLUActivation`，而 `"swish"` 才是 nn.SiLU。此前只接受 nn.SiLU 的白名单导致真实 SiLU 请求回到缺少 kernel 的原路径。现在从已导入的 HF 模块读取已核对的类及其 forward，保留函数身份检查、来源检查和自定义/原地激活拒绝；不额外实例化或 kernelize 激活。

早期 12 个 SiLU 原生 gate 参考是在白名单加入前通过，不能代表当时最终源码。这次将真实 HF 激活与两个 SiLU ID 的组合纳入独立子进程自动回归，补齐该缺口。

## 数值与行为证据

- 穷举全部 63,488 个有限 FP16 编码：原生 MUSA 与 CPU 有 10,162 个输出不同；FP32 中间计算后降至 2 个，与独立 double 数学参考有 1 个不同。采用预设 rtol=0.001、atol=1e-5 验证，不宣称位一致。
- 8,193 点单位上游梯度对照，提升精度后的 MUSA 与 CPU FP16 梯度完全相同。
- 独立 ONLY smoke 还验证 double 参考下变化的上游梯度、一阶/二阶导数、NaN/Inf、signed zero、4 类布局、autocast、输入版本/存储/RNG、异常不重试和图回放。
- 原先失败的 FP16 gated 专家固定 seed=319、block32 用例在完整 CPU 参考下复跑；没有改用原生 gate 参考，也没有放宽容差。FP32/FP16/BF16 × batched/grouped × gated/non-gated 共12个普通场景和4个零值/极小值场景通过，另有18类拒绝条件及图回放。
- SiLU/签名回归118 passed，含 BF16 与 FP16 各自 ONLY 设备测试；专家回归12 passed，含 ReLU 独立路径和 SiLU 三个 ID 的组合。两者为不同命令，范围见日志。

环境：MTT S5000，torch/torch_musa2.7.1，HF5.16.1。证据和脚本在相邻报告 `development/20261011-silu-fp16/`。第一次专家复跑因白名单遗漏报缺少 Hub kernel，保留在 `expert-cpu-reference.log`；修复后结果为 `expert-cpu-reference-r2.log`、`expert-regression.log`。

## 版本依据

沿用 BF16 修复已经保存的 PyTorch v2.6.0/v2.7.1/v2.8.0 固定提交与源码审计，CUDA SiLU 前后向均对 Half/BFloat16 使用 opmath 类型；三个 ActivationSiluKernel.cu 内容一致。依据位于相邻报告 `development/20261011-silu/source-audit.json`。

本轮另核对 HF5.15.1、5.16.1、5.17.0 的 SiLUActivation，类 forward 调用 nn.functional.silu，带有 Hub kernel 装饰器。固定提交及摘录见 `hf-silu-source-audit.json`。专家补丁仍精确限制当前已验证版本，未扩大到相邻发行版。

## 成本与限制

预热10次、5组各50次调用，组末同步，统计每调用 wall time 中位数，包含 Python 发射开销；峰值分配相对常驻输入，包含输出。

| FP16 元素数 | 原生 | 补丁 | 原生额外峰值 | 补丁额外峰值 |
|---|---:|---:|---:|---:|
| 4,096 | 12.57 μs | 60.97 μs | 8,192 B | 32,768 B |
| 262,144 | 12.79 μs | 60.63 μs | 524,288 B | 2,097,152 B |

这是一项精度修复，有约48 μs局部延迟增量与 FP32 临时存储成本；不是加速补丁，也不能推断完整模型吞吐。两个 CPU 舍入差异仍保留；完整量化 checkpoint、训练和分布式未因此验收。torch.compile/Inductor 继续按项目范围延期。

## 最终检查与舍入记录

最终 SiLU/签名118 passed、专家12 passed、台账391 passed，均0 skipped；quick-check、mypy（77个源文件）、git diff --check通过。中途为新增 PATCHES 元组补充了变长 tuple 类型标注，最终类型检查通过。最终源码和结果摘要在相邻报告 `development/20261011-silu-fp16/accepted-source/`、`final-result.json`，本轮未提交 commit。

剩余 CPU 差异位于输入 `-1.7881393432617188e-7` 和 `-2.724609375`：前者提升后的输出为 `-1.1920928955078125e-7`，CPU/double为 `-5.960464477539063e-8`；后者提升后的输出为 `-0.167724609375`，与double一致，CPU为 `-0.1676025390625`。原始数据见 `rounding-details.log`。这些数值保留在验收范围内，不用按输入值特判来制造位一致。
