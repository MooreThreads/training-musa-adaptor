# MUSA BF16 SiLU 精度修复

补丁 ID：`torch.ops.silu.bf16-fp32-intermediates`，属于 `torch_ops` 套件。当前仅适配 torch/torch_musa 2.7.1。

## 问题与实现

原始 FP8Experts 的默认 eager 路径在 BF16 激活阶段产生误差，随后影响 down projection 的 FP8 编码。65,280 个有限 BF16 值中，原生 MUSA SiLU 与 CPU 有 917 个值不一致；使用原生 FP32 SiLU 再转回 BF16 后剩余 1 个。

普通 AttrPatch 替换 `torch.nn.functional.silu(input, inplace=False)`；仅 plain Tensor/Parameter、MUSA、BF16、strided 非 nested、显式或默认 `inplace=False` 进入 FP32 路径。内部关闭 autocast、调用捕获的原函数并转回原 dtype。无 CPU 传输、值扫描、错误捕获或执行后切换实现。沿用原生 autograd，未另写 backward。

inplace=True、非 bool False 参数、其它 dtype/device、tensor subclass 和其它布局保留原调用。补丁不宣称原生 BF16 inplace 路径已经修复，也不改变直接调用 `aten.silu` 的行为。普通 `nn.SiLU` 通过 F.silu 生效。额外 dtype 转换会增加 kernel 调用和临时存储，不是加速补丁。

## 精度边界

不以 CPU 位一致作为跨设备正确性的定义：输入 5.9375 时，CPU BF16 为 5.90625，FP32 MUSA 中间计算后为 5.9375；单位上游梯度输入 -0.005859375 时，CPU 梯度为 0.49609375，MUSA 提升精度后为 0.498046875。显式 FP32 exp/divide 公式也保留这两个差异，没有据此编写按值特例。

验证采用独立 double 数学参考、一阶/二阶梯度与固定 BF16 精度界限 rtol=0.016、atol=1e-5；没有放宽先前专家实验的容差。有限值的单个 CPU 位差异保留在测试中。NaN/Inf、signed zero、输入不变、输出存储、非连续/channels_last/空输入、autocast、RNG、捕获回放及执行错误不重试另有检查。

## 多版本源码审查

| 上游 | 固定提交 | API 与计算契约 |
|---|---|---|
| PyTorch v2.6.0 | `1eba9b3aa3c43f86f4a2c807ac8e12c4a7767340` | F.silu(input, inplace=False)，CUDA 使用 opmath 前后向 |
| PyTorch v2.7.1 | `e2d141dbde55c2a4370fac5165b0561b6af4798b` | 同上 |
| PyTorch v2.8.0 | `ba56102387ef21a3b04b357e5b183d48f0afefc7` | 同上 |

三个 CUDA `ActivationSiluKernel.cu` SHA256 均为 `c34b18c7a72368a157eb6fddda2ca631cb57af10ca231a5da03bf47df194d8bc`。当前 vendor BF16 SiLU 通过 muDNN 实现；未验证其它 vendor 二进制，故保持精确 2.7.1 门控，上游 API 稳定不等于其它 MUSA 版本已验收。

完整下载出处与 SHA256、脚本和日志在相邻报告仓库 `development/20261011-silu/`。此前定位实验在 `development/20261011-fp8-expert-review/`，两组证据不可混作新补丁完整验收。

## 验收范围

真实设备 smoke 为 `tests/silu_smoke.py`，单位/门控和独立 ONLY 入口为 `tests/test_silu.py`。专家验收调用原始 `FP8Experts.forward`，使用正式注册的补丁；不临时改写 F.silu。覆盖 plain/gated/clamped/SwiGLU-OAI 与 FP32/BF16、重复路由、合法 sentinel、输出和路由权重梯度。独立 CPU 参考使用 double 点积及实测的 FP32 倒数尺度舍入。

grouped/batched 专家 provider 仍未适配；本补丁没有将其改到 eager。模型训练、FP8 核心梯度、完整模型吞吐不在本轮验收结论内。torch.compile/Inductor 按用户指定范围延期，普通 eager graph 已单独验证。

## 当前实测结果与成本

测试硬件 MTT S5000，torch/torch_musa 2.7.1，Transformers 5.16.1。独立 ONLY 设备 smoke 已通过，包含 65,280 个有限 BF16 前向、double 参考的一二阶梯度、4 类布局、NaN/Inf、signed zero、autocast、输入/版本/RNG 保持、原生 inplace 所有权和图回放。正式注册补丁的原始 eager 专家 8 场景通过，最大输出误差 FP32 `1.862645149230957e-09`、BF16 `1.52587890625e-05`；BF16 路由权重梯度最大误差 `6.103515625e-05`。

| 元素数 | 原生延迟 | 补丁延迟 | 原生额外峰值分配 | 补丁额外峰值分配 |
|---|---:|---:|---:|---:|
| 4,096 | 10.27 μs | 49.28 μs | 8,192 B | 32,768 B |
| 262,144 | 10.80 μs | 49.08 μs | 524,288 B | 2,097,152 B |

测量为每种路径预热 10 次、5 组各 50 次调用、每组末同步，取每调用 wall time 中位数；含 Python wrapper 与发射开销，非单 kernel 设备时长。额外峰值分配相对常驻输入统计，包含输出。该局部基准不能推断完整模型吞吐；与原生相比约多 39 μs，较大规模多 1.5 MiB 峰值分配。保留独立 ID 方便按负载评估，不能以这组数据宣称无成本。

最终检查：SiLU 专用/门控/签名 107 passed（0 skipped），台账 389 passed；quick-check、mypy（74 个源码文件）和 git diff --check 通过。结果摘要与新模块 SHA256 见相邻报告 `development/20261011-silu/final-result.json`。本轮未提交 commit；按用户要求在本轮结束后暂停，未关闭整轮 Transformers 全量适配目标。
