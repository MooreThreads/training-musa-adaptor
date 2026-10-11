# MUSA 静态 block FP8 线性层（2026-10-10）

新增独立 ID `transformers.fp8.static-block-musa`，扩展已实现的动态 block FP8 路径。静态实现保留上游激活饱和、缩放顺序、输出 dtype 与 bias 语义；不是用动态尺度替代校准尺度。动态 ID、配置及已有输入路径保持不变。

## 公式与范围

对原激活除以用户的单元素 activation_scale，然后采用 E4M3 finite-saturation 转换；各 K block 点积乘对应权重 scale，在 FP32 中累加。最后统一乘 activation_scale，转换为 input.dtype，再执行外部 bias.add_。

静态路径不能直接使用 Torch 的未饱和 FP8 转换：CPU 与 MUSA 的 raw cast 会把 ±500/±Inf 转成 NaN，而官方 NVIDIA Triton lowering 使用 cvt.rn.satfinite.e4m3。实现先 clamp 到 ±448，再转 E4M3；NaN 保持 NaN。没有为零/负/非有限尺度另造 clamp 或正值假设，保留原公式行为。

核心输入沿用已验证的 plain dense MUSA E4M3 + FP32 block scales 约束，block 每维为 32/64/128/256。activation_scale 必须是同设备、非 nested、单元素的 FP16/BF16/FP32 Tensor/Parameter；零维、(1,) 和其它单元素形状都由 reshape 处理。per-tensor、MX/FP4、grouped/batched、其它尺度 dtype/设备、无效形状及显式 provider 继续原路径。

执行前选择实现，不捕获原执行异常再换实现。静态和动态工厂共享经过验证的计算结构，但两项 patch 都可独立启用，没有隐式前置。

## 梯度与图

原 kernel 的核心 triton_op 没有注册反向。本实现允许带梯度参数的前向，但核心梯度（包括 activation_scale）仍明确拒绝。bias 在自定义核心边界之外，bias-only 梯度保留。没有假零梯度。

内部关闭 autocast 对 FP32 累加的干扰，退出后恢复原状态。RNG 不变，计算与尺度读取都在 MUSA 上。普通图捕获验证更新了输入和尺度，再回放并与 eager 结果逐值比较；这不是 torch.compile 验收。

## 来源

运行门控保持 HF 5.16.1、torch/torch_musa 2.7.1、kernels 0.16.2。

- 当前 kernel v4 commit：3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8。
- 相邻 v3 commit：a22b1363ecc6b7cba1840e9a4cb221a6f6afff0b。静态计算 kernel AST 相同，Python 包装与派发器有变化，未将门控扩大到其它调用协议。
- Triton 3.2.0 tag 对应 9641643da6c52000c807b5eeed05edaec4402a67；官方 NVIDIA ElementwiseOpToLLVM.cpp 中的 E4M3 satfinite 指令是溢出规则依据。
- HF 5.15.1/5.16.1/5.17.0 的调用方审计沿用前轮记录。

固定源码、哈希、转换实测与目标比较见相邻报告 `development/20261010-fp8-static/`；v4 完整审计位于 `20261010-fp8-kernel-assessment/v4/`。

## 验收

- numerics-final.log/json：15 组独立 CPU double 参考，覆盖四种 block 尺寸、三个浮点输入 dtype、尾块、单元素尺度形状、饱和、负/零/Inf/NaN 尺度与 AMP。最大有限值误差 1.20e-7，非有限值按原公式比较，未修改容差。
- 同一隔离脚本验证 bias-only 梯度、尺度反向拒绝、7 个不支持/ownership 委托条件、RNG 和输入/尺度更新后的图回放。
- only.log：仅启用 static ID 即通过精确数值检查，applied 列表只有该 ID。
- original-regression/：冻结最终源码后两个原始动态 FP8Linear 用例仍通过，0 skipped。
- contracts.log：静态、动态、签名、台账回归共 489 passed；质量与 mypy（73 个源码文件）通过。

```bash
TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  MUSA_VISIBLE_DEVICES=0 python tests/fp8_static_smoke.py
python -m pytest tests/test_fp8_block.py tests/test_patch_signatures.py tests/test_ledger.py -q
```

这是静态 block 路径的验收，没有宣称整个 FP8 文件、所有模型、核心训练梯度或其它量化格式已完成。Python block 循环和 FP32 暂存的成本仍存在；本轮未对静态路径做独立吞吐基准，不复用动态路径数字宣称静态性能。
