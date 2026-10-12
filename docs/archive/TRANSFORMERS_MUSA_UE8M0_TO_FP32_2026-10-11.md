# UE8M0 Tensor.to(FP32) 解码补齐

[逐 ID 台账](../PATCH_LEDGER.md) · [已有 UE8M0 转换](TRANSFORMERS_MUSA_UE8M0_2026-10-10.md)

## 缺口与实现

已有Tensor.float补丁不能拦截Tensor.to(torch.float32)。真实MUSA探针在这个调用上仍报SetMUTensorDType Unsupported tensor dtype: Float8_e8m0fnu；HF Fp8Quantize._quantize_one计算UE8M0权重尺度时正使用该形式。

新增独立ID `torch.ops.ue8m0.to-fp32-conversion`，精确门控torch/torch_musa2.7.1。与原编码ID共用dtype-only重载解析，原ID的范围不变。仅接受plain strided非nested、无梯度的MUSA UE8M0输入，以及同步FP32 dtype-only调用。以uint8视图传到CPU，用捕获的原生to和原dtype/copy/memory_format参数解码，再将FP32结果返回原MUSA设备。

不复用兄弟补丁的注册状态；单独ONLY该ID即可运行。其它device/other-Tensor重载、异步、梯度、子类、非法参数及其它dtype都委托捕获的原函数。CPU传输不能进入普通图捕获，沿用已有明确eager-only拒绝，不把它包装成图内GPU算子。传输或转换错误直接传播，无失败后重试。

## 验证

- 全256种UE8M0编码与CPU原生FP32解码的int32位模式一致，包括极小幂、极大幂和NaN。
- 独立ONLY设备脚本覆盖13组布局/调用形式：矩阵、转置、切片、标量、空张量、channels_last；位置/关键字dtype、copy和memory_format；输出设备、dtype、stride、输入字节/版本、RNG均检查。
- 原编码、Tensor.float和copy_设备脚本回归通过，没有因共享解析逻辑破坏原路径。
- 真实HF Fp8Quantize使用scale_fmt=ue8m0、block32，对随机、全零和幂边界输入比较CPU/MUSA结果，生成权重和尺度逐字节一致。此检查只证明权重量化，不证明UE8M0模型的全部推理算子已适配。
- 131项专用/签名回归通过，包含精确版本拒绝、重载透传、捕获拒绝和传输错误身份保持。未降低容差或修改原始Transformers测试。

证据与脚本在相邻报告development/20261011-ue8m0-decode/；before.log为原失败，smoke.log、existing.log、quantizer.log和contracts-final.log为对应验证。

## 源码与限制

Tensor.to三类原生重载已经对照PyTorch2.6.0、2.7.1、2.8.0固定提交；MuDNN dtype映射已对照vendor kuae-release-v2.1.4/v2.1.5/v2.1.6-rc1。原始SHA、链接与摘录在development/20261010-ue8m0/source-audit/，本次未扩大版本范围。

该路径有同步CPU搬运：N个UE8M0元素传出N字节，返回4N字节FP32。不能宣称异步、图捕获、梯度、任意to重载或完整UE8M0/FP4计算能力。checkpoint、模型前向的其它尺度访问形式仍需逐项核对。

## 成本与最终检查

预热3次、5组各10次调用、组末同步，统计含传输与Python开销的每调用wall-time中位数：256元素约86.80 μs，65,536元素约370.13 μs。无可运行的原生MUSA解码作为性能基线，不能宣称加速。原始数据见benchmark.log。

最终专用/签名131 passed、0 skipped，台账400 passed；ruff、black、isort、mypy（79个源文件）和git diff --check通过。本页本地链接检查通过；全仓quick-check未通过，因为现有团队介绍文档引用的PDF/PPTX附件缺失，详见quality-recheck.log。没有修改这些并行文档引用来绕过检查。新源码与测试快照、SHA256及结果摘要见相邻报告accepted-source/、final-result.json。本轮未提交commit。
