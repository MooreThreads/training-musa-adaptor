# FP8 per-tensor 权重尺度（2026-10-10）

新增 `transformers.fp8.tensor-scale-musa`，覆盖官方 v4 的 tensor-dynamic 路由：权重使用一个 FP32 scale，激活按每个 token 的完整 K 维计算一个 scale。两个原始 FP8Linear 形状节点在最终冻结源码上通过。

## 公式与派发

对每个展平输入行计算 `s_a=max(abs(a))/448`，将整行除以 `max(s_a,1e-12)` 后转换 E4M3；权重以单个 scale 直接使用。FP32 累加所有 K，最后乘 `s_a * s_b`，转换到 input dtype，再执行外部 bias.add_。None 或与完整权重形状相同的 block_size 才进入该路由；显式 activation_scale 不进入该路由，会委托静态/原路径。

只支持 plain dense MUSA FP16/BF16/FP32 输入、E4M3 二维权重和单元素 FP32 权重 scale。已加载或替换的 provider 保留所有权；其它设备、布局、dtype、grouped/batched、MX/FP4、非法尺度形状及显式静态尺度不重试、不降级。

核心自定义边界没有伪造反向；bias-only 梯度保留。关闭 autocast 进行 FP32 中间计算，RNG 和图回放契约保留。

## 验证

环境为 Transformers 5.16.1、torch/torch_musa 2.7.1、kernels 0.16.2、MTT S5000。官方 v4 commit `3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8`；HF 5.15.1/5.16.1/5.17.0 调用方源码审计在 FP8 kernel assessment 目录。

- `numerics-r2.log`：独立 CPU double 参考，覆盖 FP32/FP16/BF16、尾块、full block、单元素尺度不同形状、零/极小/负/NaN scale、AMP；有限值误差低于 `3e-8`，非有限值按原公式比较。
- 同一真实 MUSA 脚本验证 bias-only 梯度、核心反向拒绝、7 个委托条件、RNG 和图回放。
- `original-final/`：最终冻结源码两个原始 FP8Linear 节点 passed、0 skipped；源码 SHA256 一致，见 final-evidence.json。
- contracts.log：动态/静态/per-tensor、签名与台账共 491 passed；quality.log、mypy.log 通过，73 个源码文件。
- `triton_quant_probe.json` 记录该输入上 MUSA Triton 与 Torch MUSA 编码一致、与 CPU 直接除法有 3 个编码差异；CPU 参考采用 FP32 倒数乘法匹配此处的尺度舍入。该实测不等同于已证明所有输入的编译器降级规则，`quant-assembly.txt` 也不能单独证明一般化结论。未放宽比较容差。

## 限制

该补丁不提供显式静态 activation_scale、grouped/batched、MXFP8/FP4 或核心输入梯度；静态 block 由独立 ID 覆盖。Python block/tensor 循环和 FP32 暂存有成本；本轮只对 per-tensor 复用同一局部测量方式，没有声称原生 FP8 kernel 性能。torch.compile/Inductor 仍按 torch_musa 2.7.1 的项目范围延期。

后续专家补丁复审时已补跑单独启用 `TRAINING_MUSA_ADAPTOR_ONLY=transformers.fp8.tensor-scale-musa` 的设备 smoke，退出码 0；证据见相邻报告 `development/20261011-fp8-expert-review/tensor-only.log`。
