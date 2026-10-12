# FP8 专家路径：现有算子库替换验证

[逐 ID 台账](../PATCH_LEDGER.md) · [专家候选撤回与验收要求](TRANSFORMERS_MUSA_FP8_EXPERT_2026-10-10.md)

本轮未注册新的专家补丁。真实数值反例表明，当前 torch-kernels 和 TransformerEngine 不能按已测试的方式直接替换 HF 动态 block FP8 计算。这个结论只覆盖下述接口、输入与误差标准，不是对算子库全部能力的判断。

## 环境与来源

MTT S5000，torch/torch_musa 2.7.1，TransformerEngine `2.0.0+651a47b7`，torch-kernels 0.1.0（editable，提交 `afc9fe027866a6fab5c7d3d8b18ae82dcd25e084`）。官方 HF kernel v4 固定源码 `3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8`。

完整包版本、TE 量化器路径与 SHA256 见相邻报告 `development/20261011-model-numerics/provider-environment.json`。长日志和独立脚本在同目录，未复制进生产包。

## torch-kernels

`gemm/general_gemm.py` 的公开接口只接受同 dtype 的 FP16/BF16、二维 GEMM，没有 E4M3、block scale、expert_ids 或 offsets 的直接接口。MUTLASS 后端还拒绝不同于输入的 out_dtype。普通 GEMM 的存在不能证明 HF FP8 所需的激活量化、FP32 分块累加及尺度顺序已实现。

## TE 量化器

测试 `MTFP8Quantizer`：BF16 输入 `[4,256]`、block_m=1、block_n=32/128、rowwise=True、columnwise=False；与 HF 公式产生的实际编码和 raw scale 比较。

| 输入 | block=32 | block=128 |
|---|---|---|
| 普通随机值 | 1 个编码不同，scale 相同 | 编码和 scale 相同 |
| 全零 | 编码相同；TE scale 约 2.23214295e-18，HF 为 0 | 同左 |
| 随机值乘 1e-11 | 1024/1024 个编码不同 | 1024/1024 个编码不同 |

HF 使用 raw scale，并只把编码分母夹到 1e-12。另一量化器的边界行为不能直接替代这个公式。证据为 `te_quantizer_probe-r2.log`。首次尝试未先通过正式 TE 包入口加载扩展，发生 ModuleNotFoundError；此导入顺序错误不计作量化能力失败。

## 只复用 TE GEMM 的反例

跳过 TE 量化，将 HF 的 E4M3 字节与 FP32 scale 手动写入 MTFP8Tensor；调用正式 `general_gemm`，TN 布局、FP32 输出、split accumulator、官方 workspace。

N=128、K=256、block=128、M=4/32。独立参考在 CPU 对提供的精确 E4M3 编码进行 double 点积，并应用每块尺度。固定验收阈值 rtol=1e-5、atol=1e-7。极小输入场景另将权重 scale 放大 1e11，避免绝对容差掩盖近零输出误差。

| M | 输入 | 最大绝对误差 | 验收 |
|---|---|---:|---|
| 4 | 普通值 | 6.899e-6 | failed |
| 32 | 普通值 | 1.407e-5 | failed |
| 4 | 极小值、放大权重尺度 | 3.343e-7 | failed |
| 32 | 极小值、放大权重尺度 | 8.792e-7 | failed |

隔离实验将 `mudnn.allow_tf32` 从 True 设为 False 后，普通值误差相同；生产环境没有因此被改写。四个案例均失败，脚本退出码 0 仅表示诊断完成。原始未放大尺度的 tiny 检查曾显示 passed，但不足以排除近零输出虚假通过，不能当作接受证据。

证据为 `te_hf_encoded_gemm_ieee.log`、`fp8-provider-result.json` 及对应脚本。尚未定位 TE 内部误差原因，也未声称所有 shape、dtype 或调用方式均不支持。

## 下一步实现约束

1. 优先保留 HF 的量化与 FP32 分块累加，以小算子组合建立可靠专家路径；不能复用普通 GEMM 时遗漏激活量化或过早舍入输出。
2. 专家 block matmul 与已实现线性层不同：官方 v4 明确要求 N/K 整除 block_n/block_k；未对齐形状应保留原路径，不能无条件处理尾块。tensor-wide、MXFP8/FP4 派发另行核对。
3. 复用现有线性计算部分时，提取无状态 helper，验证三个线性 ID 不回归；不读取兄弟补丁私有状态形成隐式依赖。
4. 在 provider 执行前完成元数据判定；原 loader 被替换、provider 已加载或请求不支持时，原参数委托。禁止捕获 ImportError/JIT/ABI/执行异常后换实现。
5. 覆盖输入/权重/尺度/路由梯度边界、原 gating、sentinel、排序恢复、dtype/autocast、ONLY、错误身份和图回放。避免动态 nonzero 的主机同步；若组合实现需要额外计算，测量延迟和峰值内存。

这些仍是待完成的生产补丁验收要求。本轮提供实际反例和明确的实现约束，未将专家工作项标为通过。
