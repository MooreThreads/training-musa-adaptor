# Qwen4 MUSA mask 与 cached 数值续轮（2026-10-08）

本轮处理最新 09-29 基线中 Qwen4-exp 的左 padding NaN。七个原始失败节点和 50 个已有 eager/SDPA 对照节点通过；cached/full 剩余 1 个数值节点没有用放宽容差关闭。

## 根因与补丁

补丁：`transformers.qwen4-exp.eager.masked-rows`，实现于 [model_shapes.py](../../src/training_musa_adaptor/patches/transformers/model_shapes.py)，目标为 `Qwen4ExpTextModel` 使用的 `eager_attention_forward`。

第一处异常通过 anomaly 诊断捕获：Q/K/V 均为 finite，但 QSA causal+selected-token additive mask 中有 2 个 query 行全为 `-inf`；原生 eager `softmax` 对这些行产生 NaN，随后污染输出和线性 attention 状态。补丁只从 mask 本身识别 all-negative-infinity 行：这些行的 softmax 输入临时置零，再把 softmax 概率置回全零。非屏蔽行仍执行原始 matmul、scale、dtype 转换、softmax、dropout 和 value matmul。

补丁不修改全局 softmax、不按输出 NaN 清洗、不改变 finite `finfo.min` mask 行、不做 host transfer；CPU、subclass、其他 mask/device/dtype 委托原始函数。梯度对 fully blocked 行为零，非 blocked 行保留原反向路径。MUSA 支持 fp32/fp16/bf16；graph/compile 仍不在当前 2.7.1 目标范围。

## 独立数值证据

`qwen4_masked_rows_smoke.py` 用逐批、逐头的独立 batched-GEMM 参考覆盖 fp32/fp16/bf16、GQA、一个全 `-inf` 行、部分屏蔽、finite minimum、Q/K/V 梯度、全屏蔽输入零梯度、无 mask 原函数逐位委托、NaN 不被 unmasked 清洗，以及 dropout RNG 状态推进。真实 MUSA 输出：`numerics-r2.log`，通过。

`source-audit.json` 保存 v5.15.1/v5.16.0/v5.16.1/v5.17.0 的 `eager_attention_forward`、`Qwen4ExpTextAttention.forward`、`Qwen4ExpTextQSAIndexer.forward`。Qwen4-exp 在 v5.15.1 无该模型；后三版目标 hash 一致。源码一致不替代跨版本硬件验证。

## 验证

环境：MTT S5000、torch 2.7.1、torch_musa 2.7.1、Transformers 5.16.1；测试使用 adaptor 和相邻 Transformers checkout。

| 范围 | 结果 |
| --- | --- |
| 原始左 padding NaN | `left-padding-r1/summary.json`：7 passed、0 failed/error/skipped |
| 原本健康的 eager/SDPA 组合 | `attention-regression-r1/summary.json`：50 passed、0 failed/error/skipped |
| 相关补丁/门控/torch_ops | `unit-r1.log/xml`：93 passed，5 warnings |
| 质量门禁 | `quick-check-r1.log`、`mypy-r1.log`：ruff/black/isort 和 51 个源码文件 mypy 通过 |

## cached/full 剩余差异

对 `test_all_layer_types_cached_forward_match_full_forward` 的相同种子、输入和配置逐层记录 full/chunk/token 路径：

- layer0/1 linear GDN 的 token 路径在 GDN 输出最大差异约 `4.0e-7`，之后 RMSNorm 放大到约 `1.0e-5`；最终 token 路径最大差异 `3.8326e-5`，原断言为 `1e-5`。
- 直接重放相同 GDN 输入：CPU chunk 与 CPU recurrent 最大差异约 `3.6e-11`；MUSA recurrent 与 CPU recurrent 约 `2.9e-11`；MUSA chunk 与 CPU recurrent 约 `4.0e-7`。这证明差异来自 FLA chunk Triton 路径，不是 Qwen4 cache 拼接本身。
- Triton MUSA backend 的默认 `default_dot_input_precision` 是 `tf32`；FLA chunk kernel 在部分 `tl.dot` 未显式传 `input_precision`，而 recurrent 路径没有该 chunk solve。**后续更正**：前轮 monkeypatch 命中了与实际 registry 不同的 backend class，不能证明 IEEE 生效。本轮命中实际 backend 的 IEEE 及禁用 WMMA 对照仍有相同偏差，TF32/WMMA 尚不能认定为根因。详见[offload 与实验纠正记录](TRANSFORMERS_MUSA_OFFLOAD_ANALYSIS_2026-10-08.md)。

证据：`cached-layer-differences.json`、`cached-fine-differences.json`、`gdn-replay-results.json`、`gdn-replay-ieee-results.json` 和相应 probe 源码均在[本轮目录](../../../transformers-musa-report/development/20261008-qwen-masks)。

下一步应先逐阶段核对 FLA chunk 中间值和编译 IR，再决定是否需要 kernel-level precision 变体；重点检查 `chunk_fwd.py`/`chunk_o.py`/`wy_fast.py` 中未指定 dot 的集合，比较 compile cache key、前反向、不同 chunk size/head dim 与性能；不能通过 torch 全局 matmul 开关、提高 Transformers 容差或把所有 chunk 调用替换为 recurrent kernel 来关闭该项。该项仍开放。

## 仍开放的 Qwen4 节点

完整 09-29 非 compile Qwen4 组从 151 passed/15 failed 变为 155 passed/11 failed。当前剩余：

- 7 个左 padding NaN：本轮已关闭。
- 1 个 cached/full 数值差异：FLA chunk precision，开放。
- 3 个 composite CPU/disk offload：`hf_device_map` 缺失或整模型分配到 disk，下一步核对 accelerate map 生成及 base-model hook 归属。

全量 1,058 文件尚未重跑；本轮没有宣称全量通过。torch.compile/inductor 仍按 AGENTS.md 的 torch_musa 2.7.1 范围排除。


后续更新：cached/full GDN 差异现已通过局部 IEEE launch 补丁修复，原节点与梯度验收见[FLA 精度续轮](TRANSFORMERS_MUSA_GDN_PRECISION_2026-10-08.md)。其精度成本与支持范围不等同于全量 FLA 兼容。
