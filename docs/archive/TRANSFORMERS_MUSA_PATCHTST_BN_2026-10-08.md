# PatchTST MUSA BatchNorm 布局修复（2026-10-08）

本轮处理 09-29 基线中的两个 PatchTST eager 反向失败：`NativeBatchNormBwd MUDNN failed in: BN RunBwd`。

## 根因

`PatchTSTBatchNorm.forward` 接收 `(B,L,D)`，执行 `inputs.transpose(1,2)` 后直接调用 `BatchNorm1d(D)`。结果 shape 为 `(B,D,L)`，stride 非连续，例如 `(112,1,16)`。MUSA 2.7.1 的 BatchNorm backward 明确拒绝该布局；独立最小例在相同布局失败，调用 `.contiguous()` 后通过。

## 补丁

ID：`transformers.patchtst.batchnorm.contiguous-input`，实现于 [model_shapes.py](../../src/training_musa_adaptor/patches/transformers/model_shapes.py)。仅在捕获的 `PatchTSTBatchNorm.forward` 调用域中，使用 `TorchFunctionMode` 将 plain MUSA、3D、fp32、非连续的 `functional.batch_norm` 输入连续化。BatchNorm 模块、affine 参数、running mean/variance、momentum、epsilon、train/eval 分支和原生 autograd 保持不变；CPU、subclass、其他 dtype 和连续输入委托原函数。不会全局包装 BatchNorm，也不做 CPU 回退。

本轮生产范围限定为 **fp32**。半精度独立实验显示当前 vendor BN 还要求 running statistics 与 saved statistics dtype 一致，且 fp16 输入梯度与 CPU 参考未达到默认窗口，因此没有把 fp16/bf16 宣称为支持，也没有通过放宽容差关闭失败。

## 版本和源码核查

`PatchTSTBatchNorm` 与 `PatchTSTEncoderLayer` 在 v5.15.1、v5.16.0、v5.16.1、v5.17.0 源码中一致；commit/SHA256 快照在 `source-audit.json`。门控仍为 Transformers 5.16.1、torch_musa 2.7.1。

## 验证

环境：MTT S5000、torch/torch_musa 2.7.1、Transformers 5.16.1。

- 原始 `test_retain_grad_hidden_states_attentions` 与 `test_training`：2 passed，退出码 0。
- fp32 独立 smoke：输出、输入梯度、affine 梯度、running statistics，覆盖 train/eval 和 momentum=0.1/None，通过。
- 相关 model_shapes、门控、torch_ops 回归：75 passed。
- ruff/black/isort 通过；mypy 52 个源码文件通过。

证据目录：[20261008-patchtst-bn](../../../transformers-musa-report/development/20261008-patchtst-bn)。失败的 fp16/bf16 探针保留作边界证据，不纳入通过统计。

性能成本为每次非连续 fp32 输入增加一份同 shape 的 MUSA contiguous 副本；未测整模型吞吐。

## 后续

PatchTST 半精度 BN、其余 MUDNN SDPA/Flash 节点、SynthID 和 offload 规划仍开放。compile/inductor 继续按 torch_musa 2.7.1 范围排除。
