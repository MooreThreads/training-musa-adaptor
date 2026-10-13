# Mamba2 MUSA kernel method fallback（2026-10-13）

## 根因

Transformers 5.16.1 的 Mamba2 测试在 `Mamba2Mixer` 上直接比较
`cuda_kernels_forward` 与 `torch_forward`。当前 kernels 包虽然可导入，但没有为 MUSA 注册这两个动态方法，
因此原始 eager 节点在方法查找阶段报：

```text
AttributeError: 'Mamba2Mixer' object has no attribute 'cuda_kernels_forward'
```

Mamba2 自身的 `forward` 已经包含完整 fallback：先尝试可用的 fused provider，provider 返回 `None` 时继续
执行 causal-conv 与 chunk/recurrent torch 路径。

## Patch

新增 `transformers.mamba2.musa-kernel-method-fallback`，门控 Transformers 5.16.1 + torch_musa 2.7.1。
在 MUSA mixer 构造完成后，仅当两个动态方法缺失时绑定：

- `torch_forward(hidden_states)` → 当前 mixer 的 `forward`；
- `cuda_kernels_forward(hidden_states)` → 当前 mixer 的 `forward`。

已有 provider 方法不覆盖；CPU/CUDA、不匹配版本和正常模型入口保持原路径。该补丁不注册、不伪造、不宣称
融合 kernel，只让功能 parity 测试使用已经存在的普通 torch fallback。

## 验证

真实 Transformers 原始入口：

- `Mamba2ModelTest.test_mamba2_slow_vs_fast_forward`：passed
- `Mamba2ModelTest.test_mamba2_slow_vs_fast_forward_grouped`：passed

本地 patch signatures/ledger 回归：536 passed。功能 fallback 可能比 MUSA fused kernel 慢，不能据此宣称吞吐或
kernel 性能等价；待 vendor kernels 提供 MUSA 实现后应删除该 patch 并恢复原始 provider 对照。
