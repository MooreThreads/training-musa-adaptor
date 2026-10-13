# causal-conv1d Hub mapping compatibility（2026-10-13）

Transformers 5.16.1 的 `lazy_load_kernel` 会根据 `_HUB_KERNEL_MAPPING` 查找 kernel；当前安装源码快照缺少
`causal-conv1d` 条目，导致即使调用方和测试提供了 `get_kernel`，也在查询前直接返回 `None`。

新增 `transformers.hub-kernels.causal-conv1d-mapping`，仅门控 Transformers 5.16.1、kernels 0.16.2、
torch_musa 2.7.1，并复制原 mapping 后添加：

```text
causal-conv1d -> kernels-community/causal-conv1d, version=1
```

不覆盖已有条目、不改 `get_kernel`、不放宽 `ALLOW_ALL_KERNELS`，缺少实际 Hub build 时仍保留原始错误。

真实 Transformers 原始入口 `TestKernelUtilities.test_lazy_load_kernel_success_and_cache`：passed。
本补丁只修 loader 元数据缺口，不提供 causal-conv1d MUSA kernel；完整 kernel 下载、ABI 和性能仍需 vendor/provider 验收。
