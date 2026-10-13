# DynamicCache bounded dynamic dimension 兼容（2026-10-13）

## 根因

Transformers 5.16.1 的 DynamicCache export 测试使用 `torch.export.Dim.DYNAMIC(max=512)`。
torch 2.7.1 中 `Dim.DYNAMIC` 仍是 `_DimHint.DYNAMIC` 枚举 sentinel，调用时报：

```text
TypeError: '_DimHint' object is not callable
```

torch 2.7 的 export 内部使用私有 `_DimHint` 比较，因此可以只修 public
`torch.export.dynamic_shapes.Dim.DYNAMIC` 属性，不改变内部 sentinel、`Dim.AUTO`、
`Dim.STATIC` 或其它 export API。

## Patch

新增 `torch.export.dynamic-dim-hint`，门控为 torch/torch_musa 2.7.1。它将公开属性替换为
keyword-only factory，并委托原生 `torch.export.Dim("_tma_dynamic", min=..., max=...)`；
其它版本、非 MUSA 版本线和位置参数调用保持原始行为。

## 验证

真实 Transformers 5.16.1 + torch 2.7.1 + torch_musa 2.7.1 + MUSA 定点回归：

- `DynamicCacheExportPytreeTest.test_export_preserves_sliding_cache_behavior`：passed
- `CacheExportIntegrationTest.test_dynamic_cache_exportability`：passed
- `CacheExportIntegrationTest.test_dynamic_cache_exportability_multiple_run`：passed
- `CacheExportIntegrationTest.test_hybrid_cache_exportability`：仍 failed

前三项是原始 active 节点中由 `_DimHint` API 缺失导致的失败，已由该 patch 越过。
Hybrid 项目进入 `torch.export` 的 Dynamo tracing 后，在 `ue8m0.py` 的
`kwargs.keys() - set` 上报 `torch._dynamo.exc.Unsupported`；这属于当前维护栈的
export/compile tracing 边界，不把它改写成通过。完整 torch.compile/Inductor 范围仍按
[AGENTS.md 第 9 节](../../AGENTS.md)延期。

本地契约与全局 ledger/签名测试：`535 passed`（其中包含新增 patch registration、
bounded min/max、原始 sentinel 不被改写和位置参数拒绝）。
