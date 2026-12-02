"""Keep fresh MUSA cache tensors as graph inputs instead of identity constants."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch


def _marker(original: Any, owner: str, module: str = "transformers.cache_utils"):
    if (
        getattr(original, "__module__", None) != module
        or getattr(original, "__qualname__", None) != owner
        or "mark_static_address"
        not in getattr(getattr(original, "__code__", None), "co_names", ())
    ):
        return None
    import torch
    import torch._inductor.config as config

    def mark(tensor):
        # Graph trees must re-record changed static pointers. Preserve the native
        # guarded policy when the configured backend cannot do so.
        if not (
            torch._dynamo.config.inline_inbuilt_nn_modules
            or config.triton.cudagraph_support_input_mutation
        ):
            return
        if (
            type(tensor) is torch.Tensor
            and tensor.device.type == "musa"
            and getattr(tensor, "_dynamo_static_input_type", None) == "guarded"
        ):
            torch._dynamo.mark_static_address(tensor, guard=False)

    return torch, mark


def replace_static_initialization(original: Any) -> Any:
    tools = _marker(original, "StaticLayer.lazy_initialization")
    if tools is None:
        return None
    torch, mark = tools

    @functools.wraps(original)
    def lazy_initialization(self, key_states, value_states):
        result = original(self, key_states, value_states)
        if not torch.compiler.is_compiling():
            mark(self.keys)
            mark(self.values)
            mark(self.cumulative_length)
        return result

    return lazy_initialization


def replace_indexer_initialization(original: Any) -> Any:
    tools = _marker(original, "StaticIndexedLayer.lazy_initialization_indexer")
    if tools is None:
        return None
    torch, mark = tools

    @functools.wraps(original)
    def lazy_initialization_indexer(self, indexer_key_states):
        result = original(self, indexer_key_states)
        if not torch.compiler.is_compiling():
            mark(self.indexer_keys)
            mark(self.indexer_cumulative_length)
        return result

    return lazy_initialization_indexer


def replace_linear_initialization(original: Any) -> Any:
    tools = _marker(original, "LinearAttentionLayer.lazy_initialization")
    if tools is None:
        return None
    torch, mark = tools

    @functools.wraps(original)
    def lazy_initialization(
        self,
        conv_states=None,
        recurrent_states=None,
        state_idx=0,
        conv_kernel_size=None,
    ):
        result = original(
            self,
            conv_states=conv_states,
            recurrent_states=recurrent_states,
            state_idx=state_idx,
            conv_kernel_size=conv_kernel_size,
        )
        if not torch.compiler.is_compiling():
            if conv_states is not None:
                mark(self.conv_states[state_idx])
            if recurrent_states is not None:
                mark(self.recurrent_states[state_idx])
        return result

    return lazy_initialization


def replace_minimax_index_update(original: Any) -> Any:
    tools = _marker(
        original,
        "MiniMaxM3VLSparseStaticCacheLayer.update_index",
        "transformers.models.minimax_m3_vl.modeling_minimax_m3_vl",
    )
    if tools is None:
        return None
    torch, mark = tools

    @functools.wraps(original)
    def update_index(self, idx_k):
        initializing = self.idx_keys is None
        result = original(self, idx_k)
        if initializing and not torch.compiler.is_compiling():
            mark(self.idx_keys)
            mark(self.idx_cumulative_length)
        return result

    return update_index


PATCHES = tuple(
    AttrPatch(
        id=f"transformers.cache.{name}.musa-static-input",
        target=f"transformers.cache_utils:{owner}",
        replace=replace,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "torch_musa >=2.9.0,<2.10.0",
        ),
        rationale="Generation creates fresh cache tensors, but Torch 2.9 turns guarded static addresses into identity-guarded graph constants and recompiles on the next generation.",
        strategy="After native initialization, retain the static-address marker but lift plain MUSA cache tensors as unguarded inputs when graph trees support pointer-change rerecording. Preserve fresh cache ownership, CPU, subclasses, tracing and unmarked recording states.",
        upstream="HF v5.15.1 through v5.19.0 cache initializers and generation cache creation audited; v5.18 changes indexer length allocation but retains its tensor and marker contract. Torch 0fabc3ba guarded builder branch and MUSA 08d66e7 graph pointer invariants audited. Hardware evidence is limited to the local 5.16.1/2.9 build. torch-musa 2.13.0.post1 (ea6d1ac, MTT S5000) probes show torch 2.13 defaults mark_static_address to guard=False, so the no-argument calls in installed v5.17.0 cache_utils (:451-453, :662-663, :1040, :1048) tag tensors unguarded and mark()'s guarded precondition never fires; the patch is inert on the 2.13 line even though the identity-recompile mechanism itself still triggers for explicitly guarded tensors. Upstream source pins the default flip at the 2.10 line (v2.9.0 decorators.py:755 guard=True; v2.10.0 :817, v2.11.0 :1136, v2.12.0 :1341 and the local release/2.13 checkout :1425 all guard=False), and torch_musa has no release in [2.10, 2.11) (its next line 2.11.0.post1 is past the flip), so the gate is the audited defect-live 2.9 vendor line: >=2.9.0,<2.10.0.",
        remove_when="Remove when upstream cache initialization/compiler handling avoids identity recompilation while preserving graph replay, independent returned caches and mutation correctness.",
    )
    for name, owner, replace in (
        ("kv", "StaticLayer.lazy_initialization", replace_static_initialization),
        (
            "indexer",
            "StaticIndexedLayer.lazy_initialization_indexer",
            replace_indexer_initialization,
        ),
        (
            "linear",
            "LinearAttentionLayer.lazy_initialization",
            replace_linear_initialization,
        ),
    )
)

PATCHES += (
    AttrPatch(
        id="transformers.cache.minimax-index.musa-static-input",
        target="transformers.models.minimax_m3_vl.modeling_minimax_m3_vl:MiniMaxM3VLSparseStaticCacheLayer.update_index",
        replace=replace_minimax_index_update,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "torch_musa >=2.9.0,<2.10.0",
        ),
        rationale="MiniMax's model-local static index cache marks idx_keys with object identity, recompiling the decoder when the next generation owns fresh cache tensors.",
        strategy="After the native first index update, retain plain MUSA buffer static addresses as unguarded graph inputs only when native graph pointer rerecording is supported. Preserve the native update result, reset/reorder semantics, CPU/subclasses, existing state, tracing and unsupported graph configurations.",
        upstream="MiniMaxM3VLSparseStaticCacheLayer initialization/update/reset contracts audited across local HF release tags; this model-local cache is separate from cache_utils.StaticIndexedLayer. Native MUSA 08d66e7 pointer-change graph invariants use the same policy as the existing static cache variants. torch-musa 2.13.0.post1 (ea6d1ac, MTT S5000) flips mark_static_address's default to guard=False (upstream v2.10.0 line, source-pinned) and the installed v5.17.0 update_index marks its buffers without a guard argument (modeling_minimax_m3_vl.py:117-118), so the guarded precondition never fires on the 2.11+/2.13 lines; the gate is the audited defect-live 2.9 vendor line (>=2.9.0,<2.10.0) with the same evidence as the cache_utils variants.",
        remove_when="Remove when native model-local index caches avoid identity recompilation while repeated generation, independent returned caches, mutation and graph replay remain correct without this marker adjustment.",
    ),
)
