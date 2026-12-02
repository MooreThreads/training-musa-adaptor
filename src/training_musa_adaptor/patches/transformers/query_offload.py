"""Read offloaded segmentation queries through their existing Embedding hooks."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch


def _query_reader():
    import torch
    from torch.overrides import TorchFunctionMode

    getitem = torch.Tensor.__getitem__

    class QueryRead(TorchFunctionMode):
        def __init__(self, query):
            super().__init__()
            self.query = query

        def __torch_function__(self, func, types, args=(), kwargs=None):
            query = self.query
            if (
                func is getitem
                and len(args) == 2
                and not kwargs
                and args[0] is query.weight
                and args[0].device.type == "meta"
                and type(args[1]) is tuple
                and len(args[1]) == 3
                and args[1][0] is None
                and all(
                    type(s) is slice
                    and s.start is None
                    and s.stop is None
                    and s.step is None
                    for s in args[1][1:]
                )
            ):
                # The existing hook moves these indices and materializes the
                # weight on its own execution device, then offloads it again.
                # Keep no cached tensors or manually managed hook state.
                indices = torch.arange(
                    query.num_embeddings, device="cpu", dtype=torch.int64
                )
                table = query(indices)
                return getitem(table, args[1])
            return func(*args, **(kwargs or {}))

    def mode(query):
        if (
            type(query) is torch.nn.Embedding
            and getattr(query, "_hf_hook", None) is not None
            and type(query.weight) in (torch.Tensor, torch.nn.Parameter)
            and query.weight.device.type == "meta"
            and query.weight.shape == (query.num_embeddings, query.embedding_dim)
            and query.padding_idx is None
            and query.max_norm is None
            and not query.sparse
            and not query.scale_grad_by_freq
        ):
            return QueryRead(query)
        return None

    return mode


def replace_eomt_query_read(original: Any) -> Any:
    mode_for = _query_reader()

    @functools.wraps(original)
    def forward(
        self,
        pixel_values,
        mask_labels=None,
        class_labels=None,
        patch_offsets=None,
        **kwargs,
    ):
        mode = (
            mode_for(self.query)
            if getattr(getattr(pixel_values, "device", None), "type", None) == "musa"
            else None
        )
        if mode is None:
            return original(
                self, pixel_values, mask_labels, class_labels, patch_offsets, **kwargs
            )
        with mode:
            return original(
                self, pixel_values, mask_labels, class_labels, patch_offsets, **kwargs
            )

    return forward


def replace_videomt_query_read(original: Any) -> Any:
    mode_for = _query_reader()

    @functools.wraps(original)
    def forward(
        self,
        pixel_values_videos=None,
        mask_labels=None,
        class_labels=None,
        patch_offsets=None,
        **kwargs,
    ):
        mode = (
            mode_for(self.query)
            if getattr(getattr(pixel_values_videos, "device", None), "type", None)
            == "musa"
            else None
        )
        if mode is None:
            return original(
                self,
                pixel_values_videos,
                mask_labels,
                class_labels,
                patch_offsets,
                **kwargs,
            )
        with mode:
            return original(
                self,
                pixel_values_videos,
                mask_labels,
                class_labels,
                patch_offsets,
                **kwargs,
            )

    return forward


_GATES = (
    "transformers>=5.16.1,<5.20",
    # add_hook_to_module symbol-identical and AlignDevicesHook eager
    # onload/offload forward lifecycle preserved across v1.12.0-v1.16.0;
    # <1.17 is a conservative review boundary (v1.16.0
    # is the latest upstream tag, no 1.17 release line audited).
    "accelerate >=1.12,<1.17",
)
PATCHES = (
    AttrPatch(
        id="transformers.eomt.query.offload-access",
        target="transformers.models.eomt.modeling_eomt:EomtForUniversalSegmentation.forward",
        replace=replace_eomt_query_read,
        version_gates=_GATES,
        rationale="EOMT reads query.weight directly, bypassing Accelerate materialization when that child parameter is offloaded to meta.",
        strategy="Only intercept the exact full weight[None,:,:] read of the default, hooked meta Embedding inside the original forward. Call that same child with ordered query IDs so its existing hooks load/offload normally. Preserve normal parameters, custom embeddings/options, unrelated slicing, and all original model logic.",
        upstream="EOMT forward is AST-identical in HF v5.15.1/v5.16.1/v5.19.0. Accelerate add_hook_to_module and AlignDevicesHook pre/post-forward audited in v1.11.0/v1.12.0 and through v1.16.0: add_hook_to_module is symbol-identical v1.12.0-v1.16.0, AlignDevicesHook.__init__ is byte-identical, and the eager onload/offload forward lifecycle is preserved by the v1.14 SCB-statistics helper and the v1.16 _onload_weights/_offload_weights extraction; runtime now accelerate 1.16.0.",
        remove_when="Native EOMT accesses its query through an offload-aware child call and CPU/disk offload, repeated forwards and normal query gradients pass without this patch.",
    ),
    AttrPatch(
        id="transformers.videomt.query.offload-access",
        target="transformers.models.videomt.modeling_videomt:VideomtForUniversalSegmentation.forward",
        replace=replace_videomt_query_read,
        version_gates=_GATES,
        rationale="Both initial and propagated VideoMT frame queries read query.weight outside the child module offload hooks.",
        strategy="Use the same exact meta-query slice repair on every frame, retaining propagated-query update and final device conversion. Let Accelerate own all load/offload state; do not preload the full model or change placement budgets.",
        upstream="VideoMT forward is AST-identical in HF v5.15.1/v5.16.1/v5.19.0; query is constructed with the default nn.Embedding contract. Accelerate 1.12-1.16 hook lifecycle is used unchanged (add_hook_to_module symbol-identical, AlignDevicesHook eager pre/post-forward onload/offload preserved).",
        remove_when="Native multi-frame VideoMT query reads support CPU/disk offload with identical outputs and proper post-forward offloading without this patch.",
    ),
)
