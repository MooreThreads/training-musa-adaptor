"""Weak storage references and pool handles for MUSA graph capture."""

from __future__ import annotations

import functools

from ..._engine import AttrPatch


def _borrow_graph_storage(torch, source):
    # This is the non-owning storage constructor used by PyTorch's graph trees.
    # Use the starting address of the storage and apply the view offset exactly once.
    storage = source.untyped_storage()
    borrowed = torch._C._construct_storage_from_data_pointer(
        storage.data_ptr(), source.device, storage.nbytes()
    )
    return torch.empty(0, device=source.device, dtype=source.dtype).set_(
        borrowed, source.storage_offset(), source.size(), source.stride()
    )


def _graph_weak_ref(original):
    import torch

    dtypes = getattr(original, "__globals__", {}).get("_torch_dtype_to_np_typestr_dict")
    if (
        getattr(torch, "musa", None) is None
        or not isinstance(dtypes, dict)
        or not callable(getattr(torch._C, "_construct_storage_from_data_pointer", None))
    ):
        return None

    @functools.wraps(original)
    def make_weak_ref(x):
        if (
            type(x) in (torch.Tensor, torch.nn.Parameter)
            and x.device.type == "musa"
            and x.layout == torch.strided
            and not x.is_nested
            and not x.is_quantized
            and not x.is_neg()
            and not x.is_conj()
            and x.dtype in dtypes
            and torch.musa.get_device_capability(x.device) == (3, 1)
        ):
            return _borrow_graph_storage(torch, x)
        # TE owns recursive container handling and rejects its unsupported types.
        return original(x)

    return make_weak_ref


def _graph_pool_handle(original):

    import torch

    native = getattr(torch, "musa", None)
    dummy = getattr(original, "__globals__", {}).get("_graph_pool_handle")
    if (
        not isinstance(dummy, type)
        or dummy.__module__ != "torch._utils"
        or dummy.__name__ != "_graph_pool_handle"
        or dummy is not getattr(torch._C, "_graph_pool_handle", None)
        or native is None
        or not native.is_available()
        or not callable(getattr(native, "graph_pool_handle", None))
    ):
        return None

    @functools.wraps(original)
    def graph_pool_handle():
        if native.get_device_capability() == (3, 1):
            return native.graph_pool_handle()
        return original()

    return graph_pool_handle


PATCHES = (
    AttrPatch(
        id="transformer_engine.graph.musa-weak-storage",
        target="transformer_engine.pytorch.utils:make_weak_ref",
        rebind_prefixes=("transformer_engine.pytorch",),
        replace=_graph_weak_ref,
        # Audited on TE 2.13.0+496599c8 / torch_musa 2.9.0.post1 and
        # TE 2.20.2+14b44a12 / torch_musa 2.13.0.post1: make_weak_ref still
        # fails on MUSA tensors via CUDA array interface ("Unknown device: 49").
        version_gates=("transformer_engine >=2.13,<2.21", "torch_musa >=2.9,<2.14"),
        rationale="TE creates a non-owning reference to graph outputs through the CUDA array interface. PyTorch cannot import a MUSA pointer through that interface.",
        strategy="Construct a non-owning PrivateUse1 storage over the allocation, then restore the original dtype, sizes, strides and offset without retaining the source tensor or its storage.",
        upstream="TE 2.13/2.20.2 pytorch/utils.py make_weak_ref and PyTorch 2.9/2.13 graph trees _construct_storage_from_data_pointer.",
        remove_when="The installed TE can create a non-owning MUSA graph tensor and partial graph A2A replays with fresh inputs.",
    ),
    AttrPatch(
        id="transformer_engine.graph.musa-pool-handle",
        target="transformer_engine.pytorch.graph:graph_pool_handle",
        replace=_graph_pool_handle,
        # Audited on TE 2.13.0+496599c8 / torch_musa 2.9.0.post1 and
        # TE 2.20.2+14b44a12 / torch_musa 2.13.0.post1: TE still imports the
        # torch._utils dummy _graph_pool_handle class.
        version_gates=("transformer_engine >=2.13,<2.21", "torch_musa >=2.9,<2.14"),
        rationale="TE's graph builder imports the CUDA-only pool-handle placeholder directly from torch._C on the S5000 build.",
        strategy="Obtain the pool token from the installed MUSA graph allocator when the TE helper references the exact PyTorch dummy class. Explicit caller-supplied pools remain under TE's control.",
        upstream="Transformer Engine 2.13.0+496599c8 and 2.20.2+14b44a12 pytorch/graph.py and torch_musa musa_graph/graphs.py.",
        remove_when="The vendor TE obtains a native pool and its graphed model forward and backward replay with fresh inputs on MUSA.",
    ),
)
