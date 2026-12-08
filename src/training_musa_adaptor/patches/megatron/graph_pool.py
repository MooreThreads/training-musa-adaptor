"""Allocate Core local-graph tensors from the native MUSA graph pool."""

from __future__ import annotations

import functools
import hashlib
import inspect
import threading
import weakref
from pathlib import Path

from ..._engine import AttrPatch
from ...backends import musa_available


class _PoolOwner:
    """Weak-reference target for Core's lifetime interest in a pool."""


class _PoolHandle(tuple):
    """Pybind accepts the original pair; Core also retains a native allocator reference."""

    def __init__(self, handle):
        self.owner = _PoolOwner()
        self.devices = set()


@functools.lru_cache(maxsize=1)
def _load_begin():
    import torch_musa
    from torch.utils.cpp_extension import load
    from torch_musa.utils.musa_extension import include_paths

    source = Path(__file__).resolve().parents[2] / "_native" / "musa_graph_pool.cpp"
    library = Path(torch_musa.__file__).resolve().parent / "lib" / "libmusa_python.so"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    return load(
        name=f"_tma_musa_graph_pool_{digest}",
        sources=[str(source)],
        extra_include_paths=include_paths(),
        extra_ldflags=[str(library)],
        extra_cflags=["-O1", "-g0"],
        with_cuda=False,
        verbose=False,
    ).begin_current_thread


def _allocator(original):
    if (
        not musa_available()
        or inspect.unwrap(original) is not original
        or "CudaGraphManager" not in getattr(original, "__globals__", {})
        or "ArgMetadata" not in getattr(original, "__globals__", {})
    ):
        return None
    import torch
    import torch_musa

    native = torch_musa._MUSAC
    begin_cuda = getattr(torch._C, "_cuda_beginAllocateCurrentThreadToPool", None)
    if (
        torch.cuda.CUDAGraph is not torch.musa.MUSAGraph
        or not isinstance(begin_cuda, type)
        or begin_cuda.__module__ != "torch._utils"
        or not callable(getattr(native, "_musa_endAllocateCurrentStreamToPool", None))
        or not callable(getattr(native, "_musa_releasePool", None))
    ):
        return None
    native_begin = getattr(native, "_musa_beginAllocateCurrentThreadToPool", None)
    begin_fn = native_begin if callable(native_begin) else None
    manager = original.__globals__["CudaGraphManager"]
    arg_metadata = original.__globals__["ArgMetadata"]
    lock = threading.Lock()

    @functools.wraps(original)
    def allocate(meta):
        if (
            type(meta) is not arg_metadata
            or getattr(getattr(meta, "device", None), "type", None) != "musa"
        ):
            return original(meta)
        device = torch.musa.current_device()
        if meta.device.index not in (None, device) or torch.musa.get_device_capability(
            device
        ) != (3, 1):
            return original(meta)
        with lock:
            handle = manager.global_mempool
            if type(handle) not in (tuple, _PoolHandle) or len(handle) != 2:
                return original(meta)
            if type(handle) is tuple:
                handle = _PoolHandle(handle)
            # The finalizers must only own the numeric pair. Keeping the handle
            # here would keep their own weak-reference target alive forever.
            pool = tuple(handle)
            (begin_fn if begin_fn is not None else _load_begin())(device, pool)
            retained = False
            try:
                if device not in handle.devices:
                    finalizer = weakref.finalize(
                        handle.owner, native._musa_releasePool, device, pool
                    )
                    finalizer.atexit = False
                    retained = True
                    handle.devices.add(device)
                    manager.global_mempool = handle
                out = meta.zeros_like()
                out.is_from_global_mempool = True
                return out.requires_grad_(meta.requires_grad)
            finally:
                try:
                    native._musa_endAllocateCurrentStreamToPool(device, pool)
                finally:
                    if not retained:
                        native._musa_releasePool(device, pool)

    return allocate


PATCHES = (
    AttrPatch(
        id="megatron.local-graph.current-thread-pool",
        target="megatron.core.transformer.cuda_graphs:alloc_tensor_from_graph_mempool",
        # Audited on torch_musa 2.9.0.post1 and 2.13.0.post1+ea6d1ac: torch._C
        # still exposes the dummy _cuda_beginAllocateCurrentThreadToPool stub;
        # 2.13 exposes native _MUSAC._musa_beginAllocateCurrentThreadToPool
        # which is used directly when available.
        version_gates=("megatron-core >=0.20,<0.21", "torch_musa >=2.9,<2.14"),
        replace=_allocator,
        rationale="Core calls a CUDA placeholder to route allocations from the current thread into its graph pool. The S5000 allocator exposes the predicate in C++ (and natively in _MUSAC on 2.13+).",
        strategy="Filter native allocations by the caller thread (using native _MUSAC._musa_beginAllocateCurrentThreadToPool when exported, else the C++ extension), including when another thread uses the same stream. Keep a pool reference with Core's handle and release transient references at the end of each allocation.",
        upstream="Core 0.20.1 transformer/cuda_graphs.py and torch_musa ea46892e / ea6d1acc csrc/core/MUSACachingAllocator.h.",
        remove_when="torch._C._cuda_beginAllocateCurrentThreadToPool or torchada bridges current-thread pool allocation and the original local pipeline graph passes with correct pool ownership and replay.",
    ),
)
