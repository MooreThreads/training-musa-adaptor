import gc
import sys
import weakref
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from training_musa_adaptor.patches.megatron import graph_pool as patch


@pytest.fixture
def pool_backend(monkeypatch):
    class Manager:
        global_mempool = (0, 71)

    class Arg:
        device = NS(type="musa", index=0)
        requires_grad = True

        def zeros_like(self):
            return Mock()

    def original(meta):
        return meta

    monkeypatch.setitem(original.__globals__, "CudaGraphManager", Manager)
    monkeypatch.setitem(original.__globals__, "ArgMetadata", Arg)
    monkeypatch.setattr(patch, "musa_available", lambda: True)
    begin = Mock()
    monkeypatch.setattr(patch, "_load_begin", lambda: begin)
    native = NS(_musa_endAllocateCurrentStreamToPool=Mock(), _musa_releasePool=Mock())
    graph = type("Graph", (), {})
    torch = NS(
        version=NS(git_version="2.9.0"),
        cuda=NS(CUDAGraph=graph),
        musa=NS(
            MUSAGraph=graph,
            current_device=lambda: 0,
            get_device_capability=lambda dev: (3, 1),
        ),
        _C=NS(
            _cuda_beginAllocateCurrentThreadToPool=type(
                "Placeholder", (), {"__module__": "torch._utils"}
            )
        ),
    )
    vendor = NS(version=NS(git_version="2.9.0"), _MUSAC=native)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch_musa", vendor)
    return Manager, Arg, original, torch, native, begin


def test_pool_ownership_and_exception_cleanup(pool_backend):
    manager, arg, original, _, native, begin = pool_backend
    allocate = patch._allocator(original)
    meta = arg()
    with pytest.raises(ValueError, match="allocation"):
        meta.zeros_like = Mock(side_effect=ValueError("allocation"))
        allocate(meta)
    assert manager.global_mempool == (0, 71)
    live = weakref.ref(manager.global_mempool.owner)
    native._musa_endAllocateCurrentStreamToPool.assert_called_once_with(0, (0, 71))
    native._musa_releasePool.assert_not_called()
    buf = Mock()
    meta.zeros_like = lambda: buf
    allocate(meta)
    assert buf.is_from_global_mempool is True
    buf.requires_grad_.assert_called_once_with(True)
    assert (
        native._musa_endAllocateCurrentStreamToPool.call_count == begin.call_count == 2
    )
    native._musa_releasePool.assert_called_once_with(0, (0, 71))
    manager.global_mempool = None
    gc.collect()
    assert live() is None
    assert native._musa_releasePool.call_count == 2


def test_declines_foreign_device_or_metadata(pool_backend):
    _, arg, original, _, _, begin = pool_backend
    allocate = patch._allocator(original)
    for meta in (arg(), NS()):
        meta.device = NS(type="musa", index=1)
        assert allocate(meta) is meta
    begin.assert_not_called()


@pytest.mark.parametrize("change", ["cuda", "globals"])
def test_preserves_existing_binding(pool_backend, monkeypatch, change):
    _, _, original, torch, _, begin = pool_backend
    if change == "cuda":
        torch._C._cuda_beginAllocateCurrentThreadToPool = Mock()
    else:
        monkeypatch.delitem(original.__globals__, "CudaGraphManager")
    assert patch._allocator(original) is None
    begin.assert_not_called()


def test_prefers_native_musac_begin_when_exported(pool_backend):
    manager, arg, original, _, native, jit_begin = pool_backend
    native._musa_beginAllocateCurrentThreadToPool = Mock()
    allocate = patch._allocator(original)
    meta = arg()
    buf = Mock()
    meta.zeros_like = lambda: buf
    allocate(meta)
    native._musa_beginAllocateCurrentThreadToPool.assert_called_once_with(0, (0, 71))
    jit_begin.assert_not_called()
    assert buf.is_from_global_mempool is True
    manager.global_mempool = None
    gc.collect()
