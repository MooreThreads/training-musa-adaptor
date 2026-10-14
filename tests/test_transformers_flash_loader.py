"""A failed lazy load must not poison the next call's cached implementation."""

from __future__ import annotations

import types

import pytest
import torch

from training_musa_adaptor.patches.transformers import flash_attention_loader as patch

EXPECTED_STATE = (
    "_loaded_implementation",
    "_flash_fn",
    "_flash_varlen_fn",
    "_flash_with_kvcache_fn",
    "_pad_fn",
    "_unpad_fn",
    "_process_flash_kwargs_fn",
)


@pytest.fixture
def loader(monkeypatch):
    monkeypatch.setattr(
        torch, "musa", types.SimpleNamespace(is_available=lambda: True), raising=False
    )
    namespace = {name: None for name in EXPECTED_STATE}
    exec(
        """
def load(implementation, attention_wrapper=None, allow_all_kernels=False):
    global _loaded_implementation, _flash_fn, _process_flash_kwargs_fn
    global _flash_varlen_fn, _flash_with_kvcache_fn, _pad_fn, _unpad_fn
    if implementation is None and _loaded_implementation is None:
        raise ValueError('no implementation')
    if implementation is not None and implementation != _loaded_implementation:
        _loaded_implementation = implementation
        _flash_fn = prepare(implementation, attention_wrapper, allow_all_kernels)
        _flash_varlen_fn = _flash_with_kvcache_fn = _pad_fn = _unpad_fn = object()
        _process_flash_kwargs_fn = process(_flash_fn)
    return _flash_fn, _process_flash_kwargs_fn
""",
        namespace,
    )
    return namespace


@pytest.mark.parametrize("failure_at", ["prepare", "process"])
def test_failed_load_restores_complete_state_and_can_retry(loader, failure_at):
    old = object()
    loader.update({name: old for name in EXPECTED_STATE})
    boom = OSError("bad ABI")

    def fail(*args):
        raise boom

    loader.update(prepare=lambda *args: "new", process=lambda fn: ("processor", fn))
    loader[failure_at] = fail
    wrapped = patch.replace_lazy_loader(loader["load"])
    with pytest.raises(OSError) as caught:
        wrapped("fa2", attention_wrapper="wrapper", allow_all_kernels=True)
    assert caught.value is boom
    assert all(loader[name] is old for name in EXPECTED_STATE)
    loader.update(prepare=lambda *args: args, process=lambda fn: ("processor", fn))
    assert wrapped("fa2", "wrapper", True)[0] == ("fa2", "wrapper", True)
    assert wrapped(None) == wrapped("fa2")


def test_cold_failure_remains_original_error(loader):
    boom = RuntimeError("network header invalid")

    def fail(*args):
        raise boom

    loader.update(prepare=fail, process=lambda x: x)
    wrapped = patch.replace_lazy_loader(loader["load"])
    for _ in range(2):
        with pytest.raises(RuntimeError) as caught:
            wrapped("fa2")
        assert caught.value is boom
        assert all(loader[name] is None for name in EXPECTED_STATE)
    with pytest.raises(ValueError, match="no implementation"):
        wrapped(None)


def test_success_allows_sparse_kernel_none_state(loader):
    loader.update(prepare=lambda *args: None, process=lambda fn: None)
    assert patch.replace_lazy_loader(loader["load"])("sparse") == (None, None)
    assert loader["_loaded_implementation"] == "sparse"


def test_non_musa_factory_declines(monkeypatch):
    monkeypatch.delattr(torch, "musa", raising=False)
    assert patch.replace_lazy_loader(lambda: None) is None


def test_complete_upstream_state_contract():
    assert patch.STATE_NAMES == EXPECTED_STATE


#: v5.19.0 publishes the paged-cache kwargs builder in the same loader block.
EXPECTED_STATE_519 = EXPECTED_STATE + ("_process_with_kvcache_kwargs_fn",)


@pytest.fixture
def loader_519(monkeypatch):
    """The 5.19.0 loader shape: eight published fields and a two-tuple result."""
    monkeypatch.setattr(
        torch, "musa", types.SimpleNamespace(is_available=lambda: True), raising=False
    )
    namespace = {name: None for name in EXPECTED_STATE_519}
    exec(
        """
def load(implementation, attention_wrapper=None, allow_all_kernels=False):
    global _loaded_implementation, _flash_fn, _process_flash_kwargs_fn
    global _flash_varlen_fn, _flash_with_kvcache_fn, _pad_fn, _unpad_fn
    global _process_with_kvcache_kwargs_fn
    if implementation is None and _loaded_implementation is None:
        raise ValueError('no implementation')
    if implementation is not None and implementation != _loaded_implementation:
        _loaded_implementation = implementation
        _flash_fn = prepare(implementation, attention_wrapper, allow_all_kernels)
        _flash_varlen_fn = _flash_with_kvcache_fn = _pad_fn = _unpad_fn = object()
        _process_flash_kwargs_fn = process(_flash_fn)
        if _flash_with_kvcache_fn is not None:
            _process_with_kvcache_kwargs_fn = process(_flash_with_kvcache_fn)
    return (_flash_fn, _process_flash_kwargs_fn)
""",
        namespace,
    )
    return namespace


def test_version_519_state_is_restored_on_failure(loader_519):
    """The optional 5.19.0 field is restored whenever the module publishes it."""
    old = object()
    loader_519.update({name: old for name in EXPECTED_STATE_519})
    loader_519.update(prepare=lambda *args: "new", process=lambda fn: ("processor", fn))
    wrapped = patch.replace_lazy_loader(loader_519["load"])
    loader_519["process"] = lambda fn: (_ for _ in ()).throw(
        OSError("kwargs introspect")
    )
    with pytest.raises(OSError):
        wrapped("fa2")
    assert all(loader_519[name] is old for name in EXPECTED_STATE_519)


def test_version_519_paged_builder_survives_failed_retry(loader_519):
    """A successful retry publishes both builders through the patched loader."""
    loader_519.update(
        prepare=lambda *args: "impl", process=lambda fn: ("processor", fn)
    )
    wrapped = patch.replace_lazy_loader(loader_519["load"])
    result, kwargs_fn = wrapped("fa2")
    assert (result, kwargs_fn) == ("impl", ("processor", "impl"))
    assert loader_519["_process_flash_kwargs_fn"] == ("processor", "impl")
    # The paged builder is built from the kvcache function the loader published.
    assert loader_519["_process_with_kvcache_kwargs_fn"] == (
        "processor",
        loader_519["_flash_with_kvcache_fn"],
    )


def test_missing_audited_state_still_raises(loader):
    """A module that lost an audited field keeps failing loudly, not silently."""
    del loader["_process_flash_kwargs_fn"]
    with pytest.raises(
        RuntimeError, match="Unsupported Transformers flash loader state"
    ):
        patch.replace_lazy_loader(loader["load"])
