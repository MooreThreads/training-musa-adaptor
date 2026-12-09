"""Distributed checkpointing compatibility tests without importing Megatron/TE."""

from __future__ import annotations

import pickle
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from training_musa_adaptor.patches.megatron import checkpointing as _checkpointing


def test_nvrx_spawn_preserves_native_target_and_cpu_worker(monkeypatch):
    from training_musa_adaptor.backends import torch_cuda

    def launcher(self, rank):
        ctx = globals()["mp"].get_context("spawn")
        self.process = ctx.Process(
            target=self.native,
            args=(rank, 2, 3, 4, 5, 6, 7, self.cpu_shm_mode),
            daemon=False,
        )
        self.process.start()

    create = Mock()
    mp = SimpleNamespace(get_context=Mock(return_value=SimpleNamespace(Process=create)))
    monkeypatch.setitem(launcher.__globals__, "mp", mp)
    monkeypatch.setattr(_checkpointing, "musa_available", lambda: True)
    start = _checkpointing._persistent_worker_device(launcher)
    caller = SimpleNamespace(cpu_shm_mode=False, native=Mock())
    start(caller, 3)
    payload = create.call_args.kwargs
    assert payload["daemon"] is False and payload["args"][0] is caller.native
    assert (
        pickle.loads(pickle.dumps(payload["target"]))
        is _checkpointing._nvrx_musa_worker
    )
    ensure = Mock()
    monkeypatch.setattr(torch_cuda, "ensure_cuda_compat", ensure)
    assert payload["target"](*payload["args"]) is caller.native.return_value
    ensure.assert_called_once_with()
    caller.native.assert_called_once_with(3, 2, 3, 4, 5, 6, 7, False)
    caller.cpu_shm_mode = True
    start(caller, 2)
    assert create.call_args.kwargs["target"] is caller.native
    assert create.call_args.kwargs["args"][-1] is True
    assert create.return_value.start.call_count == 2


@pytest.fixture
def dcp_selector(stub_module):
    from types import SimpleNamespace

    _checkpointing._uninstall_dcp_device()
    device = SimpleNamespace(type="musa")
    cuda = SimpleNamespace(current_stream=lambda: SimpleNamespace(device=device))
    stub_module("torch", musa=SimpleNamespace(is_available=lambda: True), cuda=cuda)
    original = lambda: "cuda"
    module = stub_module(
        "torch.distributed.checkpoint.filesystem", _get_available_device_type=original
    )
    yield module, original, device
    _checkpointing._uninstall_dcp_device()


def test_dcp_selector_lifecycle_and_real_cuda(dcp_selector):
    import inspect

    module, original, device = dcp_selector
    assert _checkpointing._install_dcp_device()
    replacement = module._get_available_device_type
    assert inspect.signature(replacement) == inspect.signature(original)
    assert replacement() == "musa"
    assert not _checkpointing._install_dcp_device()
    assert module._get_available_device_type is replacement
    device.type = "cuda"
    assert replacement() == "cuda"
    _checkpointing._uninstall_dcp_device()
    assert module._get_available_device_type is original
    assert _checkpointing._install_dcp_device()
    third_party = lambda: "other"
    module._get_available_device_type = third_party
    _checkpointing._uninstall_dcp_device()
    assert module._get_available_device_type is third_party


@pytest.mark.parametrize("selected", ["cpu", "musa", "xpu", None])
def test_dcp_selector_preserves_other_devices(dcp_selector, selected):
    module, _, _ = dcp_selector
    module._get_available_device_type = lambda: selected
    assert _checkpointing._install_dcp_device()
    assert module._get_available_device_type() == selected


def test_dcp_selector_without_musa(dcp_selector, monkeypatch):
    import sys

    module, original, _ = dcp_selector
    monkeypatch.setattr(sys.modules["torch"].musa, "is_available", lambda: False)
    assert not _checkpointing._install_dcp_device()
    assert module._get_available_device_type is original


def test_local_async_shards_use_pageable_destination_and_keep_original_device(
    monkeypatch, stub_module
):
    patch = _checkpointing
    monkeypatch.setattr(patch, "musa_available", lambda: True)

    class Tensor:
        is_nested = is_quantized = False
        layout = "strided"

        def __init__(self, device="musa"):
            self.device = SimpleNamespace(type=device)

        def detach(self):
            return self

        def clone(self):
            return Tensor(self.device.type)

    dest = Tensor("cpu")
    dest.copy_ = Mock()
    empty = Mock(return_value=dest)
    stub_module(
        "torch",
        Tensor=Tensor,
        strided="strided",
        empty_like=empty,
        musa=SimpleNamespace(get_device_capability=lambda _: (3, 1)),
    )
    original = Mock()
    stage = patch._local_pageable_shards(original)
    shard = SimpleNamespace(data=Tensor())
    src = shard.data
    cpu = SimpleNamespace(data=Tensor("cpu"))
    initial_cpu = cpu.data
    state = SimpleNamespace(_sharded_tensors=[shard, cpu], is_hollow=False)
    assert stage(state, True) is original.return_value

    def save(manager, value, iteration, is_async=False):
        return stage(value, True)

    invoke = patch._local_save_scope(save)
    assert invoke(object(), state, 1, False) is original.return_value
    assert invoke(object(), state, 2, True) is None
    dest.copy_.assert_called_once_with(src, non_blocking=True)
    empty.assert_called_once_with(src, device="cpu", pin_memory=False)
    assert shard.data is dest and shard.orig_device == "musa"
    assert cpu.data is not initial_cpu and not hasattr(cpu, "orig_device")
    assert invoke(object(), state, 3, True) is None
    assert shard.data is dest and empty.call_count == 1
    assert patch._LOCAL_ASYNC_SAVE.get() is False
    with pytest.raises(AssertionError):
        invoke(object(), SimpleNamespace(is_hollow=True), 4, True)
    assert patch._LOCAL_ASYNC_SAVE.get() is False
    assert stage(state, True) is original.return_value


def test_replication_allocates_on_the_receiving_current_device(monkeypatch):
    import sys

    original = Mock(return_value=object())
    with monkeypatch.context() as m:
        m.setattr(_checkpointing, "musa_available", lambda: False)
        assert _checkpointing._replica_default_device(original) is None
        m.setattr(_checkpointing, "musa_available", lambda: True)
        musa = SimpleNamespace(current_device=Mock(side_effect=[3, 1]))
        device = Mock(side_effect=lambda kind, index: (kind, index))
        m.setitem(sys.modules, "torch", SimpleNamespace(musa=musa, device=device))

        # Use a regular function so functools.wraps retains its public name.
        def resolver(device_type):
            return original(device_type)

        resolve = _checkpointing._replica_default_device(resolver)
        assert resolve("musa") == ("musa", 3)
        assert resolve("musa") == ("musa", 1)
        for name in ("cuda", "cpu", "xpu", None):
            assert resolve(name) is original.return_value
            original.assert_called_with(name)
        original.side_effect = ValueError("unsupported")
        with pytest.raises(ValueError, match="unsupported"):
            resolve("unrecognized")
