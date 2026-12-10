"""Call contracts for AutoModel infrastructure and its distributed device selector."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from training_musa_adaptor.patches.automodel import device_consumers, distributed

torch = None


def test_infrastructure_forwards_extra_keywords_and_return_value(monkeypatch):
    received = {}
    sentinel = object()

    def original(model, **kwargs):
        received.update(kwargs)
        return model

    device = Mock()
    fake = SimpleNamespace(
        device=device, musa=SimpleNamespace(is_available=lambda: True)
    )
    monkeypatch.setitem(original.__globals__, "torch", fake)
    monkeypatch.setattr(device_consumers._support, "require_target", lambda *args: True)
    call = device_consumers.replace_apply(original)
    assert call(sentinel, device=3, is_meta_device=False, sentinel=sentinel) is sentinel
    assert received["sentinel"] is sentinel
    assert received["device"] is device.return_value
    device.assert_called_once_with("musa", 3)


@pytest.mark.parametrize("indexed, expected", [(True, ("musa", 3)), (False, ("cpu",))])
def test_distributed_devices_match_native_call_forms(monkeypatch, indexed, expected):
    def original(backend, timeout_minutes=1):
        if indexed:
            return SimpleNamespace(device=torch.device("cuda", 3))
        return SimpleNamespace(device=torch.device("cpu"))

    device = Mock()
    monkeypatch.setitem(
        original.__globals__,
        "torch",
        SimpleNamespace(
            device=device,
            distributed=SimpleNamespace(is_initialized=lambda: False),
            musa=SimpleNamespace(is_available=lambda: True),
        ),
    )
    monkeypatch.setattr(distributed._support, "require_target", lambda *args: True)
    assert (
        distributed.replace_initialize(original)("nccl").device is device.return_value
    )
    device.assert_called_once_with(*expected)


def test_distributed_initialize_forwards_legacy_nccl_when_present(monkeypatch):
    import inspect

    seen = []

    def original(backend, timeout_minutes=1, *, legacy_nccl=False):
        seen.append((backend, timeout_minutes, legacy_nccl))
        return SimpleNamespace(device=torch.device("cuda", 0), backend=backend)

    device = Mock()
    device.return_value = SimpleNamespace(type="musa")
    dist = SimpleNamespace(
        is_initialized=lambda: False,
        get_backend=lambda: "mccl",
    )
    monkeypatch.setitem(
        original.__globals__,
        "torch",
        SimpleNamespace(
            device=device,
            distributed=dist,
            musa=SimpleNamespace(is_available=lambda: True),
        ),
    )
    monkeypatch.setattr(distributed._support, "require_target", lambda *args: True)
    wrapped = distributed.replace_initialize(original)
    assert inspect.signature(wrapped, follow_wrapped=False) == inspect.signature(
        original
    )
    info = wrapped("nccl", 5, legacy_nccl=True)
    assert seen == [("mccl", 5, True)]
    assert info.backend == "mccl"


@pytest.mark.parametrize("rank, expected", [(None, 3), (0, 0)])
def test_signal_uses_participating_device_and_waits(monkeypatch, rank, expected):
    from training_musa_adaptor.patches.automodel import signal

    def original(item, dtype, group=None, async_op=False, local_rank=None):
        raise AssertionError("expected MCCL signal path")

    fake = Mock()
    group = object()
    dist = fake.distributed
    dist.get_backend.return_value = "mccl"
    dist.get_world_size.return_value = 1
    fake.musa.current_device.return_value = 3
    monkeypatch.setitem(original.__globals__, "torch", fake)
    monkeypatch.setattr(signal._support, "require_target", lambda *args: True)
    result = signal.replace_all_gather(original)(1, "dtype", group, True, rank)
    fake.device.assert_called_once_with("musa", expected)
    dist.get_backend.assert_called_once_with(group)
    dist.all_gather.return_value.wait.assert_called_once_with()
    assert result is fake.cat.return_value.cpu.return_value.tolist.return_value


def test_norm_factories_decline_without_musa(monkeypatch):
    import torch

    from training_musa_adaptor.patches.automodel import norm

    def original():
        raise AssertionError("factory should decline")

    monkeypatch.setitem(original.__globals__, "torch", torch)
    monkeypatch.setattr(norm._support, "require_target", lambda *args: True)
    monkeypatch.setattr(norm._support, "musa_module", lambda _: None)
    assert norm.replace_clip_scalar(original) is None
    assert norm.replace_combine_norms(original) is None


def test_early_torchada_import_is_rejected_before_device_work(monkeypatch):
    import sys
    import types

    from training_musa_adaptor.patches.automodel import platform

    monkeypatch.setitem(sys.modules, "torchada", types.ModuleType("torchada"))
    monkeypatch.setattr(platform._support, "visible_musa", lambda: True)
    monkeypatch.setattr(platform._support, "at_root_boundary", lambda: "/checkout")
    monkeypatch.setenv("TORCHADA_DISABLE_OP_OVERRIDE_multinomial", "1")
    monkeypatch.setattr(platform.torch_cuda, "is_applied", lambda: False)
    calls = []
    monkeypatch.setattr(
        platform.torch_cuda, "ensure_cuda_compat", lambda: calls.append(1) or True
    )
    with pytest.raises(RuntimeError, match="torchada was imported before"):
        platform.prepare_device()
    assert calls == []


def test_missing_torchada_fails_loudly_from_device_hook(monkeypatch):
    import sys

    from training_musa_adaptor._engine.errors import MusaUnavailable
    from training_musa_adaptor.patches.automodel import platform

    # A masked torchada import passes the early-import guard; the hard
    # binding surfaces as MusaUnavailable and the hook lets it propagate
    # instead of declining to run.
    monkeypatch.setitem(sys.modules, "torchada", None)
    monkeypatch.setattr(platform._support, "visible_musa", lambda: True)
    monkeypatch.setattr(platform._support, "at_root_boundary", lambda: "/checkout")
    monkeypatch.setenv("TORCHADA_DISABLE_OP_OVERRIDE_multinomial", "1")

    def refuse():
        raise MusaUnavailable("training-musa-adaptor is bound to torchada")

    monkeypatch.setattr(platform.torch_cuda, "ensure_cuda_compat", refuse)
    with pytest.raises(MusaUnavailable, match="bound to torchada"):
        platform.prepare_device()
