"""Bridge 0.7.1 expert-group backend selection."""

from unittest.mock import Mock

import torch

from training_musa_adaptor.patches.megatron_bridge import training


def test_shared_expert_custom_group_delegates_before_backend_lookup(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    backend = Mock(side_effect=ValueError("unregistered process group"))
    monkeypatch.setattr(torch.distributed, "get_backend", backend)
    from types import FunctionType

    original = Mock()

    def _orig(weights, ep_group):
        return globals()["_call"](weights, ep_group)

    fn = FunctionType(
        _orig.__code__,
        {"_call": original, "globals": globals, "_process_group_size": lambda g: 1},
    )
    values = [torch.ones(1)]
    group = object()
    assert (
        training._shared_expert_mccl_broadcast(fn)(values, group)
        is original.return_value
    )
    backend.assert_not_called()
    original.assert_called_once_with(values, group)


def test_cpu_backend_retains_original_expert_group(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group: "gloo")
    from types import FunctionType

    native = Mock()

    def _orig(weights, ep_group):
        return globals()["_call"](weights, ep_group)

    fn = FunctionType(
        _orig.__code__,
        {"_call": native, "globals": globals, "_process_group_size": lambda g: 1},
    )
    weights = [torch.ones(3)]
    group = object()
    assert (
        training._shared_expert_mccl_broadcast(fn)(weights, group)
        is native.return_value
    )
    native.assert_called_once_with(weights, group)
