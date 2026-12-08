"""Bridge 0.7.1 QKV byte storage and expert-group backend selection."""

from types import SimpleNamespace
from unittest.mock import Mock

import torch

from training_musa_adaptor.patches.megatron_bridge import mapping, training


def test_fp8_qkv_split_preserves_nan_codes_and_dtype(monkeypatch):
    pieces = ([0, 2], [1], [3])

    def native(provider, qkv, feature_dim=None):
        assert provider is config and feature_dim == 64
        assert qkv.dtype == torch.uint8
        return tuple(qkv[rows] for rows in pieces)

    config = object()
    payload = torch.arange(256, dtype=torch.uint8).reshape(4, 64)
    weights = payload.view(torch.float8_e4m3fn)
    split = mapping._split_fp8_qkv(native)
    for value, rows in zip(split(config, weights, feature_dim=64), pieces, strict=True):
        assert value.dtype is weights.dtype
        torch.testing.assert_close(value.view(torch.uint8), payload[rows])


def test_qkv_trainable_tensor_delegates():
    native = Mock()

    def orig(provider, qkv, feature_dim=None):
        return native(provider, qkv, feature_dim=feature_dim)

    weight = torch.zeros(2, 3, requires_grad=True)
    cfg = object()
    assert mapping._split_fp8_qkv(orig)(cfg, weight, 3) is native.return_value
    native.assert_called_once_with(cfg, weight, feature_dim=3)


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


def test_grouped_expert_namespace_keeps_torch_functional_local(monkeypatch):

    import torch

    from training_musa_adaptor.patches.megatron_bridge import peft

    native = lambda *args, **kwargs: ()
    namespace = SimpleNamespace(functional=SimpleNamespace(linear=object()))
    monkeypatch.setattr(torch, "nn", namespace)
    monkeypatch.setattr(
        torch,
        "musa",
        SimpleNamespace(get_device_capability=lambda: (3, 1)),
        raising=False,
    )
    monkeypatch.setattr(
        torch,
        "ops",
        SimpleNamespace(
            aten=SimpleNamespace(
                _grouped_mm=SimpleNamespace(
                    default=SimpleNamespace(_schema=peft._SCHEMA)
                )
            )
        ),
    )
    monkeypatch.setattr(torch, "_grouped_mm", native, raising=False)
    monkeypatch.setattr(peft, "musa_available", lambda: True)
    view = peft._grouped_mm_nn(namespace)
    assert view.functional.grouped_mm is native
    assert view.functional.linear is namespace.functional.linear
    assert not hasattr(namespace.functional, "grouped_mm")
    monkeypatch.setattr(namespace.functional, "grouped_mm", native, raising=False)
    assert peft._grouped_mm_nn(namespace) is None
