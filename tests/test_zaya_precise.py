"""Zaya precision dispatch preserves native calls outside its measured scope."""

import math
from dataclasses import replace
from types import FunctionType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor._engine import compat
from training_musa_adaptor.patches.transformers import zaya_norm as patch


class Owner:
    use_norm = False

    def forward(self, query_states, key_states):
        if self.use_norm:
            eps = torch.finfo(query_states.dtype).eps
            query_states = query_states * (
                self.head_dim_scale
                / query_states.norm(p=2, dim=-1, keepdim=True).clamp_min(eps)
            )
            key_states = (
                key_states
                * (
                    self.head_dim_scale
                    / key_states.norm(p=2, dim=-1, keepdim=True).clamp_min(eps)
                )
                * self.temp[None, None, :, None]
            )
        self.calls.append((query_states, key_states))
        return query_states, key_states


class Tensor:
    layout = "strided"
    is_nested = False

    def __init__(self, shape=(2, 3, 2, 16), device="musa", dtype="float32"):
        self.shape = shape
        self.ndim = len(shape)
        self.device = SimpleNamespace(type=device, index=0)
        self.dtype = dtype

    def numel(self):
        return math.prod(self.shape)


@pytest.fixture
def selected(stub_module, monkeypatch):
    native = Owner.forward
    original = FunctionType(
        native.__code__, {**native.__globals__, "ZayaQKNorm": Owner}
    )
    original.__module__ = "transformers.models.zaya.modeling_zaya"
    original.__qualname__ = "ZayaQKNorm.forward"
    native_mul, native_div = object(), object()
    stub_module(
        "torch",
        Tensor=Tensor,
        nn=SimpleNamespace(Parameter=Tensor),
        musa=object(),
        version=SimpleNamespace(cuda=None, hip=None),
        strided="strided",
        float32="float32",
        float16="float16",
        bfloat16="bfloat16",
        _foreach_mul=native_mul,
        _foreach_div=native_div,
        _C=SimpleNamespace(
            _VariableFunctions=SimpleNamespace(
                _foreach_mul=native_mul, _foreach_div=native_div
            )
        ),
    )
    monkeypatch.setattr(compat, "find_spec_without_watchers", lambda name: object())
    stub_module(
        "triton", backends=stub_module("triton.backends", backends={"mtgpu": object()})
    )
    backend = Mock(return_value=object())
    stub_module("training_musa_adaptor.backends.zaya_norm", forward=backend)
    return patch.replace_norm(original), backend


def test_supported_call_and_no_retry(selected):
    wrapped, backend = selected
    owner = Owner()
    owner.calls = []
    owner.temp = Tensor((2,))
    owner.head_dim_scale = 4.0
    q, k = Tensor(), Tensor()
    result = wrapped(owner, q, key_states=k)
    assert result is backend.return_value and not owner.calls
    backend.assert_called_once_with(q, k, owner.temp, 4.0)
    failure = RuntimeError("selected kernel failed")
    backend.side_effect = failure
    with pytest.raises(RuntimeError) as error:
        wrapped(owner, q, k)
    assert error.value is failure and not owner.calls
    with pytest.raises(TypeError):
        wrapped(owner, q, k, key_states=k)


@pytest.mark.parametrize(
    "case",
    [
        "cpu",
        "subclass",
        "dtype",
        "empty",
        "wide",
        "grid",
        "heads",
        "temperature_device",
        "scale",
    ],
)
def test_preserves_unselected_calls(selected, case):
    wrapped, backend = selected
    owner = Owner()
    owner.calls = []
    owner.temp = Tensor((2,))
    owner.head_dim_scale = 4.0
    q, k = Tensor(), Tensor()
    if case == "cpu":
        q = Tensor(device="cpu")
    elif case == "subclass":
        q = type("Subclass", (Tensor,), {})()
    elif case == "dtype":
        q = Tensor(dtype="float64")
    elif case == "empty":
        q = Tensor((0, 3, 2, 16))
    elif case == "wide":
        q = Tensor((2, 3, 2, 257))
    elif case == "grid":
        q = Tensor((2**31, 1, 1, 16))
    elif case == "heads":
        owner.temp = Tensor((3,))
    elif case == "temperature_device":
        owner.temp = Tensor((2,), device="cpu")
    elif case == "scale":
        owner.head_dim_scale = object()
    assert wrapped(owner, q, k) == (q, k) and owner.calls == [(q, k)]
    backend.assert_not_called()


def test_changed_norm_order_declines():
    def l1_keys(self, query_states, key_states):
        return query_states.norm(2, -1, True), key_states.norm(1, -1, True)

    assert not patch._last_dim_l2_pair(l1_keys)


def test_unknown_source_declines():
    assert patch.replace_norm(Owner.forward) is None
    assert patch.replace_norm(object()) is None


def test_missing_or_foreign_provider_declines(selected, monkeypatch):
    import sys

    wrapped, backend = selected
    original = wrapped.__wrapped__
    monkeypatch.setattr(compat, "find_spec_without_watchers", lambda name: None)
    assert patch.replace_norm(original) is None
    monkeypatch.setattr(compat, "find_spec_without_watchers", lambda name: object())
    monkeypatch.setattr(sys.modules["triton.backends"], "backends", {})
    assert patch.replace_norm(original) is None
    monkeypatch.setattr(sys.modules["triton.backends"], "backends", {"mtgpu": object()})
    monkeypatch.setattr(sys.modules["torch"], "_foreach_mul", object())
    assert patch.replace_norm(original) is None
    backend.assert_not_called()


@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("transformers", "5.16.0", False),
        ("transformers", "5.16.1", True),
        ("transformers", "5.19.0", True),
        ("transformers", "5.20.0", False),
        ("torch-musa", "2.8.0", False),
        ("torch-musa", "2.9.0.post1", True),
        ("torch-musa", "2.9.1", True),
        ("triton-musa", "3.1.0", False),
        ("triton-musa", "3.2.0", True),
        ("triton-musa", "3.2.0+musa5.3.0", True),
        ("triton-musa", "3.3.0", False),
    ],
)
def test_version_gates(engine, stub_module, monkeypatch, package, version, allowed):
    versions = {
        "transformers": "5.16.1",
        "torch": "2.9.0.post1",
        "torch-musa": "2.9.0.post1",
        "triton-musa": "3.2.0",
    }
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    before, after = object(), object()
    module = stub_module("zaya_gate", forward=before)
    factory = Mock(return_value=after)
    engine.register(
        [replace(patch.PATCHES[0], target="zaya_gate:forward", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and module.forward is after
        engine.uninstall()
        assert module.forward is before
    else:
        assert (
            record["status"] == "skipped"
            and "does not match" in record["detail"]
            and module.forward is before
        )
        factory.assert_not_called()
