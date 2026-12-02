"""Cache input identity policy preserves native initialization and boundaries."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.transformers import static_cache as patch


def native_kv(self, key_states, value_states):
    self.keys, self.values = key_states, value_states
    self.cumulative_length = torch.zeros(())
    torch._dynamo.mark_static_address(self.keys)
    torch._dynamo.mark_static_address(self.values)
    torch._dynamo.mark_static_address(self.cumulative_length)
    return self


native_kv.__module__ = "transformers.cache_utils"
native_kv.__qualname__ = "StaticLayer.lazy_initialization"


def _native_marker() -> str:
    # The no-argument marker follows the torch line: <=2.9 defaults
    # guard=True ("guarded"), 2.10+ defaults guard=False ("unguarded").
    # The wrapper's contract is to preserve the native marker, so derive
    # the expectation from a control tensor marked the same way instead
    # of pinning a version-dependent literal.
    control = torch.zeros(2)
    torch._dynamo.mark_static_address(control)
    marker = control._dynamo_static_input_type
    assert marker in ("guarded", "unguarded")
    return marker


def test_cpu_initialization_and_call_contract():
    native_marker = _native_marker()
    wrapped = patch.replace_static_initialization(native_kv)
    owner = SimpleNamespace()
    key, value = torch.zeros(2), torch.ones(2)
    assert wrapped(owner, key_states=key, value_states=value) is owner
    assert owner.keys is key and owner.values is value
    assert key._dynamo_static_input_type == native_marker
    assert value._dynamo_static_input_type == native_marker
    with pytest.raises(TypeError):
        wrapped(owner, key, value, unexpected=True)
    with pytest.raises(TypeError):
        wrapped(owner, key, value, key_states=key)


@pytest.mark.parametrize(
    "factory",
    [
        patch.replace_static_initialization,
        patch.replace_indexer_initialization,
        patch.replace_linear_initialization,
        patch.replace_minimax_index_update,
    ],
)
def test_foreign_callable_is_declined(factory):
    assert factory(lambda: None) is None
    assert factory(object()) is None


def test_native_exception_is_preserved():
    error = RuntimeError("allocation failure")

    def original(self, key_states, value_states):
        if False:
            torch._dynamo.mark_static_address(key_states)
        raise error

    original.__module__ = native_kv.__module__
    original.__qualname__ = native_kv.__qualname__
    wrapped = patch.replace_static_initialization(original)
    with pytest.raises(RuntimeError) as caught:
        wrapped(None, None, None)
    assert caught.value is error


@pytest.mark.parametrize("index", range(4))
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
        ("torch-musa", "2.10.0", False),
        ("torch-musa", "2.13.0", False),
    ],
)
def test_gate(engine, stub_module, monkeypatch, index, package, version, allowed):
    from training_musa_adaptor._engine import compat

    versions = {
        "transformers": "5.16.1",
        "torch": "2.9.0.post1",
        "torch-musa": "2.9.0.post1",
    }
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    before, after = object(), object()
    target = stub_module("static_cache_gate", initialize=before)
    factory = Mock(return_value=after)
    engine.register(
        [
            replace(
                patch.PATCHES[index],
                target="static_cache_gate:initialize",
                replace=factory,
            )
        ]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.initialize is after
        factory.assert_called_once_with(before)
    else:
        assert record["status"] == "skipped"
        assert "does not match" in record["detail"]
        assert target.initialize is before
        factory.assert_not_called()


def test_minimax_cpu_update_keeps_native_markers():
    def native_index(self, idx_k):
        if self.idx_keys is None:
            self.idx_keys = idx_k.clone()
            self.idx_cumulative_length = torch.zeros(1)
            torch._dynamo.mark_static_address(self.idx_keys)
            torch._dynamo.mark_static_address(self.idx_cumulative_length)
        else:
            self.idx_keys.add_(idx_k)
        return self.idx_keys

    native_index.__module__ = "transformers.models.minimax_m3_vl.modeling_minimax_m3_vl"
    native_index.__qualname__ = "MiniMaxM3VLSparseStaticCacheLayer.update_index"
    native_marker = _native_marker()
    wrapped = patch.replace_minimax_index_update(native_index)
    owner = SimpleNamespace(idx_keys=None)
    value = torch.ones(2)
    result = wrapped(owner, idx_k=value)
    assert result is owner.idx_keys
    assert result._dynamo_static_input_type == native_marker
    assert owner.idx_cumulative_length._dynamo_static_input_type == native_marker
    assert wrapped(owner, value) is result
    torch.testing.assert_close(result, torch.full_like(value, 2))
    with pytest.raises(TypeError):
        wrapped(owner, value, idx_k=value)
