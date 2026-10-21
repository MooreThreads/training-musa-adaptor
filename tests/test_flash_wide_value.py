"""FlashAttention wider-value padding: delegation, signature and gates."""

import inspect
from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches.transformers import mimo_flash_attention as patches

ID = "transformers.flash-attention.wide-value-head"


def test_cpu_call_and_error_contract():
    original = Mock(return_value=object())
    wrapped = patches.replace_wide_value_head(original)
    module = object()
    q = torch.randn(1, 2, 3, 4)
    v = torch.randn(1, 2, 3, 8)
    sink = torch.randn(2)
    assert (
        wrapped(module, q, q, v, None, 0.1, None, 3, 0.5, True, sink, marker="kept")
        is original.return_value
    )
    # The 5.17-and-earlier target declares no ``cache``; nothing is forwarded.
    original.assert_called_once_with(
        module,
        q,
        q,
        v,
        None,
        dropout=0.1,
        scaling=None,
        sliding_window=3,
        softcap=0.5,
        is_causal=True,
        s_aux=sink,
        marker="kept",
    )
    signature = inspect.signature(wrapped, follow_wrapped=False)
    assert list(signature.parameters) == [
        "module",
        "query",
        "key",
        "value",
        "attention_mask",
        "dropout",
        "scaling",
        "sliding_window",
        "softcap",
        "is_causal",
        "s_aux",
        "kwargs",
    ]
    # Invalid fixed-parameter binding must fail before calling the backend.
    original.reset_mock()
    with pytest.raises(TypeError):
        wrapped(module, q, q, v)
    with pytest.raises(TypeError):
        wrapped(module, q, q, v, None, query=q)
    original.assert_not_called()
    original.side_effect = ValueError("native failure")
    with pytest.raises(ValueError, match="native failure"):
        wrapped(module, q, q, v, None)
    assert original.call_count == 1


@pytest.mark.parametrize(
    "package,version,accepted",
    [
        ("transformers", "5.16.1", True),
        ("transformers", "5.16.1+vendor", True),
        ("transformers", "5.16.0", False),
        ("transformers", "5.17.0", True),
        ("transformers", "5.19.0", True),
        ("transformers", "5.20.0", False),
        ("transformers", "5.16.1rc1", False),
        ("torch", "2.7.0", False),
        ("torch", "2.7.2", True),
        ("torch", "2.8.0", False),
        ("torch", "2.9.0.post1", True),
        ("torch", "2.9.1", False),
        ("torch-musa", "2.7.0", False),
        ("torch-musa", "2.7.2", True),
        ("torch-musa", "2.8.0", False),
        ("torch-musa", "2.9.0.post1", True),
        ("torch-musa", "2.9.1", False),
        ("torch-musa", "2.7.1rc1", False),
    ],
)
def test_gate(engine, stub_module, monkeypatch, package, version, accepted):
    versions = {"transformers": "5.16.1", "torch": "2.7.1", "torch-musa": "2.7.1"}
    versions[package] = version
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    original, replacement = object(), object()
    target = stub_module("flash_wide_gate", value=original)
    factory = Mock(return_value=replacement)
    spec = next(p for p in patches.PATCHES if p.id == ID)
    engine.register([replace(spec, target="flash_wide_gate:value", replace=factory)])
    engine.install()
    record = engine.report()["patches"][0]
    if accepted:
        factory.assert_called_once_with(original)
        assert target.value is replacement and record["status"] == "applied"
    else:
        factory.assert_not_called()
        assert target.value is original and record["status"] == "skipped"
        assert "does not match" in record["detail"]


def test_mimo_policy_source_and_device_guard(stub_module, monkeypatch):
    from types import SimpleNamespace

    backend = stub_module(
        "torch",
        musa=SimpleNamespace(is_available=lambda: True),
        version=SimpleNamespace(cuda=None),
    )
    source = Mock(return_value=True)
    monkeypatch.setattr(_compat, "module_source_contains", source)
    original = ["flash_attention_4"]
    result = patches.prefer_mimo_local_fa3(original)
    assert result == ["flash_attention_3", "flash_attention_4"]
    assert original == ["flash_attention_4"] and result is not original
    assert patches.prefer_mimo_local_fa3(["unrelated/kernel"]) is None
    source.return_value = None
    assert patches.prefer_mimo_local_fa3(original) is None
    source.return_value = False
    assert patches.prefer_mimo_local_fa3(original) is None
    source.reset_mock()
    backend.musa.is_available = lambda: False
    assert patches.prefer_mimo_local_fa3(original) is None
    backend.musa.is_available = lambda: True
    backend.version.cuda = "12.8"
    assert patches.prefer_mimo_local_fa3(original) is None
    source.assert_not_called()


@pytest.mark.parametrize(
    "mate,fa3,accepted",
    [
        ("0.2.3", "0.2.3", True),
        ("0.2.6", "0.2.6+musa", True),
        ("0.2.7", "0.2.7+musa", True),
        ("0.2.2", "0.2.6+musa", False),
        ("0.3.0", "0.2.6+musa", False),
        ("0.2.6", "0.2.2", False),
        ("0.2.6", "0.3.0", False),
    ],
)
def test_mimo_provider_gate(engine, stub_module, monkeypatch, mate, fa3, accepted):
    versions = {
        "transformers": "5.16.1",
        "torch": "2.7.1",
        "torch-musa": "2.7.1",
        "mate": mate,
        "flash-attn-3": fa3,
    }
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    spec = next(
        p
        for p in patches.PATCHES
        if p.id == "transformers.mimo-v2-flash.local-fa3-compatibility"
    )
    width_spec = next(p for p in patches.PATCHES if p.id == ID)
    assert spec.version_gates[:3] == width_spec.version_gates
    original, replacement = ["flash_attention_4"], [
        "flash_attention_3",
        "flash_attention_4",
    ]
    target = stub_module("mimo_policy_gate", policy=original)
    factory = Mock(return_value=replacement)
    engine.register([replace(spec, target="mimo_policy_gate:policy", replace=factory)])
    engine.install()
    record = engine.report()["patches"][0]
    if accepted:
        factory.assert_called_once_with(original)
        assert target.policy is replacement and record["status"] == "applied"
    else:
        factory.assert_not_called()
        assert target.policy is original and record["status"] == "skipped"
        assert "does not match" in record["detail"]


def test_paged_cache_argument_is_forwarded_only_when_declared():
    """5.19.0 declares ``cache``; earlier lines must not receive it."""

    def current(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=0.0,
        scaling=None,
        sliding_window=None,
        softcap=None,
        is_causal=None,
        s_aux=None,
        cache=None,
        **kwargs,
    ):
        return ("current", cache, kwargs)

    def legacy(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=0.0,
        scaling=None,
        sliding_window=None,
        softcap=None,
        is_causal=None,
        s_aux=None,
        **kwargs,
    ):
        return ("legacy", kwargs)

    module = object()
    cache = object()
    q = torch.randn(1, 2, 3, 4)
    v = torch.randn(1, 2, 3, 8)
    kind, forwarded, kwargs = patches.replace_wide_value_head(current)(
        module, q, q, v, None, cache=cache, marker="kept"
    )
    assert kind == "current" and forwarded is cache and kwargs == {"marker": "kept"}
    kind, kwargs = patches.replace_wide_value_head(legacy)(
        module, q, q, v, None, marker="kept"
    )
    assert kind == "legacy" and kwargs == {"marker": "kept"}
