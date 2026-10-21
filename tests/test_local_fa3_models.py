"""MUSA FA3 model policy: exact provider gates and unchanged explicit choices."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches.transformers import local_flash_attention as patches

IDS = {
    "transformers.granite-swa.local-fa3-compatibility": "GraniteSWAPreTrainedModel",
    "transformers.granitemoe-swa.local-fa3-compatibility": "GraniteMoeSWAPreTrainedModel",
    "transformers.gpt-oss.local-fa3-compatibility": "GptOssPreTrainedModel",
}


@pytest.fixture
def provider(stub_module, monkeypatch):
    torch = stub_module(
        "torch",
        musa=SimpleNamespace(is_available=lambda: True),
        version=SimpleNamespace(cuda=None),
    )
    probe = Mock(return_value=True)
    monkeypatch.setattr(_compat, "module_source_contains", probe)
    return torch, probe


def test_factory_preserves_explicit_choices_and_original(provider):
    original = [
        "kernels-community/vllm-flash-attn3",
        "flash_attention_4",
        "kernels-community/metal-flash-sdpa",
    ]
    result = patches.prefer_local_fa3(original)
    assert result == ["flash_attention_3", *original]
    assert result is not original
    assert original[0] == "kernels-community/vllm-flash-attn3"
    assert result[1:] == original  # all explicitly supported repo/backend names remain
    assert patches.prefer_local_fa3(result) is None
    selected = [p for p in patches.PATCHES if p.id in IDS]
    assert len(selected) == 3
    for spec in selected:
        assert spec.target.endswith(IDS[spec.id] + "._compatible_flash_implementations")
        assert spec.version_gates == selected[0].version_gates


@pytest.mark.parametrize("source_result", [None, False])
def test_unknown_provider_declines(provider, source_result):
    _, probe = provider
    probe.return_value = source_result
    assert patches.prefer_local_fa3(["kernels-community/vllm-flash-attn3"]) is None


def test_non_musa_or_cuda_process_declines(provider):
    torch, probe = provider
    original = ["kernels-community/vllm-flash-attn3"]
    torch.musa.is_available = lambda: False
    assert patches.prefer_local_fa3(original) is None
    torch.musa.is_available = lambda: True
    torch.version.cuda = "12.8"
    assert patches.prefer_local_fa3(original) is None
    probe.assert_not_called()


@pytest.mark.parametrize("original", [None, (), [], ["unrelated/kernel"]])
def test_unknown_model_policy_declines(provider, original):
    assert patches.prefer_local_fa3(original) is None
    provider[1].assert_not_called()


@pytest.mark.parametrize(
    "package,value,accepted",
    [
        ("transformers", "5.16.1", True),
        ("transformers", "5.16.1+vendor", True),
        ("transformers", "5.16.0", False),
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
        ("mate", "0.2.3", True),
        ("mate", "0.2.7", True),
        ("mate", "0.2.2", False),
        ("mate", "0.3.0", False),
        ("flash-attn-3", "0.2.3", True),
        ("flash-attn-3", "0.2.6+cuda", True),
        ("flash-attn-3", "0.2.7+musa", True),
        ("flash-attn-3", "0.2.2", False),
        ("flash-attn-3", "0.3.0", False),
    ],
)
def test_gate(engine, stub_module, monkeypatch, package, value, accepted):
    versions = {
        "transformers": "5.16.1",
        "torch": "2.7.1",
        "torch-musa": "2.7.1",
        "mate": "0.2.6",
        "flash-attn-3": "0.2.6+musa",
    }
    versions[package] = value
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    original = ["kernels-community/vllm-flash-attn3", "flash_attention_4"]
    result = ["flash_attention_3", *original]
    target = stub_module("local_fa3_gate", policy=original)
    factory = Mock(return_value=result)
    spec = next(p for p in patches.PATCHES if p.id in IDS)
    engine.register([replace(spec, target="local_fa3_gate:policy", replace=factory)])
    engine.install()
    record = engine.report()["patches"][0]
    if accepted:
        assert record["status"] == "applied"
        factory.assert_called_once_with(original)
        assert target.policy is result
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        factory.assert_not_called()
        assert target.policy is original
