"""Perplexity patch delegation, descriptor and activation boundaries."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches import PATCH_SUITES
from training_musa_adaptor.patches.transformers.audio_quantization import (
    PATCHES,
    replace_wav2vec2_perplexity,
)


def test_cpu_contract():
    original = Mock(return_value=object())
    wrapped = replace_wav2vec2_perplexity(original)
    probs = torch.ones(3, 2, 4)
    mask = torch.ones(3, dtype=torch.bool)
    assert wrapped(probs, mask) is original.return_value
    original.assert_called_once_with(probs, mask=mask)
    original.side_effect = ValueError("native failure")
    with pytest.raises(ValueError, match="native failure"):
        wrapped(probs)
    with pytest.raises(TypeError):
        wrapped(probs, invalid=True)
    assert PATCH_SUITES[PATCHES[0].id] == "transformers"


@pytest.mark.parametrize(
    "package,version,accepted",
    [
        ("transformers", "5.16.1", True),
        ("transformers", "5.16.1+vendor", True),
        ("transformers", "5.16.0", False),
        ("transformers", "5.19.0", True),
        ("transformers", "5.20.0", False),
        ("transformers", "5.16.1rc1", False),
        ("torch", "2.7.0", False),
        ("torch", "2.7.2", False),
        ("torch-musa", "2.7.0", False),
        ("torch-musa", "2.7.2", False),
        ("torch-musa", "2.7.1rc1", False),
    ],
)
def test_gate_staticmethod(
    engine, stub_module, monkeypatch, package, version, accepted
):
    versions = {"transformers": "5.16.1", "torch": "2.7.1", "torch-musa": "2.7.1"}
    versions[package] = version
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])

    def original(probs, mask=None):
        return probs, mask

    class Quantizer:
        value = staticmethod(original)

    target = stub_module("perplexity_gate_target", Quantizer=Quantizer)
    replacement = lambda probs, mask=None: (mask, probs)
    factory = Mock(return_value=replacement)
    engine.register(
        [
            replace(
                PATCHES[0],
                target="perplexity_gate_target:Quantizer.value",
                replace=factory,
            )
        ]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if accepted:
        assert record["status"] == "applied"
        factory.assert_called_once_with(original)
        assert target.Quantizer.value(1, 2) == (2, 1)
        assert target.Quantizer().value(1, 2) == (2, 1)
    else:
        factory.assert_not_called()
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.Quantizer.value is original
