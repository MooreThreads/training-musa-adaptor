"""Diffusion resize gate and CPU delegation."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches.transformers import resize_embeddings as patch


@pytest.mark.parametrize(
    "patch_id",
    [
        "transformers.diffusion-gemma.zero3.resize-tied-embeddings",
    ],
)
@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("transformers", "5.16.0", False),
        ("transformers", "5.16.1rc1", False),
        ("transformers", "5.16.1", True),
        ("transformers", "5.16.1+vendor", True),
        ("transformers", "5.17.0", True),
        ("transformers", "5.19.0", True),
        ("transformers", "5.20.0", False),
        ("deepspeed", "0.19.3", True),
        ("deepspeed", "0.19.3+3791c4da", True),
        ("deepspeed", "0.19.2", False),
        ("deepspeed", "0.20.0", False),
        ("torch-musa", "2.7.0", False),
        ("torch-musa", "2.7.2", True),
        ("torch-musa", "2.8.0", False),
        ("torch-musa", "2.9.0.post1", True),
        ("torch-musa", "2.9.1", False),
    ],
)
def test_gate(engine, stub_module, monkeypatch, package, version, allowed, patch_id):
    versions = {"transformers": "5.16.1", "torch-musa": "2.7.1", "deepspeed": "0.19.7"}
    versions[package] = version
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    target = stub_module("diffusion_resize_gate", value=object())
    old, new = target.value, object()
    factory = Mock(return_value=new)
    spec = next(p for p in patch.PATCHES if p.id == patch_id)
    engine.register(
        [replace(spec, target="diffusion_resize_gate:value", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.value is new
        factory.assert_called_once_with(old)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.value is old
        factory.assert_not_called()


def test_cpu_model_delegates_original_arguments():
    import torch
    from transformers.models.diffusion_gemma.modeling_diffusion_gemma import (
        DiffusionGemmaModel,
    )

    model = DiffusionGemmaModel.__new__(DiffusionGemmaModel)
    torch.nn.Module.__init__(model)
    embedding = torch.nn.Embedding(3, 2)
    original = Mock(return_value=embedding)
    wrapped = patch.replace_diffusion_tied_embeddings(original)
    assert wrapped(model, embedding, 7, 8, False) is embedding
    original.assert_called_once_with(model, embedding, 7, 8, False)
    assert embedding.weight.shape == (3, 2)
