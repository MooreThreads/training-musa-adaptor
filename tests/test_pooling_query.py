"""Pooling layout scope, native errors and independent version gates."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.transformers import pooling_query as patch


@pytest.mark.parametrize(
    "factory", [patch.replace_timm_pool_query, patch.replace_videoprism_pool_query]
)
def test_cpu_layout_and_projection_hooks_preserved(factory):
    query = torch.nn.Parameter(torch.randn(1, 1, 8))
    model = SimpleNamespace(latent=query, pooling_attention_query=query)
    seen = []
    projection = torch.nn.Linear(8, 4)
    projection.register_forward_pre_hook(lambda m, a: seen.append(a[0].stride()))

    def forward(self, x, mask=None, **kwargs):
        return projection(self.latent.expand(x.shape[0], -1, -1))

    value = torch.randn(3, 2, 8)
    actual = factory(forward)(model, value)
    expected = forward(model, value)
    torch.testing.assert_close(actual, expected)
    assert seen == [(0, 8, 1), (0, 8, 1)]
    with pytest.raises(TypeError):
        factory(forward)(model, value, None, None)


@pytest.mark.parametrize(
    "index,package,version,allowed",
    [
        # Independent gates: each patch constrains only its framework
        # package (timm / transformers); no vendor-stack clause remains.
        (0, "transformers", "5.16.0", False),
        (0, "transformers", "5.16.1", True),
        (0, "transformers", "5.19.0", True),
        (0, "transformers", "5.20.0", False),
        # timm.attention-pool.query.contiguous: timm >=1.0.16,<1.0.32
        # (forward contract unchanged through 1.0.31; the upper bound is a
        # conservative audited boundary, not a proven incompatibility)
        (1, "timm", "1.0.15", False),
        (1, "timm", "1.0.16", True),
        (1, "timm", "1.0.17", True),
        (1, "timm", "1.0.31", True),
        (1, "timm", "1.0.32", False),
    ],
)
def test_gates(engine, stub_module, monkeypatch, index, package, version, allowed):
    from training_musa_adaptor._engine import compat

    versions = {"transformers": "5.16.1", "timm": "1.0.16", "torch-musa": "2.9.0.post1"}
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    before, after = object(), object()
    target = stub_module("pooling_gate", forward=before)
    factory = Mock(return_value=after)
    engine.register(
        [replace(patch.PATCHES[index], target="pooling_gate:forward", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.forward is after
        factory.assert_called_once_with(before)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.forward is before
        factory.assert_not_called()
