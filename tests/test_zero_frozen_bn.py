"""Frozen BN conversion owns only the affine parameters it reads."""

from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches.transformers import zero_init as patch


@pytest.mark.parametrize(
    "model,suffix",
    [
        (model, suffix)
        for model in (
            "d-fine",
            "deformable-detr",
            "pp-doclayout-v3",
            "rt-detr",
            "rt-detr-v2",
        )
        for suffix in ("frozen-batch-norm", "initialize-detector-children")
    ]
    + [
        (model, "frozen-batch-norm")
        for model in ("detr", "conditional-detr", "dab-detr", "table-transformer")
    ],
)
@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("transformers", "5.16.0", False),
        ("transformers", "5.16.1rc1", False),
        ("transformers", "5.16.1", True),
        ("transformers", "5.16.1+vendor", True),
        ("transformers", "5.19.0", True),
        ("transformers", "5.20.0", False),
        ("deepspeed", "0.19.3", True),
        ("deepspeed", "0.19.3+3791c4da", True),
        ("deepspeed", "0.19.2", False),
        ("deepspeed", "0.20.0", False),
        ("torch-musa", "2.7.0", False),
        ("torch-musa", "2.9.1", False),
    ],
)
def test_gate(
    engine, stub_module, monkeypatch, model, package, version, allowed, suffix
):
    versions = {"transformers": "5.16.1", "deepspeed": "0.19.7", "torch-musa": "2.7.1"}
    versions[package] = version
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    target = stub_module("bn_gate", value=object())
    old, new = target.value, object()
    factory = Mock(return_value=new)
    spec = next(
        p for p in patch.PATCHES if p.id == f"transformers.{model}.zero3.{suffix}"
    )
    engine.register([replace(spec, target="bn_gate:value", replace=factory)])
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.value is new
        factory.assert_called_once_with(old)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.value is old
        factory.assert_not_called()


def test_direct_bn_only_deduplicates_and_respects_outer_owner(stub_module, monkeypatch):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    a, b = torch.nn.BatchNorm2d(3), torch.nn.BatchNorm2d(3)
    b.weight, b.bias = a.weight, a.bias
    a.extra = torch.nn.Parameter(torch.ones(3))
    root = torch.nn.Sequential(a, b, torch.nn.Linear(3, 3))
    for i, p in enumerate(root.parameters()):
        p.ds_id = i
    a.weight._ds_z3_gathered_param_context_depth = 1
    events = []

    @contextmanager
    def gather(parameters, modifier_rank):
        assert len(parameters) == 1 and parameters[0] is a.bias
        assert modifier_rank is None
        events.append("gather")
        try:
            yield
        finally:
            events.append("partition")

    stub_module("deepspeed", zero=SimpleNamespace(GatheredParameters=gather))

    def original(model):
        assert model is root and events == ["gather"]
        assert a.weight._ds_z3_gathered_param_context_depth == 1
        raise ValueError("original conversion error")

    with pytest.raises(ValueError, match="original conversion error"):
        patch.replace_frozen_batch_norm_conversion(original)(root)
    assert events == ["gather", "partition"]
    assert a.weight._ds_z3_gathered_param_context_depth == 1


def test_plain_modules_delegate_and_no_accelerator_refuses(monkeypatch):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    original = Mock(return_value="unchanged")
    model = torch.nn.Sequential(torch.nn.BatchNorm2d(3), torch.nn.Linear(3, 3))
    wrapped = patch.replace_frozen_batch_norm_conversion(original)
    assert wrapped(model) == "unchanged"
    original.assert_called_once_with(model)
    monkeypatch.setattr(torch.musa, "is_available", lambda: False)
    assert patch.replace_frozen_batch_norm_conversion(original) is None
