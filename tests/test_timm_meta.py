"""Scalar planning stays scoped to EVA without moving meta parameters."""

import functools
from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.transformers import timm_meta as patch


@pytest.mark.parametrize("wrapped_factory", [False, True])
def test_only_direct_meta_scalar_plan_moves_to_cpu(monkeypatch, wrapped_factory):
    if wrapped_factory:
        native = torch.linspace

        @functools.wraps(native)
        def transparent_factory(*args, **kwargs):
            return native(*args, **kwargs)

        monkeypatch.setattr(torch, "linspace", transparent_factory)
    result = {}

    def custom_layer():
        return torch.linspace(0, 0.3, 3)

    def constructor(*args, norm_layer=None):
        result["schedule"] = torch.linspace(0, 0.3, 3)
        result["parameter"] = torch.empty(3)
        result["custom"] = custom_layer()

    wrapped = patch.replace_eva_drop_path_plan(constructor)
    with torch.device("meta"):
        wrapped(object())
        assert torch.empty(1).device.type == "meta"
    assert result["schedule"].device.type == "cpu"
    torch.testing.assert_close(
        result["schedule"], torch.linspace(0, 0.3, 3), rtol=0, atol=0
    )
    assert result["parameter"].device.type == result["custom"].device.type == "meta"
    wrapped(object())
    assert all(t.device.type == "cpu" for t in result.values())


def test_native_factory_error_and_mode_cleanup():
    def constructor(*args, norm_layer=None):
        torch.linspace(0, 1, -1)

    with torch.device("meta"):
        with pytest.raises(RuntimeError, match="steps"):
            patch.replace_eva_drop_path_plan(constructor)(object())
        assert torch.linspace(0, 1, 2).device.type == "meta"


@pytest.mark.parametrize(
    "index,package,version,allowed",
    [
        # timm.eva.drop-path.cpu-plan: timm >=1.0.16,<1.0.17
        # (the 39-parameter pass-through matches only 1.0.16)
        (0, "timm", "1.0.15", False),
        (0, "timm", "1.0.16", True),
        (0, "timm", "1.0.17", False),
        # transformers.timm.rotary-cat.nonpersistent-init: timm >=1.0.16,<1.0.18
        # (1.0.17 keeps the constructor formula; 1.0.18 adds
        # _get_pos_embed_values, so the patch is no longer applicable)
        (1, "timm", "1.0.15", False),
        (1, "timm", "1.0.16", True),
        (1, "timm", "1.0.17", True),
        (1, "timm", "1.0.18", False),
    ],
)
def test_version_gates(
    engine, stub_module, monkeypatch, index, package, version, allowed
):
    from training_musa_adaptor._engine import compat

    versions = {"timm": "1.0.16", "torch-musa": "2.9.0.post1", "transformers": "5.16.1"}
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    before, after = object(), object()
    target = stub_module("eva_meta_gate", initialize=before)
    factory = Mock(return_value=after)
    engine.register(
        [
            replace(
                patch.PATCHES[index], target="eva_meta_gate:initialize", replace=factory
            )
        ]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.initialize is after
        factory.assert_called_once_with(before)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.initialize is before
        factory.assert_not_called()


@pytest.mark.parametrize(
    "version,allowed",
    [("5.16.0", False), ("5.16.1", True), ("5.19.0", True), ("5.20.0", False)],
)
def test_rotary_hf_gate(engine, stub_module, monkeypatch, version, allowed):
    test_version_gates(
        engine, stub_module, monkeypatch, 1, "transformers", version, allowed
    )
