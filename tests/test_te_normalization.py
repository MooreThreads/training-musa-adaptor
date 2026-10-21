"""Native-call preservation and exact vendor-build gates for RMSNorm."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches import te_normalization as patch


def test_forward_cpu_and_nonzero_centered_calls_preserve_original():
    original = Mock(return_value=object())
    fixed = patch.replace_rmsnorm_forward(original)
    x, weight = torch.randn(2, 4), torch.zeros(4)
    args = (x, weight, 1e-6, None, None, object(), 0, True)
    assert fixed(*args) is original.return_value
    original.assert_called_once_with(*args)
    original.reset_mock()
    args = (*args[:-1], False)
    assert fixed(*args) is original.return_value
    original.assert_called_once_with(*args)
    with pytest.raises(TypeError):
        fixed(*args, unknown=True)


def test_backward_preserves_positional_only_native_contract_and_errors():
    original = Mock(side_effect=RuntimeError("native failure"))
    fixed = patch.replace_rmsnorm_backward(original)
    x, weight = torch.randn(2, 4), torch.zeros(4)
    args = (x, x, torch.ones(2), weight, 0, True)
    with pytest.raises(RuntimeError, match="native failure"):
        fixed(*args)
    original.assert_called_once_with(*args)
    with pytest.raises(TypeError):
        fixed(
            dz=x,
            x=x,
            rsigma=args[2],
            gamma=weight,
            sm_margin=0,
            zero_centered_gamma=True,
        )


@pytest.mark.parametrize(
    "version,allowed",
    [
        ("2.0.0", False),
        ("2.13.0", False),
        ("2.13.0+213a232e", True),
        ("2.13.0+other", False),
        ("2.14.0", False),
    ],
)
def test_vendor_build_gate_and_original_restoration(
    engine, stub_module, monkeypatch, version, allowed
):
    from training_musa_adaptor._engine import compat

    versions = {
        "transformer-engine": version,
        "torch": "2.9.0.post1",
        "torch-musa": "2.9.0.post1",
    }
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    old = object()
    module = stub_module("te_norm_gate", forward=old)
    factory = Mock(return_value=object())
    engine.register(
        [replace(patch.PATCHES[0], target="te_norm_gate:forward", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == ("applied" if allowed else "skipped")
    if allowed:
        factory.assert_called_once_with(old)
    else:
        assert "does not match" in record["detail"]
        factory.assert_not_called()
        assert module.forward is old
    engine.uninstall()
    assert module.forward is old


def test_both_real_python_consumers_are_registered_independently():
    assert {p.target for p in patch.PATCHES} == {
        f"{module}:rmsnorm_{direction}"
        for module in (
            "transformer_engine.pytorch.cpp_extensions",
            "transformer_engine.pytorch.ops.basic.rmsnorm",
        )
        for direction in ("fwd", "bwd")
    }
