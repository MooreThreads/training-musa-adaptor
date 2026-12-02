"""Provider and format selection stays ahead of execution; no error retry."""

import functools
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.transformers import fp8_block as patch


@pytest.fixture
def routing(monkeypatch):
    marker = object()
    calls = []

    def original(
        input,
        weight,
        weight_scale_inv,
        block_size=None,
        bias=None,
        activation_scale=None,
        output_dtype=None,
    ):
        calls.append(
            (
                input,
                weight,
                weight_scale_inv,
                block_size,
                bias,
                activation_scale,
                output_dtype,
            )
        )
        return marker

    def load_finegrained_fp8_kernel():
        return None

    # A synthetic native-loader contract; custom-loader rejection is separate.
    load_finegrained_fp8_kernel.__module__ = "transformers.integrations.finegrained_fp8"
    monkeypatch.setitem(
        original.__globals__, "load_finegrained_fp8_kernel", load_finegrained_fp8_kernel
    )
    monkeypatch.setitem(original.__globals__, "_FINEGRAINED_FP8", None)
    return patch.replace_linear(original), original.__globals__, marker, calls


def test_cpu_and_unknown_factory_preserve_original(routing):
    wrapped, _, marker, calls = routing
    x = torch.ones(2, 256)
    w = torch.zeros(256, 256).to(torch.float8_e4m3fn)
    s = torch.ones(2, 2)
    assert wrapped(x, w, s, [128, 128]) is marker
    assert calls[0][:3] == (x, w, s)
    assert patch.replace_linear(Mock()) is None


@pytest.mark.parametrize(
    "package,value,applied",
    [
        ("transformers", "5.20.0", False),
        ("kernels", "0.15.9", False),
        ("kernels", "0.20.0", False),
        # In-window kernels lines apply; the gate is ">=0.16,<0.20".
        ("kernels", "0.17.0", True),
        ("kernels", "0.19.1", True),
    ],
)
def test_version_boundaries(engine, stub_module, monkeypatch, package, value, applied):
    from dataclasses import replace

    from training_musa_adaptor._engine import compat as _compat

    versions = {
        "transformers": "5.16.1",
        "torch": "2.7.1",
        "torch-musa": "2.7.1",
        "kernels": "0.16.2",
    }
    versions[package] = value
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    original = object()
    target = stub_module("fp8_gate_target", linear=original)
    replacement = object()
    factory = Mock(return_value=replacement)
    engine.register(
        [replace(patch.PATCHES[0], target="fp8_gate_target:linear", replace=factory)]
    )
    engine.install()
    r = engine.report()["patches"][0]
    if applied:
        assert r["status"] == "applied"
        assert target.linear is replacement
        factory.assert_called_once_with(original)
    else:
        assert r["status"] == "skipped" and "does not match" in r["detail"]
        assert target.linear is original
        factory.assert_not_called()


@pytest.mark.skip(
    reason="FP8 hardware validation is temporarily unsupported; see docs/testing.md#fp8-硬件测试"
)
@pytest.mark.musa
def test_real_fp8_block_contracts():
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("fp8_block_smoke.py"))],
        env=integration_env(),
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode == 77:
        pytest.skip("no MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"graph_replay_exact": true' in result.stdout


@pytest.mark.skip(
    reason="FP8 hardware validation is temporarily unsupported; see docs/testing.md#fp8-硬件测试"
)
@pytest.mark.musa
def test_real_static_fp8_contracts():
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("fp8_static_smoke.py"))],
        env=integration_env(),
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode == 77:
        pytest.skip("no MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"guard_cases": 7' in result.stdout


@pytest.mark.skip(
    reason="FP8 hardware validation is temporarily unsupported; see docs/testing.md#fp8-硬件测试"
)
@pytest.mark.musa
def test_real_tensor_scale_fp8_contracts():
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("fp8_tensor_smoke.py"))],
        env=integration_env(),
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode == 77:
        pytest.skip("no MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"guard_cases": 7' in result.stdout


@pytest.mark.parametrize(
    "factory",
    [patch.replace_linear, patch.replace_static_linear, patch.replace_tensor_linear],
)
@pytest.mark.parametrize("wrapped", [False, True])
def test_preexisting_custom_loader_refuses_factory(monkeypatch, factory, wrapped):
    def original(
        input,
        weight,
        weight_scale_inv,
        block_size=None,
        bias=None,
        activation_scale=None,
        output_dtype=None,
    ):
        return None

    def custom_provider():
        raise AssertionError("factory must not probe a provider")

    if wrapped:

        def native_loader():
            return None

        native_loader.__module__ = "transformers.integrations.finegrained_fp8"
        native_loader.__name__ = "load_finegrained_fp8_kernel"
        custom_provider = functools.wraps(native_loader)(custom_provider)

    monkeypatch.setitem(
        original.__globals__, "load_finegrained_fp8_kernel", custom_provider
    )
    monkeypatch.setitem(original.__globals__, "_FINEGRAINED_FP8", None)
    assert factory(original) is None


def test_current_line_declaration_and_delegation(monkeypatch):
    """5.17.0 dropped ``output_dtype``; the wrapper must match that declaration.

    The delegate call must not carry the removed argument, and the captured
    rejection behavior (no seventh positional argument) has to survive.
    """
    calls = []

    def original(
        input,
        weight,
        weight_scale_inv,
        block_size=None,
        bias=None,
        activation_scale=None,
    ):
        calls.append(
            (input, weight, weight_scale_inv, block_size, bias, activation_scale)
        )
        return "delegated"

    def load_finegrained_fp8_kernel():
        return None

    load_finegrained_fp8_kernel.__module__ = "transformers.integrations.finegrained_fp8"
    monkeypatch.setitem(
        original.__globals__, "load_finegrained_fp8_kernel", load_finegrained_fp8_kernel
    )
    monkeypatch.setitem(original.__globals__, "_FINEGRAINED_FP8", None)
    wrapped = patch.replace_linear(original)
    import inspect

    assert list(inspect.signature(wrapped, follow_wrapped=False).parameters) == [
        "input",
        "weight",
        "weight_scale_inv",
        "block_size",
        "bias",
        "activation_scale",
    ]
    x = torch.ones(2, 256)
    w = torch.zeros(256, 256).to(torch.float8_e4m3fn)
    s = torch.ones(2, 2)
    assert wrapped(x, w, s, [128, 128]) == "delegated"
    assert calls[0][3:] == ([128, 128], None, None)
    with pytest.raises(TypeError):
        wrapped(x, w, s, [128, 128], None, None, torch.float32)


def test_legacy_line_keeps_declared_output_dtype(monkeypatch, routing):
    """5.16.x declared ``output_dtype``; the delegate call still forwards it."""
    wrapped, _, marker, calls = routing
    import inspect

    assert "output_dtype" in inspect.signature(wrapped, follow_wrapped=False).parameters
    x = torch.ones(2, 256)
    w = torch.zeros(256, 256).to(torch.float8_e4m3fn)
    s = torch.ones(2, 2)
    assert wrapped(x, w, s, [128, 128], None, None, torch.float32) is marker
    assert calls[0][6] is torch.float32


@pytest.mark.skip(
    reason="FP8 hardware validation is temporarily unsupported; see docs/testing.md#fp8-硬件测试"
)
@pytest.mark.musa
def test_real_preinstalled_provider_ownership(tmp_path):
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env, write_patch_config

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("fp8_loader_ownership_smoke.py")),
        ],
        env=integration_env(
            {
                "TRAINING_MUSA_ADAPTOR_AUTOLOAD": "0",
                "TRAINING_MUSA_ADAPTOR_CONFIG": write_patch_config(
                    tmp_path,
                    only=[
                        f"transformers.fp8.{name}-musa"
                        for name in ("dynamic-block", "static-block", "tensor-scale")
                    ],
                ),
            }
        ),
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode == 77:
        pytest.skip("no MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"provider_gradient_preserved": true' in result.stdout


@pytest.mark.parametrize("layout", ["all", "transpose", "slice", "scalar", "empty"])
def test_ue8m0_block_scale_decode_bits(layout):
    raw = torch.arange(256, dtype=torch.int16).to(torch.uint8)
    payload = {
        "all": raw,
        "transpose": raw.reshape(16, 16).t(),
        "slice": raw[::2],
        "scalar": raw[0],
        "empty": raw[:0],
    }[layout]
    source = payload.view(torch.float8_e8m0fnu)
    actual = patch._decode_block_scale(torch, source)
    assert torch.equal(actual.view(torch.int32), source.float().view(torch.int32))
    plain = torch.ones(2, 2)
    assert patch._decode_block_scale(torch, plain) is plain


@pytest.mark.skip(
    reason="FP8 hardware validation is temporarily unsupported; see docs/testing.md#fp8-硬件测试"
)
@pytest.mark.musa
def test_real_ue8m0_block_scales(tmp_path):
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env, write_patch_config

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("fp8_ue8m0_smoke.py"))],
        env=integration_env(
            {
                "TRAINING_MUSA_ADAPTOR_CONFIG": write_patch_config(
                    tmp_path,
                    only=[
                        "transformers.fp8.dynamic-block-musa",
                        "transformers.fp8.experts-block-musa",
                    ],
                )
            }
        ),
        capture_output=True,
        text=True,
        timeout=240,
    )
    if result.returncode == 77:
        pytest.skip("no MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"expert_modes": 2' in result.stdout
