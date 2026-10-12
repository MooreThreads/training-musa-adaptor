"""Native overloads and unsupported paths must retain their original calls."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from training_musa_adaptor.patches.torch import ue8m0 as patch


@pytest.fixture
def runtime(stub_module):
    class Tensor:
        device = SimpleNamespace(type="musa")
        layout = "strided"
        is_nested = False
        requires_grad = False
        dtype = "fp32"

    return stub_module(
        "torch",
        Tensor=Tensor,
        nn=SimpleNamespace(Parameter=type("Parameter", (Tensor,), {})),
        float8_e8m0fnu=object(),
        float32="fp32",
        strided="strided",
        preserve_format=object(),
        memory_format=object,
        musa=SimpleNamespace(is_current_stream_capturing=lambda: True),
        _C=SimpleNamespace(_overlaps=lambda a, b: True),
    )


@pytest.mark.parametrize(
    "case",
    [
        "device",
        "other",
        "async",
        "duplicate",
        "grad",
        "cpu",
        "subclass",
        "unknown",
        "memory_format",
    ],
)
@pytest.mark.parametrize("decode", [False, True])
def test_to_delegates_without_cpu_transfer(runtime, case, decode):
    x = runtime.Tensor()
    dtype = runtime.float32 if decode else runtime.float8_e8m0fnu
    if decode:
        x.dtype = runtime.float8_e8m0fnu
    factory = patch.replace_to_fp32 if decode else patch.replace_to
    args, kwargs = (dtype,), {}
    if case == "device":
        args = ("musa", dtype)
    if case == "other":
        args = (runtime.Tensor(),)
    if case == "async":
        kwargs = {"non_blocking": True}
    if case == "duplicate":
        kwargs = {"dtype": dtype}
    if case == "grad":
        x.requires_grad = True
    if case == "cpu":
        x.device = SimpleNamespace(type="cpu")
    if case == "subclass":
        x = type("Subclass", (runtime.Tensor,), {})()
        if decode:
            x.dtype = runtime.float8_e8m0fnu
    if case == "memory_format":
        kwargs = {"memory_format": "invalid"}
    if case == "unknown":
        kwargs = {"unexpected": 1}
    original = Mock(return_value=object())
    assert factory(original)(x, *args, **kwargs) is original.return_value
    original.assert_called_once_with(x, *args, **kwargs)


@pytest.mark.parametrize("decode", [False, True])
def test_capture_rejected_before_conversion(runtime, decode):
    original = Mock()
    x = runtime.Tensor()
    dtype = runtime.float8_e8m0fnu
    factory = patch.replace_to
    if decode:
        x.dtype = dtype
        dtype = runtime.float32
        factory = patch.replace_to_fp32
    with pytest.raises(RuntimeError, match="requires eager"):
        factory(original)(x, dtype)
    original.assert_not_called()


def test_copy_alias_and_float_keyword_contract(runtime):
    original = Mock(return_value=object())
    src = runtime.Tensor()
    src.dtype = runtime.float8_e8m0fnu
    dest = runtime.Tensor()
    assert patch.replace_copy(original)(dest, src) is original.return_value
    original.assert_called_once_with(dest, src, non_blocking=False)
    original.reset_mock()
    with pytest.raises(TypeError):
        patch.replace_float(original)(dest, runtime.preserve_format)
    original.assert_not_called()


@pytest.mark.musa
def test_real_dtype_decode_only():
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("ue8m0_decode_smoke.py"))],
        env=integration_env(
            {"TRAINING_MUSA_ADAPTOR_ONLY": "torch.ops.ue8m0.to-fp32-conversion"}
        ),
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode == 77:
        pytest.skip("no MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"all_codes": 256' in result.stdout


@pytest.mark.parametrize(
    "package,version",
    [
        ("torch", "2.7.0"),
        ("torch", "2.8.0"),
        ("torch-musa", "2.7.0"),
        ("torch-musa", "2.8.0"),
    ],
)
def test_decode_version_rejection(engine, stub_module, monkeypatch, package, version):
    from dataclasses import replace

    from training_musa_adaptor._engine import compat

    versions = {"torch": "2.7.1", "torch-musa": "2.7.1"}
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", lambda name: versions[name])
    target = stub_module("ue8_decode_gate", to=object())
    before, factory = target.to, Mock()
    spec = next(
        p for p in patch.PATCHES if p.id == "torch.ops.ue8m0.to-fp32-conversion"
    )
    engine.register([replace(spec, target="ue8_decode_gate:to", replace=factory)])
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "skipped" and "does not match" in record["detail"]
    assert target.to is before
    factory.assert_not_called()


def test_decode_transfer_error_is_not_retried(runtime, monkeypatch):
    monkeypatch.setattr(runtime.musa, "is_current_stream_capturing", lambda: False)
    runtime.uint8 = object()
    payload = object()
    runtime.Tensor.view = Mock(return_value=payload)
    source = runtime.Tensor()
    source.dtype = runtime.float8_e8m0fnu
    failure = RuntimeError("transport error")
    original = Mock(side_effect=failure)
    with pytest.raises(RuntimeError) as caught:
        patch.replace_to_fp32(original)(source, runtime.float32)
    assert caught.value is failure
    original.assert_called_once_with(payload, device="cpu")
