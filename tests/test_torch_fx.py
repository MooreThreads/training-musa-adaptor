"""FX must reserve native device literals without stealing custom builtin entries."""

import types
from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor import _compat
from training_musa_adaptor.patches import torch_fx as patch


def test_only_owned_stale_native_device_is_reclassified(monkeypatch):
    native = type(torch.device("cpu"))
    registry = {"device": types.SimpleNamespace(obj=native)}

    def original(obj):
        return True

    original = types.FunctionType(
        original.__code__, dict(original.__globals__, _custom_builtins=registry)
    )
    wrapped = patch.replace_fx_device_classification(original)

    class Meta(type):
        def __call__(cls, *args, **kwargs):
            return native(*args, **kwargs)

    class Proxy(metaclass=Meta):
        pass

    monkeypatch.setattr(torch, "device", Proxy)
    assert wrapped(native) is False
    assert wrapped(object()) is True
    registry["device"] = types.SimpleNamespace(obj=object())
    assert wrapped(native) is True
    registry["device"] = types.SimpleNamespace(obj=native)
    monkeypatch.setattr(torch, "device", native)
    assert wrapped(native) is True


@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("torch", "2.6.0", False),
        ("torch", "2.7.1rc1", False),
        ("torch", "2.7.1", True),
        ("torch", "2.7.1+vendor", True),
        ("torch", "2.8.0", False),
        ("torch-musa", "2.7.0", False),
        ("torch-musa", "2.7.2", False),
    ],
)
def test_fx_gate(engine, stub_module, monkeypatch, package, version, allowed):
    versions = {"torch": "2.7.1", "torch-musa": "2.7.1"}
    versions[package] = version
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    target = stub_module("fx_gate", classify=object())
    old, new = target.classify, object()
    factory = Mock(return_value=new)
    engine.register(
        [replace(patch.PATCHES[0], target="fx_gate:classify", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.classify is new
        factory.assert_called_once_with(old)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.classify is old
        factory.assert_not_called()


@pytest.mark.musa
def test_real_fx_device_globals_and_pickle():
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = Path(__file__).with_name("fx_device_smoke.py")
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="1")
    env["PYTHONPATH"] = (
        str(script.parents[1] / "src") + os.pathsep + env.get("PYTHONPATH", "")
    )
    result = subprocess.run(
        [sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode == 77:
        pytest.skip("no visible MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"status": "passed"' in result.stdout
