"""Loader ownership, external configuration and RNG repair gates."""

import os
import types
from unittest.mock import Mock

import pytest
import torch

from tests.conftest import integration_env
from training_musa_adaptor.patches.torch import ops as torch_ops

KEY = "TORCHADA_DISABLE_OP_OVERRIDE_multinomial"


@pytest.fixture
def loader(monkeypatch):
    monkeypatch.delenv(KEY, raising=False)
    monkeypatch.setattr(
        torch, "musa", types.SimpleNamespace(is_available=lambda: True), raising=False
    )
    calls = []
    behavior = Mock(return_value=object())

    def original(*args, **kwargs):
        calls.append((os.environ.get(KEY), args, kwargs))
        return behavior()

    original = types.FunctionType(
        original.__code__,
        dict(original.__globals__, _cpp_ops_module=None),
        closure=original.__closure__,
    )
    return original, calls, behavior


def test_loader_scope_cleanup_and_error(loader):
    original, calls, behavior = loader
    wrapped = torch_ops.replace_torchada_cpp_multinomial_loader(original)
    assert wrapped(force_reload=True) is behavior.return_value
    assert calls == [("1", (), {"force_reload": True})]
    assert KEY not in os.environ
    behavior.side_effect = RuntimeError("extension failure")
    with pytest.raises(RuntimeError, match="extension failure"):
        wrapped()
    assert len(calls) == 2 and KEY not in os.environ


@pytest.mark.parametrize("value", ["0", "1"])
def test_loader_honors_explicit_configuration(loader, monkeypatch, value):
    original, calls, _ = loader
    wrapped = torch_ops.replace_torchada_cpp_multinomial_loader(original)
    monkeypatch.setenv(KEY, value)
    wrapped()
    assert calls[0][0] == value and os.environ[KEY] == value


def test_loader_retains_external_write(loader):
    original, _, behavior = loader
    behavior.side_effect = lambda: os.environ.__setitem__(KEY, "external")
    torch_ops.replace_torchada_cpp_multinomial_loader(original)()
    assert os.environ[KEY] == "external"
    del os.environ[KEY]


def test_loaded_extension_and_unavailable_device_decline(loader, monkeypatch):
    original, calls, _ = loader
    original.__globals__["_cpp_ops_module"] = object()
    assert torch_ops.replace_torchada_cpp_multinomial_loader(original) is None
    original.__globals__["_cpp_ops_module"] = None
    monkeypatch.setattr(torch.musa, "is_available", lambda: False)
    assert torch_ops.replace_torchada_cpp_multinomial_loader(original) is None
    assert not calls and KEY not in os.environ


@pytest.mark.parametrize(
    "version,allowed",
    [
        ("0.1.84", False),
        ("0.1.85", False),
        ("0.1.86rc1", False),
        ("0.1.86", True),
        ("0.1.86+vendor", True),
        ("0.1.87", True),
        ("0.1.97", True),
        ("0.1.103", True),
        ("0.1.104", False),
        ("0.1.105", True),
        ("0.1.106", True),
        ("0.2.0rc1", False),
        ("0.2.0", False),
    ],
)
def test_loader_version_gate(engine, stub_module, monkeypatch, version, allowed):
    from dataclasses import replace

    from training_musa_adaptor._engine import compat as _compat

    versions = {"torch": "2.7.1", "torch-musa": "2.7.1", "torchada": version}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    target = stub_module("sampling_loader_target", value=object())
    old = target.value
    new = object()
    factory = Mock(return_value=new)
    spec = next(
        p
        for p in torch_ops.PATCHES
        if p.id == "torchada.multinomial.preserve-native-rng"
    )
    engine.register(
        [replace(spec, target="sampling_loader_target:value", replace=factory)]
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


def test_double_api_delegation_and_declared_pins():
    original = Mock(return_value=object())
    value = torch.ones(7, dtype=torch.float64)
    wrapped = torch_ops.replace_double_multinomial(original)
    assert wrapped(value, 3, replacement=True) is original.return_value
    original.assert_called_once_with(value, 3, replacement=True)
    for item in torch_ops.PATCHES:
        if item.id in {
            "torch.ops.multinomial.double-selection",
            "torch.ops.multinomial.double-tensor-selection",
        }:
            # muDNN 2.13 (v3500) still rejects
            # DOUBLE for the multinomial TopK/InclusiveScan selection path,
            # and the patched CPU repair route is device-verified on
            # 2.13.0.post1, so the gates admit 2.10-2.13 (2.14 unverified).
            assert item.version_gates == ("torch_musa >=2.7.1,<2.14",)


@pytest.mark.musa
@pytest.mark.parametrize(
    "script_name,marker",
    [
        ("torchada_sampling_smoke.py", "SAMPLING:"),
        ("double_sampling_smoke.py", "DOUBLE:"),
    ],
)
def test_sampling_device_contract(script_name, marker):
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    from training_musa_adaptor._engine.compat import check_version_gate

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    if script_name == "torchada_sampling_smoke.py":
        # From torch_musa 2.11.0.post2 on, torchada._cpp_ops.load_cpp_ops itself
        # sets TORCHADA_DISABLE_OP_OVERRIDE_multinomial="1" and our loader
        # wrapper is gated out (<2.10.0).
        spec = next(
            p
            for p in torch_ops.PATCHES
            if p.id == "torchada.multinomial.preserve-native-rng"
        )
        for gate in spec.version_gates:
            blocked, reason = check_version_gate(gate)
            if blocked:
                pytest.skip(reason)
    script = Path(__file__).with_name(script_name)
    env = integration_env()
    env.pop(KEY, None)
    result = subprocess.run(
        [sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    if result.returncode == 77:
        pytest.skip("no visible MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert marker in result.stdout
