"""Offloaded Timm reports its actual execution destination, never materializes weights."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.conftest import integration_env
from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches.transformers import model_loading as patch


@pytest.fixture
def hook_type(monkeypatch, stub_module):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    stub_module("accelerate", __path__=[])

    class AlignDevicesHook:
        def __init__(self, execution_device):
            self.execution_device = execution_device

    stub_module("accelerate.hooks", AlignDevicesHook=AlignDevicesHook)
    monkeypatch.setattr(
        torch, "device", lambda *args: SimpleNamespace(type="musa", args=args)
    )
    return AlignDevicesHook


@pytest.mark.parametrize(
    "physical,execution,expected",
    [
        ("meta", 0, "musa"),
        ("meta", "musa:2", "musa"),
        ("meta", SimpleNamespace(type="musa", index=1), "musa"),
        ("meta", "cpu", "meta"),
        ("meta", None, "meta"),
        ("meta", -1, "meta"),
        ("cpu", 0, "cpu"),
        ("musa", 1, "musa"),
    ],
)
def test_device_only_changes_hooked_meta(hook_type, physical, execution, expected):
    original_result = SimpleNamespace(type=physical)
    setter, deleter = Mock(), Mock()
    original = property(lambda self: original_result, setter, deleter, "original doc")
    result = patch.replace_timm_offload_device(original)
    owner = SimpleNamespace(_hf_hook=hook_type(execution))
    assert result.fget(owner).type == expected
    assert (
        result.fset is setter
        and result.fdel is deleter
        and result.__doc__ == original.__doc__
    )
    if physical != "meta" or expected == "meta":
        assert result.fget(owner) is original_result
    owner._hf_hook = SimpleNamespace(execution_device=0)
    assert result.fget(owner) is original_result
    del owner._hf_hook
    assert result.fget(owner) is original_result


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
        ("accelerate", "1.11.0", False),
        ("accelerate", "1.13.0", True),
        ("accelerate", "1.14.0", True),
        ("accelerate", "1.15.0", True),
        ("accelerate", "1.16.0", False),
        ("torch-musa", "2.7.2", True),
        ("torch-musa", "2.8.0", False),
        ("torch-musa", "2.9.0.post1", True),
        ("torch-musa", "2.9.1", False),
        ("torch-musa", "2.10.0", False),
    ],
)
def test_gate_and_inherited_property_restore(
    engine, stub_module, monkeypatch, hook_type, package, version, allowed
):
    versions = {"transformers": "5.16.1", "accelerate": "1.12.0", "torch-musa": "2.7.1"}
    versions[package] = version
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])

    class Base:
        device = property(lambda self: SimpleNamespace(type="meta"))

    class Owner(Base):
        _hf_hook = hook_type(0)

    stub_module("timm_device_gate", Owner=Owner)
    spec = next(
        p
        for p in patch.PATCHES
        if p.id == "transformers.timm-wrapper.offload-execution-device"
    )
    factory = Mock(wraps=spec.replace)
    engine.register(
        [replace(spec, target="timm_device_gate:Owner.device", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and Owner().device.type == "musa"
        factory.assert_called_once_with(Base.device)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert Owner.device is Base.device
        factory.assert_not_called()
    engine.uninstall()
    assert "device" not in Owner.__dict__ and Owner.device is Base.device


def test_factory_declines_and_original_getter_error_survives(monkeypatch, hook_type):
    assert patch.replace_timm_offload_device(object()) is None
    error = RuntimeError("original getter failed")

    def getter(owner):
        raise error

    result = patch.replace_timm_offload_device(property(getter))
    with pytest.raises(RuntimeError) as caught:
        result.fget(SimpleNamespace(_hf_hook=hook_type(0)))
    assert caught.value is error
    monkeypatch.setattr(torch.musa, "is_available", lambda: False)
    assert patch.replace_timm_offload_device(property(getter)) is None


@pytest.mark.musa
def test_real_timm_dispatch_lifecycle():
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    if (
        importlib.util.find_spec("torch_musa") is None
        or importlib.util.find_spec("timm") is None
    ):
        pytest.skip("MUSA/timm unavailable")
    script = Path(__file__).with_name("timm_offload_smoke.py")
    env = integration_env()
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
