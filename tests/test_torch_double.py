"""FP64 bridge delegation, gates and real-device acceptance."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor import _compat
from training_musa_adaptor.patches import torch_double


@pytest.mark.parametrize(
    "spec",
    [
        p
        for p in torch_double.PATCHES
        if p.id != "torch.ops.double.torchscript-builtins"
    ],
    ids=lambda p: p.id,
)
def test_cpu_call_preserves_arguments(spec):
    old = Mock(return_value=object())
    value = torch.ones(2, 3, dtype=torch.float64)
    if "where" in spec.id:
        condition = value > 0
        args = (
            (value, condition, value)
            if "tensor" in spec.id
            else (condition, value, value)
        )
        kwargs = {}
    else:
        args, kwargs = (value,), {"dim": 1}
    assert spec.replace(old)(*args, **kwargs) is old.return_value
    old.assert_called_once_with(*args, **kwargs)


@pytest.mark.parametrize("spec", torch_double.PATCHES, ids=lambda p: p.id)
@pytest.mark.parametrize(
    "torch_version,musa_version,allowed",
    [
        ("2.7.1", "2.7.1", True),
        ("2.7.1+vendor", "2.7.1+vendor", True),
        ("2.7.0", "2.7.1", False),
        ("2.7.2", "2.7.1", False),
        ("2.7.1rc1", "2.7.1", False),
        ("2.7.1", "2.7.0", False),
        ("2.7.1", "2.7.2", False),
    ],
)
def test_gates(
    engine, stub_module, monkeypatch, spec, torch_version, musa_version, allowed
):
    versions = {"torch": torch_version, "torch-musa": musa_version}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    old, new = object(), object()
    target = stub_module("double_operator_gate", value=old)
    factory = Mock(return_value=new)
    engine.register(
        [replace(spec, target="double_operator_gate:value", replace=factory)]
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


@pytest.mark.musa
def test_device_values_gradients_and_contracts():
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = Path(__file__).with_name("double_ops_smoke.py")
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
    assert all(
        marker in result.stdout for marker in ("SOFTMAX:", "MEAN/WHERE:", "CAPTURE:")
    )


def test_jit_lookup_owns_only_exact_function_wrappers():
    import functools

    wrapped = torch_double.replace_where(torch.where)
    lookup = torch_double.replace_jit_builtin_lookup(lambda fn: None)
    assert lookup(wrapped) == "aten::where"
    assert lookup(torch_double.replace_tensor_where(torch.Tensor.where)) is None

    @functools.wraps(wrapped)
    def foreign(*args, **kwargs):
        return wrapped(*args, **kwargs)

    assert lookup(foreign) is None
    assert (
        torch_double.replace_jit_builtin_lookup(lambda fn: "third_party::where")(
            wrapped
        )
        == "third_party::where"
    )


@pytest.mark.musa
def test_jit_real_import_and_native_graphs():
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = Path(__file__).with_name("double_ops_jit_smoke.py")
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
    assert "JIT:" in result.stdout
