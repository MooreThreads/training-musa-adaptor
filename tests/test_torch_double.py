"""FP64 bridge delegation, gates and real-device acceptance."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from tests.conftest import integration_env
from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches.torch import double as torch_double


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


def test_ordinary_reductions_keep_fullgraph_contract():
    mean = torch_double.replace_tensor_mean(torch.Tensor.mean)
    softmax = torch_double.replace_softmax(torch.softmax)
    where = torch_double.replace_where(torch.where)

    def forward(value):
        probabilities = softmax(value, dim=-1)
        return mean(where(value > 0, probabilities, 0.0), dim=-1)

    value = torch.arange(12, dtype=torch.float32).reshape(3, 4) - 5
    compiled = torch.compile(forward, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(value), forward(value))


@pytest.mark.parametrize("spec", torch_double.PATCHES, ids=lambda p: p.id)
@pytest.mark.parametrize(
    "torch_version,musa_version,allowed",
    [
        # The bare-torch clause is not declared; the vendor window is carried
        # by torch_musa alone, so only the musa axis distinguishes rows. The
        # window extends to <2.14: muDNN v3500 still rejects the FP64 routes
        # this family bridges (12/14 device-probe failures on 2.13.0.post1);
        # 2.14 itself stays the unverified boundary, and a same-base
        # prerelease of it stays out.
        ("2.7.1", "2.7.1", True),
        ("2.7.1+vendor", "2.7.1+vendor", True),
        ("2.7.1", "2.7.0", False),
        ("2.7.1", "2.7.1rc1", False),
        ("2.9.0.post1", "2.9.0.post1", True),
        ("2.9.0.post1", "2.9.1", True),
        ("2.9.0.post1", "2.10.0", True),
        ("2.9.0.post1", "2.13.0.post1", True),
        ("2.9.0.post1", "2.13.0.post1+ea6d1ac", True),
        ("2.9.0.post1", "2.14", False),
        ("2.9.0.post1", "2.14.0rc1", False),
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
def test_functional_ops_bind_after_torch_documentation():
    """The functional wrappers must land after torch's ``add_docstr`` calls.

    ``torch.mean``/``where``/``multinomial`` are documented while
    ``torch._torch_docs`` executes, and ``add_docstr`` rejects callable-object
    wrappers. Patching at an earlier import boundary (eg. ``torch._tensor``)
    aborts ``import torch`` itself; patching later than the documentation is
    the audited contract.
    """
    import importlib.util
    import json
    import subprocess
    import sys

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = """
import json

import torch
import torch.nn.functional  # imports torch._torch_docs
import training_musa_adaptor as tma

statuses = {p["id"]: p["status"] for p in tma.report()["patches"]}
print("RESULT", json.dumps({
    "softmax": type(torch.softmax).__name__,
    "where": type(torch.where).__name__,
    "mean": type(torch.mean).__name__,
    "multinomial": type(torch.multinomial).__name__,
    "applied": sorted(k for k, v in statuses.items()
                      if k.startswith("torch.ops.") and v == "applied"),
}))
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=integration_env(),
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode == 77:
        pytest.skip("no visible MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout.split("RESULT", 1)[1].strip())
    assert payload["softmax"] == "_DoubleBuiltin"
    assert payload["where"] == "_DoubleBuiltin"
    assert {
        "torch.ops.mean.double-cpu",
        "torch.ops.multinomial.double-selection",
    } <= set(payload["applied"])


@pytest.mark.musa
def test_device_values_gradients_and_contracts():
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = Path(__file__).with_name("double_ops_smoke.py")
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
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = Path(__file__).with_name("double_ops_jit_smoke.py")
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
    assert "JIT:" in result.stdout


@pytest.mark.parametrize("first_import", ["torch", "megatron.core"])
def test_explicit_install_before_first_torch_import(first_import):
    """Functional APIs do not exist yet at the _tensor execution boundary."""
    import importlib.metadata
    import subprocess
    import sys

    if first_import == "megatron.core":
        try:
            importlib.metadata.version("megatron-core")
        except importlib.metadata.PackageNotFoundError:
            pytest.skip("megatron-core is not installed")
    env = integration_env()
    code = (
        "import training_musa_adaptor as tma; tma.install(); "
        f"import {first_import}; import torch; "
        "records = {r['id']: r for r in tma.report()['patches']}; "
        "ids = ['torch.ops.softmax.double-cpu', 'torch.ops.mean.double-cpu', "
        "'torch.ops.where.double-cpu', 'torch.ops.multinomial.double-selection']; "
        "assert all(records[k]['status'] == 'applied' for k in ids), records; "
        "x = torch.tensor([1., 2.], dtype=torch.float64); "
        "assert torch.softmax(x, 0).shape == x.shape; "
        "assert torch.mean(x).item() == 1.5; "
        "assert torch.equal(torch.where(x > 1, x, 0.), torch.tensor([0., 2.], dtype=x.dtype)); "
        "print('EARLY_INSTALL_PASS')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "EARLY_INSTALL_PASS" in result.stdout
