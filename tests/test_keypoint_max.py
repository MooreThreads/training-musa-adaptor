"""Keypoint reduction gates and independent layout/gradient validation."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches.transformers import model_shapes as patch

# Both max-layout ids share one audited gate declaration, so the version
# boundary matrix runs once on a representative id; each id still pins its
# own declaration and apply path.  Generic version-parsing semantics (rc /
# vendor suffix / interval bounds) live in test_version_gates.py.
_MAX_LAYOUT_GATES = ("transformers >=5.16.1,<5.20", "torch_musa >=2.7.1,<2.7.2")


@pytest.mark.parametrize(
    "patch_id",
    [
        "transformers.lightglue.matching.max-layout",
        "transformers.superglue.matching.max-layout",
    ],
)
def test_gate_declaration_and_apply(engine, stub_module, monkeypatch, patch_id):
    versions = {"transformers": "5.16.1", "torch-musa": "2.7.1", "torch": "2.7.1"}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    spec = next(p for p in patch.PATCHES if p.id == patch_id)
    assert spec.version_gates == _MAX_LAYOUT_GATES
    target = stub_module("keypoint_max_gate", value=object())
    old, new = target.value, object()
    factory = Mock(return_value=new)
    engine.register([replace(spec, target="keypoint_max_gate:value", replace=factory)])
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "applied" and target.value is new
    factory.assert_called_once_with(old)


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
        ("torch-musa", "2.7.0", False),
        ("torch-musa", "2.7.2", False),
    ],
)
def test_gate_boundaries(engine, stub_module, monkeypatch, package, version, allowed):
    # Representative id; both ids' declarations are pinned per id above.
    versions = {"transformers": "5.16.1", "torch-musa": "2.7.1", "torch": "2.7.1"}
    versions[package] = version
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    target = stub_module("keypoint_max_gate", value=object())
    old, new = target.value, object()
    factory = Mock(return_value=new)
    spec = next(
        p for p in patch.PATCHES if p.id == "transformers.lightglue.matching.max-layout"
    )
    engine.register([replace(spec, target="keypoint_max_gate:value", replace=factory)])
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
def test_real_max_layout_values_indices_and_gradients():
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = Path(__file__).with_name("keypoint_max_smoke.py")
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0")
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


def test_cpu_and_subclass_inputs_delegate_unchanged():
    import torch

    calls = []

    def original(scores, threshold=0):
        calls.append((scores, threshold))
        return scores

    wrapped = patch.replace_keypoint_matching_max_layout(original)
    for value in (torch.ones(1), torch.nn.Parameter(torch.ones(1)), object()):
        assert wrapped(scores=value, threshold=3) is value
        assert calls[-1][0] is value and calls[-1][1] == 3


# The .torch29 variants of both models share one audited declaration, so the
# version matrix runs once on a representative model; each model still pins
# its own declaration and apply path. The torch_musa window is <2.14
# (device probes on 2.13.0.post1); 2.14 is the
# unaudited conservative boundary, so 2.14.0 stays a refusal row.
_TORCH29_GATES = ("transformers>=5.16.1,<5.20", "torch_musa>=2.9.0,<2.14")


@pytest.mark.parametrize("model", ["lightglue", "superglue"])
def test_torch29_declaration_and_apply(engine, stub_module, monkeypatch, model):
    versions = {
        "transformers": "5.16.1",
        "torch": "2.9.0.post1",
        "torch-musa": "2.9.0.post1",
    }
    monkeypatch.setattr(_compat, "distribution_version", versions.get)
    spec = next(
        p
        for p in patch.PATCHES
        if p.id == f"transformers.{model}.matching.max-layout.torch29"
    )
    assert spec.version_gates == _TORCH29_GATES
    target = stub_module("matching29_gate", value=object())
    before, after = target.value, object()
    factory = Mock(return_value=after)
    engine.register([replace(spec, target="matching29_gate:value", replace=factory)])
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "applied" and target.value is after
    factory.assert_called_once_with(before)


@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("transformers", "5.16.0", False),
        ("transformers", "5.16.1", True),
        ("transformers", "5.19.0", True),
        ("transformers", "5.20.0", False),
        ("torch-musa", "2.8.0", False),
        ("torch-musa", "2.9.0.post1", True),
        ("torch-musa", "2.9.1", True),
        ("torch-musa", "2.10.0", True),
        ("torch-musa", "2.13.0.post1", True),
        ("torch-musa", "2.14.0", False),
    ],
)
def test_torch29_gate_boundaries(
    engine, stub_module, monkeypatch, package, version, allowed
):
    # Representative model; both models' declarations are pinned per id above.
    versions = {
        "transformers": "5.16.1",
        "torch": "2.9.0.post1",
        "torch-musa": "2.9.0.post1",
    }
    versions[package] = version
    monkeypatch.setattr(_compat, "distribution_version", versions.get)
    target = stub_module("matching29_gate", value=object())
    before, after = target.value, object()
    factory = Mock(return_value=after)
    spec = next(
        p
        for p in patch.PATCHES
        if p.id == "transformers.lightglue.matching.max-layout.torch29"
    )
    engine.register([replace(spec, target="matching29_gate:value", replace=factory)])
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.value is after
        factory.assert_called_once_with(before)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.value is before
        factory.assert_not_called()
