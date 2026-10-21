"""Keypoint reduction gates and independent layout/gradient validation."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches.transformers import model_shapes as patch


@pytest.mark.parametrize(
    "patch_id",
    [
        "transformers.lightglue.matching.max-layout",
        "transformers.superglue.matching.max-layout",
    ],
)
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
        ("torch", "2.6.0", False),
        ("torch", "2.8.0", False),
        ("torch-musa", "2.7.0", False),
        ("torch-musa", "2.7.2", False),
    ],
)
def test_gate(engine, stub_module, monkeypatch, package, version, allowed, patch_id):
    versions = {"transformers": "5.16.1", "torch-musa": "2.7.1", "torch": "2.7.1"}
    versions[package] = version
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    target = stub_module("keypoint_max_gate", value=object())
    old, new = target.value, object()
    factory = Mock(return_value=new)
    spec = next(p for p in patch.PATCHES if p.id == patch_id)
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


@pytest.mark.parametrize("model", ["lightglue", "superglue"])
@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("transformers", "5.16.0", False),
        ("transformers", "5.16.1", True),
        ("transformers", "5.19.0", True),
        ("transformers", "5.20.0", False),
        ("torch", "2.7.1", False),
        ("torch", "2.9.0.post1", True),
        ("torch", "2.9.1", False),
        ("torch-musa", "2.8.0", False),
        ("torch-musa", "2.9.0.post1", True),
        ("torch-musa", "2.9.1", False),
    ],
)
def test_torch29_gate(
    engine, stub_module, monkeypatch, model, package, version, allowed
):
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
        if p.id == f"transformers.{model}.matching.max-layout.torch29"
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
