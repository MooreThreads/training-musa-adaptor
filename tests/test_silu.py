"""SiLU dispatch keeps unsupported paths and native errors intact."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.torch import silu as patch


@pytest.mark.parametrize("factory", [patch.replace_silu, patch.replace_fp16_silu])
def test_cpu_inplace_subclass_and_invalid_calls_delegate(factory):
    original = Mock(return_value=object())
    wrapped = factory(original)

    class Subclass(torch.Tensor):
        pass

    for value, inplace in [
        (torch.ones(2), False),
        (torch.ones(2), True),
        (torch.ones(2).as_subclass(Subclass), False),
        (None, False),
        (torch.ones(2), 0),
    ]:
        assert wrapped(value, inplace) is original.return_value
        original.assert_called_with(value, inplace=inplace)
    with pytest.raises(TypeError):
        wrapped(torch.ones(2), False, False)
    with pytest.raises(TypeError):
        wrapped(torch.ones(2), bad=True)


@pytest.mark.parametrize("factory", [patch.replace_silu, patch.replace_fp16_silu])
def test_original_exception_identity_no_retry(factory):
    error = RuntimeError("original failure")
    original = Mock(side_effect=error)
    with pytest.raises(RuntimeError) as caught:
        factory(original)(torch.ones(1))
    assert caught.value is error
    original.assert_called_once()


@pytest.mark.parametrize(
    "package,version",
    [
        ("torch-musa", "2.7.0"),
        ("torch-musa", "2.14"),
    ],
)
@pytest.mark.parametrize("spec", patch.PATCHES)
def test_gates_refuse_without_calling_factory(
    engine, stub_module, monkeypatch, package, version, spec
):
    from training_musa_adaptor._engine import compat as _compat

    versions = {"torch": "2.7.1", "torch-musa": "2.7.1"}
    versions[package] = version
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    original = object()
    target = stub_module("silu_target", silu=original)
    factory = Mock()
    engine.register([replace(spec, target="silu_target:silu", replace=factory)])
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "skipped" and "does not match" in record["detail"]
    assert target.silu is original
    factory.assert_not_called()


@pytest.mark.musa
@pytest.mark.parametrize("dtype,index", [("bf16", 0), ("fp16", 1)])
def test_real_silu_contracts(dtype, index, tmp_path):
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
            str(Path(__file__).with_name("silu_smoke.py")),
            "--dtype",
            dtype,
        ],
        env=integration_env(
            {
                "TRAINING_MUSA_ADAPTOR_CONFIG": write_patch_config(
                    tmp_path,
                    only=[
                        patch.PATCHES[index].id,
                        "torch.musa-graph.relaxed-capture-allocation",
                    ],
                )
            }
        ),
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode == 77:
        pytest.skip("no MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"graph_exact": true' in result.stdout


@pytest.mark.parametrize(
    "version",
    ["2.7.1", "2.7.1+vendor", "2.8.0", "2.9.0.post1", "2.10.0", "2.13.0.post1"],
)
@pytest.mark.parametrize("spec", patch.PATCHES)
def test_supported_gate_applies(engine, stub_module, monkeypatch, version, spec):
    from training_musa_adaptor._engine import compat as _compat

    monkeypatch.setattr(_compat, "distribution_version", lambda name: version)
    original, replacement = object(), object()
    target = stub_module("silu_supported", silu=original)
    factory = Mock(return_value=replacement)
    engine.register([replace(spec, target="silu_supported:silu", replace=factory)])
    engine.install()
    assert engine.report()["patches"][0]["status"] == "applied"
    assert target.silu is replacement
    factory.assert_called_once_with(original)
