"""MUSA graph capture: global/thread_local captures begin in relaxed mode."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from training_musa_adaptor.patches.torch import graph_capture as patch


@pytest.fixture
def audited(monkeypatch):
    monkeypatch.setattr(patch, "module_source_contains", lambda *args: True)


@pytest.mark.parametrize(
    "requested, expected",
    [
        ("global", "relaxed"),
        ("thread_local", "relaxed"),
        ("relaxed", "relaxed"),
        ("not-a-mode", "not-a-mode"),
    ],
)
def test_modes_map_and_pool_passes_through(audited, requested, expected):
    original = Mock(return_value=None)
    wrapped = patch.replace_capture_begin(original)
    graph, pool = object(), (1, 2)
    assert wrapped(graph, pool, requested) is None
    original.assert_called_once_with(graph, pool=pool, capture_error_mode=expected)


def test_default_capture_begins_relaxed(audited):
    original = Mock()
    graph = object()
    patch.replace_capture_begin(original)(graph)
    original.assert_called_once_with(graph, pool=None, capture_error_mode="relaxed")


def test_invalid_calls_and_native_errors_are_preserved(audited):
    error = RuntimeError("native capture failure")
    original = Mock(side_effect=error)
    wrapped = patch.replace_capture_begin(original)
    with pytest.raises(TypeError):
        wrapped(object(), None, "global", "extra")
    with pytest.raises(TypeError):
        wrapped(object(), stream=None)
    original.assert_not_called()
    with pytest.raises(RuntimeError) as caught:
        wrapped(object())
    assert caught.value is error
    original.assert_called_once()


@pytest.mark.parametrize("probe", [False, None])
def test_declines_without_the_audited_signature(monkeypatch, probe):
    monkeypatch.setattr(patch, "module_source_contains", lambda *args: probe)
    original = Mock()
    assert patch.replace_capture_begin(original) is None
    original.assert_not_called()


@pytest.mark.parametrize(
    "version, applies",
    [
        ("2.7.0", False),
        ("2.7.1", True),
        ("2.7.1.post1", True),
        ("2.9.0.post1", True),
        ("2.9.1rc1", True),
        ("2.9.1", True),
        ("2.9.1.post1", True),
        ("2.10.0rc1", False),
        ("2.10.0", False),
    ],
)
def test_gate_bounds(engine, stub_module, monkeypatch, version, applies):
    from training_musa_adaptor._engine import compat as _compat

    monkeypatch.setattr(
        _compat, "distribution_version", lambda name: {"torch-musa": version}[name]
    )

    class MUSAGraph:
        def capture_begin(self, pool=None, capture_error_mode="global"):
            return capture_error_mode

    original = MUSAGraph.capture_begin
    stub_module("graph_target", MUSAGraph=MUSAGraph)
    replacement = Mock()
    factory = Mock(return_value=replacement)
    (spec,) = patch.PATCHES
    engine.register(
        [replace(spec, target="graph_target:MUSAGraph.capture_begin", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if applies:
        assert record["status"] == "applied"
        factory.assert_called_once_with(original)
        assert MUSAGraph.capture_begin is replacement
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        factory.assert_not_called()
        assert MUSAGraph.capture_begin is original


@pytest.mark.musa
def test_real_capture_of_fresh_allocations(tmp_path):
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env, write_patch_config

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("graph_capture_smoke.py"))],
        env=integration_env(
            {
                "TRAINING_MUSA_ADAPTOR_CONFIG": write_patch_config(
                    tmp_path, only=[patch.PATCHES[0].id]
                )
            }
        ),
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode == 77:
        pytest.skip("no MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count('"status": "passed"') == 12
