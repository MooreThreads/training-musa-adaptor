"""TLS build scope, early-install boundary and native ownership acceptance."""

import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from training_musa_adaptor.patches.torch import tls


@pytest.fixture(autouse=True)
def clean_owned_tls():
    yield
    tls.uninstall_tls()


@pytest.mark.parametrize(
    "torch_version,musa_version,allowed",
    [
        # Since the 2026-11-12 gate-minimalism round the gate carries only the
        # torch_musa release-line window; the exact torch build is probed by
        # tls._BUILD inside the factory, not pinned here.
        ("2.9.0.post1", "2.9.0.post1", True),
        ("2.9.0.post1", "2.9.0", True),
        ("2.9.0.post1", "2.9.0.post2", True),
        ("2.9.0.post1", "2.9.0rc1", False),
        ("2.9.0.post1", "2.10.0", False),
    ],
)
def test_window_gates(
    engine, fake_package, monkeypatch, torch_version, musa_version, allowed
):
    import importlib

    from training_musa_adaptor._engine import compat

    versions = {"torch": torch_version, "torch-musa": musa_version}
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    fake_package("tls_gate_target", "ready = True")
    run = Mock(return_value=True)
    engine.register(
        [replace(tls.PATCHES[0], trigger="tls_gate_target", run=run, undo=None)]
    )
    engine.install()
    importlib.import_module("tls_gate_target")
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied"
        run.assert_called_once_with()
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        run.assert_not_called()


def test_undo_retains_foreign_writer_and_restores_other_apis(monkeypatch):
    import torch

    monkeypatch.setattr(torch.version, "git_version", tls._BUILD)
    monkeypatch.setattr(torch.version, "cuda", None)
    for name in tls._TREE_MODULES:
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setattr(tls, "_load_stash", lambda: Mock())
    old_get = torch._C._get_obj_in_tls
    old_contains = torch._C._is_key_in_tls
    old_stash = torch._C._stash_obj_in_tls
    assert tls.install_tls()
    foreign = Mock()
    try:
        torch._C._stash_obj_in_tls = foreign
        tls.uninstall_tls()
        assert torch._C._stash_obj_in_tls is foreign
        assert torch._C._get_obj_in_tls is old_get
        assert torch._C._is_key_in_tls is old_contains
    finally:
        torch._C._stash_obj_in_tls = old_stash


def test_build_failure_leaves_targets_untouched(monkeypatch):
    import torch

    monkeypatch.setattr(torch.version, "git_version", tls._BUILD)
    monkeypatch.setattr(torch.version, "cuda", None)
    for name in tls._TREE_MODULES:
        monkeypatch.setitem(sys.modules, name, None)
    old = torch._C._stash_obj_in_tls
    failure = RuntimeError("native build failed")
    monkeypatch.setattr(tls, "_load_stash", Mock(side_effect=failure))
    with pytest.raises(RuntimeError) as error:
        tls.install_tls()
    assert error.value is failure
    assert torch._C._stash_obj_in_tls is old
    assert not tls._owned and not tls._installing


def test_unknown_build_does_not_load_native_code(monkeypatch):
    import torch

    loader = Mock(side_effect=AssertionError("unexpected build"))
    monkeypatch.setattr(tls, "_load_stash", loader)
    monkeypatch.setattr(torch.version, "git_version", "unknown")
    assert tls.install_tls() is False
    loader.assert_not_called()


def test_late_install_rejected_before_native_build(monkeypatch):
    import torch

    monkeypatch.setattr(torch.version, "git_version", tls._BUILD)
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setitem(sys.modules, tls._MUSA_TREES, SimpleNamespace(local=object()))
    loader = Mock(side_effect=AssertionError("unexpected build"))
    monkeypatch.setattr(tls, "_load_stash", loader)
    with pytest.raises(RuntimeError, match="before graph trees"):
        tls.install_tls()
    loader.assert_not_called()


def test_native_ownership_in_fresh_process():
    import subprocess
    from pathlib import Path

    import torch

    from tests.conftest import integration_env

    if torch.version.git_version != tls._BUILD:
        pytest.skip("native TLS acceptance requires the audited Torch vendor build")

    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("tls_ownership_smoke.py"))],
        env=integration_env(
            {
                "TRAINING_MUSA_ADAPTOR_AUTOLOAD": "0",
                "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
            }
        ),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "TLS: native ownership" in result.stdout


@pytest.mark.musa
@pytest.mark.parametrize("musa_first", [False, True])
def test_graph_tls_worker_propagation(musa_first):
    import subprocess
    from pathlib import Path

    import torch

    from tests.conftest import integration_env

    if torch.version.git_version != tls._BUILD:
        pytest.skip("graph TLS acceptance requires the audited Torch vendor build")
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("tls_graph_smoke.py")),
            *(["--musa-first"] if musa_first else []),
        ],
        env=integration_env(),
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode == 77:
        pytest.skip("no MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "TLS GRAPH:" in result.stdout
