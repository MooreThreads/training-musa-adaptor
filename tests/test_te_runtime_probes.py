"""TE query repair owns only exact vendor assignments and preserves failures."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.transformer_engine import runtime as patch


@pytest.fixture
def vendor(monkeypatch, stub_module):
    root = stub_module("transformer_engine", torch=torch, fail=False, foreign=None)
    exec(
        """
def patch_after_import_torch():
    torch.cuda.is_current_stream_capturing = lambda: False
    def get_default_device():
        return 'wrong-device'
    torch.get_default_device = get_default_device
    def is_autocast_enabled(device_type=None):
        return False
    torch.is_autocast_enabled = is_autocast_enabled
    torch.vendor_untouched = 'vendor-side-effect'
    if foreign is not None:
        torch.get_default_device = foreign
    if fail:
        raise RuntimeError('vendor failed')
""",
        vars(root),
    )
    default = Mock(return_value="actual-default")
    autocast = Mock(return_value=True)
    capture = Mock(return_value=True)
    monkeypatch.setattr(torch, "get_default_device", default)
    monkeypatch.setattr(torch, "is_autocast_enabled", autocast)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", Mock(return_value=False)
    )
    monkeypatch.setattr(
        torch,
        "musa",
        SimpleNamespace(is_current_stream_capturing=capture),
        raising=False,
    )
    monkeypatch.setattr(torch, "vendor_untouched", None, raising=False)
    monkeypatch.setattr(patch._compat, "module_source_contains", lambda *a: True)
    assert patch._runtime_probe_owned is None
    yield root, default, autocast, capture
    patch._uninstall_runtime_state_probes()


def test_queries_preserve_identity_and_other_vendor_changes(vendor):
    root, default, autocast, capture = vendor
    original = root.patch_after_import_torch
    assert patch._install_runtime_state_probes() is True
    assert patch._install_runtime_state_probes() is False
    for _ in range(2):
        root.patch_after_import_torch()
        assert torch.get_default_device is default
        assert torch.is_autocast_enabled is autocast
        assert torch.cuda.is_current_stream_capturing is capture
        assert torch.vendor_untouched == "vendor-side-effect"
    assert len(patch._runtime_probe_owned[3]) == 3
    assert torch.is_autocast_enabled("cpu") is True
    autocast.assert_called_once_with("cpu")
    patch._uninstall_runtime_state_probes()
    assert root.patch_after_import_torch is original
    assert torch.get_default_device() == "wrong-device"
    assert torch.is_autocast_enabled() is False


def test_vendor_exception_preserved_and_query_cleanup_runs(vendor):
    root, default, autocast, capture = vendor
    root.fail = True
    patch._install_runtime_state_probes()
    with pytest.raises(RuntimeError, match="vendor failed"):
        root.patch_after_import_torch()
    assert torch.get_default_device is default
    assert torch.is_autocast_enabled is autocast
    assert torch.cuda.is_current_stream_capturing is capture


def test_foreign_writes_before_and_after_vendor_are_preserved(vendor):
    root, default, autocast, capture = vendor
    root.foreign = Mock(return_value="foreign")
    patch._install_runtime_state_probes()
    root.patch_after_import_torch()
    assert torch.get_default_device is root.foreign
    other = Mock()
    torch.is_autocast_enabled = other
    root.patch_after_import_torch = other
    patch._uninstall_runtime_state_probes()
    assert torch.get_default_device is root.foreign
    assert torch.is_autocast_enabled is other
    assert root.patch_after_import_torch is other


@pytest.mark.parametrize("source", [False, None])
def test_unknown_vendor_source_declines(vendor, monkeypatch, source):
    root, default, *_ = vendor
    original = root.patch_after_import_torch
    monkeypatch.setattr(patch._compat, "module_source_contains", lambda *a: source)
    assert patch._install_runtime_state_probes() is False
    assert root.patch_after_import_torch is original
    assert torch.get_default_device is default


def test_late_install_does_not_capture_broken_queries(vendor):
    root, *_ = vendor
    root.patch_after_import_torch()
    assert patch._install_runtime_state_probes() is False


@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("transformer-engine", "2.13.0+213a232e", True),
        ("transformer-engine", "2.13.0+4d33acc2", True),
        ("transformer-engine", "2.13.0+2f2df9fb", True),
        ("transformer-engine", "2.13.0+aaaabbbb", True),
        ("transformer-engine", "2.13.0", True),
        ("transformer-engine", "2.13.0rc1", False),
        ("transformer-engine", "2.12.1", False),
        ("transformer-engine", "2.14.0rc1", False),
        ("transformer-engine", "2.14.0", False),
        ("torch-musa", "2.8.0", False),
        ("torch-musa", "2.9.0.post1", True),
        ("torch-musa", "2.9.1", True),
        ("torch-musa", "2.10.0", False),
    ],
)
def test_version_gate(engine, tmp_path, monkeypatch, package, version, allowed):
    import importlib
    import sys

    versions = {
        "transformer-engine": "2.13.0+2f2df9fb",
        "torch": "2.9.0.post1",
        "torch-musa": "2.9.0.post1",
    }
    versions[package] = version
    monkeypatch.setattr(patch._compat, "distribution_version", versions.get)
    (tmp_path / "te_runtime_gate.py").write_text("executed = True\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    run, undo = Mock(return_value=True), Mock()
    declaration = next(
        p for p in patch.PATCHES if p.id == "te.musa.runtime-state-probes"
    )
    engine.register(
        [replace(declaration, trigger="te_runtime_gate", run=run, undo=undo)]
    )
    engine.install()
    try:
        importlib.import_module("te_runtime_gate")
    finally:
        sys.modules.pop("te_runtime_gate", None)
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied"
        run.assert_called_once_with()
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        run.assert_not_called()


@pytest.mark.parametrize("build", ["213a232e", "4d33acc2", "2f2df9fb", "aaaabbbb"])
def test_runtime_probe_declaration_is_single(engine, fake_package, monkeypatch, build):
    import importlib

    versions = {
        "transformer-engine": "2.13.0+" + build,
        "torch": "2.9.0.post1",
        "torch-musa": "2.9.0.post1",
    }
    monkeypatch.setattr(patch._compat, "distribution_version", versions.get)
    trigger = fake_package("te_runtime_variants", "executed = True")
    declarations = [
        p for p in patch.PATCHES if p.id.startswith("te.musa.runtime-state-probes")
    ]
    # The .te2134d33 build-suffix variant was retired when the gate stopped
    # pinning a vendor git hash: one declaration serves every 2.13-line
    # rebuild, and the factory's live source/identity probe adjudicates each
    # build.  A resurrected variant would double-install the root probes.
    assert [p.id for p in declarations] == ["te.musa.runtime-state-probes"]
    runs = {p.id: Mock(return_value=True) for p in declarations}
    engine.register(
        [replace(p, trigger=trigger, run=runs[p.id], undo=Mock()) for p in declarations]
    )
    engine.install()
    importlib.import_module(trigger)
    records = engine.report()["patches"]
    assert [r["status"] for r in records] == ["applied"]
    assert records[0]["id"] == "te.musa.runtime-state-probes"
    runs["te.musa.runtime-state-probes"].assert_called_once_with()


@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("transformer-engine", "2.13.0+4d33acc2", True),
        ("transformer-engine", "2.13.0+2f2df9fb", True),
        ("transformer-engine", "2.13.0", True),
        ("transformer-engine", "2.13.0+aaaabbbb", True),
        ("transformer-engine", "2.12.1", False),
        # transformer-engine extends to <2.21 and
        # torch_musa to <2.14 (installed 2.20.2+14b44a12 over torch_musa
        # 2.13.0.post1); the flip row and new boundaries below are the
        # mechanically recomputed expectations (a same-base prerelease of
        # the old 2.14 boundary flips in; the new boundaries keep their own
        # prereleases out).
        ("transformer-engine", "2.14.0", True),
        ("transformer-engine", "2.14.0rc0", True),
        ("transformer-engine", "2.20.2+14b44a12", True),
        ("transformer-engine", "2.21.0", False),
        ("transformer-engine", "2.21.0rc0", False),
        ("torch-musa", "2.8.0", False),
        ("torch-musa", "2.10.0", True),
        ("torch-musa", "2.13.0.post1", True),
        ("torch-musa", "2.13.0.post1+ea6d1ac", True),
        ("torch-musa", "2.14.0", False),
        ("torch-musa", "2.14.0rc0", False),
    ],
)
def test_autocast_dtype_version_gate(
    engine, fake_package, monkeypatch, package, version, allowed
):
    import importlib
    import sys

    # An unknown in-range vendor build stays gated in by version (the former
    # exact 4d33acc2 pin rejected it while its helper source was identical);
    # the factory AST comparison remains the per-build applicability proof.
    versions = {
        "transformer-engine": "2.13.0+2f2df9fb",
        "torch": "2.9.0.post1",
        "torch-musa": "2.9.0.post1",
    }
    versions[package] = version
    monkeypatch.setattr(patch._compat, "distribution_version", versions.get)
    name = fake_package(
        "te_autocast_gate",
        """
import torch

def torch_get_autocast_gpu_dtype() -> torch.dtype:
    return torch.get_autocast_dtype("cuda")
""",
    )
    declaration = next(
        p for p in patch.PATCHES if p.id == "te.musa.autocast-dtype.te2134d33"
    )
    replacement = Mock(return_value=torch.bfloat16)
    factory = Mock(return_value=replacement)
    engine.register(
        [
            replace(
                declaration,
                target=f"{name}:torch_get_autocast_gpu_dtype",
                replace=factory,
            )
        ]
    )
    engine.install()
    importlib.import_module(name)
    record = engine.report()["patches"][0]
    attr = sys.modules[name].torch_get_autocast_gpu_dtype
    if allowed:
        assert record["status"] == "applied"
        original = factory.call_args[0][0]
        assert original.__module__ == name
        assert original.__name__ == "torch_get_autocast_gpu_dtype"
        assert attr is replacement
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        factory.assert_not_called()
        assert attr is not replacement
        assert attr.__module__ == name


@pytest.mark.parametrize(
    "name",
    ["te_dtype_body_drift", "te_dtype_widened"],
)
def test_dtype_helper_declines_unaudited_vendor_bodies(fake_package, name):
    import importlib

    sources = {
        # Version boundary moved: the audited helper body no longer matches.
        "te_dtype_body_drift": """
import torch

def torch_version():
    return (2, 9, 0)

def torch_get_autocast_gpu_dtype() -> torch.dtype:
    if torch_version() >= (2, 6, 0):
        return torch.get_autocast_dtype("cuda")
    return torch.get_autocast_gpu_dtype()
""",
        # Vendor helper grew a parameter: the no-argument contract is gone.
        "te_dtype_widened": """
import torch

def torch_get_autocast_gpu_dtype(device_type: str = "cuda") -> torch.dtype:
    return torch.get_autocast_dtype(device_type)
""",
    }
    candidate = importlib.import_module(fake_package(name, sources[name])).__dict__[
        "torch_get_autocast_gpu_dtype"
    ]
    candidate.__module__ = "transformer_engine.pytorch.utils"
    assert patch.replace_musa_autocast_dtype(candidate) is None


def test_dtype_helper_uses_musa_and_preserves_signature(fake_package, monkeypatch):
    import importlib
    import inspect

    name = fake_package(
        "te_dtype_source",
        """
import torch

def torch_version():
    return (2, 9, 0)

def torch_get_autocast_gpu_dtype() -> torch.dtype:
    if torch_version() >= (2, 4, 0):
        return torch.get_autocast_dtype("cuda")
    return torch.get_autocast_gpu_dtype()
""",
    )
    original = importlib.import_module(name).torch_get_autocast_gpu_dtype
    original.__module__ = "transformer_engine.pytorch.utils"
    getter = Mock(return_value=torch.bfloat16)
    monkeypatch.setattr(torch, "get_autocast_dtype", getter)
    replacement = patch.replace_musa_autocast_dtype(original)
    assert inspect.signature(replacement, follow_wrapped=False) == inspect.signature(
        original
    )
    assert replacement() == torch.bfloat16
    getter.assert_called_once_with("musa")
    with pytest.raises(TypeError):
        replacement("cuda")
    with pytest.raises(TypeError):
        replacement(device_type="cuda")
    failure = RuntimeError("native dtype query failed")
    getter.side_effect = failure
    with pytest.raises(RuntimeError) as caught:
        replacement()
    assert caught.value is failure
