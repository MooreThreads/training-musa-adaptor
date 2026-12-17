"""``megatron.bridge.pretrain.nvrx-callwrapper-placeholder``.

Bridge's ``training/pretrain.py`` imports ``nvidia_resiliency_ext.inprocess.
CallWrapper`` at module level for an annotation only.  The hook registers a
placeholder submodule when nvidia-resiliency-ext is absent; every other nvrx
import must keep failing exactly as before.  Absence is modelled with a
``None`` entry in ``sys.modules`` (import raises ModuleNotFoundError and
``find_spec`` returns None), so the tests do not depend on the local install.
"""

from __future__ import annotations

import importlib
import importlib.machinery
import subprocess
import sys
import types
from dataclasses import replace

import pytest

from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches.megatron_bridge import training as patch

_ID = "megatron.bridge.pretrain.nvrx-callwrapper-placeholder"
_PATCH = next(p for p in patch.PATCHES if p.id == _ID)
_SUB = "nvidia_resiliency_ext.inprocess"

# The two upstream uses (v0.2.0 .. v0.6.2): module-level import and the
# ``CallWrapper | None`` annotation evaluated when the function is defined.
_PRETRAIN_LIKE = """
from nvidia_resiliency_ext.inprocess import CallWrapper

def _pretrain(state, inprocess_call_wrapper: CallWrapper | None = None):
    return None if inprocess_call_wrapper is None else inprocess_call_wrapper.iteration
"""


@pytest.fixture
def nvrx_absent(monkeypatch):
    monkeypatch.setitem(sys.modules, "nvidia_resiliency_ext", None)
    for name in tuple(sys.modules):
        if name.startswith("nvidia_resiliency_ext."):
            monkeypatch.delitem(sys.modules, name)
    yield
    # Ownership-checked undo is what the tests assert; never leave a stub behind.
    patch._remove_nvrx_inprocess_stub()
    sys.modules.pop(_SUB, None)


@pytest.fixture
def bridge_version(monkeypatch):
    def set_version(version):
        monkeypatch.setattr(
            _compat, "distribution_version", {"megatron-bridge": version}.get
        )

    return set_version


def _import_trigger(engine, fake_package, name="tma_fake_bridge_pretrain"):
    module_name = fake_package(name, _PRETRAIN_LIKE)
    engine.register([replace(_PATCH, trigger=module_name)])
    engine.install()
    return module_name


@pytest.mark.parametrize(
    ("version", "allowed"),
    [
        ("0.2.0rc6", False),  # rc6 has no nvrx import; 0.2.0 introduced it
        ("0.2.0", True),
        ("0.4.2", True),
        ("0.6.2", True),
        ("0.7.0rc0", False),  # 0.7 adds an unconditional nvrx import at teardown
        ("0.7.0", False),
    ],
)
def test_gate_and_import_semantics(
    engine, fake_package, nvrx_absent, bridge_version, version, allowed
):
    bridge_version(version)
    name = _import_trigger(engine, fake_package)
    record = lambda: engine.report()["patches"][0]  # noqa: E731
    if not allowed:
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(name)
        assert record()["status"] == "skipped"
        assert record()["detail"].startswith("version gate:")
        assert _SUB not in sys.modules
        return

    module = importlib.import_module(name)
    assert record()["status"] == "applied"
    assert module._pretrain(None) is None  # annotation evaluated, call works
    stub = sys.modules[_SUB]
    assert module.CallWrapper is stub.CallWrapper
    # The placeholder must not pretend to be the package.
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("nvidia_resiliency_ext")
    with pytest.raises(ModuleNotFoundError):
        exec("import nvidia_resiliency_ext.inprocess as inprocess", {})
    with pytest.raises(ModuleNotFoundError):
        exec("from nvidia_resiliency_ext.checkpointing.async_ckpt import core", {})
    with pytest.raises(AttributeError, match="nvidia-resiliency-ext is not installed"):
        stub.Wrapper  # noqa: B018  (inprocess_restart's first real use)
    assert not hasattr(stub, "__path__")

    engine.uninstall()
    assert _SUB not in sys.modules


def test_real_install_is_left_alone(monkeypatch):
    real = types.ModuleType("nvidia_resiliency_ext")
    real.__spec__ = importlib.machinery.ModuleSpec("nvidia_resiliency_ext", None)
    monkeypatch.setitem(sys.modules, "nvidia_resiliency_ext", real)
    monkeypatch.delitem(sys.modules, _SUB, raising=False)
    assert patch._install_nvrx_inprocess_stub() is False
    assert _SUB not in sys.modules


def test_foreign_submodule_is_neither_replaced_nor_removed(monkeypatch, nvrx_absent):
    foreign = types.ModuleType(_SUB)
    monkeypatch.setitem(sys.modules, _SUB, foreign)
    assert patch._install_nvrx_inprocess_stub() is False
    patch._remove_nvrx_inprocess_stub()
    assert sys.modules[_SUB] is foreign


def test_undo_keeps_a_later_third_party_entry(nvrx_absent):
    assert patch._install_nvrx_inprocess_stub() is True
    later = types.ModuleType(_SUB)
    sys.modules[_SUB] = later
    patch._remove_nvrx_inprocess_stub()
    assert sys.modules[_SUB] is later


# ---------------------------------------------------------------------------
# real Megatron-Bridge: the training entry imports without nvrx
# ---------------------------------------------------------------------------
_REAL_SCRIPT = """
import importlib.util, json, sys
import training_musa_adaptor as tma
tma.install()
from megatron.bridge.training import pretrain, finetune
row = {r["id"]: r for r in tma.report()["patches"]}[sys.argv[1]]
try:
    import nvidia_resiliency_ext  # noqa: F401
    parent = "importable"
except ModuleNotFoundError:
    parent = "missing"
print("RESULT", json.dumps({"status": row["status"], "detail": row["detail"],
      "parent": parent, "callable": callable(pretrain.pretrain)}))
"""


def test_real_bridge_training_entry_imports():
    from tests.conftest import integration_env

    env = integration_env()
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import importlib.util, sys; import megatron.bridge;"
            " sys.exit(importlib.util.find_spec('nvidia_resiliency_ext') is not None)",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        pytest.skip(
            "needs an importable Megatron-Bridge without nvidia-resiliency-ext: "
            + (
                probe.stderr.strip().splitlines() or ["nvidia-resiliency-ext installed"]
            )[-1]
        )
    run = subprocess.run(
        [sys.executable, "-c", _REAL_SCRIPT, _ID],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stderr[-4000:]
    line = next(x for x in run.stdout.splitlines() if x.startswith("RESULT"))
    import json

    result = json.loads(line[len("RESULT") :])
    assert result == {
        "status": "applied",
        "detail": "hook completed",
        "parent": "missing",
        "callable": True,
    }
