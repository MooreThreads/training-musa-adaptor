"""Compiler boundary, native ownership, option forwarding and exact gates."""

import importlib
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from training_musa_adaptor._engine import compat
from training_musa_adaptor.patches import mate_tilelang as patch


@pytest.fixture
def known(monkeypatch):
    versions = {
        "mate": "0.2.4",
        "tilelang-musa": "0.1.12+musa.2",
        "torch": "2.9.0.post1",
        "torch-musa": "2.9.0.post1",
    }
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    monkeypatch.setattr(patch, "distribution_version", versions.get)
    monkeypatch.setattr(patch, "module_source_contains", lambda *args: True)
    return versions


def test_real_exec_boundary_and_ir_constructor_identity(
    known, stub_module, fake_package, engine
):
    tirx = SimpleNamespace(Cast=Mock(), call_extern=Mock())
    tvm = stub_module("tvm", tirx=tirx)
    stub_module("tilelang")
    name = fake_package("mate_tir_boundary", "from tvm import tir\nresult = tir.Cast\n")
    engine.register([replace(patch.PATCHES[0], trigger=name)])
    engine.install()
    assert not hasattr(tvm, "tir")
    module = importlib.import_module(name)
    assert module.result is tirx.Cast
    assert tvm.tir.call_extern is tirx.call_extern
    assert set(vars(tvm.tir)) == {"Cast", "call_extern"}
    assert patch.prepare_tir_import() is False
    engine.uninstall()
    # One-shot import setup is explicitly reported as retained, not restored.
    assert engine.report()["patches"][0]["status"] == "applied"
    assert module.tir is tvm.tir
    tirx.Cast.assert_not_called()


@pytest.mark.parametrize("native", [True, False])
def test_existing_tir_and_missing_tirx_are_untouched(known, stub_module, native):
    tvm = stub_module("tvm")
    stub_module("tilelang")
    if native:
        tvm.tir = object()
    before = dict(vars(tvm))
    assert patch.prepare_tir_import() is False
    assert vars(tvm) == before


def test_copy_scoped_binding_preserves_barrier_and_native_errors(
    known, stub_module, engine
):
    language = SimpleNamespace(copy=Mock(), tma_copy=Mock(), other=object())
    target = stub_module("mate_copy_target", T=language)
    consumer = stub_module("unrelated_copy_consumer", T=language)
    engine.register(
        [
            replace(
                patch.PATCHES[1],
                target="mate_copy_target:T",
            )
        ]
    )
    engine.install()
    fixed = target.T
    assert consumer.T is language and fixed.other is language.other
    barrier, src, dst, desc = (object() for _ in range(4))
    assert (
        fixed.copy(src, dst, force_async_copy=True, src_robust_desc=desc)
        is language.copy.return_value
    )
    language.copy.assert_called_once_with(
        src, dst, force_async_copy=True, src_robust_desc=desc
    )
    assert fixed.copy(src, dst, barrier=barrier) is language.tma_copy.return_value
    language.tma_copy.assert_called_once_with(src, dst, barrier=barrier)
    language.tma_copy.side_effect = TypeError("unsupported option")
    with pytest.raises(TypeError, match="unsupported option"):
        fixed.copy(src, dst, barrier=barrier, invalid=True)
    assert language.copy.call_count == 1
    with pytest.raises(TypeError):
        fixed.copy(src, dst, barrier)
    engine.uninstall()
    assert target.T is consumer.T is language


@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("mate", "0.2.4", True),
        ("mate", "0.2.3", False),
        ("mate", "0.2.6", False),
        ("tilelang-musa", "0.1.12+musa.2", True),
        ("tilelang-musa", "0.1.12", False),
        ("tilelang-musa", "0.1.12+musa.3", False),
        ("torch", "2.9.1", False),
        ("torch-musa", "2.7.1", False),
    ],
)
def test_gates_before_hook_execution(
    known, fake_package, engine, package, version, allowed
):
    known[package] = version
    name = fake_package("mate_gate_boundary", "value = 1\n")
    run = Mock()
    engine.register([replace(patch.PATCHES[0], trigger=name, run=run)])
    engine.install()
    importlib.import_module(name)
    record = engine.report()["patches"][0]
    assert record["status"] == ("applied" if allowed else "skipped")
    assert run.call_count == int(allowed)
    if not allowed:
        assert "does not match" in record["detail"]


@pytest.mark.parametrize("reason", ["metadata", "source"])
def test_unknown_stack_declines_without_import(known, monkeypatch, reason):
    if reason == "metadata":
        known.pop("mate")
    else:
        monkeypatch.setattr(patch, "module_source_contains", lambda *args: None)
    assert patch.prepare_tir_import() is False
    assert patch.replace_mate_language(object()) is None
