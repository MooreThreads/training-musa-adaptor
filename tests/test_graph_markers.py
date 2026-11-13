"""Graph marker validation, lazy dispatch, error and ownership contracts."""

import ast
import hashlib
import inspect
import textwrap
from dataclasses import replace
from types import FunctionType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.torch import graph_markers as patch


def counter():
    counter.value -= 1


counter.value = 0


def test_source_and_bytecode_probe():
    digest = hashlib.sha256(
        ast.dump(
            ast.parse(textwrap.dedent(inspect.getsource(counter))).body[0]
        ).encode()
    ).hexdigest()
    assert patch.known_function(counter, digest)
    assert counter.value == 0
    assert not patch.known_function(counter, "unknown")
    foreign = FunctionType(
        counter.__code__.replace(co_consts=(*counter.__code__.co_consts, "changed")),
        counter.__globals__,
    )
    assert not patch.known_function(foreign, digest)
    assert not patch.known_function(len, digest)


def test_lazy_dispatch_and_error(stub_module, monkeypatch):
    state = SimpleNamespace(cuda=0, musa=0, error=None)

    def original():
        state.cuda -= 1

    def native():
        if state.error:
            raise state.error
        state.musa -= 1

    original.__module__ = "torch.compiler"
    native.__module__ = "torch_musa._inductor.musagraph_trees"
    module = stub_module(native.__module__, mark_step_begin=native)
    stub_module("torch_musa._inductor", musagraph_trees=module)
    monkeypatch.setattr(torch, "musa", object(), raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(
        patch, "known_function", lambda fn, digest: fn in (original, native)
    )
    monkeypatch.setattr(patch.compat, "module_source_contains", lambda *args: True)
    wrapped = patch.replace_marker(original)
    assert state.cuda == state.musa == 0
    assert inspect.signature(wrapped, follow_wrapped=False) == inspect.signature(
        original
    )
    assert wrapped() is None and wrapped() is None
    assert state.musa == -2 and state.cuda == 0
    with pytest.raises(TypeError):
        wrapped(1)
    state.error = RuntimeError("native marker failure")
    with pytest.raises(RuntimeError) as error:
        wrapped()
    assert error.value is state.error and state.cuda == 0
    monkeypatch.setattr(torch.version, "cuda", "12.0")
    assert patch.replace_marker(original) is None
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.version, "hip", "6.2")
    assert patch.replace_marker(original) is None
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(patch.compat, "module_source_contains", lambda *args: False)
    assert patch.replace_marker(original) is None
    monkeypatch.setattr(patch.compat, "module_source_contains", lambda *args: True)
    monkeypatch.setattr(patch, "known_function", lambda fn, digest: fn is original)
    fresh = patch.replace_marker(original)
    with pytest.raises(RuntimeError, match="differs from the audited"):
        fresh()
    assert state.musa == -2 and state.cuda == 0
    monkeypatch.setattr(original, "__module__", "third_party")
    assert patch.replace_marker(original) is None


@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("torch-musa", "2.8.0", False),
        ("torch-musa", "2.9.0rc1", False),
        ("torch-musa", "2.9.0.post1", True),
        ("torch-musa", "2.9.1", True),
    ],
)
def test_gates_and_undo(engine, stub_module, monkeypatch, package, version, allowed):
    versions = {"torch": "2.9.0.post1", "torch-musa": "2.9.0.post1"}
    versions[package] = version
    monkeypatch.setattr(patch.compat, "distribution_version", versions.get)
    before, after = object(), object()
    module = stub_module("marker_gate", marker=before)
    factory = Mock(return_value=after)
    engine.register(
        [replace(patch.PATCHES[0], target="marker_gate:marker", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and module.marker is after
        engine.uninstall()
        assert module.marker is before
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert module.marker is before
        factory.assert_not_called()
