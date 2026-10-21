"""Default-device reset preserves local contexts and normal query delegation."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.torch import device as patch


@pytest.fixture
def native_query(stub_module, monkeypatch):
    from torch.overrides import _get_current_function_mode_stack
    from torch.utils._device import DeviceContext

    # A prior TE import can replace the process-wide query. Exercise the
    # audited native contract independently; real import orders have smokes.
    runtime = stub_module(
        "torch",
        __file__="native_device_contract.py",
        device=torch.device,
        _GLOBAL_DEVICE_CONTEXT=SimpleNamespace(),
        _get_current_function_mode_stack=_get_current_function_mode_stack,
        DeviceContext=DeviceContext,
    )
    exec(
        compile(
            "def get_default_device():\n"
            "    for mode in reversed(_get_current_function_mode_stack()):\n"
            "        if isinstance(mode, DeviceContext): return mode.device\n"
            "    if hasattr(_GLOBAL_DEVICE_CONTEXT, 'device_context'):\n"
            "        return _GLOBAL_DEVICE_CONTEXT.device_context.device\n"
            "    return device('cpu')\n",
            runtime.__file__,
            "exec",
        ),
        vars(runtime),
    )
    monkeypatch.setattr(patch.compat, "module_source_contains", lambda *a: True)
    return runtime


def test_reset_and_nested_contexts_keep_native_semantics(monkeypatch, native_query):
    monkeypatch.setattr(
        native_query, "_GLOBAL_DEVICE_CONTEXT", SimpleNamespace(device_context=None)
    )
    wrapped = patch.replace_default_device_reset(native_query.get_default_device)
    assert wrapped() == torch.device("cpu")
    with torch.device("meta"):
        assert wrapped() == torch.device("meta")
        with torch.device("cpu"):
            assert wrapped() == torch.device("cpu")
        assert wrapped() == torch.device("meta")
    assert wrapped() == torch.device("cpu")
    with pytest.raises(TypeError):
        wrapped("cpu")


@pytest.mark.parametrize(
    "context,expected",
    [
        (SimpleNamespace(), "cpu"),
        (
            SimpleNamespace(
                device_context=SimpleNamespace(device=torch.device("cpu:3"))
            ),
            "cpu:3",
        ),
    ],
)
def test_ordinary_state_delegates(monkeypatch, native_query, context, expected):
    monkeypatch.setattr(native_query, "_GLOBAL_DEVICE_CONTEXT", context)
    assert patch.replace_default_device_reset(
        native_query.get_default_device
    )() == torch.device(expected)


def test_foreign_query_is_not_wrapped(monkeypatch):
    monkeypatch.setattr(patch.compat, "module_source_contains", lambda *a: True)
    assert patch.replace_default_device_reset(lambda: "foreign") is None


@pytest.mark.parametrize("source", [False, None])
def test_unknown_source_is_not_modified(monkeypatch, source):
    monkeypatch.setattr(patch.compat, "module_source_contains", lambda *a: source)
    assert patch.replace_default_device_reset(Mock()) is None


@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("torch", "2.8.0", False),
        ("torch", "2.9.0.post1", True),
        ("torch", "2.9.1", False),
        ("torch-musa", "2.8.0", False),
        ("torch-musa", "2.9.0.post1", True),
        ("torch-musa", "2.9.1", False),
    ],
)
def test_version_gates(engine, stub_module, monkeypatch, package, version, allowed):
    versions = {"torch": "2.9.0.post1", "torch-musa": "2.9.0.post1"}
    versions[package] = version
    monkeypatch.setattr(patch.compat, "distribution_version", versions.get)
    before, after = object(), object()
    target = stub_module("default_device_gate", query=before)
    factory = Mock(return_value=after)
    engine.register(
        [replace(patch.PATCHES[0], target="default_device_gate:query", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.query is after
        factory.assert_called_once_with(before)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.query is before
        factory.assert_not_called()
