"""Placement metadata is descriptive; loading budgets and hooks stay upstream."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.conftest import integration_env
from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches.transformers import model_loading as patch


@pytest.mark.parametrize(
    "device_map,publish",
    [
        ({"": "cpu"}, True),
        ({"a": 0, "b": 0}, True),
        ({"": "musa:0"}, True),
        ({"": torch.device("cpu")}, True),
        (None, False),
        ({}, False),
        ({"": "disk"}, False),
        ({"a": 0, "b": "cpu"}, False),
    ],
)
def test_finalizer_only_publishes_actual_single_device_map(
    monkeypatch, device_map, publish
):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    model, config, info = (
        SimpleNamespace(),
        SimpleNamespace(device_map=device_map),
        object(),
    )
    result = object()
    original = Mock(return_value=result)
    wrapped = patch.replace_finalize_device_map(staticmethod(original))
    assert isinstance(wrapped, staticmethod)
    assert wrapped.__func__(model, config, info) is result
    original.assert_called_once_with(model, config, info)
    if publish:
        assert (
            model.hf_device_map == device_map and model.hf_device_map is not device_map
        )
    else:
        assert not hasattr(model, "hf_device_map")
    third_party = object()
    model.hf_device_map = third_party
    wrapped.__func__(model, config, info)
    assert model.hf_device_map is third_party


def test_finalizer_keeps_failure_and_declines_without_device(monkeypatch):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    error = ValueError("invalid checkpoint")
    model = SimpleNamespace()
    wrapped = patch.replace_finalize_device_map(Mock(side_effect=error))
    with pytest.raises(ValueError) as caught:
        wrapped(model, SimpleNamespace(device_map={"": "cpu"}), object())
    assert caught.value is error and not hasattr(model, "hf_device_map")
    monkeypatch.setattr(torch.musa, "is_available", lambda: False)
    assert patch.replace_finalize_device_map(Mock()) is None


@pytest.mark.parametrize(
    "package,version",
    [("transformers", "5.16.0"), ("transformers", "5.20.0"), ("torch-musa", "2.9.1")],
)
@pytest.mark.parametrize(
    "patch_id",
    [
        "transformers.loading.single-device-map-metadata",
        "transformers.loading.single-device-map-layers-boundary",
    ],
)
def test_loading_gate_rejects_before_mutation(
    engine, stub_module, monkeypatch, package, version, patch_id
):
    versions = {"transformers": "5.16.1", "torch-musa": "2.7.1"}
    versions[package] = version
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    original = object()
    target = stub_module("loading_gate_target", finalize=original)
    factory = Mock()
    engine.register(
        [
            replace(
                next(p for p in patch.PATCHES if p.id == patch_id),
                target="loading_gate_target:finalize",
                replace=factory,
            )
        ]
    )
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "skipped" and "does not match" in record["detail"]
    assert target.finalize is original
    factory.assert_not_called()


@pytest.mark.musa
@pytest.mark.parametrize("only_layers", [False, True])
def test_real_single_device_metadata_and_dispatch(only_layers):
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = Path(__file__).with_name("transformers_device_map_smoke.py")
    expected = (
        "transformers.loading.single-device-map-layers-boundary"
        if only_layers
        else "transformers.loading.single-device-map-metadata"
    )
    env = integration_env(
        {"TRAINING_MUSA_ADAPTOR_ONLY": expected + ",torch.cuda.compat-layer"}
        if only_layers
        else {}
    )
    result = subprocess.run(
        [sys.executable, str(script), "--expected-patch", expected],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode == 77:
        pytest.skip("no visible MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"status": "passed"' in result.stdout


def test_finalizer_alias_is_idempotent_and_restores_descriptor(
    engine, stub_module, monkeypatch
):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    monkeypatch.setattr(
        _compat,
        "distribution_version",
        lambda name: {"transformers": "5.16.1", "torch-musa": "2.7.1"}[name],
    )
    original = staticmethod(lambda model, config, info: info)

    class Owner:
        finalize = original

    stub_module("loading_alias_a", Owner=Owner)
    stub_module("loading_alias_b", Owner=Owner)
    stub_module("loading_alias_c", Owner=Owner)
    engine.register(
        [
            replace(item, target=f"loading_alias_{suffix}:Owner.finalize")
            for item, suffix in zip(
                [
                    p
                    for p in patch.PATCHES
                    if p.id
                    in {
                        "transformers.loading.single-device-map-metadata",
                        "transformers.loading.single-device-map-qwen4-boundary",
                        "transformers.loading.single-device-map-layers-boundary",
                    }
                ],
                ("a", "b", "c"),
                strict=True,
            )
        ]
    )
    engine.install()
    assert Owner.finalize.__wrapped__ is original.__func__
    assert patch.replace_finalize_device_map(Owner.__dict__["finalize"]) is None
    engine.uninstall()
    assert Owner.__dict__["finalize"] is original


@pytest.mark.parametrize("classes", ["Missing", ["Missing"], ("Missing",), {"Missing"}])
@pytest.mark.parametrize("positional", [False, True])
def test_absent_no_split_preserves_budget_and_policy(monkeypatch, classes, positional):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    monkeypatch.setattr(torch.version, "cuda", None)
    model = torch.nn.Sequential(torch.nn.Linear(3, 4))
    model._no_split_modules = classes
    memory = {0: 40, 1: 80, "cpu": 1000}
    quantizer = object()
    calls = []

    def original(
        model,
        max_memory=None,
        no_split_module_classes=None,
        hf_quantizer=None,
        low_zero=False,
    ):
        calls.append(
            (model, max_memory, no_split_module_classes, hf_quantizer, low_zero)
        )
        return max_memory

    wrapped = patch.replace_empty_no_split_balance(original)
    if positional:
        result = wrapped(model, memory, classes, quantizer, True)
    else:
        result = wrapped(
            model,
            max_memory=memory,
            no_split_module_classes=classes,
            hf_quantizer=quantizer,
            low_zero=True,
        )
    assert result is memory and memory == {0: 40, 1: 80, "cpu": 1000}
    assert calls == [(model, memory, [], quantizer, True)]
    assert model._no_split_modules is classes


@pytest.mark.parametrize("classes", [None, [], ["Linear"], ["Missing", "Linear"]])
def test_present_no_split_and_errors_preserved(monkeypatch, classes):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    monkeypatch.setattr(torch.version, "cuda", None)
    model = torch.nn.Sequential(torch.nn.Linear(3, 4))
    calls = []
    error = ValueError("invalid original budget")

    def original(
        model,
        max_memory=None,
        no_split_module_classes=None,
        hf_quantizer=None,
        low_zero=False,
    ):
        calls.append(no_split_module_classes)
        raise error

    wrapped = patch.replace_empty_no_split_balance(original)
    with pytest.raises(ValueError) as caught:
        wrapped(model, no_split_module_classes=classes)
    assert caught.value is error and len(calls) == 1 and calls[0] is classes
    monkeypatch.setattr(torch.musa, "is_available", lambda: False)
    assert patch.replace_empty_no_split_balance(original) is None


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
        ("torch-musa", "2.7.2", True),
        ("torch-musa", "2.8.0", False),
        ("torch-musa", "2.9.0.post1", True),
        ("torch-musa", "2.10.0", False),
        ("torch-musa", "2.9.1", False),
    ],
)
def test_empty_no_split_gate(
    engine, stub_module, monkeypatch, package, version, allowed
):
    versions = {"transformers": "5.16.1", "torch-musa": "2.7.1"}
    versions[package] = version
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    target = stub_module("empty_no_split_gate", balance=object())
    old, new = target.balance, object()
    factory = Mock(return_value=new)
    spec = next(
        p
        for p in patch.PATCHES
        if p.id == "transformers.loading.empty-no-split-balance"
    )
    engine.register(
        [replace(spec, target="empty_no_split_gate:balance", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.balance is new
        factory.assert_called_once_with(old)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.balance is old
        factory.assert_not_called()


def test_balance_installs_before_fallback_capture():
    ids = [p.id for p in patch.PATCHES]
    assert ids.index("transformers.loading.empty-no-split-balance") < ids.index(
        "transformers.loading.offload-bfs-fallback"
    )
