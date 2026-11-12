"""Guard the optional BFS planner without changing placement constraints."""

import types
from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from tests.conftest import integration_env
from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches.transformers import model_loading


@pytest.fixture
def setup_planner(monkeypatch, stub_module):
    monkeypatch.setattr(
        torch, "musa", types.SimpleNamespace(is_available=lambda: True), raising=False
    )
    monkeypatch.setattr(torch.version, "cuda", None)
    sizes = {"": 800, "large": 512, "middle": 256, "small": 32}
    original_map = {"": "cpu"}
    candidate = {"small": 0, "large": "cpu", "middle": "cpu"}
    package = stub_module("accelerate", __path__=[])
    utilities = stub_module("accelerate.utils", __path__=[])
    package.utils = utilities
    provider = stub_module(
        "accelerate.utils.modeling",
        find_tied_parameters=Mock(return_value=[]),
        compute_module_sizes=Mock(return_value=dict(sizes)),
        infer_auto_device_map=Mock(return_value=candidate),
    )

    utilities.modeling = provider

    balance = Mock(side_effect=lambda model, max_memory, **kwargs: dict(max_memory))

    def original(model, device_map, max_memory, hf_quantizer):
        return original_map

    original = types.FunctionType(
        original.__code__,
        dict(
            original.__globals__,
            compute_module_sizes=lambda *a, **kw: (sizes, {}),
            get_balanced_memory=balance,
        ),
        argdefs=original.__defaults__,
        closure=original.__closure__,
    )
    model = types.SimpleNamespace(
        all_tied_weights_keys={}, _no_split_modules=[], modules=lambda: []
    )
    return types.SimpleNamespace(
        call=model_loading.replace_offload_fallback(original),
        original=original,
        model=model,
        provider=provider,
        sizes=sizes,
        baseline=original_map,
        candidate=candidate,
        balance=balance,
    )


@pytest.mark.parametrize("no_split", [{"Block"}, "Block"])
@pytest.mark.parametrize("mode", ["auto", "balanced", "balanced_low_0"])
def test_candidate_preserves_budget_and_options(setup_planner, no_split, mode):
    s = setup_planner
    s.model._no_split_modules = no_split
    budget = {0: 600, "cpu": 2000}
    assert (
        s.call(s.model, device_map=mode, max_memory=budget, hf_quantizer=None)
        is s.candidate
    )
    s.balance.assert_called_once_with(
        s.model,
        max_memory=budget,
        no_split_module_classes=no_split,
        hf_quantizer=None,
        low_zero=(mode == "balanced_low_0"),
    )
    s.provider.infer_auto_device_map.assert_called_once_with(
        s.model,
        max_memory=budget,
        no_split_module_classes=["Block"],
        offload_buffers=False,
        clean_result=True,
        fallback_allocation=True,
    )
    assert budget == {0: 600, "cpu": 2000}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_memory": {"cpu": 2000}},
        {"max_memory": None},
        {"hf_quantizer": object()},
        {"device_map": "sequential"},
        {"device_map": {"": "cpu"}},
    ],
)
def test_ineligible_plan_stays_original(setup_planner, kwargs):
    s = setup_planner
    options = dict(
        device_map="auto", max_memory={0: 600, "cpu": 2000}, hf_quantizer=None
    )
    options.update(kwargs)
    assert s.call(s.model, **options) is s.baseline
    s.provider.infer_auto_device_map.assert_not_called()


def test_active_no_placement_and_mismatched_sizes_decline(setup_planner):
    s = setup_planner
    s.model.modules = lambda: [torch.nn.Linear(2, 2)]
    s.model._no_split_modules = {"Linear"}
    s.model._no_placement_params = {"weight"}
    assert s.call(s.model, "auto", max_memory={0: 600}, hf_quantizer=None) is s.baseline
    s.provider.infer_auto_device_map.assert_not_called()
    s.model._no_placement_params = None
    s.provider.compute_module_sizes.return_value = {"": 1}
    assert s.call(s.model, "auto", max_memory={0: 600}, hf_quantizer=None) is s.baseline
    s.provider.compute_module_sizes.assert_called_once()
    s.provider.infer_auto_device_map.assert_not_called()


def test_declared_ties_and_later_helpers_stay_upstream(setup_planner):
    s = setup_planner
    s.model.all_tied_weights_keys = {"b": "a"}
    assert s.call(s.model, "auto", max_memory={0: 600}, hf_quantizer=None) is s.baseline
    s.provider.infer_auto_device_map.assert_not_called()
    s.model.all_tied_weights_keys = {}
    s.original.__globals__["get_balanced_memory"] = lambda *a, **kw: {0: 9999}
    assert s.call(s.model, "auto", max_memory={0: 600}, hf_quantizer=None) is s.baseline
    s.provider.infer_auto_device_map.assert_not_called()


def test_no_improvement_and_errors(setup_planner):
    s = setup_planner
    s.provider.infer_auto_device_map.return_value = {"empty": 0, "large": "cpu"}
    assert s.call(s.model, "auto", max_memory={0: 600}, hf_quantizer=None) is s.baseline
    s.provider.infer_auto_device_map.side_effect = RuntimeError("planner error")
    with pytest.raises(RuntimeError, match="planner error"):
        s.call(s.model, "auto", max_memory={0: 600}, hf_quantizer=None)
    assert s.provider.infer_auto_device_map.call_count == 2


@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("accelerate", "1.11.0", False),
        ("accelerate", "1.12.0", True),
        ("accelerate", "1.13.0", True),
        ("accelerate", "1.14.0", True),
        ("accelerate", "1.15.0", True),
        ("accelerate", "1.16.0", False),
        ("transformers", "5.16.0", False),
        ("transformers", "5.16.1rc1", False),
        ("transformers", "5.16.1+vendor", True),
        ("transformers", "5.17.0", True),
        ("transformers", "5.19.0", True),
        ("transformers", "5.20.0", False),
        ("torch-musa", "2.7.2", True),
        ("torch-musa", "2.8.0", False),
        ("torch-musa", "2.9.0.post1", True),
        ("torch-musa", "2.10.0", False),
    ],
)
def test_fallback_gate(engine, stub_module, monkeypatch, package, version, allowed):
    versions = {"accelerate": "1.12.0", "transformers": "5.16.1", "torch-musa": "2.7.1"}
    versions[package] = version
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    target = stub_module("fallback_gate_target", value=object())
    old, new = target.value, object()
    factory = Mock(return_value=new)
    spec = next(
        p
        for p in model_loading.PATCHES
        if p.id == "transformers.loading.offload-bfs-fallback"
    )
    engine.register(
        [replace(spec, target="fallback_gate_target:value", replace=factory)]
    )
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
def test_real_budgets_ties_and_no_mutation():
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = Path(__file__).with_name("offload_fallback_smoke.py")
    env = integration_env()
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
    assert result.stdout.count('"status": "passed"') == 4


@pytest.mark.parametrize("candidate", [{"": 0}, {"small": 0}])
def test_incomplete_or_over_budget_candidate_is_rejected(setup_planner, candidate):
    s = setup_planner
    s.provider.infer_auto_device_map.return_value = candidate
    assert s.call(s.model, "auto", {0: 600, "cpu": 2000}, None) is s.baseline
