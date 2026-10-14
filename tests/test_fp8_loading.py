"""FP8 loading keeps device intent and optional parallel-plan ownership."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.transformers import fp8_loading as patch


@pytest.fixture
def validation(monkeypatch):
    calls, marker = [], object()

    def original(self, *args, **kwargs):
        calls.append((self, args, kwargs))
        return marker

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: None)
    available = Mock(return_value=True)
    monkeypatch.setitem(original.__globals__, "is_accelerate_available", available)
    capability = Mock(side_effect=AssertionError("MUSA must not use NVIDIA SM checks"))
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    quantizer = SimpleNamespace(
        quantization_config=SimpleNamespace(dequantize=False), pre_quantized=False
    )
    return (
        patch.replace_validate_environment(original),
        quantizer,
        calls,
        marker,
        available,
        capability,
    )


@pytest.mark.parametrize("device_map", ["musa", "musa:0", {"": "musa:0"}])
def test_explicit_musa_preserves_quantization(validation, device_map):
    wrapped, quantizer, calls, _, available, capability = validation
    assert wrapped(quantizer, device_map=device_map) is None
    assert not quantizer.quantization_config.dequantize
    assert not calls
    available.assert_called_once_with()
    capability.assert_not_called()


@pytest.mark.parametrize("device_map", [None, "cpu", "cuda:0", "auto", {"": "cpu"}])
def test_other_targets_delegate(validation, device_map):
    wrapped, quantizer, calls, marker, available, _ = validation
    assert wrapped(quantizer, "extra", device_map=device_map) is marker
    assert calls == [(quantizer, ("extra",), {"device_map": device_map})]
    available.assert_not_called()


def test_dequantize_and_unavailable_musa_delegate(validation, monkeypatch):
    wrapped, quantizer, _, marker, _, _ = validation
    quantizer.quantization_config.dequantize = True
    assert wrapped(quantizer, device_map="musa") is marker
    quantizer.quantization_config.dequantize = False
    monkeypatch.setattr(torch.musa, "is_available", lambda: False)
    assert wrapped(quantizer, device_map="musa") is marker


def test_accelerate_and_mixed_offload_errors(validation):
    wrapped, quantizer, _, _, available, _ = validation
    available.return_value = False
    with pytest.raises(ImportError, match="requires accelerate"):
        wrapped(quantizer, device_map="musa")
    available.return_value = True
    for offload in ("cpu", "disk"):
        mapping = {"core": "musa:0", "head": offload}
        with pytest.raises(
            ValueError, match="not supported when the model is quantized on the fly"
        ):
            wrapped(quantizer, device_map=mapping)
        quantizer.pre_quantized = True
        assert wrapped(quantizer, device_map=mapping) is None
        quantizer.pre_quantized = False
    assert quantizer.quantization_config.dequantize is False


@pytest.fixture
def planner(stub_module):
    table = {"custom": {"old": "new"}}
    stub_module(
        "transformers.integrations.finegrained_fp8",
        FP8Experts=SimpleNamespace(_impl_tp_layer_overrides=table),
    )
    original = Mock(return_value=object())
    return patch.replace_update_tp_plan(original), original, table


@pytest.mark.parametrize("mode", [None, "eager", "batched_mm", "grouped_mm"])
def test_missing_override_identity_and_scale_idempotence(planner, mode):
    wrapped, original, _ = planner
    source = {"experts.up": "grouped_gemm", "dense": "colwise"}
    config = SimpleNamespace(
        model_type="test",
        _experts_implementation=mode,
        base_model_tp_plan=source,
        base_model_ep_plan=source,
    )
    assert wrapped(None, config) is config
    expected = {
        "experts.up": "grouped_gemm",
        "experts.up_scale_inv": "grouped_gemm",
        "dense": "colwise",
    }
    assert config.base_model_tp_plan == config.base_model_ep_plan == expected
    assert source == {"experts.up": "grouped_gemm", "dense": "colwise"}
    tp = config.base_model_tp_plan
    wrapped(None, config)
    assert config.base_model_tp_plan is tp
    assert config.base_model_tp_plan == expected
    original.assert_not_called()


def test_custom_mapping_override_delegates(planner):
    wrapped, original, table = planner
    table["custom"] = SimpleNamespace(get=lambda key, default: default)
    config = SimpleNamespace(_experts_implementation="custom")
    assert wrapped(None, config) is original.return_value
    original.assert_called_once_with(None, config)


@pytest.mark.parametrize("overrides", [{}, {"old": "grouped_gemm"}])
def test_registered_override_is_idempotent(planner, overrides):
    wrapped, original, table = planner
    table["custom"] = overrides
    source = {"experts.up": "old" if overrides else "grouped_gemm"}
    config = SimpleNamespace(
        _experts_implementation="custom",
        base_model_tp_plan=source,
        base_model_ep_plan=source,
    )
    assert wrapped(None, config) is config
    expected = {"experts.up": "grouped_gemm", "experts.up_scale_inv": "grouped_gemm"}
    assert config.base_model_tp_plan == config.base_model_ep_plan == expected
    tp, ep = config.base_model_tp_plan, config.base_model_ep_plan
    wrapped(None, config)
    assert config.base_model_tp_plan is tp and config.base_model_ep_plan is ep
    assert config.base_model_tp_plan == expected
    assert "experts.up_scale_inv" not in source
    original.assert_not_called()


def test_qwen3_moe_keeps_expert_plan(planner):
    wrapped, _, table = planner
    cls = type("Qwen3MoeConfig", (), {"model_type": "qwen3_moe"})
    config = cls()
    config._experts_implementation = "custom"
    source = {
        "layers.*.mlp.experts": "old",
        "layers.*.mlp.experts.gate_up_proj": "packed_colwise",
    }
    config.base_model_tp_plan = source
    wrapped(None, config)
    assert config.base_model_tp_plan == {
        "layers.*.mlp.experts": "new",
        "layers.*.mlp.experts.gate_up_proj": "packed_colwise",
    }
    assert source["layers.*.mlp.experts"] == "old"
    assert table == {"custom": {"old": "new"}}


def test_dense_qwen3_weight_and_scale_plan(planner):
    wrapped, _, _ = planner
    config = type(
        "Qwen3Config", (), {"model_type": "qwen3", "_experts_implementation": None}
    )()
    wrapped(None, config)
    plan = config.base_model_tp_plan
    assert len(plan) == 14
    assert plan["layers.*.self_attn.q_proj.weight"] == "colwise"
    assert plan["layers.*.self_attn.q_proj.weight_scale_inv"] == "colwise"
    assert plan["layers.*.self_attn.o_proj.weight"] == "rowwise"
    assert plan["layers.*.mlp.down_proj.weight_scale_inv"] == "rowwise"
    assert all(".experts" not in key for key in plan)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize(
    "package,version",
    [("transformers", "5.15.1"), ("transformers", "5.20.0"), ("torch-musa", "2.8.0")],
)
def test_version_gate_rejection(
    engine, stub_module, monkeypatch, index, package, version
):
    from dataclasses import replace

    from training_musa_adaptor._engine import compat

    versions = {"transformers": "5.16.1", "torch": "2.7.1", "torch-musa": "2.7.1"}
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", lambda name: versions[name])
    target = stub_module("fp8_loading_gate", method=object())
    before, factory = target.method, Mock()
    engine.register(
        [
            replace(
                patch.PATCHES[index], target="fp8_loading_gate:method", replace=factory
            )
        ]
    )
    engine.install()
    result = engine.report()["patches"][0]
    assert result["status"] == "skipped" and "does not match" in result["detail"]
    assert target.method is before
    factory.assert_not_called()


def test_invalid_plan_style_preserves_type_error(planner):
    wrapped, _, _ = planner
    config = SimpleNamespace(
        _experts_implementation=None, base_model_tp_plan={"weight": []}
    )
    with pytest.raises(TypeError):
        wrapped(None, config)


@pytest.mark.skip(
    reason="FP8 hardware validation is temporarily unsupported; see docs/testing.md#fp8-硬件测试"
)
@pytest.mark.musa
@pytest.mark.parametrize(
    "device_map,offload,architecture,scale_fmt",
    [
        ("musa", None, "qwen3", "float"),
        ("auto", None, "qwen3", "float"),
        ("cuda", None, "qwen3", "float"),
        ("musa", "cpu", "qwen3", "float"),
        ("musa", "disk", "qwen3", "float"),
        ("musa", None, "minimax", "ue8m0"),
        ("split", None, "minimax", "ue8m0"),
    ],
)
def test_real_local_checkpoint_recovery(device_map, offload, architecture, scale_fmt):
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("fp8_checkpoint_smoke.py")),
            "--device-map",
            device_map,
            "--architecture",
            architecture,
            "--scale-fmt",
            scale_fmt,
            *(["--offload", offload] if offload else []),
        ],
        env=integration_env(),
        capture_output=True,
        text=True,
        timeout=360,
    )
    if result.returncode == 77:
        pytest.skip("no MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"state_bytes_exact": true' in result.stdout


@pytest.mark.parametrize(
    "device_map", ["auto", "balanced", "balanced_low_0", "sequential", 0, {"": 0}]
)
def test_native_musa_inferred_maps(validation, monkeypatch, device_map):
    wrapped, quantizer, calls, _, _, capability = validation
    monkeypatch.setattr(
        torch.accelerator, "current_accelerator", lambda: SimpleNamespace(type="musa")
    )
    monkeypatch.setattr(torch.version, "cuda", None)
    assert wrapped(quantizer, device_map=device_map) is None
    assert not calls and not quantizer.quantization_config.dequantize
    capability.assert_not_called()


@pytest.mark.parametrize(
    "device_map", ["cuda", "cuda:0", {"": "cuda:0"}, torch.device("cuda", 0)]
)
def test_cuda_spelling_requires_native_alias(validation, monkeypatch, device_map):
    wrapped, quantizer, calls, marker, _, capability = validation
    monkeypatch.setattr(
        torch.accelerator, "current_accelerator", lambda: SimpleNamespace(type="musa")
    )
    monkeypatch.setattr(torch.version, "cuda", None)
    assert wrapped(quantizer, device_map=device_map) is marker
    monkeypatch.setattr(torch.cuda, "is_available", torch.musa.is_available)
    assert wrapped(quantizer, device_map=device_map) is None
    assert len(calls) == 1
    capability.assert_not_called()


@pytest.mark.parametrize(
    "accelerator,cuda_build",
    [("cuda", "12.0"), ("xpu", None), (None, None), ("musa", "12.0")],
)
def test_other_accelerator_or_cuda_build_delegates(
    validation, monkeypatch, accelerator, cuda_build
):
    wrapped, quantizer, calls, marker, _, _ = validation
    current = SimpleNamespace(type=accelerator) if accelerator else None
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: current)
    monkeypatch.setattr(torch.version, "cuda", cuda_build)
    assert wrapped(quantizer, device_map="auto") is marker
    assert len(calls) == 1
    assert not quantizer.quantization_config.dequantize
