"""Dispatch must reject unsupported requests before importing FA3."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from training_musa_adaptor.patches.torch import sdpa_flash as patch


@pytest.mark.parametrize(
    "case",
    [
        "scale_zero",
        "scale_negative",
        "mask",
        "dropout",
        "causal_rectangular",
        "math",
        "efficient",
        "deterministic",
        "cpu",
        "float32",
    ],
)
def test_rejected_calls_delegate(stub_module, monkeypatch, case):
    class Tensor:
        layout = "strided"
        is_nested = False
        ndim = 4
        device = SimpleNamespace(type="musa")
        dtype = "half"
        shape = (1, 8, 16, 256)

        def stride(self, dim):
            return 1

        def numel(self):
            return 32768

    flags = {"flash": True, "math": False, "efficient": False, "cudnn": False}
    torch = stub_module(
        "torch",
        Tensor=Tensor,
        nn=SimpleNamespace(Parameter=Tensor),
        strided="strided",
        float16="half",
        bfloat16="bf16",
        float32="float",
        backends=SimpleNamespace(
            cuda=SimpleNamespace(
                flash_sdp_enabled=lambda: flags["flash"],
                math_sdp_enabled=lambda: flags["math"],
                mem_efficient_sdp_enabled=lambda: flags["efficient"],
                cudnn_sdp_enabled=lambda: flags["cudnn"],
            )
        ),
        are_deterministic_algorithms_enabled=lambda: case == "deterministic",
        is_autocast_enabled=lambda device: False,
    )
    monkeypatch.setattr(patch, "module_source_contains", lambda *args: True)
    q, k, v = Tensor(), Tensor(), Tensor()
    mask = None
    dropout = 0.0
    causal = False
    scale = None
    if case == "scale_zero":
        scale = 0.0
    if case == "scale_negative":
        scale = -0.1
    if case == "mask":
        mask = object()
    if case == "dropout":
        dropout = 0.1
    if case == "causal_rectangular":
        q.shape = (1, 8, 3, 256)
        causal = True
    if case in flags:
        flags[case] = True
    if case == "cpu":
        q.device = SimpleNamespace(type="cpu")
    if case == "float32":
        q.dtype = k.dtype = v.dtype = torch.float32
    original = Mock(return_value=object())
    actual = patch.replace_sdpa(original)(q, k, v, mask, dropout, causal, scale=scale)
    assert actual is original.return_value
    original.assert_called_once_with(
        q, k, v, mask, dropout, causal, scale=scale, enable_gqa=False
    )


@pytest.mark.parametrize("probe", [False, None])
def test_unknown_provider_rejects(stub_module, monkeypatch, probe):
    stub_module("torch")
    monkeypatch.setattr(patch, "module_source_contains", lambda *args: probe)
    assert patch.replace_sdpa(Mock()) is None


@pytest.mark.musa
def test_real_flash256(tmp_path):
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env, write_patch_config

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("sdpa_flash256_smoke.py"))],
        env=integration_env(
            {
                "TRAINING_MUSA_ADAPTOR_CONFIG": write_patch_config(
                    tmp_path,
                    only=[
                        "torch.ops.sdpa.flash-head256-local-fa3",
                        "mate",
                        "torch.musa-graph.relaxed-capture-allocation",
                    ],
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
    assert '"graph_exact": true' in result.stdout


@pytest.mark.parametrize(
    "package,version",
    [
        ("torch-musa", "2.7.0"),
        # The torch_musa window extends to <2.14, so
        # 2.10.0 now admits; the 2.14 boundary and its same-base prerelease
        # stay out.
        ("torch-musa", "2.14"),
        ("torch-musa", "2.14.0rc1"),
        ("flash-attn-3", "0.2.3+musa"),
        ("flash-attn-3", "0.2.7+musa"),
        ("flash-attn-3", "0.2.9+musa"),
        ("mate", "0.2.3"),
        ("mate", "0.2.7"),
        ("mate", "0.2.9"),
    ],
)
def test_gate_rejection(engine, stub_module, monkeypatch, package, version):
    from dataclasses import replace

    from training_musa_adaptor._engine import compat

    versions = {
        "torch": "2.7.1",
        "torch-musa": "2.7.1",
        "flash-attn-3": "0.2.6+musa",
        "mate": "0.2.6",
    }
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", lambda name: versions[name])
    target = stub_module("flash256_gate", sdpa=object())
    before = target.sdpa
    factory = Mock()
    engine.register(
        [replace(patch.PATCHES[0], target="flash256_gate:sdpa", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "skipped" and "does not match" in record["detail"]
    assert target.sdpa is before
    factory.assert_not_called()


@pytest.mark.parametrize(
    "stack",
    [
        ("2.7.1", "0.2.4+musa", "0.2.4"),
        ("2.7.1", "0.2.6+musa", "0.2.6"),
        ("2.9.0.post1", "0.2.8+musa", "0.2.8"),
        # The torch_musa window extends to <2.14;
        # 2.13.0.post1 and its local vendor build both admit (post and
        # local suffixes stay inside range checks).
        ("2.13.0.post1", "0.2.8+musa", "0.2.8"),
        ("2.13.0.post1+ea6d1ac", "0.2.8+musa", "0.2.8"),
    ],
)
def test_gate_accepts_audited_stacks(engine, stub_module, monkeypatch, stack):
    from dataclasses import replace

    from training_musa_adaptor._engine import compat

    torch_version, fa3, mate = stack
    versions = {
        "torch": torch_version,
        "torch-musa": torch_version,
        "flash-attn-3": fa3,
        "mate": mate,
    }
    monkeypatch.setattr(compat, "distribution_version", lambda name: versions[name])
    target = stub_module("flash256_gate_ok", sdpa=object())
    before, after = target.sdpa, object()
    factory = Mock(return_value=after)
    engine.register(
        [replace(patch.PATCHES[0], target="flash256_gate_ok:sdpa", replace=factory)]
    )
    engine.install()
    assert engine.report()["patches"][0]["status"] == "applied"
    assert target.sdpa is after
    factory.assert_called_once_with(before)
    engine.uninstall()
    assert target.sdpa is before


@pytest.fixture
def provider_runtime(stub_module, monkeypatch):
    from contextlib import nullcontext

    class Tensor:
        layout = "strided"
        is_nested = False
        ndim = 4
        device = SimpleNamespace(type="musa")
        dtype = "half"
        shape = (1, 8, 16, 256)

        def stride(self, dim):
            return 1

        def numel(self):
            return 32768

        def to(self, dtype):
            return self

        def transpose(self, a, b):
            return self

    capture = {"active": False}
    stub_module(
        "torch",
        Tensor=Tensor,
        nn=SimpleNamespace(Parameter=Tensor),
        strided="strided",
        float16="half",
        bfloat16="bf16",
        float32="float",
        backends=SimpleNamespace(
            cuda=SimpleNamespace(
                flash_sdp_enabled=lambda: True,
                math_sdp_enabled=lambda: False,
                mem_efficient_sdp_enabled=lambda: False,
                cudnn_sdp_enabled=lambda: False,
            )
        ),
        are_deterministic_algorithms_enabled=lambda: False,
        is_autocast_enabled=lambda device: False,
        autocast=lambda *args, **kwargs: nullcontext(),
        musa=SimpleNamespace(is_current_stream_capturing=lambda: capture["active"]),
    )
    calls = []

    def flash_attn_func(q, k, v, *, softmax_scale, causal):
        calls.append((softmax_scale, causal))
        return q

    flash_attn_func.__module__ = "flash_attn_3.interface"
    module = stub_module("flash_attn_3.interface", flash_attn_func=flash_attn_func)
    stub_module("flash_attn_3", interface=module)
    monkeypatch.setattr(patch, "module_source_contains", lambda *args: True)
    original = Mock(return_value=object())
    return patch.replace_sdpa(original), original, module, calls, Tensor(), capture


def test_provider_replacement_before_and_after_first_call(provider_runtime):
    wrapped, original, module, calls, tensor, _ = provider_runtime
    native = module.flash_attn_func
    module.flash_attn_func = Mock()
    assert wrapped(tensor, tensor, tensor) is original.return_value
    module.flash_attn_func.assert_not_called()
    module.flash_attn_func = native
    assert wrapped(tensor, tensor, tensor, scale=0.125) is tensor
    assert calls == [(0.125, False)]
    module.flash_attn_func = Mock()
    assert wrapped(tensor, tensor, tensor) is original.return_value
    module.flash_attn_func.assert_not_called()
    assert len(calls) == 1


def test_provider_error_is_not_retried(provider_runtime):
    wrapped, original, module, _, tensor, _ = provider_runtime
    error = RuntimeError("vendor JIT failure")
    calls = []

    def flash_attn_func(*args, **kwargs):
        calls.append(1)
        raise error

    flash_attn_func.__module__ = "flash_attn_3.interface"
    module.flash_attn_func = flash_attn_func
    with pytest.raises(RuntimeError) as caught:
        wrapped(tensor, tensor, tensor)
    assert caught.value is error and len(calls) == 1
    original.assert_not_called()


def test_first_capture_refuses_before_import(provider_runtime):
    wrapped, original, _, calls, tensor, capture = provider_runtime
    capture["active"] = True
    with pytest.raises(RuntimeError, match="warmup"):
        wrapped(tensor, tensor, tensor)
    assert not calls
    original.assert_not_called()
