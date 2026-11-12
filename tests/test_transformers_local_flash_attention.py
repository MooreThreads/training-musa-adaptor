"""The local bridge must never silently discard a requested FA2 feature."""

from __future__ import annotations

import inspect
import types

import pytest

from tests.conftest import integration_env
from training_musa_adaptor.ops import attention as _ops_attention
from training_musa_adaptor.patches.transformers import local_flash_attention as patch


@pytest.fixture
def no_mate_backends(monkeypatch):
    # Stub kernels model the pre-0.2.8 keyword contract, independent of the
    # MATE release installed in the test environment.
    monkeypatch.setattr(_ops_attention, "_mate_explicit_backends", lambda: {})


@pytest.fixture
def bridge(stub_module, no_mate_backends):
    class Tensor:
        def __init__(self, shape=(2, 7, 4, 64), dtype="fp16", device="musa"):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = types.SimpleNamespace(type=device)

        def numel(self):
            import math

            return math.prod(self.shape)

    torch = stub_module(
        "torch",
        Tensor=Tensor,
        nn=types.SimpleNamespace(Parameter=type("Parameter", (Tensor,), {})),
        musa=types.SimpleNamespace(
            is_available=lambda: True, is_current_stream_capturing=lambda: False
        ),
        version=types.SimpleNamespace(cuda=None),
        float16="fp16",
        bfloat16="bf16",
        int32="int32",
        are_deterministic_algorithms_enabled=lambda: False,
    )
    calls = []
    # Real MATE returns a Tensor; this no-grad sentinel preserves its minimal contract.
    sentinel = types.SimpleNamespace(requires_grad=False)

    def kernel(*args, **kwargs):
        calls.append((args, kwargs))
        return sentinel

    stub_module("mate", flash_attn_varlen_func=kernel)
    stub_module("flash_attn")
    stub_module("torch.nn.functional")
    original_calls = []

    def original(*args, **kwargs):
        original_calls.append((args, kwargs))
        return (kernel,) * 5

    original = types.FunctionType(
        original.__code__,
        dict(original.__globals__, _pad_input="pad", _unpad_input="unpad"),
        closure=original.__closure__,
    )
    load = patch.replace_local_fa2_imports(original)
    return types.SimpleNamespace(
        load=load,
        torch=torch,
        Tensor=Tensor,
        calls=calls,
        sentinel=sentinel,
        original_calls=original_calls,
        original=original,
    )


@pytest.mark.parametrize("fingerprint", [False, None, True])
@pytest.mark.parametrize("paged", [False, True])
def test_complete_native_package_intercepts_only_audited_musa_shim(
    bridge, stub_module, monkeypatch, fingerprint, paged
):
    native = lambda *a, **k: None
    stub_module(
        "flash_attn",
        flash_attn_func=native,
        flash_attn_varlen_func=native,
        flash_attn_with_kvcache=native,
    )
    monkeypatch.setattr(patch, "module_source_contains", lambda *a: fingerprint)
    functions = bridge.load("paged|flash_attention_2" if paged else "flash_attention_2")
    if fingerprint is True and paged:
        assert functions[2] is None
        assert functions[0] is not bridge.original()[0]
    else:
        assert functions == bridge.original()


def test_dense_forwards_features_and_reports_no_kvcache(bridge):
    dense, varlen, kv, pad, unpad = bridge.load("flash_attention_2")
    q = bridge.Tensor()
    assert (
        dense(
            q,
            q,
            q,
            softmax_scale=0.25,
            causal=True,
            window_size=(2, 0),
            softcap=2.0,
            deterministic=True,
        )
        is bridge.sentinel
    )
    assert len(bridge.calls) == 1
    assert bridge.calls[0][1] == dict(
        softmax_scale=0.25,
        causal=True,
        window_size=(2, 0),
        softcap=2.0,
        deterministic=True,
    )
    assert kv is None
    assert (pad, unpad) == ("pad", "unpad")
    # These explicit parameters make HF forward, instead of silently dropping,
    # unsupported features; the bridge validates them before kernel execution.
    assert {
        "dropout_p",
        "s_aux",
        "window_size",
        "softcap",
        "deterministic",
        "max_seqlen_q",
        "max_seqlen_k",
    } <= set(inspect.signature(varlen).parameters)


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        ({"dropout_p": 0.1}, "dropout"),
        ({"s_aux": object()}, "sinks"),
        ({"return_attn_probs": True}, "probabilities"),
    ],
)
def test_unsupported_feature_never_calls_kernel(bridge, kwargs, reason):
    dense = bridge.load("flash_attention_2")[0]
    q = bridge.Tensor()
    with pytest.raises(NotImplementedError, match=reason):
        dense(q, q, q, **kwargs)
    assert bridge.calls == []


@pytest.mark.parametrize(
    "shape,dtype,reason",
    [
        ((2, 7, 4, 192), "fp16", "widths"),
        ((2, 7, 4, 64), "fp32", "fp16/bf16"),
        ((2, 0, 4, 64), "fp16", "nonempty"),
    ],
)
def test_unverified_metadata_never_calls_kernel(bridge, shape, dtype, reason):
    q = bridge.Tensor(shape, dtype)
    with pytest.raises(NotImplementedError, match=reason):
        bridge.load("flash_attention_2")[0](q, q, q)
    assert bridge.calls == []


def test_varlen_offsets_and_global_determinism(bridge):
    bridge.torch.are_deterministic_algorithms_enabled = lambda: True
    q = bridge.Tensor((8, 4, 64))
    offsets = bridge.Tensor((3,), "int32")
    assert (
        bridge.load("flash_attention_2")[1](q, q, q, offsets, offsets, 5, 5)
        is bridge.sentinel
    )
    assert bridge.calls[0][1]["cu_seqlens_q"] is offsets
    assert bridge.calls[0][1]["max_seqlen_q"] == 5
    assert bridge.calls[0][1]["deterministic"] is True
    offsets.dtype = "int64"
    with pytest.raises(ValueError, match="int32"):
        bridge.load("flash_attention_2")[1](q, q, q, offsets, offsets, 5, 5)
    assert len(bridge.calls) == 1


def test_other_implementations_and_paged_stay_upstream(bridge):
    for name, wrapper in [
        (None, None),
        ("flash_attention_3", None),
        ("org/custom", None),
        ("flash_attention_2", "paged"),
    ]:
        bridge.load(name, wrapper, allow_all_kernels=True)
        assert bridge.original_calls[-1] == (
            (name, wrapper),
            {"allow_all_kernels": True},
        )
    assert bridge.calls == []


def test_complete_native_package_stays_upstream(bridge, stub_module):
    stub_module(
        "flash_attn",
        **{
            name: lambda: None
            for name in (
                "flash_attn_func",
                "flash_attn_varlen_func",
                "flash_attn_with_kvcache",
            )
        },
    )
    bridge.load("flash_attention_2")
    assert len(bridge.original_calls) == 1


def test_kernel_failure_is_not_retried(bridge, stub_module):
    boom = RuntimeError("kernel failure")
    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        raise boom

    stub_module("mate", flash_attn_varlen_func=fail)
    q = bridge.Tensor()
    with pytest.raises(RuntimeError) as caught:
        bridge.load("flash_attention_2")[0](q, q, q)
    assert caught.value is boom
    assert calls == [1]
    assert bridge.original_calls == []


def test_cpu_and_factory_decline(bridge):
    q = bridge.Tensor(device="cpu")
    assert bridge.load("flash_attention_2")[0](q, q, q) is bridge.sentinel
    assert len(bridge.original_calls) == 1
    assert "s_aux" not in bridge.calls[-1][1]
    bridge.torch.musa.is_available = lambda: False
    assert patch.replace_local_fa2_imports(bridge.original) is None


def test_explicit_mate_backends_are_forwarded(bridge, monkeypatch):
    backends = dict(backend="mutlass", bwd_backend="tilelang")
    monkeypatch.setattr(_ops_attention, "_mate_explicit_backends", lambda: backends)
    dense = bridge.load("flash_attention_2")[0]
    q = bridge.Tensor()
    assert dense(q, q, q, softmax_scale=0.25) is bridge.sentinel
    assert bridge.calls[0][1].items() >= backends.items()


@pytest.mark.parametrize("width", [8, 12, 48])
def test_narrow_padding_preserves_scale_values_and_gradients(width, no_mate_backends):
    import torch

    q, k, v = (
        torch.randn(2, 5, 3, width, dtype=torch.float64, requires_grad=True)
        for _ in range(3)
    )

    def reference(q, k, v, softmax_scale):
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
        return ((q @ k.transpose(-1, -2) * softmax_scale).softmax(-1) @ v).transpose(
            1, 2
        )

    result = patch._run_mate(reference, q, k, v, softmax_scale=None)
    expected = reference(q, k, v, width**-0.5)
    torch.testing.assert_close(result, expected)
    grad = torch.randn_like(result)
    actual_grads = torch.autograd.grad(result, (q, k, v), grad, retain_graph=True)
    expected_grads = torch.autograd.grad(expected, (q, k, v), grad)
    for actual, wanted in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, wanted)


@pytest.mark.parametrize(
    "changed,version,accepted",
    [
        (None, None, True),
        ("mate", "0.2.4", True),
        ("mate", "0.2.5", True),
        ("mate", "0.2.7", False),
        ("mate", "0.2.8", True),
        ("mate", "0.2.9", False),
        ("torch-musa", "2.9.0.post1", True),
        ("torch-musa", "2.10.0", False),
        ("transformers", "5.17.0", True),
        ("transformers", "5.19.0", True),
        ("transformers", "5.20.0", False),
        ("torch-musa", "2.9.1", False),
    ],
)
def test_registered_version_gate(
    engine, stub_module, monkeypatch, changed, version, accepted
):
    from dataclasses import replace
    from unittest.mock import Mock

    from training_musa_adaptor._engine import compat as _compat

    versions = {"transformers": "5.16.1", "torch-musa": "2.7.1", "mate": "0.2.6"}
    if changed:
        versions[changed] = version
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    old, new = object(), object()
    target = stub_module("local_flash_gate_target", value=old)
    factory = Mock(return_value=new)
    engine.register(
        [
            replace(
                patch.PATCHES[0],
                target="local_flash_gate_target:value",
                replace=factory,
            )
        ]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if accepted:
        assert record["status"] == "applied"
        assert target.value is new
        factory.assert_called_once_with(old)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.value is old
        factory.assert_not_called()


def test_mate_reduction_gradient_is_contiguous_without_changing_values():
    import torch

    class ContiguousBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v):
            return q + k + v

        @staticmethod
        def backward(ctx, grad):
            if grad.stride(-1) != 1:
                raise ValueError("dout must have contiguous last dimension")
            return grad, grad, grad

    def backend(q, k, v, **kwargs):
        return ContiguousBackward.apply(q, k, v)

    values = [torch.randn(1, 3, 2, 64, requires_grad=True) for _ in range(3)]
    with pytest.raises(ValueError, match="contiguous last dimension"):
        backend(*values).sum().backward()
    result = patch._run_mate(backend, *values, softmax_scale=None)
    result.sum().backward()
    for value in values:
        torch.testing.assert_close(value.grad, torch.ones_like(value), rtol=0, atol=0)


@pytest.mark.musa
def test_real_mate_reduction_gradients():
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    if (
        importlib.util.find_spec("torch_musa") is None
        or importlib.util.find_spec("mate") is None
    ):
        pytest.skip("MUSA/MATE unavailable")
    script = Path(__file__).with_name("mate_reduction_smoke.py")
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    env["TRAINING_MUSA_ADAPTOR_ONLY"] = "mate"
    env["PYTHONPATH"] = (
        str(script.parents[1] / "src") + os.pathsep + env.get("PYTHONPATH", "")
    )
    # Cold TileLang JIT for MATE backward kernels exceeds 3 minutes on a fresh
    # cache (2026-11-11: two runs timed out at 180s mid-compile with kernels
    # still completing; a warm-cache run finishes in 24s). Budget like the GDN
    # hardware smoke instead of guessing a cold-compile deadline.
    result = subprocess.run(
        [sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    if result.returncode == 77:
        pytest.skip("no visible MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count('"status": "passed"') == 4


def test_paged_preload_and_exact_wrapper_use_local_varlen(bridge, stub_module):
    def wrapper(*args):
        return None

    stub_module(
        "transformers.integrations.flash_paged", paged_attention_forward=wrapper
    )
    for requested_wrapper in (None, wrapper):
        functions = bridge.load("paged|flash_attention_2", requested_wrapper)
        assert functions[2] is None  # no fused KV updater is advertised
        q = bridge.Tensor((8, 4, 64))
        offsets = bridge.Tensor((3,), "int32")
        assert functions[1](q, q, q, offsets, offsets, 5, 5) is bridge.sentinel
    assert not bridge.original_calls
    bridge.load("paged|flash_attention_2", object())
    assert len(bridge.original_calls) == 1


def test_paged_graph_scope_and_unverified_features_rejected(bridge):
    q = bridge.Tensor((8, 4, 64))
    offsets = bridge.Tensor((3,), "int32")
    varlen = bridge.load("paged|flash_attention_2")[1]
    bridge.torch.musa.is_current_stream_capturing = lambda: True
    bridge.torch.is_grad_enabled = lambda: False
    assert varlen(q, q, q, offsets, offsets, 5, 5) is bridge.sentinel
    bridge.calls.clear()
    for options in ({"window_size": (2, 0)}, {"softcap": 2.0}):
        with pytest.raises(NotImplementedError, match="full attention"):
            varlen(q, q, q, offsets, offsets, 5, 5, **options)
    narrow = bridge.Tensor((8, 4, 32))
    with pytest.raises(NotImplementedError, match="64 or 128"):
        varlen(narrow, narrow, narrow, offsets, offsets, 5, 5)
    bridge.torch.is_grad_enabled = lambda: True
    with pytest.raises(NotImplementedError, match="eager"):
        varlen(q, q, q, offsets, offsets, 5, 5)
    assert not bridge.calls


@pytest.mark.musa
def test_real_paged_fa2_graph_replay():
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    if (
        importlib.util.find_spec("torch_musa") is None
        or importlib.util.find_spec("mate") is None
    ):
        pytest.skip("MUSA/MATE unavailable")
    script = Path(__file__).with_name("paged_fa2_graph_smoke.py")
    env = integration_env()
    result = subprocess.run(
        [sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    if result.returncode == 77:
        pytest.skip("no visible MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count('"status": "passed"') == 12


@pytest.mark.musa
def test_real_paged_fa2_generation_matches_ordinary():
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    if (
        importlib.util.find_spec("torch_musa") is None
        or importlib.util.find_spec("mate") is None
    ):
        pytest.skip("MUSA/MATE unavailable")
    script = Path(__file__).with_name("paged_fa2_generation_smoke.py")
    env = integration_env()
    result = subprocess.run(
        [sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    if result.returncode == 77:
        pytest.skip("no visible MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count('"status": "passed"') == 2
