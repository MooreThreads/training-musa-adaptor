"""Selective GDN regions: layouts, precision and rejection contracts."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.ops import qwen35_gdn_compile as ops
from training_musa_adaptor.patches.transformers import qwen35_gdn_compile as patch


@pytest.mark.parametrize("layout", ["hf", "mcore"])
def test_prepare_preserves_head_order_and_gradients(layout):
    # Two K heads, four V heads. Each coordinate is identifiable.
    source = (
        torch.arange(2 * 3 * 24.0, dtype=torch.float32).view(2, 3, 24).requires_grad_()
    )
    q, k, v = ops.prepare_qkv_for_gdn(source, 4, 16, 2, 4, layout)
    if layout == "hf":
        expected_q = source[:, :, :4].view(2, 3, 2, 2)
        expected_k = source[:, :, 4:8].view(2, 3, 2, 2)
        expected_v = source[:, :, 8:].view(2, 3, 4, 4)
    else:
        groups = source.view(2, 3, 2, 12)
        expected_q = groups[:, :, :, :2]
        expected_k = groups[:, :, :, 2:4]
        expected_v = groups[:, :, :, 4:].reshape(2, 3, 4, 4)
    for got, want in zip((q, k), (expected_q, expected_k), strict=True):
        torch.testing.assert_close(got[:, :, ::2], want, rtol=0, atol=0)
        torch.testing.assert_close(got[:, :, 1::2], want, rtol=0, atol=0)
    torch.testing.assert_close(v, expected_v, rtol=0, atol=0)
    (q.sum() + k.sum() + v.sum()).backward()
    expected_grad = torch.ones_like(source)
    if layout == "hf":
        expected_grad[:, :, :8] = 2
    else:
        expected_grad.view(2, 3, 2, 12)[:, :, :, :4] = 2
    torch.testing.assert_close(source.grad, expected_grad, rtol=0, atol=0)


def test_decay_preserves_hf_and_mcore_exp_precision():
    a_log = torch.tensor([1.1, 2.2], dtype=torch.bfloat16, requires_grad=True)
    dt = torch.tensor([0.1, 0.2], requires_grad=True)
    a = torch.tensor([[[0.25, -0.5]]], dtype=torch.bfloat16, requires_grad=True)
    b = torch.tensor([[[0.5, 1.5]]], dtype=torch.bfloat16, requires_grad=True)
    hf, beta = ops.compute_g_and_beta(a_log, dt, a, b, True)
    core, _ = ops.compute_g_and_beta(a_log, dt, a, b, False)
    torch.testing.assert_close(
        hf, -a_log.float().exp() * torch.log1p((a.float() + dt).exp())
    )
    torch.testing.assert_close(core, -a_log.exp() * torch.log1p((a.float() + dt).exp()))
    assert not torch.equal(hf, core)
    assert beta.dtype == b.dtype
    (hf.sum() + beta.float().sum()).backward()
    assert all(
        t.grad is not None and torch.isfinite(t.grad).all() for t in (a_log, dt, a, b)
    )


def test_norm_fp64_reference_and_compiler_errors():
    torch.manual_seed(10)
    x, gate, weight = [
        torch.randn(shape, requires_grad=True) for shape in ((7, 16), (7, 16), (16,))
    ]
    got = ops.apply_gated_rmsnorm(x, gate, weight, 1e-6, "hf")
    ref_x, ref_g, ref_w = [
        t.detach().double().requires_grad_() for t in (x, gate, weight)
    ]
    denominator = (torch.einsum("ij,ij->i", ref_x, ref_x) / 16 + 1e-6).sqrt()[:, None]
    expected = ref_x / denominator * ref_w * ref_g / (1 + (-ref_g).exp())
    got.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(got.double(), expected, rtol=1e-5, atol=1e-6)
    for a, b in zip((x, gate, weight), (ref_x, ref_g, ref_w), strict=True):
        torch.testing.assert_close(a.grad.double(), b.grad, rtol=1e-5, atol=1e-6)
    failure = RuntimeError("compiler unavailable")
    compiler = Mock(side_effect=failure)
    with pytest.raises(RuntimeError) as caught:
        ops.make_helpers(compiler, 256, 512, 128, 128, 1e-6)
    assert caught.value is failure and compiler.call_count == 1


def test_unknown_source_compiler_and_cpu_decline(monkeypatch):
    def forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
        return hidden_states

    assert patch.replace_gdn(forward) is None
    forward.__module__ = "transformers.models.qwen3_5.modeling_qwen3_5"
    monkeypatch.setattr(patch, "distribution_version", lambda _: "known")
    monkeypatch.setattr(patch, "native_compile", lambda: None)
    assert patch.replace_gdn(forward) is None
    assert not patch._eligible(SimpleNamespace(), torch.ones(1, 2, 4), None, None, {})
    monkeypatch.setattr(torch, "compile", lambda f: f)
    assert ops.native_compile() is None


def test_norm_declines_unknown_arithmetic():
    def forward(self, hidden_states, gate=None):
        return (hidden_states, gate)

    forward.__module__ = "transformers.models.qwen3_5.modeling_qwen3_5"
    assert patch.replace_norm(forward) is None
    assert patch._ACTIVE.get() is None


def test_bundle_signature_is_bounded_and_compile_error_is_not_retried():
    entries = []

    def compiler(function, **kwargs):
        entry = Mock(side_effect=function)
        entries.append(entry)
        assert kwargs == {
            "fullgraph": True,
            "dynamic": False,
            "options": {"triton.cudagraphs": False},
        }
        return entry

    prepare, _ = ops.make_helpers(compiler, 4, 16, 2, 4, 1e-6)
    first = torch.randn(1, 3, 24)
    decay_args = [torch.randn(4) for _ in range(4)]
    prepare(first, *decay_args)
    prepare(first.clone(), *decay_args)
    prepare(torch.randn(1, 5, 24), *decay_args)
    assert entries[0].call_count == 2
    failure = RuntimeError("compiled execution failed")
    entries[0].side_effect = failure
    with pytest.raises(RuntimeError) as caught:
        prepare(first, *decay_args)
    assert caught.value is failure


@pytest.mark.parametrize(
    "version,allowed",
    [
        ("5.15.1", False),
        ("5.16.0rc1", False),
        ("5.16.0", True),
        ("5.16.1+vendor", True),
        ("5.17.0", True),
    ],
)
def test_gate_requires_binding(version, allowed, engine, stub_module, monkeypatch):
    from dataclasses import replace

    from training_musa_adaptor._engine import compat

    monkeypatch.setattr(
        compat,
        "distribution_version",
        {
            "transformers": version,
            "torch": "2.9.0.post1",
            "torch-musa": "2.9.0.post1",
        }.get,
    )
    norm, gdn = patch.PATCHES[:2]
    original = lambda: None
    norm_cls = type("Qwen3_5RMSNormGated", (), {"forward": original})
    gdn_cls = type("Qwen3_5GatedDeltaNet", (), {"forward": original})
    stub_module(
        "transformers.models.qwen3_5.modeling_qwen3_5",
        Qwen3_5RMSNormGated=norm_cls,
        Qwen3_5GatedDeltaNet=gdn_cls,
    )
    factory = Mock(return_value=object())
    engine.register((replace(norm, replace=factory), replace(gdn, replace=factory)))
    engine.install()
    rows = engine.report()["patches"]
    if allowed:
        assert all(r["status"] == "applied" for r in rows)
        assert factory.call_count == 2
        engine.uninstall()
    else:
        assert all(
            r["status"] == "skipped" and "does not match" in r["detail"] for r in rows
        )
        factory.assert_not_called()
    assert norm_cls.forward is original and gdn_cls.forward is original


@pytest.mark.integration
@pytest.mark.musa
def test_real_hf_selective_compile():
    import os
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env

    if os.environ.get("TMA_RUN_INTEGRATION") != "1":
        pytest.skip("set TMA_RUN_INTEGRATION=1 with the audited Torch/MUSA 2.9 stack")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("qwen35_gdn_compile_smoke.py"))],
        env=integration_env({"TORCH_DEVICE_BACKEND_AUTOLOAD": "0"}),
        text=True,
        capture_output=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count('"event": "GDN_COMPILE_PASS"') == 6


@pytest.mark.parametrize(
    "overrides",
    [
        {"cache": object()},
        {"mask": object()},
        {"kwargs": {"cu_seq_lens_q": object()}},
        {"kwargs": {"padding_free": True}},
        {"kwargs": {"packed_seq_params": object()}},
        {"training": False},
        {"grad_enabled": False},
        {"dtype": torch.float32},
        {"device": "cpu"},
        {"device": "cuda"},
        {"contiguous": False},
    ],
)
def test_preflight_rejects_before_device_query(overrides, monkeypatch):
    class Tensor:
        device = SimpleNamespace(type=overrides.get("device", "musa"))
        dtype = overrides.get("dtype", torch.bfloat16)
        ndim = 3
        shape = (1, 64, 128)

        def is_contiguous(self):
            return overrides.get("contiguous", True)

    monkeypatch.setattr(torch, "Tensor", Tensor)
    monkeypatch.setattr(
        torch, "is_grad_enabled", lambda: overrides.get("grad_enabled", True)
    )
    model = SimpleNamespace(training=overrides.get("training", True))
    assert not patch._eligible(
        model,
        Tensor(),
        overrides.get("cache"),
        overrides.get("mask"),
        overrides.get("kwargs", {}),
    )


def test_musa_sigmoid_keeps_saved_bf16_backward_rounding():
    sigmoid = ops.make_musa_sigmoid()
    value = torch.linspace(-5, 5, 257, dtype=torch.bfloat16).requires_grad_()
    grad = torch.linspace(-1, 1, 257, dtype=torch.bfloat16)
    output = sigmoid(value)
    output.backward(grad)
    # Independent explicit rounding at each native low-precision intermediate.
    saved = output.detach().float()
    first = (grad.float() * saved).bfloat16().float()
    sub = (1.0 - saved).bfloat16().float()
    expected = (first * sub).bfloat16()
    torch.testing.assert_close(value.grad, expected, rtol=0, atol=0)


@pytest.mark.parametrize("batch", [1, 2])
def test_paired_l2_and_native_decay_use_one_compile_region(batch):
    compiler = Mock(side_effect=lambda fn, **kwargs: fn)
    normalize = Mock(side_effect=lambda x: torch.nn.functional.normalize(x, dim=-1))
    decay = Mock(wraps=ops.compute_g_and_beta)
    (prepare,) = ops.make_helpers(
        compiler,
        4,
        16,
        2,
        4,
        1e-6,
        layout="mcore",
        normalize=normalize,
        decay_function=decay,
        include_norm=False,
        emulate_precision_casts=True,
        sigmoid=ops.make_musa_sigmoid(),
        pair_l2=True,
    )
    assert compiler.call_count == 1
    for call in compiler.call_args_list:
        assert call.kwargs["options"] == {
            "triton.cudagraphs": False,
            "emulate_precision_casts": True,
        }
    mixed = torch.randn(batch, 3, 24, requires_grad=True)
    reference = mixed.detach().clone().requires_grad_()
    grouped = reference.view(batch, 3, 2, 12)
    expected = (
        torch.nn.functional.normalize(grouped[..., :2], dim=-1).repeat_interleave(
            2, dim=2
        ),
        torch.nn.functional.normalize(grouped[..., 2:4], dim=-1).repeat_interleave(
            2, dim=2
        ),
        grouped[..., 4:].reshape(batch, 3, 4, 4),
    )
    a_log, dt, alpha, beta = [
        torch.randn(shape, requires_grad=True)
        for shape in ((4,), (4,), (batch, 3, 4), (batch, 3, 4))
    ]
    outputs = prepare(mixed, a_log, dt, alpha, beta)
    assert normalize.call_count == 1 and normalize.call_args.args[0].shape == (
        batch * 2,
        3,
        2,
        2,
    )
    decay.assert_called_once()
    for actual, wanted in zip(outputs[:3], expected, strict=True):
        torch.testing.assert_close(actual, wanted)
    sum(t.sum() for t in outputs).backward()
    sum(t.sum() for t in expected).backward()
    torch.testing.assert_close(mixed.grad, reference.grad)
    assert all(
        t.grad is not None and torch.isfinite(t.grad).all()
        for t in (mixed, a_log, dt, alpha, beta)
    )
