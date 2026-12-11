"""Scoped promotion must not replace public operators or perturb other work."""

from types import SimpleNamespace

import pytest
import torch

from training_musa_adaptor.patches.transformers import model_initialization as patch


def test_cpu_scope_keeps_factories_rng_and_operator_identity(monkeypatch):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    log, arange = torch.log, torch.arange

    def original():
        values = torch.arange(1, 9, device="cpu")
        return values, torch.log(values), torch.rand(7, device="cpu")

    torch.manual_seed(611)
    expected = original()
    state = torch.get_rng_state()
    torch.manual_seed(611)
    actual = patch.replace_log_arange_scope(original)()
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), state)
    assert torch.log is log and torch.arange is arange
    assert actual[0].dtype == torch.int64


def test_scope_cleanup_after_original_failure(monkeypatch):
    from torch.overrides import _get_current_function_mode_stack

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    before = _get_current_function_mode_stack()
    boom = ValueError("original initialization failure")

    def fail():
        raise boom

    with pytest.raises(ValueError) as caught:
        patch.replace_log_arange_scope(fail)()
    assert caught.value is boom
    assert _get_current_function_mode_stack() == before


def test_absent_device_factory_declines(monkeypatch):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: False), raising=False
    )
    assert patch.replace_log_arange_scope(lambda: None) is None


def test_silog_non_musa_keeps_arguments_and_gradients():
    pred = torch.tensor([1.2, 3.2, 5.1], requires_grad=True)
    labels = torch.tensor([1, 0, 6])

    def original(owner, p, target):
        assert target is labels
        valid = target > 0
        return (target[valid].log() - p[valid].log()).square().sum()

    result = patch.replace_silog_target(original)(None, pred, labels)
    expected = original(None, pred, labels)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(
        torch.autograd.grad(result, pred)[0], torch.autograd.grad(expected, pred)[0]
    )


def test_fixed_point_round_staticmethod_keeps_cpu_and_descriptor(monkeypatch):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )

    def original(
        ctx,
        pre_act,
        pre_act_scaling_factor,
        bit_num,
        z_scaling_factor,
        identity=None,
        identity_scaling_factor=None,
    ):
        return torch.round(pre_act)

    wrapped = patch.replace_fixed_point_double_round(staticmethod(original))
    assert isinstance(wrapped, staticmethod)
    value = torch.tensor([1.25, -2.5], dtype=torch.float64)
    torch.testing.assert_close(
        wrapped.__func__(None, value, 1.0, 8, 1.0), torch.round(value)
    )


def test_fixed_point_round_declines_without_musa(monkeypatch):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: False), raising=False
    )
    assert (
        patch.replace_fixed_point_double_round(staticmethod(lambda value: value))
        is None
    )


@pytest.mark.parametrize(
    "hf,musa,blocked",
    [
        ("5.16.0", "2.13.0.post1", False),
        ("5.19.0", "2.13.1+vendor", False),
        ("5.16rc1", "2.13", True),
        ("5.20", "2.13", True),
        ("5.17", "2.13rc1", True),
        ("5.17", "2.14", True),
    ],
)
def test_oneformer_transposed_ce_release_window(monkeypatch, hf, musa, blocked):
    from training_musa_adaptor._engine import compat

    spec = next(
        p
        for p in patch.PATCHES
        if p.id == "transformers.oneformer.loss.contiguous-cross-entropy"
    )
    monkeypatch.setattr(
        compat, "distribution_version", {"transformers": hf, "torch-musa": musa}.get
    )
    assert (
        any(compat.check_version_gate(gate)[0] for gate in spec.version_gates)
        is blocked
    )


def test_double_exp_scope_keeps_cpu_dtype_and_gradient(monkeypatch):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    wrapped = patch.replace_double_exp_scope(
        lambda self, contrastive_queries_logits, text_queries: torch.exp(
            contrastive_queries_logits
        )
    )
    value = torch.tensor([0.25, -0.5], dtype=torch.float64, requires_grad=True)
    actual = wrapped(None, value, None)
    expected = torch.exp(value)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.dtype == torch.float64

    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), value)[0],
        torch.autograd.grad(expected.sum(), value)[0],
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    "factory",
    [
        patch.replace_fixed_point_double_round,
        patch.replace_double_exp_scope,
        patch.replace_contrastive_cross_entropy_scope,
    ],
)
def test_double_scope_delegates_out_and_unwinds_errors(monkeypatch, factory):
    from torch.overrides import _get_current_function_mode_stack

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    values = torch.tensor([0.25, -2.5], dtype=torch.float64)
    output = torch.empty_like(values)
    operation = (
        torch.round if factory is patch.replace_fixed_point_double_round else torch.exp
    )
    # Exercise the operator out= contract inside the real model call interface.
    if factory is patch.replace_fixed_point_double_round:

        def original(
            ctx,
            pre_act,
            pre_act_scaling_factor,
            bit_num,
            z_scaling_factor,
            identity=None,
            identity_scaling_factor=None,
        ):
            return operation(pre_act, out=output)

        arguments = (None, values, 1.0, 8, 1.0)
    else:

        def original(self, contrastive_queries_logits, text_queries):
            return operation(contrastive_queries_logits, out=output)

        arguments = (None, values, None)
    wrapped = factory(original)
    assert wrapped(*arguments) is output
    torch.testing.assert_close(output, operation(values), rtol=0, atol=0)
    assert operation is (
        torch.round if factory is patch.replace_fixed_point_double_round else torch.exp
    )
    stack = _get_current_function_mode_stack()
    failure = ValueError("original double call failure")

    def fail(*args, **kwargs):
        raise failure

    with pytest.raises(ValueError) as caught:
        factory(fail)(*arguments)
    assert caught.value is failure
    assert _get_current_function_mode_stack() == stack


@pytest.mark.musa
def test_double_precision_device_acceptance():
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = Path(__file__).with_name("transformers_double_precision_smoke.py")
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    env["PYTHONPATH"] = (
        str(script.parents[1] / "src") + os.pathsep + env.get("PYTHONPATH", "")
    )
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
    assert '"status": "passed"' in result.stdout


def test_residual_backward_cpu_descriptor_and_original_error(monkeypatch):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    result = (object(), None, None, None, None, object(), None)
    context = SimpleNamespace(identity=torch.ones(1))
    grad = torch.ones(1)
    calls = []

    def original(ctx, value):
        calls.append((ctx, value))
        return result

    wrapped = patch.replace_fixed_point_residual_backward(staticmethod(original))
    assert isinstance(wrapped, staticmethod)
    assert wrapped.__func__(context, grad) is result
    assert calls == [(context, grad)]
    failure = ValueError("original backward failure")

    def fail(ctx, value):
        raise failure

    with pytest.raises(ValueError) as caught:
        patch.replace_fixed_point_residual_backward(fail)(context, grad)
    assert caught.value is failure
    monkeypatch.setattr(torch.musa, "is_available", lambda: False)
    assert patch.replace_fixed_point_residual_backward(original) is None
