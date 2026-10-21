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


@pytest.mark.parametrize("value", [1e10, -1e9, -1e5, 65505.0, 4.0])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_half_constant_buffer_cast_contract(monkeypatch, value, dtype):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    module = torch.nn.Module()
    module.register_buffer("constant", torch.empty((), dtype=dtype), persistent=False)
    before = module.constant
    fill = torch.Tensor.fill_

    def original(owner, module):
        torch.nn.init.constant_(module.constant, value)
        return torch.rand(3)

    wrapped = patch.replace_half_constant_buffers(original, names=("constant",))
    torch.manual_seed(123)
    expected_random = torch.rand(3)
    torch.manual_seed(123)
    result = wrapped(None, module)
    reference = torch.tensor(value, dtype=torch.float32).to(dtype)
    torch.testing.assert_close(module.constant, reference, atol=0, rtol=0)
    torch.testing.assert_close(result, expected_random, atol=0, rtol=0)
    assert module.constant is before and module.constant.dtype == dtype
    assert torch.Tensor.fill_ is fill and not module.state_dict()


def test_half_constant_scope_does_not_swallow_errors(monkeypatch):
    from torch.overrides import TorchFunctionMode, _get_current_function_mode_stack

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    module = torch.nn.Module()
    module.register_buffer(
        "constant", torch.empty((), dtype=torch.float16), persistent=False
    )

    def original(owner, module):
        torch.nn.init.constant_(module.constant, 1e10)
        torch.empty((), dtype=torch.float16).fill_(1e10)

    # Model the old scalar-overflow parser explicitly: torch 2.9 accepts it.
    # The unrelated fill must still fail, proving that only named buffers change.
    class LegacyHalfFill(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if (
                func in (torch.Tensor.fill_, torch.nn.init.constant_)
                and len(args) == 2
                and args[0].dtype == torch.float16
                and type(args[1]) in (int, float)
                and abs(args[1]) > 65504
            ):
                raise RuntimeError("value cannot be converted to Half without overflow")
            return func(*args, **(kwargs or {}))

    with LegacyHalfFill():
        stack = _get_current_function_mode_stack()
        with pytest.raises(RuntimeError, match="overflow"):
            patch.replace_half_constant_buffers(original, names=("constant",))(
                None, module
            )
        assert _get_current_function_mode_stack() == stack
        assert torch.isposinf(module.constant)
        module._non_persistent_buffers_set.clear()
        with pytest.raises(RuntimeError, match="overflow"):
            patch.replace_half_constant_buffers(original, names=("constant",))(
                None, module
            )

    def fails(owner, module):
        raise ValueError("initializer failed")

    with pytest.raises(ValueError, match="initializer failed"):
        patch.replace_half_constant_buffers(fails, names=("constant",))(None, module)


@pytest.mark.musa
def test_half_constant_real_modules_and_consumers():
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = Path(__file__).with_name("half_constant_buffers_smoke.py")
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
    assert result.stdout.count('"status": "passed"') == 3
