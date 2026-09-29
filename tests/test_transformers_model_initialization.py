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
