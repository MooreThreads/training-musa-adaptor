"""DeepSpeed's first AutoTP input check and its release boundaries."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from training_musa_adaptor._engine import compat
from training_musa_adaptor.patches import deepspeed


@pytest.mark.parametrize(
    "version,applies",
    [
        ("0.19.2", False),
        ("0.19.3rc1", False),
        ("0.19.3+vendor", True),
        ("0.19.9", True),
        ("0.20.0", True),
        ("0.20.2+vendor", True),
        ("0.20.3", False),  # native checker stages the broadcast payload
        ("0.21.0", False),
    ],
)
def test_tp_input_gate(engine, stub_module, monkeypatch, version, applies):
    patch = next(
        p
        for p in deepspeed.PATCHES
        if p.id == "deepspeed.autotp.musa-input-consistency"
    )
    original = object()
    module = stub_module("tp_input_gate", configure=original)
    monkeypatch.setattr(compat, "distribution_version", lambda name: version)
    factory = Mock()
    engine.register([replace(patch, target="tp_input_gate:configure", replace=factory)])
    engine.install()
    (record,) = engine.report()["patches"]
    if applies:
        assert record["status"] == "applied"
        factory.assert_called_once_with(original)
        assert module.configure is factory.return_value
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        factory.assert_not_called()
        assert module.configure is original


@pytest.mark.parametrize(
    "backend,tp_rank,foreign_hook",
    [("musa", 0, False), ("musa", 1, False), ("cpu", 0, False), ("musa", 0, True)],
)
def test_only_source_stages_checker_inputs(
    monkeypatch, stub_module, backend, tp_rank, foreign_hook
):
    from types import SimpleNamespace

    class Tensor:
        device = SimpleNamespace(type="musa")

        def detach(self):
            return self

        def cpu(self):
            return host_tensor

    host_tensor, device_tensor = object(), Tensor()
    stub_module(
        "torch",
        musa=object(),
        _C=SimpleNamespace(_has_cuda=False),
        Tensor=Tensor,
        nn=SimpleNamespace(Parameter=type("Parameter", (), {})),
        device=lambda value: SimpleNamespace(type=value),
    )
    stub_module(
        "deepspeed.accelerator",
        get_accelerator=lambda: SimpleNamespace(device_name=lambda: backend),
    )
    check = Mock(return_value=None)
    model = SimpleNamespace(_forward_pre_hooks={}, _forward_pre_hooks_with_kwargs={})
    owner = SimpleNamespace(
        mpu=SimpleNamespace(get_tensor_model_parallel_rank=lambda: tp_rank)
    )

    def first_check(module, args, kwargs):
        return check(module, args, kwargs)

    if foreign_hook:
        monkeypatch.setattr(first_check, "__module__", "user_hooks")

    def register(owner, model):
        owner.first_dataloader_check = SimpleNamespace(id=7)
        model._forward_pre_hooks[7] = first_check
        model._forward_pre_hooks_with_kwargs[7] = True

    def configure(self, model):
        self.module = model
        register(self, model)

    # The synthetic target models the reviewed registration and existing handle.
    deepspeed.replace_autotp_input_check(configure)(owner, model)
    args = (device_tensor,)
    kwargs = {"labels": device_tensor, "flag": True}
    callback = model._forward_pre_hooks[owner.first_dataloader_check.id]
    assert callback(model, args, kwargs) is None
    if foreign_hook:
        assert callback is first_check
    expected = (
        host_tensor
        if backend == "musa" and tp_rank == 0 and not foreign_hook
        else device_tensor
    )
    check.assert_called_once_with(
        model, (expected,), {"labels": expected, "flag": True}
    )
    assert args[0] is device_tensor and kwargs["labels"] is device_tensor
    check.side_effect = AssertionError("Data inconsistency")
    with pytest.raises(AssertionError, match="Data inconsistency"):
        callback(model, args, kwargs)
    assert check.call_count == 2


def test_tp_input_incompatible_signature_declines(stub_module):
    from types import SimpleNamespace

    stub_module("torch", musa=object(), _C=SimpleNamespace(_has_cuda=False))
    assert deepspeed.replace_autotp_input_check(lambda self, *, model: None) is None
