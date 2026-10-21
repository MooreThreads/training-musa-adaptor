"""Outer gather ownership drives existing HF non-overlap filters."""

from types import SimpleNamespace

import pytest

from training_musa_adaptor.patches.deepspeed import replace_gathered_parameter_depth
from training_musa_adaptor.patches.transformers.zero_init import (
    _non_overlapping_gather_factory,
)


@pytest.fixture
def context(stub_module, monkeypatch):
    from training_musa_adaptor._engine import compat

    monkeypatch.setattr(compat, "module_source_contains", lambda *args: False)

    class Tensor:
        device = SimpleNamespace(type="musa")
        full = False

    stub_module(
        "torch", Tensor=Tensor, nn=SimpleNamespace(Parameter=Tensor), musa=object()
    )

    class Native:
        def __init__(self, params, modifier_rank=None, fwd_module=None, enabled=True):
            self.params = list(params)
            self.enabled = enabled
            self.enter_count = self.exit_count = 0

        def __enter__(self):
            self.enter_count += 1
            if self.enabled:
                for p in self.params:
                    p.full = True
            return "entered"

        def __exit__(self, *exc):
            self.exit_count += 1
            self.exceptions = exc
            if self.enabled:
                for p in self.params:
                    assert p.full
                    p.full = False

    Native.__module__ = "deepspeed.runtime.zero.partition_parameters"
    return Tensor, Native, replace_gathered_parameter_depth(Native)


def test_filtered_inner_gather_does_not_repartition_outer(context):
    import inspect

    Tensor, Native, Wrapped = context
    assert inspect.signature(Wrapped) == inspect.signature(Native)
    p = Tensor()
    outer = Wrapped([p], modifier_rank=0)
    inner = _non_overlapping_gather_factory(Wrapped)
    with outer as result:
        assert result == "entered"
        assert p._ds_z3_gathered_param_context_depth == 1
        with inner([p], modifier_rank=0):
            assert p.full
        assert p.full
    assert not p.full
    assert not hasattr(p, "_ds_z3_gathered_param_context_depth")
    assert outer.enter_count == outer.exit_count == 1
    assert isinstance(outer, Native)


def test_exception_restores_depth_and_preserves_native_exit(context):
    Tensor, _, Wrapped = context
    p = Tensor()
    p._ds_z3_gathered_param_context_depth = 2
    scope = Wrapped([p])
    failure = RuntimeError("body failed")
    with pytest.raises(RuntimeError) as caught:
        with scope:
            assert p._ds_z3_gathered_param_context_depth == 3
            raise failure
    assert caught.value is failure
    assert scope.exceptions[1] is failure
    assert p._ds_z3_gathered_param_context_depth == 2


def test_cpu_disabled_and_foreign_marker_are_preserved(context):
    Tensor, _, Wrapped = context
    p = Tensor()
    p.device = SimpleNamespace(type="cpu")
    with Wrapped([p]):
        assert not hasattr(p, "_ds_z3_gathered_param_context_depth")
    p.device = SimpleNamespace(type="musa")
    with Wrapped([p], enabled=False):
        assert not hasattr(p, "_ds_z3_gathered_param_context_depth")
    with Wrapped([p]):
        p._ds_z3_gathered_param_context_depth = 99
    assert p._ds_z3_gathered_param_context_depth == 99


def test_native_exit_failure_still_restores_owned_marker(context, monkeypatch):
    Tensor, Native, Wrapped = context
    parameter = Tensor()
    failure = RuntimeError("broadcast failed")

    def fail(self, *exc):
        raise failure

    monkeypatch.setattr(Native, "__exit__", fail)
    with pytest.raises(RuntimeError) as caught:
        with Wrapped([parameter]):
            pass
    assert caught.value is failure
    assert not hasattr(parameter, "_ds_z3_gathered_param_context_depth")


@pytest.mark.parametrize("source_result", [True, None])
def test_existing_or_unknown_vendor_depth_is_not_wrapped(
    context, monkeypatch, source_result
):
    from training_musa_adaptor._engine import compat

    _, Native, _ = context
    monkeypatch.setattr(compat, "module_source_contains", lambda *args: source_result)
    assert replace_gathered_parameter_depth(Native) is None
