"""MCCL and Gloo routing for the native recipe's DP counters."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from training_musa_adaptor.patches.automodel import recipe_collectives


@pytest.mark.parametrize("backend", ["mccl", "gloo"])
def test_counter_dispatch_preserves_group_and_cpu_result(monkeypatch, backend):
    import torch
    import torch.distributed as dist

    original_result = object()

    def original(recipe, tensor, op, include_cp):
        return original_result

    group = object()
    recipe = SimpleNamespace(device_mesh=True, _get_dp_group=Mock(return_value=group))
    counter = Mock()
    counter.device.type = "cpu"
    reduce = Mock()
    monkeypatch.setattr(
        recipe_collectives._support, "require_target", lambda *args: True
    )
    monkeypatch.setattr(
        recipe_collectives._support,
        "musa_module",
        lambda _: SimpleNamespace(current_device=lambda: 1),
    )
    monkeypatch.setattr(torch, "device", lambda kind, index: (kind, index))
    monkeypatch.setattr(dist, "get_backend", lambda group: backend)
    monkeypatch.setattr(dist, "all_reduce", reduce)
    wrapper = recipe_collectives.replace_dp_allreduce(original)
    value = wrapper(recipe, counter, op=dist.ReduceOp.SUM, include_cp=True)
    recipe._get_dp_group.assert_called_once_with(include_cp=True)
    if backend == "mccl":
        counter.to.assert_called_once_with(("musa", 1))
        reduce.assert_called_once_with(
            counter.to.return_value, op=dist.ReduceOp.SUM, group=group
        )
        assert value is counter.to.return_value.cpu.return_value
    else:
        reduce.assert_not_called()
        counter.to.assert_not_called()
        assert value is original_result


def test_mesh_without_dp_group_never_reduces_world(monkeypatch):
    import torch.distributed as dist

    recipe = SimpleNamespace(device_mesh=[], _get_dp_group=lambda include_cp: None)
    monkeypatch.setattr(
        recipe_collectives._support, "require_target", lambda *args: True
    )
    monkeypatch.setattr(recipe_collectives._support, "musa_module", lambda _: object())
    get_backend = Mock(side_effect=AssertionError("unexpected WORLD collective"))
    monkeypatch.setattr(dist, "get_backend", get_backend)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    wrapper = recipe_collectives.replace_dp_allreduce(lambda *args: None)
    token_count = object()
    assert wrapper(recipe, token_count) is token_count
    get_backend.assert_not_called()
