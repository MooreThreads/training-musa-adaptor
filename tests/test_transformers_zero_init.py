"""ZeRO initialization gathers parameters without skipping empty local shards."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from training_musa_adaptor.patches.transformers import zero_init as patch


def test_partitioned_initialization_runs_inside_gather(stub_module, monkeypatch):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    param = SimpleNamespace(ds_id=4, numel=lambda: 0)
    module = SimpleNamespace(parameters=lambda recurse: [param])
    events = []

    @contextmanager
    def gather(params, modifier_rank):
        assert params == [param] and modifier_rank == 0
        events.append("gather")
        try:
            yield
        finally:
            events.append("partition")

    stub_module("deepspeed", zero=SimpleNamespace(GatheredParameters=gather))

    def original(self, mod, *args, **kwargs):
        assert events[-1] == "gather"
        events.append(("initialize", args, kwargs))
        return "initialized"

    assert (
        patch.replace_initialize_weights(original)("model", module, True)
        == "initialized"
    )
    assert events == ["gather", ("initialize", (True,), {}), "partition"]


def test_failure_repartitions_and_propagates(stub_module, monkeypatch):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    parameter = SimpleNamespace(ds_id=1)
    module = SimpleNamespace(parameters=lambda recurse: [parameter])
    cleaned = []

    @contextmanager
    def gather(*args, **kwargs):
        try:
            yield
        finally:
            cleaned.append(True)

    stub_module("deepspeed", zero=SimpleNamespace(GatheredParameters=gather))
    error = ValueError("initialization failed")

    def original(*args):
        raise error

    with pytest.raises(ValueError) as caught:
        patch.replace_initialize_weights(original)(None, module)
    assert caught.value is error and cleaned == [True]


def test_ordinary_or_initialized_module_delegates(monkeypatch):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    ordinary = SimpleNamespace(parameters=lambda recurse: [object()])
    initialized = SimpleNamespace(
        _is_hf_initialized=True, parameters=lambda recurse: []
    )
    seen = []
    wrapped = patch.replace_initialize_weights(lambda self, module: seen.append(module))
    wrapped(None, ordinary)
    wrapped(None, initialized)
    assert seen == [ordinary, initialized]


def test_partitioner_boundary_is_idempotent_and_preserves_later_writer(
    stub_module, monkeypatch
):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )

    class Model:
        def _initialize_weights(self, module):
            return module

    original = Model._initialize_weights
    stub_module("transformers.modeling_utils", PreTrainedModel=Model)
    try:
        assert patch.install_before_partitioner()
        assert getattr(Model._initialize_weights, "_tma_zero_initializer", False)
        assert not patch.install_before_partitioner()
        assert patch.replace_initialize_weights(Model._initialize_weights) is None
        later = lambda *args: None
        Model._initialize_weights = later
        patch.undo_before_partitioner()
        assert Model._initialize_weights is later
    finally:
        patch.undo_before_partitioner()
        Model._initialize_weights = original


def test_partitioner_boundary_does_not_import_missing_or_in_progress_framework(
    monkeypatch, stub_module
):
    import sys

    monkeypatch.delitem(sys.modules, "transformers.modeling_utils", raising=False)
    assert not patch.install_before_partitioner()
    assert "transformers.modeling_utils" not in sys.modules
    stub_module(
        "transformers.modeling_utils", __spec__=SimpleNamespace(_initializing=True)
    )
    assert not patch.install_before_partitioner()


def test_local_initialized_flag_cannot_skip_collective(stub_module, monkeypatch):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    parameter = SimpleNamespace(ds_id=3)
    module = SimpleNamespace(
        _is_hf_initialized=True, parameters=lambda recurse: [parameter]
    )
    events = []

    @contextmanager
    def gather(params, modifier_rank):
        events.append("gather")
        yield
        events.append("partition")

    stub_module("deepspeed", zero=SimpleNamespace(GatheredParameters=gather))
    original = lambda self, module: events.append("delegate")
    patch.replace_initialize_weights(original)(None, module)
    assert events == ["gather", "delegate", "partition"]
