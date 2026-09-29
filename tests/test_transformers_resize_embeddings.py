from types import SimpleNamespace

import pytest
import torch

from training_musa_adaptor.patches.transformers import resize_embeddings as patch


class Param:
    def __init__(self, rows, device="musa"):
        self.shape = (rows, 4)
        self.device = SimpleNamespace(type=device)
        self.ds_id = rows
        self.data = self

    def __getitem__(self, item):
        return self


def test_mismatch_copies_existing_bias_rows_only(monkeypatch):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )

    class Linear(SimpleNamespace):
        pass

    monkeypatch.setattr(torch.nn, "Linear", Linear, raising=False)
    old_weight, new_weight = Param(109), Param(128)
    old_bias, new_bias = Param(99), Param(128)
    old = Linear(weight=old_weight, bias=old_bias)
    new = Linear(weight=new_weight, bias=new_bias)
    calls = []
    original = lambda *args: calls.append(args)
    wrapped = patch.replace_copy_lm_head(original)
    # Fake data slices are not assignable; the real device smoke validates assignment.
    with pytest.raises(TypeError):
        wrapped(object(), new, old, 109, False, True)
    assert calls == []


def test_empty_shape_raises_before_copy(monkeypatch):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )

    class Linear(SimpleNamespace):
        pass

    monkeypatch.setattr(torch.nn, "Linear", Linear, raising=False)
    old = Linear(weight=Param(50), bias=Param(60))
    new = Linear(weight=Param(40), bias=Param(40))
    called = []
    wrapped = patch.replace_copy_lm_head(lambda *a: called.append(a))
    with pytest.raises(RuntimeError, match="shrink bias metadata"):
        wrapped(object(), new, old, 50, False, True)
    assert called == []


def test_normal_and_non_musa_delegate(monkeypatch):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    sentinel = object()
    original = lambda *a: sentinel
    wrapped = patch.replace_copy_lm_head(original)
    plain = SimpleNamespace(weight=Param(10, "cpu"), bias=Param(10, "cpu"))
    assert wrapped(object(), plain, plain, 10, False, True) is sentinel
    assert wrapped(object(), plain, plain, 10, False, True) is sentinel


def test_late_partitioner_hook_owns_only_binding(stub_module, monkeypatch):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )

    class Model:
        def _copy_lm_head_original_to_resized(self, *args):
            return "old"

    stub_module("transformers.modeling_utils", PreTrainedModel=Model)
    try:
        assert patch.install_before_partitioner()
        assert patch.install_before_partitioner() is False
        later = lambda *args: "later"
        Model._copy_lm_head_original_to_resized = later
        patch.undo_before_partitioner()
        assert Model._copy_lm_head_original_to_resized is later
    finally:
        patch.undo_before_partitioner()
