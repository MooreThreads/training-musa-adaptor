"""Strided DTensor placement classification preserves owner state and error paths."""

from __future__ import annotations

import pytest

from training_musa_adaptor.patches.transformers import dtensor_compat as patch


def test_strided_loader_view_keeps_owner_unchanged(monkeypatch):
    from types import SimpleNamespace

    import torch
    from torch.distributed.tensor.placement_types import Shard, _StridedShard

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    strided = _StridedShard(1, split_factor=2)
    # PyTorch 2.7 classified _StridedShard as plain Shard (is_shard() == True);
    # PyTorch 2.13+ returns False natively, so synthesize the 2.7 contract on
    # the test instance to exercise the wrapper deterministically across builds.
    monkeypatch.setattr(strided, "is_shard", lambda dim=None: True)
    owner = SimpleNamespace(placements=(Shard(0), strided))
    before = owner.placements

    def original(view, source, tensor_idx=None, device=None, dtype=None):
        assert view is not owner
        assert view.placements[0] is before[0]
        assert not view.placements[1].is_shard()
        assert view.placements[1].dim == 1 and view.placements[1].split_factor == 2
        raise ValueError("read failed")

    with pytest.raises(ValueError, match="read failed"):
        patch.replace_shard_tensor(original)(owner, object())
    assert owner.placements is before


@pytest.mark.parametrize("missing", [True, False])
def test_distributed_unavailable_never_imports_dtensor(
    stub_module, monkeypatch, missing
):
    import builtins
    from types import SimpleNamespace
    from unittest.mock import Mock

    musa = Mock(return_value=True)
    fields = {"musa": SimpleNamespace(is_available=musa)}
    if not missing:
        fields["distributed"] = SimpleNamespace(is_available=lambda: False)
    stub_module("torch", **fields)
    original_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.startswith("torch.distributed.tensor"):
            raise AssertionError("DTensor must not be imported")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    original = Mock()
    assert patch.replace_shard_tensor(original) is None
    original.assert_not_called()
    musa.assert_not_called()


def test_available_distributed_keeps_real_import_failure(stub_module, monkeypatch):
    import builtins
    from types import SimpleNamespace
    from unittest.mock import Mock

    stub_module(
        "torch",
        musa=SimpleNamespace(is_available=lambda: True),
        distributed=SimpleNamespace(is_available=lambda: True),
    )
    original_import = builtins.__import__

    def broken(name, *args, **kwargs):
        if name.startswith("torch.distributed.tensor"):
            raise ImportError("broken placement dependency")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken)
    with pytest.raises(ImportError, match="broken placement dependency"):
        patch.replace_shard_tensor(Mock())
