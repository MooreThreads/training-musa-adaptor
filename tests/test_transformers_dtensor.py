"""Shard compatibility preserves real offsets, descriptors and ownership."""

from __future__ import annotations

import pytest

from training_musa_adaptor.patches.transformers import dtensor_compat as patch


@pytest.fixture
def shard():
    class Shard:
        @staticmethod
        def _local_shard_size_on_dim(
            size_on_dim, num_chunks, rank, return_offset=False
        ):
            # Independent slicing reference, padded with empty trailing ranks.
            chunks = [
                list(range(size_on_dim))[
                    i : i + max(1, (size_on_dim + num_chunks - 1) // num_chunks)
                ]
                for i in range(
                    0, size_on_dim, max(1, (size_on_dim + num_chunks - 1) // num_chunks)
                )
            ]
            chunks += [[] for _ in range(num_chunks - len(chunks))]
            return len(chunks[rank]), (
                sum(map(len, chunks[:rank])) if return_offset else -1
            )

    yield Shard
    patch.undo()


@pytest.mark.parametrize(
    "size,parts,expected",
    [
        (10, 3, [(4, 0), (4, 4), (2, 8)]),
        (2, 4, [(1, 0), (1, 1), (0, 2), (0, 2)]),
        (0, 2, [(0, 0), (0, 0)]),
        (8, 2, [(4, 0), (4, 4)]),
    ],
)
def test_methods_return_offsets_and_are_static(shard, size, parts, expected):
    assert patch.install_methods(shard)
    for name in patch.METHOD_NAMES:
        assert isinstance(vars(shard)[name], staticmethod)
        assert [
            getattr(shard(), name)(size, parts, r) for r in range(parts)
        ] == expected
    assert not patch.install_methods(shard)
    patch.undo()
    assert all(not hasattr(shard, name) for name in patch.METHOD_NAMES)


def test_existing_and_third_party_methods_preserved(shard):
    existing = staticmethod(lambda *args: (7, 9))
    shard.local_shard_size_and_offset = existing
    patch.install_methods(shard)
    later = staticmethod(lambda *args: (8, 10))
    shard._local_shard_size_and_offset = later
    patch.undo()
    assert vars(shard)["local_shard_size_and_offset"] is existing
    assert vars(shard)["_local_shard_size_and_offset"] is later


def test_inherited_original_keeps_its_contract(shard):
    class Child(shard):
        pass

    patch.install_methods(Child)
    assert Child.local_shard_size_and_offset(
        curr_local_size=10, num_chunks=3, rank=2
    ) == (2, 8)
    patch.undo()
    assert not hasattr(Child, "local_shard_size_and_offset")
    assert Child._local_shard_size_on_dim(10, 3, 2) == (2, -1)


def test_strided_loader_view_keeps_owner_unchanged(monkeypatch):
    from types import SimpleNamespace

    import torch
    from torch.distributed.tensor.placement_types import Shard, _StridedShard

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    owner = SimpleNamespace(placements=(Shard(0), _StridedShard(1, split_factor=2)))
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
