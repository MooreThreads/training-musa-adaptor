"""Checkpoint metadata equivalence against the installed, guarded PyTorch."""

from __future__ import annotations

import inspect
import random

import pytest

from training_musa_adaptor._engine import compat
from training_musa_adaptor.patches.torch import checkpoint_validation as patch


@pytest.fixture
def upstream():
    torch = pytest.importorskip("torch")
    if any(compat.check_version_gate(gate)[0] for gate in patch._GATES):
        pytest.skip("real-source test requires audited torch/MUSA 2.9.0.post1")
    from torch.distributed._shard.metadata import ShardMetadata
    from torch.distributed._shard.sharding_spec import _internals
    from torch.distributed.checkpoint import default_planner
    from torch.distributed.checkpoint.metadata import (
        BytesStorageMetadata,
        ChunkStorageMetadata,
        Metadata,
        TensorProperties,
        TensorStorageMetadata,
    )

    def shards(boxes):
        return [
            ShardMetadata(list(off), list(size), "rank:0/cpu") for off, size in boxes
        ]

    def metadata(size, boxes):
        return Metadata(
            {
                "tensor": TensorStorageMetadata(
                    TensorProperties(),
                    torch.Size(size),
                    [
                        ChunkStorageMetadata(torch.Size(o), torch.Size(s))
                        for o, s in boxes
                    ],
                ),
                "bytes": BytesStorageMetadata(),
            }
        )

    shard_original = _internals.validate_non_overlapping_shards_metadata
    plan_original = default_planner._validate_global_plan
    shard_fast = patch.replace_shard_validation(shard_original)
    plan_fast = patch.replace_plan_validation(plan_original)
    assert shard_fast is not None and plan_fast is not None
    return shards, metadata, shard_original, plan_original, shard_fast, plan_fast


def outcome(fn, *args):
    try:
        return ("return", fn(*args))
    except (ValueError, IndexError, TypeError) as exc:
        return (type(exc), str(exc))


@pytest.mark.parametrize(
    "boxes",
    [
        [],
        [([0], [1])],
        [([], []), ([], [])],
        [([0, 0], [0, 2]), ([0, 0], [0, 2])],
        [([1, 0], [0, 2]), ([1, 0], [0, 2])],
        [([0, 0], [2, 2]), ([2, 2], [2, 2])],
        [([0, 0], [2, 2]), ([1, 1], [2, 2])],
        [([0], [2]), ([2], [2]), ([4], [0])],
        [([0, 0], [2**63, 2]), ([2**63, 2], [1, 2])],
    ],
)
def test_shards_match_upstream(upstream, boxes):
    shards, _, original, _, fast, _ = upstream
    values = shards(boxes)
    assert outcome(fast, values) == outcome(original, values)


@pytest.mark.parametrize("plans", [0, 1, 2])
@pytest.mark.parametrize(
    "size,boxes",
    [
        ([], []),
        ([4, 4], []),
        ([0, 4], [([0, 0], [0, 4])]),
        ([4, 4], [([0, 0], [2, 4]), ([2, 0], [2, 4])]),
        ([4, 4], [([0, 0], [2, 4])]),
        ([4, 4], [([0, 0], [3, 4]), ([2, 0], [1, 4])]),
        ([4, 4], [([-1, 0], [4, 4])]),
        ([4, 4], [([1, 0], [4, 4])]),
        ([4, 4], [([0, 0], [-1, 4])]),
        ([2**32, 2**32], [([0, 0], [2**32, 2**32])]),
        ([2**62, 8], [([0, 0], [2**61, 8])]),
        ([2**63 - 1], [([2**63 - 2], [2])]),
    ],
)
def test_plans_match_upstream(upstream, plans, size, boxes, caplog):
    _, metadata, _, original, _, fast = upstream
    values = metadata(size, boxes)
    expected = outcome(original, [None] * plans, values)
    expected_logs = [r.getMessage() for r in caplog.records]
    caplog.clear()
    assert outcome(fast, [None] * plans, values) == expected
    assert [r.getMessage() for r in caplog.records] == expected_logs


def test_randomized_equivalence(upstream):
    shards, metadata, shard_original, plan_original, shard_fast, plan_fast = upstream
    rng = random.Random(20261111)
    for _ in range(120):
        ndim = rng.randint(1, 4)
        boxes = [
            (
                [rng.randrange(8) for _ in range(ndim)],
                [rng.randrange(5) for _ in range(ndim)],
            )
            for _ in range(rng.randrange(2, 12))
        ]
        values = shards(boxes)
        assert outcome(shard_fast, values) == outcome(shard_original, values)
        meta = metadata([10] * ndim, boxes)
        plans = [None] * rng.randrange(3)
        assert outcome(plan_fast, plans, meta) == outcome(plan_original, plans, meta)


def test_block_boundary_and_fast_path(upstream, monkeypatch):
    shards, metadata, _, _, shard_fast, plan_fast = upstream
    boxes = [([i // 40, i % 40], [1, 1]) for i in range(1600)]
    # Both validators must avoid the Python quadratic helper on a valid grid.
    from torch.distributed._shard.sharding_spec import _internals
    from torch.distributed.checkpoint import default_planner

    monkeypatch.setattr(
        _internals, "_find_nd_overlapping_shards", lambda *a: pytest.fail("slow path")
    )
    monkeypatch.setattr(
        default_planner, "_check_box_overlap", lambda *a: pytest.fail("slow path")
    )
    assert shard_fast(shards(boxes)) is None
    assert plan_fast([None, None], metadata([40, 40], boxes)) is True
    import numpy as np

    offsets = np.asarray([o for o, _ in boxes])
    sizes = np.ones_like(offsets)
    offsets[-1] = offsets[0]
    assert patch._box_any_overlap(offsets, sizes, np)


def test_plan_with_factored_helpers_delegates_unusual_metadata():
    from types import SimpleNamespace

    def verify(plans, meta):
        return False

    def validate(global_plan, metadata) -> bool:
        return verify(global_plan, metadata)

    pytest.importorskip("numpy")
    wrapper = patch.replace_plan_validation(validate)
    assert wrapper is not None
    empty = SimpleNamespace(size=(4,), chunks=[])
    assert (
        wrapper([None], SimpleNamespace(state_dict_metadata={"empty": empty})) is False
    )


def test_plan_rejects_list_result_and_changed_parameter_kind():
    def reporting_plan(global_plan, metadata) -> list[str]:
        return []

    def keyword_plan(global_plan, *, metadata) -> bool:
        return True

    assert patch.replace_plan_validation(reporting_plan) is None
    assert patch.replace_plan_validation(keyword_plan) is None


def test_signatures_and_source_drift(upstream):
    _, _, original_shards, original_plan, fast_shards, fast_plan = upstream
    for original, fast in [(original_shards, fast_shards), (original_plan, fast_plan)]:
        assert inspect.signature(fast, follow_wrapped=False) == inspect.signature(
            original
        )
        with pytest.raises(TypeError):
            fast(unexpected=True)
    assert patch.replace_shard_validation(outcome) is None
    assert patch.replace_plan_validation(outcome) is None


def test_missing_numpy_declines(upstream, monkeypatch):
    _, _, shards, plan, _, _ = upstream
    monkeypatch.setattr(patch, "find_spec_without_watchers", lambda _: None)
    assert patch.replace_shard_validation(shards) is None
    assert patch.replace_plan_validation(plan) is None


@pytest.mark.parametrize(
    "torch_version,musa_version,allowed",
    [
        ("2.9.0.post1", "2.9.0.post1", True),
        # torch is deliberately unconstrained (minimal clause, AGENTS §3.3);
        # the torch_musa release-line window decides.
        ("2.8.0", "2.9.0.post1", True),
        ("2.10.0", "2.9.0.post1", True),
        ("2.9.0.post1", "2.8.0", False),
        ("2.9.0.post1", "2.9.0", True),
        ("2.9.0.post1", "2.9.0.post2", True),
        ("2.9.0.post1", "2.10.0", False),
    ],
)
def test_version_scope(monkeypatch, torch_version, musa_version, allowed):
    versions = {"torch": torch_version, "torch-musa": musa_version}
    monkeypatch.setattr(compat, "distribution_version", lambda name: versions[name])
    for record in patch.PATCHES:
        assert (
            not any(compat.check_version_gate(g)[0] for g in record.version_gates)
        ) is allowed


def test_engine_aliases_idempotence_and_ownership(upstream, engine, monkeypatch):
    from torch.distributed._shard.sharded_tensor import api as tensor_api
    from torch.distributed._shard.sharding_spec import _internals
    from torch.distributed._shard.sharding_spec import api as spec_api
    from torch.distributed.checkpoint import default_planner

    _, _, original_shards, original_plan, _, _ = upstream
    engine.register(patch.PATCHES)
    engine.install()
    assert all(p["status"] == "applied" for p in engine.report()["patches"])
    fast = _internals.validate_non_overlapping_shards_metadata
    assert tensor_api.validate_non_overlapping_shards_metadata is fast
    assert spec_api.validate_non_overlapping_shards_metadata is fast
    engine.install()
    assert _internals.validate_non_overlapping_shards_metadata is fast
    foreign = lambda shards: None
    monkeypatch.setattr(spec_api, "validate_non_overlapping_shards_metadata", foreign)
    engine.uninstall()
    assert _internals.validate_non_overlapping_shards_metadata is original_shards
    assert tensor_api.validate_non_overlapping_shards_metadata is original_shards
    assert spec_api.validate_non_overlapping_shards_metadata is foreign
    assert default_planner._validate_global_plan is original_plan


def test_engine_rejects_out_of_line_version(upstream, engine, monkeypatch):
    from torch.distributed.checkpoint import default_planner

    _, _, _, original_plan, _, _ = upstream
    # 2.9.1 sits inside the >=2.9.0,<2.10.0 release-line window now, so the
    # out-of-window anchor must lie beyond the upper bound.
    monkeypatch.setattr(compat, "distribution_version", lambda name: "2.10.0")
    engine.register(patch.PATCHES)
    engine.install()
    for record in engine.report()["patches"]:
        assert record["status"] == "skipped"
        assert (
            "torch-musa 2.10.0" in record["detail"]
            and "does not match" in record["detail"]
        )
    assert default_planner._validate_global_plan is original_plan
