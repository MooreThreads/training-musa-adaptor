"""Installed Bridge autoload and CPU DCP roundtrip; no training or device work."""

from __future__ import annotations

import argparse
import importlib
import inspect
import statistics
import tempfile
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--order", choices=("torch-first", "bridge-first"), required=True)
parser.add_argument("--disabled", action="store_true")
parser.add_argument("--benchmark", action="store_true")
args = parser.parse_args()

modules = (
    ("torch", "megatron.bridge")
    if args.order == "torch-first"
    else ("megatron.bridge", "torch")
)
for module in modules:
    importlib.import_module(module)

import torch
from torch.distributed._shard.sharded_tensor import api as tensor_api
from torch.distributed._shard.sharding_spec import _internals
from torch.distributed._shard.sharding_spec import api as spec_api
from torch.distributed.checkpoint import default_planner, load, save
from torch.distributed.checkpoint.metadata import (
    ChunkStorageMetadata,
    Metadata,
    TensorProperties,
    TensorStorageMetadata,
)

import training_musa_adaptor as adaptor
from training_musa_adaptor.patches.torch.checkpoint_validation import PATCHES

ids = {p.id for p in PATCHES}
rows = [p for p in adaptor.report()["patches"] if p["id"] in ids]
assert len(rows) == 2, rows
assert all(
    p["status"] == ("skipped" if args.disabled else "applied") for p in rows
), rows
shard_fn = _internals.validate_non_overlapping_shards_metadata
plan_fn = default_planner._validate_global_plan
assert spec_api.validate_non_overlapping_shards_metadata is shard_fn
assert tensor_api.validate_non_overlapping_shards_metadata is shard_fn
assert hasattr(plan_fn, "__wrapped__") is not args.disabled
print("autoload", args.order, [(p["id"], p["status"], p["detail"]) for p in rows])

state = {
    "weight": torch.arange(256, dtype=torch.float32).reshape(16, 16),
    "optimizer": {"step": torch.tensor(20), "momentum": torch.ones(16, 16)},
    "empty": torch.empty(0),
    "iteration": 20,
}
restored = {
    "weight": torch.zeros(16, 16),
    "optimizer": {"step": torch.tensor(0), "momentum": torch.zeros(16, 16)},
    "empty": torch.empty(0),
    "iteration": 0,
}
with tempfile.TemporaryDirectory(prefix="tma-dcp-validation-") as directory:
    save(state, checkpoint_id=directory)
    load(restored, checkpoint_id=directory)
assert torch.equal(state["weight"], restored["weight"])
assert torch.equal(state["optimizer"]["momentum"], restored["optimizer"]["momentum"])
assert restored["optimizer"]["step"].item() == 20
assert restored["iteration"] == 20 and restored["empty"].numel() == 0
print("CPU DCP save/load: PASS")

if args.benchmark:
    from torch.distributed._shard.metadata import ShardMetadata

    boxes = [([i // 40, i % 40], [1, 1]) for i in range(1600)]
    shards = [ShardMetadata(o, s, "rank:0/cpu") for o, s in boxes]
    metadata = Metadata(
        {
            "tensor": TensorStorageMetadata(
                TensorProperties(),
                torch.Size([40, 40]),
                [ChunkStorageMetadata(torch.Size(o), torch.Size(s)) for o, s in boxes],
            )
        }
    )
    for name, fn, inputs in [
        ("shards", shard_fn, (shards,)),
        ("plan", plan_fn, ([None, None], metadata)),
    ]:
        for label, call in [("upstream", inspect.unwrap(fn)), ("adaptor", fn)]:
            call(*inputs)
            times = []
            for _ in range(3):
                start = time.perf_counter()
                call(*inputs)
                times.append(time.perf_counter() - start)
            print(
                f"1600 CPU boxes {name} {label}: median={statistics.median(times):.6f}s"
            )

adaptor.uninstall()
assert _internals.validate_non_overlapping_shards_metadata is inspect.unwrap(shard_fn)
assert spec_api.validate_non_overlapping_shards_metadata is inspect.unwrap(shard_fn)
assert tensor_api.validate_non_overlapping_shards_metadata is inspect.unwrap(shard_fn)
assert default_planner._validate_global_plan is inspect.unwrap(plan_fn)
print("uninstall: PASS")
