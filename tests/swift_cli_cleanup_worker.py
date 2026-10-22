"""Two-rank real CLI boundary with an instrumented tiny training pipeline."""

import importlib
import os
import runpy
import sys
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch_musa  # noqa: F401

from training_musa_adaptor import report

route, mode, output = sys.argv[1:]
module_name, function_name, class_name = {
    "sft": ("sft", "sft_main", "SwiftSft"),
    "pt": ("pretrain", "pretrain_main", "SwiftPretrain"),
    "rlhf": ("rlhf", "rlhf_main", "SwiftRLHF"),
}[route]
module = importlib.import_module(f"swift.pipelines.train.{module_name}")
torch.musa.set_device(int(os.environ["LOCAL_RANK"]))
rank = int(os.environ["RANK"])
calls = []
original_destroy = dist.destroy_process_group
original_sync = torch.musa.synchronize


def tracked_destroy(group=None):
    calls.append("destroy")
    return original_destroy(group)


def tracked_sync(device=None):
    calls.append("sync")
    return original_sync(device)


def initialize():
    dist.init_process_group("mccl", timeout=timedelta(seconds=30))


class TrainingFailure(RuntimeError):
    pass


class TinyPipeline:
    def __init__(self, args=None):
        self.args = args

    def main(self):
        if not dist.is_initialized():
            initialize()
        host = dist.new_group(backend="gloo")
        dist.barrier(group=host)
        torch.manual_seed(42)
        layer = torch.nn.Linear(4, 2, bias=False, device="musa")
        before = layer.weight.detach().clone()
        optimizer = torch.optim.SGD(layer.parameters(), lr=0.01)
        layer(torch.ones(2, 4, device="musa")).square().mean().backward()
        work = dist.all_reduce(layer.weight.grad, async_op=True)
        work.wait()
        optimizer.step()
        assert torch.isfinite(layer.weight).all()
        assert not torch.equal(layer.weight, before)
        torch.save(layer.weight.detach().cpu(), Path(output) / f"rank-{rank}.pt")
        if mode == "error" or (mode == "rank_error" and rank == 0):
            raise TrainingFailure("expected pipeline failure")
        return {"trained": True}


setattr(module, class_name, TinyPipeline)
dist.destroy_process_group = tracked_destroy
torch.musa.synchronize = tracked_sync
entry = getattr(module, function_name)
if mode == "borrowed":
    initialize()
    world = dist.group.WORLD
    assert entry() == {"trained": True}  # ordinary API must retain the world
    assert dist.group.WORLD is world and "destroy" not in calls
sys.argv = [f"swift.cli.{route}"]
try:
    runpy.run_module(f"swift.cli.{route}", run_name="__main__", alter_sys=True)
except TrainingFailure as error:
    if mode == "rank_error":
        raise
    assert mode == "error" and str(error) == "expected pipeline failure"
else:
    assert mode != "error"
if mode in ("owned", "rank_error"):
    assert not dist.is_initialized()
    assert calls[-2:] == ["sync", "destroy"]
    assert calls.count("destroy") == 1
else:
    assert dist.is_initialized() and "destroy" not in calls
    if mode == "borrowed":
        assert dist.group.WORLD is world
    value = torch.ones(1, device="musa")
    dist.all_reduce(value)
    assert value.item() == 2  # still usable after API/CLI return or exception
    original_destroy()

record = next(
    r for r in report()["patches"] if r["id"] == f"ms-swift.{route}.cli-mccl-cleanup"
)
assert record["status"] == "applied", record
print(f"CLI_CLEANUP_OK {route} {mode} rank={rank}", flush=True)
