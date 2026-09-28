"""Two-rank public/c10d backend routing with CPU and MUSA collectives."""

from __future__ import annotations

import os

import torch
import torch.distributed as dist
import torch_musa  # noqa: F401

import training_musa_adaptor as tma

tma.install()
import transformers  # noqa: F401


def main():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.musa.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend="cpu:gloo,cuda:nccl")
    subgroup = None
    try:
        for device in ["cpu", f'musa:{int(os.environ["LOCAL_RANK"])}']:
            value = torch.ones(1, device=device)
            dist.all_reduce(value)
            assert value.item() == world
        subgroup = dist.new_group(ranks=list(range(world)), backend="nccl")
        value = torch.tensor([rank + 1.0], device="musa")
        dist.all_reduce(value, group=subgroup)
        assert value.item() == world * (world + 1) / 2
        cpu_mesh = dist.init_device_mesh("cpu", (world,), mesh_dim_names=("dp",))
        value = torch.ones(1, device="cpu")
        dist.all_reduce(value, group=cpu_mesh.get_group())
        assert value.item() == world
        print(f"backend acceptance rank={rank} passed", flush=True)
    finally:
        if subgroup is not None:
            dist.destroy_process_group(subgroup)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
