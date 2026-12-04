"""Device smoke for the pinned AutoModel source, run under torchrun with 1 or 2 ranks."""

import argparse
import os
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch_musa  # noqa: F401

import training_musa_adaptor as tma

PATCHES = (
    "automodel.import-boundary.device-compat",
    "automodel.distributed.destroy.musa",
    "automodel.distributed.initialize.musa",
    "automodel.mesh.device-type.musa",
)


def main(preinitialized, reject_gloo):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "selection.toml"
        path.write_text("[patches]\nonly = " + repr(list(PATCHES)))
        tma.install(config_path=str(path))
    from nemo_automodel.components.distributed import init_utils, mesh_utils
    from nemo_automodel.components.distributed.mesh import ParallelismSizes

    try:
        if preinitialized or reject_gloo:
            if preinitialized:
                dist.init_process_group("gloo")
            try:
                init_utils.initialize_distributed("nccl" if preinitialized else "gloo")
            except RuntimeError as exc:
                assert "MUSA" in str(exc) and "mccl" in str(exc), exc
            else:
                raise AssertionError("Gloo-only group accepted for a MUSA device")
            assert dist.is_initialized() == preinitialized
            if preinitialized:
                assert dist.get_backend() == "gloo"
                dist.barrier()
            return
        info = init_utils.initialize_distributed("nccl")
        mesh, _ = mesh_utils._create_fsdp2_device_mesh(
            ParallelismSizes(), world_size=info.world_size
        )
        print(f"{info.device=} {info.backend=} {mesh.device_type=}", flush=True)
        assert info.device.type == mesh.device_type == "musa"
        assert info.backend == dist.get_backend()
        assert set(PATCHES) <= {
            row["id"] for row in tma.report()["patches"] if row["status"] == "applied"
        }
        if info.world_size == 1:
            assert "cpu:gloo" in dist.get_backend_config().split(",")
            cpu = torch.tensor(3)
            dist.all_reduce(cpu)
            assert cpu.item() == 3
        for axis in ("dp_shard", "dp"):
            group = mesh[axis].get_group()
            tensor = torch.tensor(info.rank + 1, device=info.device)
            dist.all_reduce(tensor, group=group)
            assert tensor.item() == sum(range(1, info.world_size + 1))
        assert info.world_size == int(os.environ["WORLD_SIZE"])
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        tma.uninstall()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preinitialized", action="store_true")
    parser.add_argument("--reject-gloo", action="store_true")
    main(**vars(parser.parse_args()))
