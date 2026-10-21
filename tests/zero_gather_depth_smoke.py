"""Two-rank outer gather ownership, subgroup broadcast and CPU repartition."""

import os

import torch
import torch_musa  # noqa: F401

import training_musa_adaptor as adaptor
from training_musa_adaptor.patches.transformers.zero_init import (
    _non_overlapping_gather_factory,
)


def main():
    adaptor.install()
    import deepspeed

    rank = int(os.environ["RANK"])
    torch.musa.set_device(int(os.environ["LOCAL_RANK"]))
    deepspeed.init_distributed(dist_backend="mccl")
    world = torch.distributed.get_world_size()
    assert world == 2
    config = {
        "train_micro_batch_size_per_gpu": 1,
        "train_batch_size": world,
        "zero_optimization": {
            "stage": 3,
            "offload_param": {"device": "cpu", "pin_memory": True},
        },
    }
    subgroup = torch.distributed.new_group(list(range(world)))
    for group in (None, subgroup):
        with deepspeed.zero.Init(
            config_dict_or_path=config, data_parallel_group=group, dtype=torch.float32
        ):
            module = torch.nn.Linear(2, 2, bias=False)
        parameter = module.weight
        filtered = _non_overlapping_gather_factory(deepspeed.zero.GatheredParameters)
        for fail_body in (False, True):
            try:
                with deepspeed.zero.GatheredParameters([parameter], modifier_rank=0):
                    assert parameter._ds_z3_gathered_param_context_depth == 1
                    with filtered([parameter], modifier_rank=0):
                        assert parameter.shape == (2, 2)
                        if rank == 0:
                            with torch.no_grad():
                                parameter.fill_(7 if not fail_body else 9)
                    assert parameter.shape == (2, 2)
                    if fail_body:
                        raise ValueError("body failed")
            except ValueError as error:
                assert fail_body and str(error) == "body failed"
            assert not hasattr(parameter, "_ds_z3_gathered_param_context_depth")
            assert parameter.numel() == 0 and parameter.ds_numel == 4
            assert parameter.ds_tensor.device.type == "cpu"
            with deepspeed.zero.GatheredParameters([parameter], modifier_rank=None):
                torch.testing.assert_close(
                    parameter, torch.full_like(parameter, 7 if not fail_body else 9)
                )
        print(
            f"GATHER DEPTH: rank {rank}, subgroup={group is not None} passed",
            flush=True,
        )
    torch.distributed.destroy_process_group(subgroup)
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
