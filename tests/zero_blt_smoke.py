"""Two-rank BLT initialization must match the original values and RNG exactly."""

import os

import torch
import torch_musa  # noqa: F401

import training_musa_adaptor as tma

tma.install()
import deepspeed  # noqa: E402
from transformers.models.blt.configuration_blt import (  # noqa: E402
    BltLocalEncoderConfig,
)
from transformers.models.blt.modeling_blt import (  # noqa: E402
    BltCrossAttention,
    BltMLP,
    BltPreTrainedModel,
    BltSelfAttention,
)


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    assert world == 2
    torch.musa.set_device(int(os.environ["LOCAL_RANK"]))
    deepspeed.init_distributed(dist_backend="mccl")
    config = BltLocalEncoderConfig(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=1,
    )
    owner = BltPreTrainedModel(config)
    original = BltPreTrainedModel._init_weights.__wrapped__
    ds_config = {
        "train_batch_size": world,
        "train_micro_batch_size_per_gpu": 1,
        "zero_optimization": {"stage": 3, "offload_param": {"device": "cpu"}},
    }
    for cls in (BltMLP, BltSelfAttention, BltCrossAttention):
        args = (config,) if cls is BltMLP else (config, 0)
        for outer in (False, True):
            reference = cls(*args).to("musa")
            with deepspeed.zero.Init(
                config_dict_or_path=ds_config, dtype=torch.float32
            ):
                partitioned = cls(*args)
            params = list(partitioned.parameters())
            assert all(p.numel() == 0 for p in params)
            torch.manual_seed(72)
            torch.musa.manual_seed(73)
            original(owner, reference)
            cpu_rng = torch.get_rng_state().clone()
            musa_rng = torch.musa.get_rng_state().clone()
            torch.manual_seed(72)
            torch.musa.manual_seed(73)
            if outer:
                with deepspeed.zero.GatheredParameters([params[0]], modifier_rank=0):
                    owner._init_weights(partitioned)
                    assert params[0].numel() > 0
            else:
                owner._init_weights(partitioned)
            torch.testing.assert_close(torch.get_rng_state(), cpu_rng, rtol=0, atol=0)
            torch.testing.assert_close(
                torch.musa.get_rng_state(), musa_rng, rtol=0, atol=0
            )
            assert all(p.numel() == 0 for p in params)
            with deepspeed.zero.GatheredParameters(params, modifier_rank=None):
                for (name, p), (ref_name, ref_p) in zip(
                    partitioned.named_parameters(),
                    reference.named_parameters(),
                    strict=True,
                ):
                    assert name == ref_name
                    torch.testing.assert_close(p, ref_p, rtol=0, atol=0)
                    value = p.detach().clone()
                    torch.distributed.broadcast(value, src=0)
                    torch.testing.assert_close(value, p, rtol=0, atol=0)
                if cls is BltMLP:
                    x = (
                        torch.arange(16, dtype=torch.float32, device="musa").reshape(
                            2, 8
                        )
                        / 10
                    )
                    with torch.no_grad():
                        torch.testing.assert_close(
                            partitioned(x), reference(x), rtol=0, atol=0
                        )
            assert all(p.numel() == 0 for p in params)
            print(
                f"PASS rank={rank} type={cls.__name__} outer={outer}: values, RNG, repartition",
                flush=True,
            )
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
