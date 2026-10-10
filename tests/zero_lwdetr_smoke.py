"""Two-rank LwDetr grid and optional head initialization parity."""

import math
import os
from functools import partial

import torch
import torch_musa  # noqa: F401

import training_musa_adaptor as tma

tma.install()
import deepspeed  # noqa: E402
from transformers import LwDetrConfig  # noqa: E402
from transformers.models.lw_detr.modeling_lw_detr import (  # noqa: E402
    LwDetrMLPPredictionHead,
    LwDetrMultiscaleDeformableAttention,
    LwDetrPreTrainedModel,
)


class Heads(torch.nn.Module):
    """The upstream optional branches are attribute-based, not type-based."""

    def __init__(self, enabled):
        super().__init__()
        self.level_embed = torch.nn.Parameter(torch.empty(2, 8))
        self.refpoint_embed = torch.nn.Embedding(4, 2) if enabled else None
        self.class_embed = torch.nn.Linear(8, 3) if enabled else None
        self.bbox_embed = LwDetrMLPPredictionHead(8, 8, 4, 3) if enabled else None
        self.unrelated = torch.nn.Linear(8, 8)


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    assert world == 2
    torch.musa.set_device(int(os.environ["LOCAL_RANK"]))
    deepspeed.init_distributed(dist_backend="mccl")
    ds = {
        "train_batch_size": world,
        "train_micro_batch_size_per_gpu": 1,
        "zero_optimization": {"stage": 3, "offload_param": {"device": "cpu"}},
    }
    cfg = LwDetrConfig(d_model=8, num_feature_levels=2, disable_custom_kernels=True)
    owner = LwDetrPreTrainedModel(cfg)
    original = LwDetrPreTrainedModel._init_weights.__wrapped__
    for kind, factory in [
        ("attention", partial(LwDetrMultiscaleDeformableAttention, cfg, 2, 2)),
        ("heads", partial(Heads, True)),
        ("none", partial(Heads, False)),
    ]:
        for outer in (False, True):
            reference = factory().to("musa")
            with deepspeed.zero.Init(config_dict_or_path=ds, dtype=torch.float32):
                actual = factory()
            params = list(actual.parameters())
            with torch.no_grad():
                for p in reference.parameters():
                    p.fill_(0.37)
            with deepspeed.zero.GatheredParameters(params, modifier_rank=0):
                with torch.no_grad():
                    for p in params:
                        p.fill_(0.37)
            torch.manual_seed(21)
            torch.musa.manual_seed(22)
            original(owner, reference)
            cpu_rng, musa_rng = (
                torch.get_rng_state().clone(),
                torch.musa.get_rng_state().clone(),
            )
            torch.manual_seed(21)
            torch.musa.manual_seed(22)
            if outer:
                with deepspeed.zero.GatheredParameters([params[0]], modifier_rank=0):
                    owner._init_weights(actual)
                    assert params[0].numel() > 0
            else:
                owner._init_weights(actual)
            torch.testing.assert_close(torch.get_rng_state(), cpu_rng, rtol=0, atol=0)
            torch.testing.assert_close(
                torch.musa.get_rng_state(), musa_rng, rtol=0, atol=0
            )
            assert all(p.numel() == 0 for p in params)
            with deepspeed.zero.GatheredParameters(params, modifier_rank=None):
                for p, ref in zip(
                    actual.parameters(), reference.parameters(), strict=True
                ):
                    torch.testing.assert_close(p, ref, rtol=0, atol=0)
                    copied = p.detach().clone()
                    torch.distributed.broadcast(copied, src=0)
                    torch.testing.assert_close(p, copied, rtol=0, atol=0)
                if kind == "attention":
                    expected = torch.tensor(
                        [
                            1.0,
                            0.0,
                            2.0,
                            0.0,
                            1.0,
                            0.0,
                            2.0,
                            0.0,
                            -1.0,
                            0.0,
                            -2.0,
                            0.0,
                            -1.0,
                            0.0,
                            -2.0,
                            0.0,
                        ]
                    )
                    torch.testing.assert_close(
                        actual.sampling_offsets.bias.cpu(), expected, rtol=0, atol=1e-6
                    )
                    assert torch.count_nonzero(actual.sampling_offsets.weight) == 0
                elif kind == "heads":
                    assert torch.count_nonzero(actual.refpoint_embed.weight) == 0
                    assert torch.count_nonzero(actual.bbox_embed.layers[-1].weight) == 0
                    torch.testing.assert_close(
                        actual.class_embed.bias.cpu(),
                        torch.full((3,), -math.log(99)),
                        rtol=0,
                        atol=0,
                    )
                    torch.testing.assert_close(
                        actual.class_embed.weight,
                        torch.full_like(actual.class_embed.weight, 0.37),
                        rtol=0,
                        atol=0,
                    )
            assert all(p.numel() == 0 for p in params)
            print(
                f"PASS rank={rank} kind={kind} outer={outer}: values, RNG, repartition",
                flush=True,
            )
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
