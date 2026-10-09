"""Two-rank bounded OmDetTurbo initialization and original RNG parity."""

import math
import os

import torch
import torch_musa  # noqa: F401

import training_musa_adaptor as tma

tma.install()
import deepspeed  # noqa: E402
from transformers import OmDetTurboConfig  # noqa: E402
from transformers.models.omdet_turbo.modeling_omdet_turbo import (  # noqa: E402
    OmDetTurboDecoder,
    OmDetTurboEncoderLayer,
    OmDetTurboPreTrainedModel,
)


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
    for learned in (False, True):
        cfg = OmDetTurboConfig(
            encoder_hidden_dim=8,
            decoder_hidden_dim=8,
            encoder_attention_heads=2,
            decoder_num_heads=2,
            encoder_dim_feedforward=16,
            decoder_dim_feedforward=16,
            decoder_num_layers=1,
            num_queries=4,
            vision_features_channels=[8, 8],
            num_feature_levels=2,
            class_embed_dim=8,
            task_encoder_hidden_dim=16,
            decoder_num_points=2,
            learn_initial_query=learned,
            disable_custom_kernels=True,
        )
        owner = OmDetTurboPreTrainedModel(cfg)
        original = OmDetTurboPreTrainedModel._init_weights.__wrapped__
        for cls in (OmDetTurboEncoderLayer, OmDetTurboDecoder):
            for outer in (False, True):
                reference = cls(cfg).to("musa").eval()
                with deepspeed.zero.Init(config_dict_or_path=ds, dtype=torch.float32):
                    actual = cls(cfg).eval()
                params = list(actual.parameters())
                with torch.no_grad():
                    for p in reference.parameters():
                        p.fill_(0.25)
                with deepspeed.zero.GatheredParameters(params, modifier_rank=0):
                    with torch.no_grad():
                        for p in params:
                            p.fill_(0.25)
                torch.manual_seed(41)
                torch.musa.manual_seed(42)
                original(owner, reference)
                cpu_rng, musa_rng = (
                    torch.get_rng_state().clone(),
                    torch.musa.get_rng_state().clone(),
                )
                torch.manual_seed(41)
                torch.musa.manual_seed(42)
                held = (
                    actual.fc1.weight
                    if cls is OmDetTurboEncoderLayer
                    else actual.encoder_bbox_head.layers[-1].weight
                )
                if outer:
                    with deepspeed.zero.GatheredParameters([held], modifier_rank=0):
                        owner._init_weights(actual)
                        assert held.numel() > 0
                else:
                    owner._init_weights(actual)
                torch.testing.assert_close(
                    torch.get_rng_state(), cpu_rng, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    torch.musa.get_rng_state(), musa_rng, rtol=0, atol=0
                )
                assert all(p.numel() == 0 for p in params)
                with deepspeed.zero.GatheredParameters(params, modifier_rank=None):
                    for (name, p), (ref_name, ref) in zip(
                        actual.named_parameters(),
                        reference.named_parameters(),
                        strict=True,
                    ):
                        assert name == ref_name
                        torch.testing.assert_close(p, ref, rtol=0, atol=0)
                        rank0 = p.detach().clone()
                        torch.distributed.broadcast(rank0, src=0)
                        torch.testing.assert_close(p, rank0, rtol=0, atol=0)
                    if cls is OmDetTurboEncoderLayer:
                        for layer in (actual.fc1, actual.fc2):
                            bound = 1 / math.sqrt(layer.out_features)
                            assert (layer.weight.abs() <= bound).all()
                            assert (layer.bias.abs() <= bound).all()
                    else:
                        for mlp in (
                            actual.encoder_bbox_head,
                            *actual.decoder_bbox_head,
                        ):
                            assert torch.count_nonzero(mlp.layers[-1].weight) == 0
                            assert torch.count_nonzero(mlp.layers[-1].bias) == 0
                        # The original initializer must not modify class heads.
                        torch.testing.assert_close(
                            actual.encoder_class_head.weight,
                            torch.full_like(actual.encoder_class_head.weight, 0.25),
                            rtol=0,
                            atol=0,
                        )
                assert all(p.numel() == 0 for p in params)
                print(
                    f"PASS rank={rank} type={cls.__name__} learned={learned} outer={outer}: values, RNG, repartition",
                    flush=True,
                )
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
