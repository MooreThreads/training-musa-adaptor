"""Two-rank grounding initializer values, RNG and conditional ownership."""

import importlib
import math
import os
from functools import partial

import torch
import torch_musa  # noqa: F401

import training_musa_adaptor as tma

tma.install()
import deepspeed  # noqa: E402


class References(torch.nn.Module):
    """The upstream reference/level branches are explicitly attribute-based."""

    def __init__(self):
        super().__init__()
        self.reference_points = torch.nn.Linear(8, 2)
        self.level_embed = torch.nn.Parameter(torch.empty(2, 8))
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
    for name, prefix in (
        ("grounding_dino", "GroundingDino"),
        ("mm_grounding_dino", "MMGroundingDino"),
    ):
        module = importlib.import_module(f"transformers.models.{name}.modeling_{name}")
        cfg = getattr(module, prefix + "Config")(
            d_model=8,
            encoder_ffn_dim=16,
            encoder_attention_heads=2,
            num_feature_levels=2,
            disable_custom_kernels=True,
        )
        owner = getattr(module, prefix + "PreTrainedModel")(cfg)
        original = type(owner)._init_weights.__wrapped__
        cases = [
            (
                "position",
                partial(getattr(module, prefix + "LearnedPositionEmbedding"), cfg),
                False,
            ),
            (
                "deformable",
                partial(
                    getattr(module, prefix + "MultiscaleDeformableAttention"), cfg, 2, 2
                ),
                False,
            ),
            (
                "bidirectional",
                partial(getattr(module, prefix + "BiMultiHeadAttention"), cfg),
                False,
            ),
            ("fusion", partial(getattr(module, prefix + "FusionLayer"), cfg), False),
            (
                "head",
                partial(getattr(module, prefix + "MLPPredictionHead"), 8, 8, 4, 3),
                False,
            ),
            ("references", References, False),
            ("references", References, True),
        ]
        if prefix == "MMGroundingDino":
            cases.append(
                (
                    "contrastive",
                    partial(module.MMGroundingDinoContrastiveEmbedding, cfg),
                    False,
                )
            )
        for kind, factory, two_stage in cases:
            cfg.two_stage = two_stage
            for outer in (False, True):
                reference = factory().to("musa")
                with deepspeed.zero.Init(config_dict_or_path=ds, dtype=torch.float32):
                    actual = factory()
                params = list(actual.parameters())
                with torch.no_grad():
                    for p in reference.parameters():
                        p.fill_(0.25)
                with deepspeed.zero.GatheredParameters(params, modifier_rank=0):
                    with torch.no_grad():
                        for p in params:
                            p.fill_(0.25)
                held = params[0]
                torch.manual_seed(51)
                torch.musa.manual_seed(52)
                original(owner, reference)
                cpu_rng, musa_rng = (
                    torch.get_rng_state().clone(),
                    torch.musa.get_rng_state().clone(),
                )
                torch.manual_seed(51)
                torch.musa.manual_seed(52)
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
                    for (key, p), (ref_key, ref) in zip(
                        actual.named_parameters(),
                        reference.named_parameters(),
                        strict=True,
                    ):
                        assert key == ref_key
                        torch.testing.assert_close(p, ref, rtol=0, atol=0)
                        copied = p.detach().clone()
                        torch.distributed.broadcast(copied, src=0)
                        torch.testing.assert_close(p, copied, rtol=0, atol=0)
                    if kind == "deformable":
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
                            actual.sampling_offsets.bias.cpu(),
                            expected,
                            rtol=0,
                            atol=1e-6,
                        )
                        assert torch.count_nonzero(actual.sampling_offsets.weight) == 0
                        assert torch.count_nonzero(actual.attention_weights.weight) == 0
                    elif kind == "head":
                        assert torch.count_nonzero(actual.layers[-1].weight) == 0
                        torch.testing.assert_close(
                            actual.layers[0].weight,
                            torch.full_like(actual.layers[0].weight, 0.25),
                            rtol=0,
                            atol=0,
                        )
                    elif kind == "fusion":
                        torch.testing.assert_close(
                            actual.vision_param,
                            torch.full_like(actual.vision_param, 1e-4),
                            rtol=0,
                            atol=0,
                        )
                    elif kind == "contrastive":
                        torch.testing.assert_close(
                            actual.bias.cpu(),
                            torch.tensor(-math.log(99)),
                            rtol=0,
                            atol=0,
                        )
                    elif kind == "references" and two_stage:
                        torch.testing.assert_close(
                            actual.reference_points.weight,
                            torch.full_like(actual.reference_points.weight, 0.25),
                            rtol=0,
                            atol=0,
                        )
                assert all(p.numel() == 0 for p in params)
                print(
                    f"PASS rank={rank} model={name} kind={kind} two_stage={two_stage} outer={outer}: values, RNG, repartition",
                    flush=True,
                )
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
