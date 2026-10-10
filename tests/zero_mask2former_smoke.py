"""Two-rank Mask2Former logical-rank and child initialization checks."""

import os
from functools import partial

import torch
import torch_musa  # noqa: F401

import training_musa_adaptor as tma

tma.install()
import deepspeed  # noqa: E402
from transformers import Mask2FormerConfig  # noqa: E402
from transformers.models.mask2former import modeling_mask2former as m  # noqa: E402


def all_params(module):
    values = list(module.parameters())
    # Upstream TransformerModule stores its projections in a plain list.
    if isinstance(module, m.Mask2FormerTransformerModule):
        values.extend(
            p for layer in module.input_projections for p in layer.parameters()
        )
    return list({id(p): p for p in values}.values())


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
    cfg = Mask2FormerConfig(
        hidden_dim=32,
        feature_size=32,
        mask_feature_size=32,
        num_attention_heads=4,
        dim_feedforward=64,
        encoder_layers=1,
        decoder_layers=2,
        num_queries=4,
        dropout=0.0,
        init_xavier_std=0.7,
    )
    owner = m.Mask2FormerPreTrainedModel(cfg)
    original = m.Mask2FormerPreTrainedModel._init_weights.__wrapped__
    cases = [
        (
            "grid",
            partial(
                m.Mask2FormerPixelDecoderEncoderMultiscaleDeformableAttention,
                8,
                2,
                2,
                2,
            ),
        ),
        ("decoder", partial(m.Mask2FormerMaskedAttentionDecoderLayer, cfg)),
        ("pixel", partial(m.Mask2FormerPixelDecoder, cfg, [8, 16, 32, 64])),
        ("projection", partial(m.Mask2FormerTransformerModule, 16, cfg)),
        ("sequential", partial(m.Mask2FormerTransformerModule, 32, cfg)),
    ]
    for kind, factory in cases:
        for outer in (False, True):
            reference = factory().to("musa")
            if isinstance(reference, m.Mask2FormerTransformerModule):
                for layer in reference.input_projections:
                    layer.to("musa")
            with deepspeed.zero.Init(config_dict_or_path=ds, dtype=torch.float32):
                actual = factory()
            params, refs = all_params(actual), all_params(reference)
            with torch.no_grad():
                for p in refs:
                    p.fill_(0.37)
            with deepspeed.zero.GatheredParameters(params, modifier_rank=0):
                with torch.no_grad():
                    for p in params:
                        p.fill_(0.37)
            torch.manual_seed(61)
            torch.musa.manual_seed(62)
            original(owner, reference)
            cpu_rng, musa_rng = (
                torch.get_rng_state().clone(),
                torch.musa.get_rng_state().clone(),
            )
            torch.manual_seed(61)
            torch.musa.manual_seed(62)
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
                for p, ref in zip(params, refs, strict=True):
                    torch.testing.assert_close(p, ref, rtol=0, atol=0)
                    copied = p.detach().clone()
                    torch.distributed.broadcast(copied, src=0)
                    torch.testing.assert_close(p, copied, rtol=0, atol=0)
                if kind == "grid":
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
                elif kind == "decoder":
                    assert torch.count_nonzero(actual.cross_attn.in_proj_bias) == 0
                    torch.testing.assert_close(
                        actual.fc1.bias,
                        torch.full_like(actual.fc1.bias, 0.37),
                        rtol=0,
                        atol=0,
                    )
                    assert not torch.equal(
                        actual.fc1.weight, torch.full_like(actual.fc1.weight, 0.37)
                    )
                elif kind == "pixel":
                    assert torch.count_nonzero(actual.level_embed) == 0
                elif kind == "sequential":
                    assert all((p == 0.37).all() for p in params)
            assert all(p.numel() == 0 for p in params)
            print(
                f"PASS rank={rank} kind={kind} outer={outer}: values, RNG, repartition",
                flush=True,
            )
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
