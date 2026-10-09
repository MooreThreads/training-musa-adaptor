"""Two-rank DETR-family frozen BN and special initialization parity."""

import importlib
import os
from functools import partial

import torch
import torch_musa  # noqa: F401

import training_musa_adaptor as tma

tma.install()
import deepspeed  # noqa: E402
from transformers import ResNetConfig  # noqa: E402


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
        ("detr", "Detr"),
        ("conditional_detr", "ConditionalDetr"),
        ("dab_detr", "DabDetr"),
    ):
        m = importlib.import_module(f"transformers.models.{name}.modeling_{name}")
        cfg = getattr(m, prefix + "Config")(
            d_model=32,
            encoder_layers=1,
            decoder_layers=1,
            encoder_attention_heads=4,
            decoder_attention_heads=4,
            encoder_ffn_dim=64,
            decoder_ffn_dim=64,
            num_queries=4,
            num_labels=3,
            backbone_config=ResNetConfig(
                embedding_size=8,
                hidden_sizes=[8, 16],
                depths=[1, 1],
                layer_type="basic",
                out_features=["stage1", "stage2"],
            ).to_dict(),
            use_timm_backbone=False,
            use_pretrained_backbone=False,
        )
        owner = getattr(m, prefix + "PreTrainedModel")(cfg)
        original = type(owner)._init_weights.__wrapped__
        for outer in (False, True):
            with deepspeed.zero.Init(config_dict_or_path=ds, dtype=torch.float32):
                root = torch.nn.Sequential(
                    torch.nn.Sequential(torch.nn.BatchNorm2d(3)), torch.nn.Linear(3, 3)
                )
            bn = root[0][0]
            old = list(bn.parameters())
            with deepspeed.zero.GatheredParameters(old, modifier_rank=0):
                with torch.no_grad():
                    bn.weight.fill_(2)
                    bn.bias.fill_(0.5)
            if outer:
                with deepspeed.zero.GatheredParameters([old[0]], modifier_rank=None):
                    m.replace_batch_norm(root)
                    assert old[0].numel() == 3
            else:
                m.replace_batch_norm(root)
            frozen = root[0][0]
            assert all(p.numel() == 0 for p in old) and root[1].weight.numel() == 0
            torch.testing.assert_close(
                frozen.weight.cpu(), torch.full((3,), 2.0), rtol=0, atol=0
            )
            torch.testing.assert_close(
                frozen.bias.cpu(), torch.full((3,), 0.5), rtol=0, atol=0
            )
            x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 2, 2) / 10
            ref = torch.nn.functional.batch_norm(
                x,
                torch.zeros(3),
                torch.ones(3),
                torch.full((3,), 2.0),
                torch.full((3,), 0.5),
                training=False,
                eps=1e-5,
            )
            with torch.no_grad():
                torch.testing.assert_close(
                    frozen.to("musa")(x.to("musa")).cpu(), ref, rtol=1e-6, atol=1e-6
                )
            print(f"PASS rank={rank} model={name} bn outer={outer}", flush=True)
        if name == "dab_detr":
            cases = [
                partial(m.DabDetrMHAttentionMap, 8, 8, 2),
                partial(m.DabDetrForObjectDetection, cfg),
                partial(torch.nn.PReLU, 3),
            ]
        else:
            cases = [
                partial(getattr(m, prefix + "MaskHeadSmallConv"), 8, [8, 8, 8], 128),
                partial(getattr(m, prefix + "MHAttentionMap"), 8, 2),
                partial(getattr(m, prefix + "LearnedPositionEmbedding"), 4),
            ]
        for factory in cases:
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
                torch.manual_seed(71)
                torch.musa.manual_seed(72)
                original(owner, reference)
                cpu_rng, musa_rng = (
                    torch.get_rng_state().clone(),
                    torch.musa.get_rng_state().clone(),
                )
                torch.manual_seed(71)
                torch.musa.manual_seed(72)
                if outer:
                    with deepspeed.zero.GatheredParameters(
                        [params[0]], modifier_rank=0
                    ):
                        owner._init_weights(actual)
                        assert params[0].numel() > 0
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
                    for p, ref in zip(
                        actual.parameters(), reference.parameters(), strict=True
                    ):
                        torch.testing.assert_close(p, ref, rtol=0, atol=0)
                        rank0 = p.detach().clone()
                        torch.distributed.broadcast(rank0, src=0)
                        torch.testing.assert_close(p, rank0, rtol=0, atol=0)
                assert all(p.numel() == 0 for p in params)
                print(
                    f"PASS rank={rank} model={name} type={type(actual).__name__} outer={outer}: values, RNG, repartition",
                    flush=True,
                )
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
