"""Two-rank MaskFormer initializer branches and untouched parameter parity."""

import os
from functools import partial

import torch
import torch_musa  # noqa: F401

import training_musa_adaptor as tma

tma.install()
import deepspeed  # noqa: E402
from transformers.models.maskformer import modeling_maskformer as mf  # noqa: E402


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
    dc = mf.MaskFormerDetrConfig(
        d_model=32,
        decoder_layers=1,
        decoder_attention_heads=4,
        decoder_ffn_dim=64,
        num_queries=4,
        init_xavier_std=0.7,
    )
    config = mf.MaskFormerConfig(
        decoder_config=dc.to_dict(),
        fpn_feature_size=32,
        mask_feature_size=32,
        init_xavier_std=1.3,
    )
    detr = mf.MaskFormerDetrPreTrainedModel(dc)
    owner = mf.MaskFormerPreTrainedModel(config)
    cases = [
        (
            "conv_head",
            detr,
            partial(mf.MaskFormerDetrMaskHeadSmallConv, 8, [8, 8, 8], 128),
        ),
        ("attention", detr, partial(mf.MaskFormerDetrMHAttentionMap, 8, 2)),
        ("position", detr, partial(mf.MaskFormerDetrLearnedPositionEmbedding, 4)),
        ("project", owner, partial(mf.MaskFormerTransformerModule, 16, config)),
        ("no_project", owner, partial(mf.MaskFormerTransformerModule, 32, config)),
        ("fpn", owner, partial(mf.MaskFormerFPNModel, 8, [8, 8], 32)),
        ("fpn_layer", owner, partial(mf.MaskFormerFPNLayer, 32, 8)),
        ("fpn_conv", owner, partial(mf.MaskFormerFPNConvLayer, 8, 32)),
        ("mlp", owner, partial(mf.MaskformerMLPPredictionHead, 8, 16, 4)),
        ("batchnorm", owner, partial(torch.nn.BatchNorm2d, 4)),
    ]
    for kind, initializer, factory in cases:
        original = type(initializer)._init_weights.__wrapped__
        for outer in (False, True):
            reference = factory().to("musa").eval()
            with deepspeed.zero.Init(config_dict_or_path=ds, dtype=torch.float32):
                actual = factory().eval()
            params = list(actual.parameters())
            with torch.no_grad():
                for p in reference.parameters():
                    p.fill_(0.25)
                for b in reference.buffers():
                    b.zero_()
            with deepspeed.zero.GatheredParameters(params, modifier_rank=0):
                with torch.no_grad():
                    for p in params:
                        p.fill_(0.25)
                    for b in actual.buffers():
                        b.zero_()
            torch.manual_seed(91)
            torch.musa.manual_seed(92)
            original(initializer, reference)
            cpu_rng, musa_rng = (
                torch.get_rng_state().clone(),
                torch.musa.get_rng_state().clone(),
            )
            torch.manual_seed(91)
            torch.musa.manual_seed(92)
            if outer:
                with deepspeed.zero.GatheredParameters([params[0]], modifier_rank=0):
                    initializer._initialize_weights(actual)
                    assert params[0].numel() > 0
            else:
                initializer._initialize_weights(actual)
            torch.testing.assert_close(torch.get_rng_state(), cpu_rng, rtol=0, atol=0)
            torch.testing.assert_close(
                torch.musa.get_rng_state(), musa_rng, rtol=0, atol=0
            )
            assert all(p.numel() == 0 for p in params)
            with deepspeed.zero.GatheredParameters(params, modifier_rank=None):
                for (key, p), (ref_key, ref) in zip(
                    actual.named_parameters(), reference.named_parameters(), strict=True
                ):
                    assert key == ref_key
                    torch.testing.assert_close(p, ref, rtol=0, atol=0)
                    rank0 = p.detach().clone()
                    torch.distributed.broadcast(rank0, src=0)
                    torch.testing.assert_close(p, rank0, rtol=0, atol=0)
                for b, ref in zip(actual.buffers(), reference.buffers(), strict=True):
                    torch.testing.assert_close(b.cpu(), ref.cpu(), rtol=0, atol=0)
                if kind == "no_project":
                    assert actual.input_projection is None
                    assert all((p == 0.25).all() for p in params)
                if kind == "fpn_layer":
                    torch.testing.assert_close(
                        actual.block.get_submodule("0").weight,
                        torch.full_like(actual.block.get_submodule("0").weight, 0.25),
                        rtol=0,
                        atol=0,
                    )
                if kind == "mlp":
                    x = (
                        torch.arange(16, device="musa", dtype=torch.float32).reshape(
                            2, 8
                        )
                        / 10
                    )
                    with torch.no_grad():
                        torch.testing.assert_close(
                            actual(x), reference(x), rtol=0, atol=0
                        )
            assert all(p.numel() == 0 for p in params)
            print(
                f"PASS rank={rank} kind={kind} outer={outer}: values, buffers, RNG, repartition",
                flush=True,
            )
    # Buffer-only branch must still execute original loss initialization.
    loss = mf.MaskFormerLoss(3, torch.nn.Identity(), {}, 0.2).to("musa")
    loss.empty_weight.zero_()
    owner._init_weights(loss)
    torch.testing.assert_close(
        loss.empty_weight.cpu(), torch.tensor([1.0, 1.0, 1.0, 0.2]), rtol=0, atol=0
    )
    print(f"PASS rank={rank} loss-buffer", flush=True)
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
