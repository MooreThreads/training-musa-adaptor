"""Two-rank audio initializer parity, including computed weight and gradients."""

import importlib
import os
from functools import partial

import torch
import torch_musa  # noqa: F401

import training_musa_adaptor as tma

tma.install()
import deepspeed  # noqa: E402
from transformers.integrations import HfDeepSpeedConfig  # noqa: E402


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
    detection = HfDeepSpeedConfig(ds)
    for name, prefix in (
        ("unispeech_sat", "UniSpeechSat"),
        ("wav2vec2", "Wav2Vec2"),
        ("wav2vec2_conformer", "Wav2Vec2Conformer"),
        ("unispeech", "UniSpeech"),
        ("wavlm", "WavLM"),
    ):
        module = importlib.import_module(f"transformers.models.{name}.modeling_{name}")
        cfg = getattr(module, prefix + "Config")(
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            conv_dim=(4,),
            conv_stride=(2,),
            conv_kernel=(3,),
            num_conv_pos_embeddings=4,
            num_conv_pos_embedding_groups=2,
            num_codevector_groups=2,
            num_codevectors_per_group=4,
            codevector_dim=8,
            proj_codevector_dim=4,
            vocab_size=17,
            mask_time_prob=0.0,
            mask_feature_prob=0.0,
        )
        owner = getattr(module, prefix + "PreTrainedModel")(cfg)
        original = type(owner)._init_weights.__wrapped__
        positional = getattr(module, prefix + "PositionalConvEmbedding")
        cases = [
            ("conv", partial(positional, cfg)),
            ("position", partial(positional, cfg)),
            ("feature", partial(getattr(module, prefix + "FeatureProjection"), cfg)),
            (
                "quantizer",
                partial(getattr(module, prefix + "GumbelVectorQuantizer"), cfg),
            ),
        ]
        if prefix in ("Wav2Vec2", "Wav2Vec2Conformer"):
            cases.append(
                (
                    "pretraining",
                    partial(getattr(module, prefix + "ForPreTraining"), cfg),
                )
            )
        for kind, factory in cases:
            for outer in (False, True):
                reference = factory()
                reference = (
                    (reference.conv if kind == "conv" else reference).to("musa").eval()
                )
                with deepspeed.zero.Init(config_dict_or_path=ds, dtype=torch.float32):
                    actual = factory()
                    actual = (actual.conv if kind == "conv" else actual).eval()
                params = list(actual.parameters())
                assert all(p.numel() == 0 for p in params)
                with torch.no_grad():
                    for p in reference.parameters():
                        p.fill_(0.25)
                with deepspeed.zero.GatheredParameters(params, modifier_rank=0):
                    with torch.no_grad():
                        for p in params:
                            p.fill_(0.25)
                if kind in ("conv", "position"):
                    conv = actual if kind == "conv" else actual.conv
                    held = conv.parametrizations.weight.original0
                elif kind == "feature":
                    held = actual.projection.weight
                elif kind == "quantizer":
                    held = actual.weight_proj.weight
                else:
                    held = actual.project_hid.weight
                torch.manual_seed(85)
                torch.musa.manual_seed(86)
                original(owner, reference)
                cpu_rng, musa_rng = (
                    torch.get_rng_state().clone(),
                    torch.musa.get_rng_state().clone(),
                )
                torch.manual_seed(85)
                torch.musa.manual_seed(86)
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
                        copy = p.detach().clone()
                        torch.distributed.broadcast(copy, src=0)
                        torch.testing.assert_close(p, copy, rtol=0, atol=0)
                    if kind in ("conv", "position"):
                        conv = actual if kind == "conv" else actual.conv
                        g = (
                            conv.parametrizations.weight.original0.detach()
                            .cpu()
                            .double()
                        )
                        v = (
                            conv.parametrizations.weight.original1.detach()
                            .cpu()
                            .double()
                        )
                        oracle = v * g / v.square().sum((0, 1), keepdim=True).sqrt()
                        torch.testing.assert_close(
                            conv.weight.detach().cpu().double(),
                            oracle,
                            rtol=1e-6,
                            atol=1e-6,
                        )
                        x = (
                            torch.arange(
                                128, device="musa", dtype=torch.float32
                            ).reshape(2, 8, 8)
                            / 100
                        ).requires_grad_()
                        y = x.detach().clone().requires_grad_()
                        out, ref_out = actual(x), reference(y)
                        torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
                        out.sum().backward()
                        ref_out.sum().backward()
                        torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)
                        for p, ref in zip(
                            actual.parameters(), reference.parameters(), strict=True
                        ):
                            torch.testing.assert_close(p.grad, ref.grad, rtol=0, atol=0)
                assert all(p.numel() == 0 for p in params)
                print(
                    f"PASS rank={rank} model={name} kind={kind} outer={outer}: values, RNG, repartition",
                    flush=True,
                )
    assert detection.config == ds
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
