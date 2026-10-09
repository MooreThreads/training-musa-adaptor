"""Two-rank original-value/RNG parity for shape-dependent initializers."""

import math
import os

import torch
import torch_musa  # noqa: F401

import training_musa_adaptor as tma

tma.install()
import deepspeed  # noqa: E402
from transformers import (  # noqa: E402
    Siglip2Config,
    Siglip2VisionConfig,
    T5Gemma2Config,
    WhisperConfig,
)
from transformers.models.siglip2 import modeling_siglip2 as sig  # noqa: E402
from transformers.models.t5gemma2 import modeling_t5gemma2 as t5  # noqa: E402
from transformers.models.whisper import modeling_whisper as wh  # noqa: E402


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
    vc = Siglip2VisionConfig(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_hidden_layers=1,
        num_patches=4,
        patch_size=2,
    )
    sc = Siglip2Config(vision_config=vc.to_dict(), num_labels=3)
    wc = WhisperConfig(
        d_model=8,
        encoder_layers=1,
        encoder_attention_heads=2,
        encoder_ffn_dim=16,
        num_mel_bins=4,
        max_source_positions=8,
        vocab_size=17,
        pad_token_id=0,
    )
    sig_owner = sig.Siglip2PreTrainedModel(sc)
    cases = [
        (
            t5.T5Gemma2PreTrainedModel(T5Gemma2Config()),
            lambda: t5.T5Gemma2ClassificationHead(8, 3),
        ),
        (wh.WhisperPreTrainedModel(wc), lambda: wh.WhisperEncoder(wc)),
        (sig_owner, lambda: sig.Siglip2VisionEmbeddings(vc)),
        (sig_owner, lambda: sig.Siglip2Attention(vc)),
        (sig_owner, lambda: sig.Siglip2MLP(vc)),
        (sig_owner, lambda: sig.Siglip2MultiheadAttentionPoolingHead(vc)),
        (sig_owner, lambda: sig.Siglip2ForImageClassification(sc)),
    ]
    for owner, factory in cases:
        original = type(owner)._init_weights.__wrapped__
        for outer in (False, True):
            reference = factory().to("musa").eval()
            with deepspeed.zero.Init(config_dict_or_path=ds, dtype=torch.float32):
                actual = factory().eval()
            params = list(actual.parameters())
            assert all(p.numel() == 0 for p in params)
            with torch.no_grad():
                for p in reference.parameters():
                    p.fill_(0.25)
            with deepspeed.zero.GatheredParameters(params, modifier_rank=0):
                with torch.no_grad():
                    for p in params:
                        p.fill_(0.25)
            torch.manual_seed(61)
            torch.musa.manual_seed(62)
            original(owner, reference)
            cpu_rng, musa_rng = (
                torch.get_rng_state().clone(),
                torch.musa.get_rng_state().clone(),
            )
            torch.manual_seed(61)
            torch.musa.manual_seed(62)
            # Hold one relevant parameter, rather than an unrelated first child.
            if hasattr(actual, "out_proj"):
                held = actual.out_proj.weight
            elif hasattr(actual, "embed_positions"):
                held = actual.embed_positions.weight
            elif hasattr(actual, "position_embedding"):
                held = actual.position_embedding.weight
            elif hasattr(actual, "fc1"):
                held = actual.fc1.weight
            elif hasattr(actual, "probe"):
                held = actual.probe
            else:
                held = actual.classifier.weight
            if outer:
                with deepspeed.zero.GatheredParameters([held], modifier_rank=0):
                    owner._init_weights(actual)
                    assert held.numel() > 0
            else:
                owner._init_weights(actual)
            torch.testing.assert_close(torch.get_rng_state(), cpu_rng, rtol=0, atol=0)
            torch.testing.assert_close(
                torch.musa.get_rng_state(), musa_rng, rtol=0, atol=0
            )
            assert all(p.numel() == 0 for p in params)
            with deepspeed.zero.GatheredParameters(params, modifier_rank=None):
                for (name, p), (ref_name, ref_p) in zip(
                    actual.named_parameters(), reference.named_parameters(), strict=True
                ):
                    assert name == ref_name
                    torch.testing.assert_close(p, ref_p, rtol=0, atol=0)
                    from_rank0 = p.detach().clone()
                    torch.distributed.broadcast(from_rank0, src=0)
                    torch.testing.assert_close(p, from_rank0, rtol=0, atol=0)
                if isinstance(actual, wh.WhisperEncoder):
                    expected = torch.tensor(
                        [
                            [math.sin(i * 10000 ** (-j / 3)) for j in range(4)]
                            + [math.cos(i * 10000 ** (-j / 3)) for j in range(4)]
                            for i in range(8)
                        ]
                    )
                    torch.testing.assert_close(
                        actual.embed_positions.weight.cpu(),
                        expected,
                        rtol=1e-6,
                        atol=1e-6,
                    )
                if isinstance(actual, (t5.T5Gemma2ClassificationHead, sig.Siglip2MLP)):
                    x = (
                        torch.arange(16, dtype=torch.float32, device="musa").reshape(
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
                f"PASS rank={rank} type={type(actual).__name__} outer={outer}: values, RNG, repartition",
                flush=True,
            )
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
