"""Two-rank ChineseCLIP values, padding buffers and original RNG parity."""

import os
from functools import partial

import torch
import torch_musa  # noqa: F401

import training_musa_adaptor as tma

tma.install()
import deepspeed  # noqa: E402
from transformers import (  # noqa: E402
    ChineseCLIPConfig,
    ChineseCLIPTextConfig,
    ChineseCLIPVisionConfig,
)
from transformers.models.chinese_clip import modeling_chinese_clip as m  # noqa: E402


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
    tc = ChineseCLIPTextConfig(
        vocab_size=17,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=8,
        type_vocab_size=2,
        pad_token_id=0,
        hidden_dropout_prob=0.0,
        initializer_range=0.05,
        initializer_factor=0.7,
    )
    vc = ChineseCLIPVisionConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        image_size=8,
        patch_size=4,
        initializer_range=0.04,
        initializer_factor=0.8,
    )
    full = ChineseCLIPConfig(
        text_config=tc.to_dict(),
        vision_config=vc.to_dict(),
        projection_dim=4,
        initializer_factor=0.6,
    )
    text_owner, vision_owner, full_owner = [
        m.ChineseCLIPPreTrainedModel(c) for c in (tc, vc, full)
    ]
    cases = [
        ("text", text_owner, partial(m.ChineseCLIPTextEmbeddings, tc)),
        ("vision", vision_owner, partial(m.ChineseCLIPVisionEmbeddings, vc)),
        ("attention", vision_owner, partial(m.ChineseCLIPVisionAttention, vc)),
        ("mlp", vision_owner, partial(m.ChineseCLIPVisionMLP, vc)),
        ("model", full_owner, partial(m.ChineseCLIPModel, full)),
    ]
    original = m.ChineseCLIPPreTrainedModel._init_weights.__wrapped__
    for kind, owner, factory in cases:
        for outer in (False, True):
            reference = factory().to("musa").eval()
            with deepspeed.zero.Init(config_dict_or_path=ds, dtype=torch.float32):
                actual = factory().eval()
            params = list(actual.parameters())
            with torch.no_grad():
                for p in reference.parameters():
                    p.fill_(0.37)
                for b in reference.buffers():
                    b.zero_()
            with deepspeed.zero.GatheredParameters(params, modifier_rank=0):
                with torch.no_grad():
                    for p in params:
                        p.fill_(0.37)
                    for b in actual.buffers():
                        b.zero_()
            held = actual.word_embeddings.weight if kind == "text" else params[0]
            torch.manual_seed(81)
            torch.musa.manual_seed(82)
            original(owner, reference)
            cpu_rng, musa_rng = (
                torch.get_rng_state().clone(),
                torch.musa.get_rng_state().clone(),
            )
            torch.manual_seed(81)
            torch.musa.manual_seed(82)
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
                for (name, p), (ref_name, ref) in zip(
                    actual.named_parameters(), reference.named_parameters(), strict=True
                ):
                    assert name == ref_name
                    torch.testing.assert_close(p, ref, rtol=0, atol=0)
                    rank0 = p.detach().clone()
                    torch.distributed.broadcast(rank0, src=0)
                    torch.testing.assert_close(p, rank0, rtol=0, atol=0)
                for b, ref in zip(actual.buffers(), reference.buffers(), strict=True):
                    torch.testing.assert_close(b.cpu(), ref.cpu(), rtol=0, atol=0)
                if kind == "text":
                    assert torch.count_nonzero(actual.word_embeddings.weight[0]) == 0
                    torch.testing.assert_close(
                        actual.position_ids.cpu(), torch.arange(8)[None], rtol=0, atol=0
                    )
                    assert torch.count_nonzero(actual.token_type_ids) == 0
                    ids = torch.tensor([[0, 1, 2, 3]], device="musa")
                    with torch.no_grad():
                        torch.testing.assert_close(
                            actual(ids), reference(ids), rtol=0, atol=0
                        )
                if kind == "attention":
                    torch.testing.assert_close(
                        actual.q_proj.bias,
                        torch.full_like(actual.q_proj.bias, 0.37),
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
                f"PASS rank={rank} kind={kind} outer={outer}: values, padding, buffers, RNG, repartition",
                flush=True,
            )
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
