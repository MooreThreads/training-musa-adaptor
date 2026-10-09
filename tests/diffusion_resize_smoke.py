"""Two-rank DiffusionGemma resize must retain vocabulary, rows and existing ties."""

import copy
import io
import os

import torch
import torch_musa  # noqa: F401

import training_musa_adaptor as tma

tma.install()
import deepspeed  # noqa: E402
from transformers import (  # noqa: E402
    DiffusionGemmaForBlockDiffusion,
    DiffusionGemmaModel,
)
from transformers.integrations import HfDeepSpeedConfig  # noqa: E402
from transformers.integrations.deepspeed import (  # noqa: E402
    set_hf_deepspeed_config,
    unset_hf_deepspeed_config,
)
from transformers.models.diffusion_gemma.modeling_diffusion_gemma import (  # noqa: E402
    DiffusionGemmaPreTrainedModel,
)

from tests.models.diffusion_gemma.test_modeling_diffusion_gemma import (  # noqa: E402
    DiffusionGemmaVisionText2TextModelTester,
)


def core_of(model):
    return model.model if isinstance(model, DiffusionGemmaForBlockDiffusion) else model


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
    keep = HfDeepSpeedConfig(ds)
    original = DiffusionGemmaPreTrainedModel._get_resized_embeddings.__wrapped__
    for cls in (DiffusionGemmaModel, DiffusionGemmaForBlockDiffusion):
        for frozen in (False, True):
            cfg = DiffusionGemmaVisionText2TextModelTester(None).get_config()
            cfg.vision_config.pooling_kernel_size = 2
            with deepspeed.zero.Init(config_dict_or_path=ds, dtype=torch.float32):
                model = cls(cfg).eval()
            core = core_of(model)
            encoder, decoder = model.get_input_embeddings(), core.decoder.embed_tokens
            decoder.embed_scale.fill_(
                3.0
            )  # Preserve this registered buffer and module.
            encoder.weight.requires_grad_(not frozen)
            initial = encoder.weight
            assert initial is decoder.weight and initial.numel() == 0
            assert model.resize_token_embeddings() is encoder
            assert encoder.weight is initial and initial.numel() == 0
            for count, multiple, mean, expected_rows in (
                (None, 16, True, 112),
                (112, None, True, 112),
                (122, None, True, 122),
                (127, 16, False, 128),
                (64, None, False, 64),
            ):
                if expected_rows == 64:
                    decoder.padding_idx = 100
                old = encoder.weight
                with deepspeed.zero.GatheredParameters([old], modifier_rank=None):
                    prior = old.detach().clone()
                reference = torch.nn.Embedding(
                    prior.shape[0],
                    prior.shape[1],
                    padding_idx=encoder.padding_idx,
                    device="musa",
                )
                with torch.no_grad():
                    reference.weight.copy_(prior)
                reference_lm = None
                if cls is DiffusionGemmaForBlockDiffusion:
                    reference_lm = torch.nn.Linear(
                        prior.shape[1], prior.shape[0], bias=False, device="musa"
                    )
                    with torch.no_grad():
                        reference_lm.weight.copy_(prior)
                torch.manual_seed(101)
                torch.musa.manual_seed(102)
                expected = (
                    original(model, reference, count, multiple, mean)
                    .weight.detach()
                    .clone()
                )
                if reference_lm is not None:
                    model._get_resized_lm_head(
                        reference_lm, expected_rows, mean_resizing=mean
                    )
                cpu_rng, musa_rng = (
                    torch.get_rng_state().clone(),
                    torch.musa.get_rng_state().clone(),
                )
                torch.manual_seed(101)
                torch.musa.manual_seed(102)
                returned = model.resize_token_embeddings(
                    count, pad_to_multiple_of=multiple, mean_resizing=mean
                )
                torch.testing.assert_close(
                    torch.get_rng_state(), cpu_rng, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    torch.musa.get_rng_state(), musa_rng, rtol=0, atol=0
                )
                assert returned is encoder and core.decoder.embed_tokens is decoder
                assert encoder.weight is decoder.weight and decoder.embed_scale == 3.0
                assert encoder.num_embeddings == decoder.num_embeddings == expected_rows
                assert model.config.text_config.vocab_size == expected_rows
                assert encoder.weight.requires_grad is (not frozen)
                assert encoder.weight.shape == (expected_rows, 32)
                torch.testing.assert_close(encoder.weight, expected, rtol=0, atol=0)
                n = min(prior.shape[0], expected_rows)
                torch.testing.assert_close(
                    encoder.weight[:n], prior[:n], rtol=0, atol=0
                )
                same = encoder.weight.detach().clone()
                torch.distributed.broadcast(same, src=0)
                torch.testing.assert_close(same, encoder.weight, rtol=0, atol=0)
                ids = torch.tensor([expected_rows - 1], device="musa")
                torch.testing.assert_close(
                    decoder(ids), encoder.weight[ids] * 3.0, rtol=0, atol=0
                )
                if expected_rows == 64:
                    assert decoder.padding_idx is None and encoder.padding_idx == 0
                if cls is DiffusionGemmaForBlockDiffusion:
                    assert model.lm_head.weight is encoder.weight
                    assert model.lm_head.out_features == expected_rows
                    assert (
                        model.lm_head(torch.zeros(1, 32, device="musa")).shape[-1]
                        == expected_rows
                    )
            with deepspeed.zero.GatheredParameters(
                list(model.parameters()), modifier_rank=None
            ):
                state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
            stream = io.BytesIO()
            torch.save(state, stream)
            stream.seek(0)
            unset_hf_deepspeed_config()
            try:
                restored = cls(copy.deepcopy(model.config))
                restored.load_state_dict(torch.load(stream, weights_only=True))
                restored_core = core_of(restored)
                assert (
                    restored.get_input_embeddings().weight
                    is restored_core.decoder.embed_tokens.weight
                )
                torch.testing.assert_close(
                    restored.get_input_embeddings().weight,
                    encoder.weight.cpu(),
                    rtol=0,
                    atol=0,
                )
                if cls is DiffusionGemmaForBlockDiffusion:
                    assert (
                        restored.lm_head.weight
                        is restored_core.decoder.embed_tokens.weight
                    )
            finally:
                set_hf_deepspeed_config(keep)
            print(
                f"PASS rank={rank} cls={cls.__name__} frozen={frozen}: resize, ties, rows, padding, restore",
                flush=True,
            )
    from training_musa_adaptor.patches.transformers.resize_embeddings import (
        replace_diffusion_tied_embeddings,
    )

    # Scope and foreign-writer checks use the last real MUSA model.
    embedding = model.get_input_embeddings()
    decoder = core_of(model).decoder.embed_tokens
    old = embedding.weight
    calls = []

    def delegate(self, value, count=None, multiple=None, mean=True):
        calls.append((self, value, count, multiple, mean))
        return value

    wrapped = replace_diffusion_tied_embeddings(delegate)
    model.hf_quantizer = object()
    assert wrapped(model, embedding, 70, None, False) is embedding
    assert calls[-1] == (model, embedding, 70, None, False)
    assert decoder.weight is old
    model.hf_quantizer = None
    decoder.weight = torch.nn.Parameter(old.detach().clone())
    untied = decoder.weight
    assert wrapped(model, embedding, 70) is embedding
    assert decoder.weight is untied and embedding.weight is old
    decoder.weight = old
    foreign = torch.nn.Parameter(torch.zeros_like(old))

    def writer(self, value, count=None, multiple=None, mean=True):
        value.weight = torch.nn.Parameter(torch.ones_like(old))
        decoder.weight = foreign
        return value

    replace_diffusion_tied_embeddings(writer)(model, embedding, 64)
    assert decoder.weight is foreign
    assert embedding.weight.requires_grad == old.requires_grad
    print(f"PASS rank={rank} guards: quantized, untied, foreign writer", flush=True)
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
