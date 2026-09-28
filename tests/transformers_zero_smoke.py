"""Two-rank ZeRO init/resize/Adam and fresh-process checkpoint acceptance.

Launch once with --mode save, then in a new torchrun with --mode resume.
Uses an explicitly requested torch Adam optimizer; fused_adam is a separate
unsupported-build issue and is not silently substituted by the adaptor.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import torch_musa  # noqa: F401

import training_musa_adaptor as tma

tma.install()
import deepspeed
from transformers import BertConfig, BertForMaskedLM
from transformers.integrations.deepspeed import HfDeepSpeedConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("save", "resume"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.musa.set_device(int(os.environ["LOCAL_RANK"]))
    torch.manual_seed(17)
    torch.musa.manual_seed(17)
    deepspeed.init_distributed(dist_backend="mccl")
    config = {
        "train_micro_batch_size_per_gpu": 1,
        "train_batch_size": world,
        "gradient_accumulation_steps": 1,
        "zero_optimization": {"stage": 3},
        "fp16": {"enabled": False},
        "bf16": {"enabled": False},
        "optimizer": {"type": "Adam", "params": {"lr": 0.001, "torch_adam": True}},
    }
    hf_config = HfDeepSpeedConfig(config)
    with deepspeed.zero.Init(config_dict_or_path=config, dtype=torch.float32):
        model = BertForMaskedLM(
            BertConfig(
                vocab_size=17,
                hidden_size=8,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=16,
                pad_token_id=0,
            )
        )
    model.resize_token_embeddings(19, mean_resizing=False)
    model.resize_token_embeddings(17, mean_resizing=False)
    with deepspeed.zero.GatheredParameters(
        model.get_input_embeddings().weight, modifier_rank=None
    ):
        assert model.get_input_embeddings().weight.shape == (17, 8)
        assert torch.count_nonzero(model.get_input_embeddings().weight[0]) == 0
    engine, _, _, _ = deepspeed.initialize(
        model=model, model_parameters=model.parameters(), config=config
    )
    device = torch.device("musa", int(os.environ["LOCAL_RANK"]))
    ids = torch.tensor([[1 + rank, 2, 3, 4]], device=device)

    def step():
        loss = engine(input_ids=ids, labels=ids).loss
        assert torch.isfinite(loss)
        engine.backward(loss)
        engine.step()
        return loss.detach().cpu()

    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "save":
        step()
        engine.save_checkpoint(str(args.output / "checkpoint"), tag="one")
        torch.save(
            {"cpu": torch.get_rng_state(), "musa": torch.musa.get_rng_state()},
            args.output / f"rng-{rank}.pt",
        )
    else:
        loaded, _ = engine.load_checkpoint(str(args.output / "checkpoint"), tag="one")
        assert loaded
        rng = torch.load(args.output / f"rng-{rank}.pt", weights_only=True)
        torch.set_rng_state(rng["cpu"])
        torch.musa.set_rng_state(rng["musa"])
    loss = step()
    with deepspeed.zero.GatheredParameters(
        list(engine.module.parameters()), modifier_rank=None
    ):
        weights = [p.detach().cpu().clone() for p in engine.module.parameters()]
    output = {"loss": loss, "weights": weights, "rng": torch.musa.get_rng_state()}
    if args.mode == "save":
        torch.save(output, args.output / f"expected-{rank}.pt")
    else:
        expected = torch.load(args.output / f"expected-{rank}.pt", weights_only=True)
        torch.testing.assert_close(loss, expected["loss"], rtol=1e-5, atol=1e-6)
        for got, want in zip(weights, expected["weights"], strict=True):
            torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
        assert torch.equal(output["rng"], expected["rng"])
    print(f"zero acceptance {args.mode} rank={rank} passed", flush=True)
    assert hf_config is not None
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
