"""Two-rank outer-ZeRO reuse, child initialization and fresh-process resume."""

from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path

import torch
import torch_musa  # noqa: F401

import training_musa_adaptor as tma

tma.install()
import deepspeed  # noqa: E402
from deepspeed.runtime.config import DeepSpeedConfig  # noqa: E402
from deepspeed.runtime.zero import partition_parameters as partition  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    FunnelConfig,
    LlamaConfig,
    T5GemmaConfig,
)
from transformers import modeling_utils as hf  # noqa: E402
from transformers.integrations import HfDeepSpeedConfig  # noqa: E402
from transformers.models.funnel.modeling_funnel import (  # noqa: E402
    FunnelBaseModel,
    FunnelEmbeddings,
)
from transformers.models.t5gemma.modeling_t5gemma import (  # noqa: E402
    T5GemmaClassificationHead,
    T5GemmaLMHead,
    T5GemmaPreTrainedModel,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("save", "resume", "check"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.musa.set_device(int(os.environ["LOCAL_RANK"]))
    deepspeed.init_distributed(dist_backend="mccl")
    stage_only = {"zero_optimization": {"stage": 3}}
    original_config = copy.deepcopy(stage_only)
    detection = HfDeepSpeedConfig(stage_only)
    train_config = {
        "train_micro_batch_size_per_gpu": 1,
        "train_batch_size": world,
        "gradient_accumulation_steps": 1,
        "zero_optimization": {"stage": 3},
        "optimizer": {"type": "Adam", "params": {"lr": 0.001, "torch_adam": True}},
        "fp16": {"enabled": False},
        "bf16": {"enabled": False},
    }
    # The compatibility patch must not legalize an invalid training config.
    try:
        DeepSpeedConfig(stage_only)
    except AssertionError as exc:
        assert "train_batch_size" in str(exc)
    else:
        raise AssertionError("training batch validation was bypassed")
    torch.manual_seed(613)
    torch.musa.manual_seed(614)
    with deepspeed.zero.Init(config_dict_or_path=train_config, dtype=torch.float32):
        assert partition.zero_init_context == 1 and not hf._is_ds_init_called
        if args.mode == "check":
            try:
                AutoModelForCausalLM.from_config(
                    LlamaConfig(), dtype="invalid_dtype_for_exception_check"
                )
            except AttributeError:
                assert not hf._is_ds_init_called and partition.zero_init_context == 1
            else:
                raise AssertionError("expected original dtype error")
        model = AutoModelForCausalLM.from_config(
            LlamaConfig(
                vocab_size=17,
                hidden_size=8,
                intermediate_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                attention_dropout=0.1,
                pad_token_id=0,
            ),
            attn_implementation="eager",
        )
        assert partition.zero_init_context == 1 and not hf._is_ds_init_called
        assert detection.config == original_config and stage_only == original_config
        funnel = FunnelBaseModel(
            FunnelConfig(
                vocab_size=17,
                block_sizes=[1],
                block_repeats=[1],
                num_decoder_layers=1,
                d_model=8,
                n_head=2,
                d_head=4,
                d_inner=16,
                pad_token_id=3,
            )
        )
        t5_owner = T5GemmaPreTrainedModel(T5GemmaConfig(tie_word_embeddings=False))
        heads = [T5GemmaLMHead(8, 17), T5GemmaClassificationHead(8, 3)]
        for head in heads:
            t5_owner._initialize_weights(head)
    assert partition.zero_init_context == 0 and not hf._is_ds_init_called
    checks = [(funnel.embeddings.word_embeddings.weight, (17, 8))] + [
        (head.out_proj.weight, (head.out_proj.out_features, 8)) for head in heads
    ]
    for parameter, shape in checks:
        with deepspeed.zero.GatheredParameters([parameter], modifier_rank=None):
            assert tuple(parameter.shape) == shape and torch.isfinite(parameter).all()
            assert torch.count_nonzero(parameter) > 0
            copy_from_rank0 = parameter.detach().clone()
            torch.distributed.broadcast(copy_from_rank0, src=0)
            torch.testing.assert_close(parameter, copy_from_rank0, rtol=0, atol=0)
    with deepspeed.zero.GatheredParameters(
        [funnel.embeddings.word_embeddings.weight], modifier_rank=None
    ):
        assert torch.count_nonzero(funnel.embeddings.word_embeddings.weight[3]) == 0
    with deepspeed.zero.GatheredParameters(
        [heads[1].out_proj.bias], modifier_rank=None
    ):
        assert torch.count_nonzero(heads[1].out_proj.bias) == 0
    print(
        f"PASS rank={rank}: external Init reused, config unchanged, child weights/zeros/rank values verified",
        flush=True,
    )
    if args.mode == "check":
        from training_musa_adaptor.patches.transformers.zero_init import (
            replace_child_initializer,
        )

        assert isinstance(funnel.embeddings, FunnelEmbeddings)

        def fail_on_every_rank(owner, module):
            raise ValueError("controlled initializer failure")

        repaired = replace_child_initializer(fail_on_every_rank)
        try:
            repaired(None, funnel.embeddings)
        except ValueError as exc:
            assert str(exc) == "controlled initializer failure"
        else:
            raise AssertionError("expected initializer error")
        assert (
            funnel.embeddings.word_embeddings.weight.ds_status
            == partition.ZeroParamStatus.NOT_AVAILABLE
        )
        assert funnel.embeddings.word_embeddings.weight.numel() == 0
        print(
            f"PASS rank={rank}: nested-guard and child-gather exception cleanup",
            flush=True,
        )
        torch.distributed.destroy_process_group()
        return
    del funnel, heads, t5_owner
    model.resize_token_embeddings(19, mean_resizing=False)
    engine, _, _, _ = deepspeed.initialize(
        model=model, model_parameters=model.parameters(), config=train_config
    )
    ids = torch.tensor([[1 + rank, 2, 3, 4]], device="musa")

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

    def cpu_state(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().clone()
        if isinstance(value, dict):
            return {key: cpu_state(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return type(value)(cpu_state(item) for item in value)
        return value

    # Stage3 temporarily clears the base optimizer parameter groups between
    # steps; its public exporter reattaches them while serializing Adam state.
    zero_state = engine.optimizer.state_dict()
    optimizer_state = cpu_state(
        {
            key: zero_state[key]
            for key in (
                "optimizer_state_dict",
                "fp32_flat_groups",
                "partition_count",
                "dynamic_loss_scale",
                "overflow",
            )
        }
    )
    optimizer_state["loss_scale"] = engine.optimizer.loss_scale
    result = {
        "optimizer": optimizer_state,
        "loss": loss,
        "weights": weights,
        "rng": torch.musa.get_rng_state(),
        "cpu_rng": torch.get_rng_state(),
    }
    if args.mode == "save":
        torch.save(result, args.output / f"expected-{rank}.pt")
    else:
        expected = torch.load(args.output / f"expected-{rank}.pt", weights_only=True)
        torch.testing.assert_close(loss, expected["loss"], atol=1e-6, rtol=1e-5)
        for actual, wanted in zip(weights, expected["weights"], strict=True):
            torch.testing.assert_close(actual, wanted, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(
            optimizer_state, expected["optimizer"], rtol=1e-5, atol=1e-6
        )
        assert torch.equal(result["rng"], expected["rng"])
        assert torch.equal(result["cpu_rng"], expected["cpu_rng"])
    print(f"PASS {args.mode} rank={rank}: Adam training/checkpoint/RNG", flush=True)
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
