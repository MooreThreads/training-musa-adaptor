"""Unsharded vs Ulysses/ZeRO on one or more nodes, using the same global sequence."""

import argparse
import copy
import os
import socket

import deepspeed
import torch
from deepspeed.runtime.sequence_parallel.ulysses_sp import UlyssesSPAttentionHF
from deepspeed.utils import safe_get_full_grad
from transformers import LlamaConfig, LlamaForCausalLM


def run(length, stage):
    rank, local_rank, size = (
        int(os.environ[name]) for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    )
    torch.musa.set_device(local_rank)
    deepspeed.init_distributed(dist_backend="mccl", auto_mpi_discovery=False)
    device = torch.device("musa", local_rank)
    assert size in (2, 4) and length % size == 0
    torch.manual_seed(715)
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=length,
        use_cache=False,
        attn_implementation="sdpa",
        attention_dropout=0.0,
    )
    ref = LlamaForCausalLM(config).to(device=device, dtype=torch.bfloat16)
    model = copy.deepcopy(ref)
    ids = torch.randint(
        3, 128, (1, length), generator=torch.Generator().manual_seed(42)
    ).to(device)
    positions = torch.arange(length, device=device).unsqueeze(0)
    ref.train()
    full = ref(input_ids=ids, position_ids=positions, labels=ids)
    full.loss.backward()
    mpu = UlyssesSPAttentionHF.register_with_transformers(
        model, "sdpa", size, 1, seq_length=length, seq_length_is_variable=False
    )
    group = mpu.get_sequence_parallel_group()
    shard_rank = mpu.get_sequence_parallel_rank()
    config_ds = dict(
        train_micro_batch_size_per_gpu=1,
        sequence_parallel_size=size,
        zero_optimization={"stage": stage},
        bf16={"enabled": True},
        optimizer={"type": "AdamW", "params": {"lr": 0.001}},
    )
    engine, *_ = deepspeed.initialize(
        model=model, model_parameters=model.parameters(), mpu=mpu, config=config_ds
    )
    params = dict(model.named_parameters())
    names = [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "lm_head.weight",
    ]
    with deepspeed.zero.GatheredParameters([params[names[0]]]):
        before = params[names[0]].detach().clone()
    local = slice(shard_rank * (length // size), (shard_rank + 1) * (length // size))
    out = engine(input_ids=ids[:, local], position_ids=positions[:, local])
    expected = full.logits.detach()[:, local].float()
    torch.testing.assert_close(out.logits.float(), expected, rtol=0.016, atol=0.003)
    labels = torch.nn.functional.pad(ids[:, 1:], (0, 1), value=-100)[:, local]
    local_loss = model.loss_function(
        logits=out.logits, labels=None, shift_labels=labels, vocab_size=128
    )
    valid = labels.ne(-100).sum()
    # The objective is a mean over valid global tokens. ZeRO-2 sums SP
    # gradients; the ZeRO-3 coalesced reduce-scatter averages them. Match
    # the latter's backward convention using DS's differentiable gather.
    contribution = local_loss * (valid.float() / (length - 1))
    loss = contribution.detach().clone()
    torch.distributed.all_reduce(loss, group=group)
    torch.testing.assert_close(loss.detach(), full.loss.detach(), rtol=1e-5, atol=1e-5)
    if stage == 3:
        from torch.distributed.nn.functional import all_gather

        training_loss = sum(all_gather(contribution, group=group))
    else:
        training_loss = contribution
    engine.backward(training_loss)
    for name in names:
        g = safe_get_full_grad(params[name]).float()
        ref_grad = dict(ref.named_parameters())[name].grad.float()
        assert ref_grad.norm() > 0
        torch.testing.assert_close(g, ref_grad, rtol=0.016, atol=0.00002)
    engine.step()
    with deepspeed.zero.GatheredParameters([params[names[0]]]):
        assert params[names[0]].isfinite().all() and not torch.equal(
            before, params[names[0]]
        )
    assert engine.global_steps == 1 and engine.skipped_steps == 0
    print(
        f"PASS host={socket.gethostname()} rank={rank} tokens={length} stage={stage} loss={loss.item()}",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("length", type=int)
    p.add_argument("stage", type=int, choices=(2, 3))
    args = p.parse_args()
    try:
        run(args.length, args.stage)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
