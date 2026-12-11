"""Train two ZeRO-3 steps from local, Transformers-native causal LM weights."""

import argparse
import os
from pathlib import Path

import deepspeed
import torch
from deepspeed.utils import safe_get_full_grad
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.integrations import HfDeepSpeedConfig


def run(path, task):
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.musa.set_device(local_rank)
    deepspeed.init_distributed(dist_backend="mccl", auto_mpi_discovery=False)
    rank = torch.distributed.get_rank()
    config = {
        "train_micro_batch_size_per_gpu": 1,
        "gradient_accumulation_steps": 1,
        "bf16": {"enabled": True},
        "zero_optimization": {"stage": 3},
        "optimizer": {"type": "AdamW", "params": {"lr": 0.001}},
    }
    # HF holds a weak reference to this config during sharded loading.
    hf_config = HfDeepSpeedConfig(config)
    assert hf_config.is_zero3()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model, info = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, local_files_only=True, output_loading_info=True
    )
    assert not any(info.values()), info
    print(f"Loaded {model.__class__.__name__}, rank {rank}", flush=True)

    torch.manual_seed(729)
    if task == "sft":
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(
            model,
            LoraConfig(
                r=4,
                lora_alpha=8,
                lora_dropout=0,
                target_modules=["o_proj"],
                task_type="CAUSAL_LM",
            ),
        )
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    engine, *_ = deepspeed.initialize(
        model=model,
        model_parameters=[p for p in model.parameters() if p.requires_grad],
        config=config,
    )
    engine.train()
    probe_name = (
        "o_proj.lora_B.default.weight" if task == "sft" else "self_attn.o_proj.weight"
    )
    name, weight = next(
        (n, p) for n, p in model.named_parameters() if n.endswith(probe_name)
    )
    with deepspeed.zero.GatheredParameters([weight]):
        before = weight.detach().clone()
    for step in range(2):
        prompt = (
            f"Question: What is the next number after {100 + rank + step}?\nAnswer:"
        )
        prefix = tokenizer(prompt, add_special_tokens=False).input_ids
        response = tokenizer(
            f" {101 + rank + step}.", add_special_tokens=False
        ).input_ids
        ids = torch.tensor([prefix + response], device=engine.device)
        labels = ids.clone()
        if task == "sft":
            labels[:, : len(prefix)] = -100
        out = engine(input_ids=ids, labels=labels, use_cache=False)
        ce = torch.nn.functional.cross_entropy(
            out.logits[0, :-1].detach().float().cpu(), labels[0, 1:].cpu()
        )
        torch.testing.assert_close(out.loss.detach().cpu(), ce, rtol=1e-5, atol=1e-5)
        engine.backward(out.loss)
        grad = safe_get_full_grad(weight)
        assert grad is not None and grad.isfinite().all() and grad.norm() > 0
        engine.step()
        print(f"{task} step={step + 1} rank={rank} loss={ce.item()}", flush=True)
    with deepspeed.zero.GatheredParameters([weight]):
        assert not torch.equal(before, weight) and weight.isfinite().all()
    assert engine.global_steps == 2 and engine.skipped_steps == 0
    print(
        f"PASS {task} rank={rank} parameter={name} peak_bytes={torch.musa.max_memory_allocated()}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("task", choices=("pretrain", "sft"))
    options = parser.parse_args()
    try:
        run(options.path, options.task)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
