"""Two-rank BF16 DeepSpeed pretraining, LoRA SFT/DPO and checkpoint continuation."""

import argparse
import copy
import os
from pathlib import Path

import deepspeed
import torch
from deepspeed.checkpoint.constants import (
    BASE_OPTIMIZER_STATE,
    FP32_FLAT_GROUPS,
    OPTIMIZER_STATE_DICT,
    SINGLE_PARTITION_OF_FP32_GROUPS,
)
from deepspeed.utils import safe_get_full_grad
from trainer_adamw_distributed_smoke import cpu_copy, equal
from transformers import (
    DeepseekV3Config,
    DeepseekV3ForCausalLM,
    Glm4MoeConfig,
    Glm4MoeForCausalLM,
    Kimi_K25Config,
    Kimi_K25ForConditionalGeneration,
    KimiLinearConfig,
    KimiLinearForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    MiniMaxM2Config,
    MiniMaxM2ForCausalLM,
)


def build_model(family):
    common = dict(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        use_cache=False,
    )
    routed = dict(
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        moe_intermediate_size=64,
        first_k_dense_replace=1,
    )
    if family in ("kimi", "deepseek"):
        text = DeepseekV3Config(
            **common,
            **routed,
            kv_lora_rank=32,
            q_lora_rank=32,
            qk_rope_head_dim=8,
            qk_nope_head_dim=8,
            v_head_dim=16,
        )
        if family == "deepseek":
            model = DeepseekV3ForCausalLM(text)
        else:
            config = Kimi_K25Config(
                text_config=text,
                vision_config=dict(
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    patch_size=4,
                    pos_emb_height=4,
                    pos_emb_width=4,
                    pos_emb_time=2,
                ),
                projection_hidden_size=32,
                image_token_id=124,
                video_token_id=125,
                vision_start_token_id=126,
                vision_end_token_id=127,
            )
            model = Kimi_K25ForConditionalGeneration(config)
    elif family == "kimi-linear":
        model = KimiLinearForCausalLM(
            KimiLinearConfig(
                **common,
                num_local_experts=4,
                n_shared_experts=1,
                num_experts_per_tok=2,
                moe_intermediate_size=64,
                kv_lora_rank=32,
                q_lora_rank=32,
                qk_rope_head_dim=8,
                qk_nope_head_dim=8,
                v_head_dim=16,
                linear_num_heads=4,
                linear_head_dim=16,
                layer_types=["linear_attention", "full_attention"],
                mlp_layer_types=["dense", "sparse"],
            )
        )
    elif family == "glm":
        model = Glm4MoeForCausalLM(Glm4MoeConfig(**common, **routed))
    elif family == "minimax":
        model = MiniMaxM2ForCausalLM(
            MiniMaxM2Config(
                **common, num_local_experts=4, num_experts_per_tok=2, head_dim=16
            )
        )
    else:
        model = LlamaForCausalLM(LlamaConfig(**common))
    return model.to(dtype=torch.bfloat16)


def load_policy(family, base_dir):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    cls = AutoModelForImageTextToText if family == "kimi" else AutoModelForCausalLM
    model, info = cls.from_pretrained(
        base_dir, dtype=torch.bfloat16, local_files_only=True, output_loading_info=True
    )
    assert not any(info.values()), info

    return get_peft_model(
        model,
        LoraConfig(r=4, lora_alpha=8, target_modules=["o_proj"], task_type="CAUSAL_LM"),
    )


def batch(family, task, step, rank, device):
    gen = torch.Generator(device="cpu").manual_seed(53 + 7 * step + rank)
    tokens = torch.randint(3, 120, (1, 16), generator=gen)
    inputs = {}
    if family == "kimi":
        tokens[0, 1] = 124
        inputs["pixel_values"] = torch.randn(4, 3, 4, 4, generator=gen).to(
            device=device, dtype=torch.bfloat16
        )
        inputs["image_grid_thw"] = torch.tensor([[1, 2, 2]], device=device)
    if task == "dpo":
        # Chosen and rejected examples share the prompt and, for Kimi, the image.
        rejected = tokens.clone()
        rejected[:, 8:] = torch.randint(3, 120, (1, 8), generator=gen)
        tokens = torch.cat((tokens, rejected))
        inputs = {key: torch.cat((value, value)) for key, value in inputs.items()}
    labels = tokens.clone()
    if task != "pretrain":
        labels[:, :8] = -100
    if family == "kimi":
        labels[:, 1] = -100
    return dict(input_ids=tokens.to(device), labels=labels.to(device), **inputs)


def response_logps(logits, labels):
    targets = labels[:, 1:]
    mask = targets != -100
    logps = logits[:, :-1].float().log_softmax(-1)
    selected = logps.gather(-1, targets.masked_fill(~mask, 0).unsqueeze(-1)).squeeze(-1)
    return selected.masked_fill(~mask, 0).sum(-1)


def objective(module, model, inputs, task):
    if task == "dpo":
        with torch.no_grad(), model.disable_adapter():
            reference = response_logps(module(**inputs).logits, inputs["labels"])
        output = module(**inputs)
        advantage = response_logps(output.logits, inputs["labels"]) - reference
        loss = -torch.nn.functional.logsigmoid(0.1 * (advantage[0] - advantage[1]))
    else:
        output = module(**inputs)
        loss = output.loss
    logits = output.logits.detach().float().cpu()
    local_ce = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)),
        inputs["labels"][:, 1:].reshape(-1).cpu(),
    )
    torch.testing.assert_close(
        output.loss.detach().float().cpu(), local_ce, rtol=1e-5, atol=1e-5
    )
    return loss, logits


def parameters(model):
    params = list(model.named_parameters())
    with deepspeed.zero.GatheredParameters([p for _, p in params]):
        return {n: p.detach().cpu().clone() for n, p in params}


def run(args):
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.musa.set_device(local_rank)
    deepspeed.init_distributed(dist_backend="mccl", auto_mpi_discovery=False)
    assert torch.distributed.get_world_size() == 2
    rank = torch.distributed.get_rank()
    device = torch.device("musa", local_rank)
    torch.manual_seed(1729)
    base_dir = args.path / f"{args.family}-base"
    model = (
        build_model(args.family)
        if args.task == "pretrain"
        else load_policy(args.family, base_dir)
    )
    reference = copy.deepcopy(model).to(device) if args.phase == "save" else None
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    config = dict(
        train_micro_batch_size_per_gpu=1,
        gradient_accumulation_steps=1,
        bf16={"enabled": True},
        zero_optimization={"stage": args.stage},
        optimizer={"type": "AdamW", "params": {"lr": 0.002, "weight_decay": 0.0}},
    )
    engine, *_ = deepspeed.initialize(
        model=model,
        model_parameters=[p for p in model.parameters() if p.requires_grad],
        config=config,
    )
    engine.train()
    if reference is not None:
        # PEFT promotes adapters to fp32. DeepSpeed casts them during engine
        # initialization; the unsharded reference must use the same arithmetic.
        reference.train()
        dtypes = {name: p.dtype for name, p in model.named_parameters()}
        for name, p in reference.named_parameters():
            p.data = p.data.to(dtype=dtypes[name])

    directory = args.path / f"{args.family}-{args.task}-z{args.stage}"
    directory.mkdir(parents=True, exist_ok=True)
    expected = directory / f"expected-{rank}.pt"
    if args.phase == "resume":
        path, state = engine.load_checkpoint(str(directory), tag="first")
        assert path and state["next_step"] == engine.global_steps == 1
    else:
        before = parameters(model)
    for step in range(0 if reference is not None else 1, 2):
        inputs = batch(args.family, args.task, step, rank, device)
        loss, logits = objective(engine, model, inputs, args.task)
        engine.backward(loss)
        if reference is not None and step == 0:
            ref_loss, ref_logits = objective(reference, reference, inputs, args.task)
            torch.testing.assert_close(logits, ref_logits, rtol=0, atol=0)
            if args.task == "dpo":
                torch.testing.assert_close(
                    loss.detach(), ref_loss.detach(), rtol=0, atol=0
                )
            # For language modeling both forwards have already been checked
            # against CPU cross-entropy on these bit-identical logits.

            ref_loss.backward()
            target = "embed_tokens.weight" if args.task == "pretrain" else "lora_B"
            name, p = next((n, p) for n, p in model.named_parameters() if target in n)
            grad = dict(reference.named_parameters())[name].grad.float()
            torch.distributed.all_reduce(grad)
            grad /= 2
            actual = safe_get_full_grad(p).float()
            assert grad.norm() > 0
            torch.testing.assert_close(actual, grad, rtol=0.015625, atol=0.00005)
        engine.step()
        assert engine.global_steps == step + 1 and engine.skipped_steps == 0
        if args.phase == "save" and step == 0:
            engine.save_checkpoint(
                str(directory), tag="first", client_state={"next_step": 1}
            )
    after = parameters(model)
    assert all(t.isfinite().all() for t in after.values())
    zero_state = engine.optimizer.state_dict()
    master_key, opt_key = (
        (FP32_FLAT_GROUPS, OPTIMIZER_STATE_DICT)
        if args.stage == 3
        else (SINGLE_PARTITION_OF_FP32_GROUPS, BASE_OPTIMIZER_STATE)
    )
    state = cpu_copy((zero_state[master_key], zero_state[opt_key]))
    if args.phase == "save":
        changed = {
            name for name in before if not torch.equal(before[name], after[name])
        }
        assert changed and changed <= trainable
        if args.task != "pretrain":
            assert any("lora_B" in name for name in changed)
        elif args.family != "llama":
            assert any(".experts." in name for name in changed)
            assert any(name.endswith(".gate.weight") for name in changed)
            if args.family == "kimi":
                assert any("vision_tower" in name for name in changed)
                assert any("mm_projector" in name for name in changed)
        if args.task == "pretrain":
            # The full HF state includes tied names and persistent buffers.
            with deepspeed.zero.GatheredParameters(list(model.parameters())):
                if rank == 0:
                    model.save_pretrained(
                        base_dir,
                        state_dict={
                            n: t.detach().cpu() for n, t in model.state_dict().items()
                        },
                    )
            torch.distributed.barrier()
        torch.save((logits, after, state), expected)
    else:
        ref_logits, ref_params, ref_state = torch.load(
            expected, map_location="cpu", weights_only=True
        )
        torch.testing.assert_close(logits, ref_logits, rtol=0, atol=0)
        torch.testing.assert_close(after, ref_params, rtol=0, atol=0)
        equal(state, ref_state)
    print(
        f"PASS {args.family} {args.task} stage={args.stage} {args.phase} rank={rank}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "family", choices=("llama", "deepseek", "kimi", "kimi-linear", "glm", "minimax")
    )
    parser.add_argument("task", choices=("pretrain", "sft", "dpo"))
    parser.add_argument("stage", choices=(2, 3), type=int)
    parser.add_argument("phase", choices=("save", "resume"))
    parser.add_argument("path", type=Path)
    try:
        run(parser.parse_args())
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
