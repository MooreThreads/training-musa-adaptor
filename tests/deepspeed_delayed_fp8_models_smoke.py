"""Two-rank ZeRO-2 training on Transformers models with Accelerate-converted FP8 linears."""

import argparse
import os

import deepspeed
import torch
from accelerate import Accelerator
from accelerate.utils.transformer_engine import convert_model
from deepspeed.utils import safe_get_full_grad
from deepspeed_model_training_smoke import batch, build_model, objective
from transformer_engine.common.recipe import DelayedScaling, Format
from transformer_engine.pytorch import Linear, autocast


def check_grouped_views(device):
    from transformers.integrations.moe import _grouped_mm

    # Offset both dense allocations by one BF16 element. Middle expert is empty.
    def flat(count):
        base = torch.arange(count + 1, dtype=torch.int32)
        return (
            (base % 7 - 3).to(dtype=torch.bfloat16, device=device) / 8
        ).requires_grad_()

    inputs, weights = flat(16 * 32), flat(3 * 16 * 32)
    x = inputs[1:].view(16, 32)
    w = weights[1:].view(3, 16, 32).transpose(1, 2)
    assert x.data_ptr() % 16 == w.data_ptr() % 16 == 2
    offs = torch.tensor([8, 8, 16], device=device, dtype=torch.int32)
    out = _grouped_mm(x, w, offs)
    cpu_x = x.detach().cpu().float().requires_grad_()
    cpu_w = w.detach().cpu().float().requires_grad_()
    expected = torch.cat((cpu_x[:8] @ cpu_w[0], cpu_x[8:] @ cpu_w[2]))
    torch.testing.assert_close(
        out.detach().cpu(), expected.detach().bfloat16(), rtol=0, atol=0
    )
    # Feed a dense, non-uniform cotangent as in the trained expert blocks.
    dy = (torch.arange(expected.numel()).view_as(expected) % 5 - 2).float()
    expected.backward(dy)
    out.backward(dy.to(device=device, dtype=out.dtype))
    torch.testing.assert_close(
        inputs.grad[1:].view_as(x).cpu(), cpu_x.grad.bfloat16(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        weights.grad[1:].view(3, 16, 32).transpose(1, 2).cpu(),
        cpu_w.grad.bfloat16(),
        rtol=0,
        atol=0,
    )
    assert inputs.grad[0] == weights.grad[0] == 0


def run(family, fmt):
    torch.manual_seed(357)
    model = build_model(family)
    with torch.no_grad():
        convert_model(model)
    linears = [(n, m) for n, m in model.named_modules() if isinstance(m, Linear)]
    assert len(linears) > 2
    engine, *_ = deepspeed.initialize(
        model=model,
        model_parameters=model.parameters(),
        config={
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {"stage": 2},
            "bf16": {"enabled": True},
            "optimizer": {"type": "AdamW", "params": {"lr": 0.001}},
        },
    )
    rank = torch.distributed.get_rank()
    recipe = DelayedScaling(fp8_format=fmt, amax_history_len=16)
    name, projection = next(
        (n, m) for n, m in linears if n.endswith(("o_proj", "lm_head"))
    )
    for step, task in enumerate(("pretrain", "sft")):
        inputs = batch(family, task, step, rank, engine.device)
        if family == "kimi":
            # 32 real image patches merge to eight image tokens. Both vision
            # and projector linears then meet TE's multiple-of-eight contract.
            gen = torch.Generator().manual_seed(211 + 7 * step + rank)
            inputs["pixel_values"] = torch.randn(32, 3, 4, 4, generator=gen).to(
                device=engine.device, dtype=torch.bfloat16
            )
            inputs["image_grid_thw"] = torch.tensor([[1, 4, 8]], device=engine.device)
            inputs["input_ids"][:, 1:9] = 124
            inputs["labels"][:, 1:9] = -100
        with autocast(
            recipe=recipe, amax_reduction_group=torch.distributed.group.WORLD
        ):
            loss, _ = objective(engine, model, inputs, task)
        engine.backward(loss)
        grad = safe_get_full_grad(projection.weight)
        assert grad.isfinite().all() and grad.norm() > 0
        before = projection.weight.detach().clone()
        engine.step()
        assert not torch.equal(before, projection.weight)
        assert engine.global_steps == step + 1 and engine.skipped_steps == 0
        for key in ("scaling_fwd", "scaling_bwd"):
            assert projection.fp8_meta[key].amax_history.abs().max() > 0
        print(
            f"PASS {family} {task} rank={rank} fp8_layers={len(linears)} "
            f"checked={name} loss={loss.item()}",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "family",
        nargs="+",
        choices=("llama", "deepseek", "glm", "minimax", "kimi", "kimi-linear"),
    )
    parser.add_argument("--format", choices=("HYBRID", "E4M3"), default="HYBRID")
    args = parser.parse_args()
    torch.musa.set_device(int(os.environ["LOCAL_RANK"]))
    deepspeed.init_distributed(dist_backend="mccl", auto_mpi_discovery=False)
    try:
        assert torch.distributed.get_world_size() == 2
        Accelerator()  # convert_model reads the initialized Accelerate state.
        check_grouped_views(torch.device("musa", int(os.environ["LOCAL_RANK"])))
        for family in args.family:
            run(family, getattr(Format, args.format))
    finally:
        torch.distributed.destroy_process_group()
