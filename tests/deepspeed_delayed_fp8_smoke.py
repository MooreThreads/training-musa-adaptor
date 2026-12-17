"""Delayed FP8 numerics, scale history, optimizer updates and new-process resume."""

import argparse
import os
from pathlib import Path

import deepspeed
import pytest
import torch
from deepspeed.utils import safe_get_full_grad
from packaging.version import Version
from trainer_adamw_distributed_smoke import cpu_copy, equal
from transformer_engine.common.recipe import DelayedScaling, Format
from transformer_engine.pytorch import Linear, autocast
from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer, tex


def check_cast(device):
    x = (
        torch.arange(16 * 32, dtype=torch.float32, device=device).reshape(16, 32) - 231
    ) / 64
    for dt, fmt in (
        (torch.float8_e4m3fn, tex.DType.kFloat8E4M3),
        (torch.float8_e5m2, tex.DType.kFloat8E5M2),
    ):
        expected = (x.cpu() * 2).to(dt).view(torch.uint8)
        for row, col in ((True, False), (False, True), (True, True)):
            q = Float8Quantizer(
                torch.full((1,), 2.0, device=device),
                torch.zeros(1, device=device),
                fmt,
                rowwise=row,
                columnwise=col,
            )
            y = q.quantize_impl(x)
            assert (q.rowwise_usage, q.columnwise_usage) == (row, col)
            assert (y._data is not None, y._transpose is not None) == (row, col)
            if row:
                torch.testing.assert_close(y._data.cpu(), expected, rtol=0, atol=0)
            if col:
                torch.testing.assert_close(
                    y._transpose.cpu(), expected.T, rtol=0, atol=0
                )
            assert (
                q.amax.item() == x.cpu().abs().max().item()
                and y._scale_inv.item() == 0.5
            )


def fp8_ref(t, fmt):
    # The first cast starts at scale one; use CPU conversion and FP32 GEMM
    # to independently check forward, dgrad and wgrad (including orientations).
    return t.detach().float().cpu().to(fmt).float()


def check_stage_zero_adamw(device, directory):
    layer = torch.nn.Linear(4, 2, bias=False, dtype=torch.float16)
    initial = (torch.arange(8, dtype=torch.float32) - 4) / 8
    with torch.no_grad():
        layer.weight.copy_(initial.view_as(layer.weight))
    options = dict(lr=1 / 64, betas=(0.875, 0.96875), eps=1 / 1024, weight_decay=0.125)
    ref = torch.nn.Parameter(initial.clone())
    optimizer = torch.optim.AdamW([ref], **options)
    # DeepSpeed started accumulating detached, unscaled train_loss in 0.20.2.
    track_loss = Version(deepspeed.__version__) >= Version("0.20.2")
    logged_loss = torch.tensor(0.0)
    engine, *_ = deepspeed.initialize(
        model=layer,
        model_parameters=layer.parameters(),
        config={
            "train_micro_batch_size_per_gpu": 1,
            "gradient_accumulation_steps": 2,
            "gradient_clipping": 0,
            "csv_monitor": {"enabled": track_loss, "output_path": str(directory)},
            "fp16": {"enabled": True, "loss_scale": 8},
            "optimizer": {"type": "AdamW", "params": options},
        },
    )
    master = engine.optimizer.fp32_groups_flat[0]
    state = engine.optimizer.optimizer.state[master]
    torch.testing.assert_close(master.cpu(), initial, rtol=0, atol=0)
    assert state["step"] == 0 and not state["exp_avg"].count_nonzero()
    assert not state["exp_avg_sq"].count_nonzero()
    ref.grad = torch.zeros_like(ref)
    dy = torch.tensor([0.25, -0.5], dtype=torch.float16)
    rank = torch.distributed.get_rank()
    for micro in range(2):
        x = torch.tensor([1, -2, 3, 4], dtype=torch.float16) + micro + rank
        loss = (engine(x.to(device)[None]).float() * dy.to(device)).sum()
        if micro == 0:
            loss = loss.half()
        scale_wrt_gas = micro == 0
        divisor = 2 if scale_wrt_gas else 1
        returned = engine.backward(loss, scale_wrt_gas=scale_wrt_gas)
        torch.testing.assert_close(
            returned.detach(), loss.detach() / divisor, rtol=0, atol=0
        )
        if not scale_wrt_gas:
            assert returned is loss
        if track_loss:
            logged_loss += loss.detach().float().cpu() / divisor
            torch.testing.assert_close(engine.losses.cpu(), logged_loss, rtol=0, atol=0)
        # Linear's dW is an outer product. Average the two ranks analytically.
        mean_x = x.float() - rank + 0.5
        ref.grad.add_(torch.outer(dy.float(), mean_x).flatten() / divisor)
        engine.step()
    optimizer.step()
    assert state["step"] == engine.global_steps == 1 and engine.skipped_steps == 0
    for key in ("exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(state[key].cpu(), optimizer.state[ref][key])
    torch.testing.assert_close(master.cpu(), ref.detach())
    torch.testing.assert_close(layer.weight.flatten().cpu(), ref.detach().half())

    # FP64 forward values and gradient seeds can carry bits absent from FP32.
    leaf = torch.tensor(
        1 + 2**-30, dtype=torch.float64, device=device, requires_grad=True
    )
    loss = leaf * 2
    scale = 8 + 2**-30
    engine.optimizer.loss_scale = scale
    returned = engine.backward(loss, retain_graph=True)
    assert returned.dtype == torch.float64 and returned.item() == leaf.item()
    assert leaf.grad.item() == scale

    # A graph built before no_grad can still run backward when GAS division
    # is disabled. With division enabled, upstream rejects the detached loss.
    leaf.grad = None
    with torch.no_grad():
        assert engine.backward(loss, scale_wrt_gas=False) is loss
        assert leaf.grad.item() == 2 * scale
        with pytest.raises(RuntimeError, match="does not require grad"):
            engine.backward(loss)
    complex_loss = (leaf * 1j).sum()
    with pytest.raises(RuntimeError, match="real scalar outputs"):
        engine.backward(complex_loss)


def run(phase, directory):
    local = int(os.environ["LOCAL_RANK"])
    torch.musa.set_device(local)
    deepspeed.init_distributed(dist_backend="mccl", auto_mpi_discovery=False)
    rank = torch.distributed.get_rank()
    assert torch.distributed.get_world_size() == 2
    dev = torch.device("musa", local)
    if phase == "save":
        check_stage_zero_adamw(dev, directory)
    check_cast(dev)
    torch.manual_seed(587)
    layer = Linear(64, 32, bias=True, params_dtype=torch.bfloat16)
    engine, *_ = deepspeed.initialize(
        model=layer,
        model_parameters=layer.parameters(),
        config={
            "train_micro_batch_size_per_gpu": 1,
            "bf16": {"enabled": True},
            "zero_optimization": {"stage": 2},
            "optimizer": {
                "type": "AdamW",
                "params": {"lr": 0.002, "weight_decay": 0.0},
            },
        },
    )
    recipe = DelayedScaling(fp8_format=Format.HYBRID, amax_history_len=16)
    directory.mkdir(exist_ok=True, parents=True)
    expected = directory / f"expected-{rank}.pt"
    if phase == "resume":
        loaded, state = engine.load_checkpoint(str(directory), tag="step1")
        assert loaded and state["next_step"] == engine.global_steps == 1
    for step in range(1 if phase == "resume" else 0, 3):
        gen = torch.Generator(device="cpu").manual_seed(973 + rank + 6 * step)
        x = (
            torch.randn(16, 64, generator=gen)
            .to(device=dev, dtype=torch.bfloat16)
            .requires_grad_()
        )
        dy = torch.randn(16, 32, generator=gen).to(device=dev, dtype=torch.bfloat16)
        with autocast(
            recipe=recipe, amax_reduction_group=torch.distributed.group.WORLD
        ):
            y = engine(x)
        engine.backward((y.float() * dy.float()).sum())
        if not step:
            a, w, d = (
                fp8_ref(x, torch.float8_e4m3fn),
                fp8_ref(layer.weight, torch.float8_e4m3fn),
                fp8_ref(dy, torch.float8_e5m2),
            )
            torch.testing.assert_close(
                y.detach().cpu(),
                (a @ w.T + layer.bias.detach().float().cpu()).bfloat16(),
                rtol=0.008,
                atol=0.001,
            )
            torch.testing.assert_close(
                x.grad.cpu(), (d @ w).bfloat16(), rtol=0.008, atol=0.001
            )
            for param, local_grad in (
                (layer.weight, (d.T @ a).bfloat16()),
                (layer.bias, dy.detach().cpu().sum(0)),
            ):
                full = local_grad.to(dev).float()
                torch.distributed.all_reduce(full)
                torch.testing.assert_close(
                    safe_get_full_grad(param).float(), full / 2, rtol=0.008, atol=0.04
                )
            amax = x.detach().abs().amax().float()
            torch.distributed.all_reduce(amax, op=torch.distributed.ReduceOp.MAX)
            assert layer.fp8_meta["scaling_fwd"].amax_history[:, 0].max() == amax
        engine.step()
        assert engine.global_steps == step + 1 and engine.skipped_steps == 0
        if step == 0:
            engine.save_checkpoint(
                str(directory), tag="step1", client_state={"next_step": 1}
            )
    result = cpu_copy(
        {
            "out": y.detach(),
            "weight": layer.weight,
            "bias": layer.bias,
            "optimizer": engine.optimizer.optimizer.state_dict(),
            "master": engine.optimizer.single_partition_of_fp32_groups,
            "fp8": {
                k: (layer.fp8_meta[k].scale, layer.fp8_meta[k].amax_history)
                for k in ("scaling_fwd", "scaling_bwd")
            },
        }
    )
    if phase == "save":
        torch.save(result, expected)
    else:
        equal(result, torch.load(expected, map_location="cpu", weights_only=True))
    print(f"PASS FP8 {phase} rank={rank}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("save", "resume"))
    p.add_argument("path", type=Path)
    args = p.parse_args()
    try:
        run(args.phase, args.path)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
