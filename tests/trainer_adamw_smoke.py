"""MUSA Trainer fused AdamW updates, AMP skip, scheduler and process resume."""

import argparse
from pathlib import Path

import torch


def build(device, optimizer_class, kwargs, dtype=torch.float32):
    params = [
        torch.nn.Parameter(torch.arange(1, 9, dtype=dtype, device=device) / 8)
        for _ in range(2)
    ]
    groups = [
        {"params": [params[0]], "weight_decay": 0.1, "amsgrad": True},
        {"params": [params[1]], "weight_decay": 0.0, "maximize": True, "lr": 0.02},
    ]
    optimizer = optimizer_class(groups, **kwargs)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)
    return params, optimizer, scheduler


def step(params, optimizer, scheduler, number):
    for index, param in enumerate(params):
        param.grad = torch.full_like(param, (index + 1) * (number + 1) / 16)
    optimizer.step()
    scheduler.step()


def compare(actual, expected):
    for left, right in zip(actual, expected, strict=True):
        torch.testing.assert_close(left.detach().cpu(), right.detach().cpu())


def check_tensor_learning_rates(optimizer_class):
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for lr_device in ("cpu", "musa"):
            actual = torch.nn.Parameter(torch.ones(8, device="musa", dtype=dtype))
            expected = torch.nn.Parameter(torch.ones(8, dtype=dtype))
            lr = torch.tensor(0.01, device=lr_device)
            optimizer = optimizer_class([actual], lr=lr, weight_decay=0.1)
            reference = torch.optim.AdamW(
                [expected], lr=0.01, weight_decay=0.1, foreach=False, fused=False
            )
            for _ in range(2):
                actual.grad = torch.full_like(actual, 0.125)
                expected.grad = torch.full_like(expected, 0.125)
                optimizer.step()
                reference.step()
                compare([actual], [expected])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("save", "resume"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--map-location", choices=("cpu", "musa"), default="cpu")
    options = parser.parse_args()
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise SystemExit(77)
    from torch_musa.optim import FusedAdamW
    from transformers import Trainer, TrainingArguments

    args = TrainingArguments(
        output_dir=str(options.path.parent),
        optim="adamw_torch_fused",
        learning_rate=0.01,
        report_to="none",
    )
    cls, kwargs = Trainer.get_optimizer_cls_and_kwargs(args)
    assert cls is FusedAdamW
    params, optimizer, scheduler = build("musa", cls, kwargs)
    if options.mode == "resume":
        state = torch.load(
            options.path, map_location=options.map_location, weights_only=False
        )
        with torch.no_grad():
            for target, saved in zip(params, state["params"], strict=True):
                target.copy_(saved)
        optimizer.load_state_dict(state["optimizer"])
        assert all(
            v["step"].device.type == options.map_location
            for v in state["optimizer"]["state"].values()
        )
        scheduler.load_state_dict(state["scheduler"])
        assert all(optimizer.state[p]["step"].device.type == "cpu" for p in params)
        step(params, optimizer, scheduler, 3)
        compare(params, state["expected"])
        for actual, expected in zip(params, state["expected_state"], strict=True):
            for key, value in expected.items():
                torch.testing.assert_close(
                    optimizer.state[actual][key].cpu(), value.cpu(), rtol=0, atol=0
                )
        assert scheduler.get_last_lr() == state["expected_lr"]
        print(
            f"ADAMW RESUME: fresh-process weights, moments, counters and scheduler passed; map_location={options.map_location}"
        )
        return

    reference, cpu_optimizer, cpu_scheduler = build(
        "cpu", torch.optim.AdamW, dict(kwargs, fused=False, foreach=False)
    )
    for number in range(3):
        step(params, optimizer, scheduler, number)
        step(reference, cpu_optimizer, cpu_scheduler, number)
        compare(params, reference)
        for actual, expected in zip(params, reference, strict=True):
            for key in ("exp_avg", "exp_avg_sq", "step"):
                torch.testing.assert_close(
                    optimizer.state[actual][key].cpu(),
                    cpu_optimizer.state[expected][key],
                )
    assert not torch.equal(params[0].cpu(), torch.arange(1, 9) / 8)
    state = {
        "params": [p.detach().cpu() for p in params],
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    }
    # Save before continuing: state_dict tensors are live references.
    torch.save(state, options.path)
    step(params, optimizer, scheduler, 3)
    state = torch.load(options.path, map_location="cpu", weights_only=False)
    state["expected"] = [p.detach().cpu() for p in params]
    state["expected_lr"] = scheduler.get_last_lr()
    state["expected_state"] = [
        {key: value.cpu().clone() for key, value in optimizer.state[p].items()}
        for p in params
    ]
    torch.save(state, options.path)

    # Real GradScaler dispatch exercises _step_supports_amp_scaling and ensures
    # found_inf skips both weights and the vendor's CPU step counters.
    amp_param = torch.nn.Parameter(torch.ones(4, device="musa"))
    amp_optimizer = cls([amp_param], **kwargs)
    scaler = torch.amp.GradScaler("musa", init_scale=8)
    scaler.scale(amp_param.square().sum()).backward()
    scaler.step(amp_optimizer)
    scaler.update()
    before = amp_param.detach().clone()
    step_before = amp_optimizer.state[amp_param]["step"].clone()
    amp_optimizer.zero_grad()
    scaler.scale(amp_param.square().sum()).backward()
    amp_param.grad.fill_(float("inf"))
    scaler.step(amp_optimizer)
    scaler.update()
    torch.testing.assert_close(amp_param, before, rtol=0, atol=0)
    torch.testing.assert_close(
        amp_optimizer.state[amp_param]["step"], step_before, rtol=0, atol=0
    )
    check_tensor_learning_rates(cls)
    print("ADAMW SAVE: CPU reference, two groups, AMSGrad/maximize and AMP skip passed")


if __name__ == "__main__":
    main()
