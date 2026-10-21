"""Vendor optimizer updates/resume under local and global MUSA defaults."""

import argparse
from contextlib import contextmanager
from pathlib import Path

import torch


@contextmanager
def musa_default(kind):
    if kind == "context":
        with torch.device("musa"):
            yield
    else:
        before = torch.get_default_device()
        torch.set_default_device("musa")
        try:
            yield
        finally:
            torch.set_default_device(before)


def advance(parameter, optimizer, number):
    parameter.grad = torch.full_like(parameter, (number + 1) / 16)
    optimizer.step()
    state = optimizer.state[parameter]
    assert state["step"].device.type == "cpu"
    assert state["exp_avg"].device == parameter.device
    assert state["exp_avg_sq"].device == parameter.device


def snapshot(parameter, optimizer):
    return {
        "parameter": parameter.detach().cpu().clone(),
        "state": {
            key: value.detach().cpu().clone()
            for key, value in optimizer.state[parameter].items()
        },
    }


def compare(actual, expected):
    torch.testing.assert_close(actual["parameter"], expected["parameter"])
    assert actual["state"].keys() == expected["state"].keys()
    for key in actual["state"]:
        torch.testing.assert_close(actual["state"][key], expected["state"][key])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("save", "resume"))
    parser.add_argument("kind", choices=("context", "global"))
    parser.add_argument("path", type=Path)
    options = parser.parse_args()
    from torch_musa.optim import FusedAdamW

    import training_musa_adaptor as adaptor

    assert adaptor.is_applied("torch-musa.optim.fused-adamw.cpu-step")
    before = torch.get_default_device()
    cpu = torch.nn.Parameter(torch.arange(1, 9, device="cpu", dtype=torch.float32) / 8)
    reference = torch.optim.AdamW(
        [cpu], lr=0.01, weight_decay=0.1, foreach=False, fused=False
    )
    parameter = torch.nn.Parameter(cpu.detach().to("musa"))
    optimizer = FusedAdamW([parameter], lr=0.01, weight_decay=0.1)
    with musa_default(options.kind):
        assert torch.zeros(()).device.type == "musa"
        if options.mode == "save":
            assert not optimizer.state
            for number in range(2):
                advance(parameter, optimizer, number)
                with torch.device("cpu"):
                    advance(cpu, reference, number)
                compare(snapshot(parameter, optimizer), snapshot(cpu, reference))
            torch.save(
                {
                    "parameter": parameter.detach().cpu(),
                    "optimizer": optimizer.state_dict(),
                },
                options.path,
            )
            for number in range(2, 4):
                advance(parameter, optimizer, number)
                with torch.device("cpu"):
                    advance(cpu, reference, number)
                compare(snapshot(parameter, optimizer), snapshot(cpu, reference))
            torch.save(
                snapshot(parameter, optimizer), options.path.with_suffix(".expected")
            )
        else:
            saved = torch.load(options.path, map_location="cpu", weights_only=False)
            with torch.no_grad():
                parameter.copy_(saved["parameter"])
            optimizer.load_state_dict(saved["optimizer"])
            for number in range(2, 4):
                advance(parameter, optimizer, number)
            actual = snapshot(parameter, optimizer)
            expected = torch.load(
                options.path.with_suffix(".expected"),
                map_location="cpu",
                weights_only=False,
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert optimizer.state[parameter]["step"].item() == 4
        assert torch.zeros(()).device.type == "musa"
    assert torch.get_default_device() == before
    print(
        f"PASS {options.kind} {options.mode}: CPU step, device moments, updates/resume and caller default"
    )


if __name__ == "__main__":
    main()
