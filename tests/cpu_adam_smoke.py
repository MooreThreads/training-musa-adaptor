"""Explicit device acceptance: native CPUAdam values and fresh-process resume."""

import copy
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

import training_musa_adaptor as tma

tma.install()
torch.ones(1, device="musa")  # Initialize the vendor CPU autograd thread context.
from deepspeed.ops.adam import DeepSpeedCPUAdam


def make(values, adamw):
    ps = [torch.nn.Parameter(x.clone()) for x in values]
    opt = DeepSpeedCPUAdam(
        [{"params": ps[:1], "lr": 0.003}, {"params": ps[1:], "lr": 0.007}],
        betas=(0.8, 0.95),
        eps=1e-6,
        weight_decay=0.03,
        adamw_mode=adamw,
    )
    return ps, opt


def advance(ps, opt, step):
    for i, p in enumerate(ps):
        p.grad = torch.sin(torch.arange(p.numel()).reshape(p.shape) * 0.17 + step + i)
    opt.step()


def same(ps, opt, expected_ps, expected_state):
    for p, expected in zip(ps, expected_ps, strict=True):
        torch.testing.assert_close(p, expected, rtol=2e-6, atol=2e-7)
    for state, expected in zip(
        opt.state_dict()["state"].values(),
        expected_state["state"].values(),
        strict=True,
    ):
        assert state["step"] == expected["step"]
        for key in ["exp_avg", "exp_avg_sq"]:
            torch.testing.assert_close(state[key], expected[key], rtol=2e-6, atol=2e-7)


def resume(path):
    records = torch.load(path, weights_only=False)
    for r in records:
        ps, opt = make(r["params"], r["adamw"])
        opt.load_state_dict(r["state"])
        for step in range(3, 7):
            advance(ps, opt, step)
        same(ps, opt, r["expected_params"], r["expected_state"])
        print(f"PASS fresh-process resume adamw={r['adamw']}", flush=True)


def run():
    records = []
    for adamw in (False, True):
        values = [
            torch.linspace(-0.5, 0.5, 257),
            torch.linspace(-0.2, 0.4, 15).reshape(3, 5),
        ]
        ps, opt = make(values, adamw)
        refs = [torch.nn.Parameter(x.clone()) for x in values]
        ref = (torch.optim.AdamW if adamw else torch.optim.Adam)(
            [{"params": refs[:1], "lr": 0.003}, {"params": refs[1:], "lr": 0.007}],
            betas=(0.8, 0.95),
            eps=1e-6,
            weight_decay=0.03,
            foreach=False,
        )
        for step in range(7):
            advance(ps, opt, step)
            advance(refs, ref, step)
            same(ps, opt, refs, ref.state_dict())
            if step == 2:
                record = dict(
                    adamw=adamw,
                    params=[x.detach().clone() for x in ps],
                    state=copy.deepcopy(opt.state_dict()),
                )
        record.update(
            expected_params=[x.detach().clone() for x in ps],
            expected_state=copy.deepcopy(opt.state_dict()),
        )
        records.append(record)
        print(f"PASS parameters/moments/steps adamw={adamw}", flush=True)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "checkpoint.pt"
        torch.save(records, path)
        subprocess.run([sys.executable, __file__, str(path)], check=True)


if __name__ == "__main__":
    resume(sys.argv[1]) if len(sys.argv) > 1 else run()
