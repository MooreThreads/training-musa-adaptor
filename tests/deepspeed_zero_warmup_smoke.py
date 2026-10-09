"""MUSA scheduler checkpoint acceptance in independent save/resume processes."""

import argparse
import json
from pathlib import Path

import torch
import torch_musa  # noqa: F401

import training_musa_adaptor as adaptor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("reference", "save", "state", "constructor"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if not torch.musa.is_available():
        raise SystemExit(77)
    adaptor.install()
    from deepspeed.runtime.lr_schedules import WarmupDecayLR, WarmupLR

    args.directory.mkdir(parents=True, exist_ok=True)
    resumed = args.mode in ("state", "constructor")
    checkpoint = (
        torch.load(
            args.directory / "checkpoint.pt", map_location="musa", weights_only=True
        )
        if resumed
        else {}
    )
    saved, outputs = {}, {}
    for name, cls in (("constant", WarmupLR), ("decay", WarmupDecayLR)):
        parameters = [
            torch.nn.Parameter(torch.tensor([1.0, -0.5], device="musa")),
            torch.nn.Parameter(torch.tensor([0.25], device="musa")),
        ]
        optimizer = torch.optim.SGD(
            [
                {"params": [parameters[0]], "lr": 0.125},
                {"params": [parameters[1]], "lr": 0.0625},
            ],
            momentum=0.5,
        )
        row = checkpoint.get(name, {})
        last = (
            row["scheduler"]["last_batch_iteration"]
            if args.mode == "constructor"
            else -1
        )
        scheduler = cls(
            optimizer,
            warmup_min_lr=[0.0, 0.0],
            warmup_max_lr=[0.125, 0.0625],
            warmup_num_steps=0,
            last_batch_iteration=last,
            **({"total_num_steps": 6} if name == "decay" else {}),
        )
        if resumed:
            with torch.no_grad():
                for parameter, value in zip(parameters, row["parameters"], strict=True):
                    parameter.copy_(value)
            optimizer.load_state_dict(row["optimizer"])
            if args.mode == "state":
                scheduler.load_state_dict(row["scheduler"])
        start = row.get("steps", 0)
        end = 3 if args.mode == "save" else 7
        lrs = []
        for step in range(start, end):
            actual = [group["lr"] for group in optimizer.param_groups]
            # DeepSpeed advances the scheduler after optimizer.step; initial
            # last=-1 and the first call to scheduler.step reaches index zero.
            gamma = max(0.0, (6 - max(0, step - 1)) / 6) if name == "decay" else 1.0
            expected = [0.125 * gamma, 0.0625 * gamma]
            assert actual == expected, (step, actual, expected)
            lrs.append(actual)
            optimizer.zero_grad(set_to_none=True)
            loss = sum(parameter.square().sum() for parameter in parameters)
            loss.backward()
            optimizer.step()
            scheduler.step()
            assert scheduler.last_batch_iteration == step
        saved[name] = {
            "parameters": [p.detach().clone() for p in parameters],
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "steps": end,
        }
        outputs[name] = {
            "parameters": [p.detach().cpu().tolist() for p in parameters],
            "momentum": [
                optimizer.state[p]["momentum_buffer"].cpu().tolist() for p in parameters
            ],
            "scheduler": scheduler.state_dict(),
            "optimizer_lrs": [g["lr"] for g in optimizer.param_groups],
            "lrs": lrs,
        }
    if args.mode == "save":
        torch.save(saved, args.directory / "checkpoint.pt")
    elif resumed:
        reference = json.loads((args.directory / "reference.json").read_text())
        for name, row in outputs.items():
            for key in ("parameters", "momentum", "scheduler", "optimizer_lrs"):
                assert row[key] == reference[name][key], (args.mode, name, key)
            assert row["lrs"] == reference[name]["lrs"][3:]
    states = {p["id"]: p["status"] for p in adaptor.report()["patches"]}
    for patch_id in (
        "deepspeed.lr-scheduler.zero-warmup-initial-lr",
        "deepspeed.lr-scheduler.zero-warmup",
    ):
        assert states[patch_id] == "applied", states[patch_id]
    (args.directory / f"{args.mode}.json").write_text(
        json.dumps(outputs, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "mode": args.mode,
                "status": "passed",
                "device": torch.musa.get_device_name(0),
            }
        )
    )


if __name__ == "__main__":
    main()
