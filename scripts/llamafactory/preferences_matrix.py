#!/usr/bin/env python3
"""Run LF v0 preference / SFT hardware acceptance on a reserved MUSA board.

No install, download, or deletion. Run with the target venv's Python; all workers
and fresh-forward checks use that very interpreter. One output directory per run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import runpy
import subprocess
import sys
import uuid
from importlib import metadata
from pathlib import Path


def _publish_worker(directory, rank, row):
    """Publish a complete receipt once; never replace an earlier rank file."""
    temp = directory / f".rank{rank}.{uuid.uuid4().hex}.tmp"
    # Some distributed filesystems do not expose the final length until
    # close. Publish the completed inode, never its open writer.
    stream = temp.open("x", encoding="utf-8")
    try:
        with stream:
            json.dump(row, stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp, directory / f"rank{rank}.json")
    finally:
        temp.unlink()


def _dpo_worker(config, run_id):
    import torch
    import yaml
    from llamafactory.train.tuner import run_exp
    from transformers import TrainerCallback

    raw = config.read_bytes()
    receipt = {}

    class Observe(TrainerCallback):
        def on_train_end(self, args, state, control, model, **kwargs):
            dist = torch.distributed
            device = torch.musa.current_device()
            parameter = next(p for p in model.parameters() if p.requires_grad)
            if parameter.device.type != "musa" or parameter.device.index != device:
                raise RuntimeError(
                    "DPO policy is not on the worker's active MUSA device"
                )
            receipt.update(
                rank=dist.get_rank(),
                world=dist.get_world_size(),
                backend=str(dist.get_backend()),
                local_rank=int(os.environ["LOCAL_RANK"]),
                device=device,
                visible=os.environ["MUSA_VISIBLE_DEVICES"],
                steps=state.global_step,
                run_id=run_id,
                config_sha256=hashlib.sha256(raw).hexdigest(),
                complete=state.global_step == state.max_steps,
            )

    run_exp(args=yaml.safe_load(raw), callbacks=[Observe()])
    if not receipt:
        raise RuntimeError("DPO did not reach on_train_end")
    _publish_worker(config.parent / "workers", receipt["rank"], receipt)


def _verified_workers(directory, run_id, digest, devices, steps):
    world = len(devices)
    if {p.name for p in directory.glob("*.json")} != {
        f"rank{i}.json" for i in range(world)
    }:
        raise ValueError("missing or unexpected DPO rank receipt")
    workers = []
    for rank in range(world):
        row = json.loads((directory / f"rank{rank}.json").read_bytes())
        # torchrun exposes the same device list to every local worker. The
        # device index is logical (e.g. 0,1 for MUSA_VISIBLE_DEVICES=5,3).
        expected = dict(
            rank=rank,
            world=world,
            local_rank=rank,
            device=rank,
            visible=",".join(devices),
            steps=steps,
            run_id=run_id,
            config_sha256=digest,
            complete=True,
            backend="mccl",
        )
        if not isinstance(row, dict) or any(
            type(row.get(key)) is not type(value) or row[key] != value
            for key, value in expected.items()
        ):
            raise ValueError(
                f"unverified DPO worker {rank}: world, device, config or completion mismatch"
            )
        workers.append(row)
    return workers


def main():
    import yaml

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-root", required=True, type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset-dir", required=True, type=Path)
    ap.add_argument("--deepspeed-z2", required=True, type=Path)
    ap.add_argument("--wheel", required=True, type=Path)
    ap.add_argument("--devices", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--single-only", action="store_true")
    ap.add_argument(
        "--reward-model",
        type=Path,
        help="previously trained local LF LoRA RM for a targeted PPO rerun",
    )
    ap.add_argument(
        "--cases",
        nargs="+",
        choices=["rm", "dpo", "ppo", "sft"],
        default=["rm", "dpo", "ppo", "sft"],
    )
    args = ap.parse_args()
    from training_musa_adaptor.integrations.llamafactory.trl_api import (
        check_training_stack,
    )

    check_training_stack()
    d = args.run_root.resolve()
    d.mkdir(parents=True, exist_ok=False)
    tools = Path(__file__).resolve().parent
    # Use the adjacent, stdlib-only launcher even when Python runs with -I.
    run_logged = runpy.run_path(str(tools / "interface_smoke.py"))["run_logged"]
    v = Path(sys.executable).parent
    gpu = args.devices.split(",")
    if not all(n.isascii() and n.isdigit() for n in gpu) or len(
        set(map(int, gpu))
    ) != len(gpu):
        ap.error("devices must be unique nonempty numeric IDs")
    if not args.single_only and len(gpu) < 2:
        ap.error("specify at least two reserved devices for distributed runs")
    wheel_digest = runpy.run_path(str(tools / "compute_audit.py"))["_wheel_digest"]
    digest = wheel_digest(args.wheel)
    report = {
        "schema": 2,
        "wheel_sha256": digest,
        "versions": {
            n: metadata.version(n)
            for n in (
                "training-musa-adaptor",
                "llamafactory",
                "transformers",
                "trl",
                "torch",
                "torch-musa",
                "torchada",
                "accelerate",
                "deepspeed",
            )
        },
        "executable": sys.executable,
        "cases": [],
    }
    env = dict(
        os.environ,
        PATH=str(v) + ":" + os.environ["PATH"],
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        PYTHON_EXEC=sys.executable,
    )
    for k in (
        "PYTHONPATH",
        "DISABLE_VERSION_CHECK",
        "USE_V1",
        "FORCE_TORCHRUN",
        "NPROC_PER_NODE",
        "TRAINING_MUSA_ADAPTOR_AUTOLOAD",
    ):
        env.pop(k, None)
    rm = args.reward_model or d / "rm-1" / "model"
    for stage in args.cases:
        for world in (
            [1, len(gpu)] if not args.single_only and stage in ("dpo", "ppo") else [1]
        ):
            case = f"{stage}-{world}"
            path = d / case
            path.mkdir()
            cfg = path / "config.yaml"
            out = path / "model"
            steps = 5 if stage == "rm" else 3
            c = dict(
                model_name_or_path=args.model,
                dataset_dir=str(args.dataset_dir.resolve()),
                stage=stage,
                do_train=True,
                dataset="dpo_en_demo" if stage in ("dpo", "rm") else "alpaca_zh_demo",
                template="qwen",
                finetuning_type="lora",
                lora_rank=8,
                lora_target="all",
                max_samples=48,
                cutoff_len=256,
                per_device_train_batch_size=2,
                gradient_accumulation_steps=1,
                bf16=True,
                learning_rate=1e-5,
                lr_scheduler_type="constant",
                max_steps=steps,
                logging_steps=1,
                report_to="none",
                gradient_checkpointing=False,
                disable_gradient_checkpointing=True,
                output_dir=str(out),
                save_strategy="no",
                preprocessing_num_workers=1,
            )
            env["MUSA_VISIBLE_DEVICES"] = ",".join(gpu[:world])
            cmd = [str(v / "llamafactory-cli"), "train", str(cfg)]
            distributed_dpo = stage == "dpo" and world > 1
            if distributed_dpo:
                run_id = uuid.uuid4().hex
                (path / "workers").mkdir()
                cmd = [
                    sys.executable,
                    "-I",
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    f"--nproc_per_node={world}",
                    "--no_python",
                    sys.executable,
                    "-I",
                    str(Path(__file__).resolve()),
                    "_dpo_worker",
                    str(cfg),
                    run_id,
                ]
            if stage == "ppo":
                if not (rm / "value_head.safetensors").is_file():
                    raise FileNotFoundError(rm / "value_head.safetensors")
                c.update(
                    reward_model_type="lora",
                    reward_model=str(rm),
                    max_new_tokens=16,
                    ppo_buffer_size=1,
                    ppo_epochs=2,
                    top_k=0,
                    top_p=1.0,
                    num_beams=1,
                    do_sample=True,
                )
                if world > 1:
                    c["deepspeed"] = str(args.deepspeed_z2.resolve())
                runpy.run_path(str(tools / "forward_check.py"))[
                    "check_initial_adapters"
                ](c)
                worker = str(tools / "ppo_audit_worker.py")
                # The reviewed 2.13 launcher propagates this timeout to its
                # Elastic agent. Older launchers may not know this argument.
                shutdown = (
                    ["--shutdown-timeout=5"]
                    if report["versions"]["torch"].startswith("2.13.")
                    else []
                )
                cmd = (
                    [sys.executable, "-I", worker, str(cfg)]
                    if world == 1
                    else [
                        sys.executable,
                        "-I",
                        "-m",
                        "torch.distributed.run",
                        "--standalone",
                        *shutdown,
                        f"--nproc_per_node={world}",
                        "--no_python",
                        sys.executable,
                        "-I",
                        worker,
                        str(cfg),
                    ]
                )
            cfg.write_text(yaml.safe_dump(c, sort_keys=False))
            record = {
                "stage": stage,
                "world": world,
                "command": cmd,
                "config": str(cfg),
                "config_sha256": hashlib.sha256(cfg.read_bytes()).hexdigest(),
                "pass": False,
            }
            if distributed_dpo:
                record.update(requested_world=world, run_id=run_id)
            report["cases"].append(record)
            try:
                with (path / "train.log").open("x") as log:
                    rc = run_logged(cmd, env, log, timeout=900)
                    if rc:
                        raise subprocess.CalledProcessError(rc, cmd)
                if distributed_dpo:
                    workers = _verified_workers(
                        path / "workers", run_id, record["config_sha256"], gpu, steps
                    )
                    record.update(
                        observed_world=workers[0]["world"],
                        observed_ranks=[w["rank"] for w in workers],
                        workers=workers,
                    )
                state = json.loads((out / "trainer_state.json").read_text())
                if state.get("global_step") != steps:
                    raise ValueError(f"{case}: expected {steps} steps")
                fields = (
                    (
                        "loss/policy_avg",
                        "loss/value_avg",
                        "objective/scores",
                        "objective/kl",
                    )
                    if stage == "ppo"
                    else ("loss",)
                )
                rows = [
                    {k: float(row[k]) for k in fields}
                    for row in state["log_history"]
                    if fields[0] in row
                ]
                if len(rows) != steps or not all(
                    math.isfinite(x) for row in rows for x in row.values()
                ):
                    raise ValueError(
                        f"{case}: incomplete or nonfinite training metrics"
                    )
                env["MUSA_VISIBLE_DEVICES"] = gpu[0]
                label = f"{stage}_{world}gpu"
                ev = path / "reload"
                with (path / "reload.log").open("x") as log:
                    subprocess.run(
                        [
                            sys.executable,
                            "-I",
                            str(tools / "forward_check.py"),
                            "--case",
                            label,
                            "--config",
                            str(cfg),
                            "--evidence",
                            str(ev),
                        ],
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=240,
                        check=True,
                    )
                chk = json.loads((ev / f"{label}_forward.json").read_text())
                if chk.get("pass") is not True or chk.get("device") != "musa:0":
                    raise ValueError(f"{case}: failed MUSA reload")
                if stage == "ppo":
                    if set(chk["runtime_to_saved_weight_witnesses"]) != {
                        "policy_lora",
                        "critic_lora",
                        "critic_head",
                    }:
                        raise ValueError("incomplete PPO policy or critic evidence")
                    if not all(
                        row.get("verified_content") is True
                        and len(row.get("final_sha256", "")) == 64
                        for row in chk["runtime_to_saved_weight_witnesses"].values()
                    ):
                        raise ValueError("unverified PPO saved tensor contents")
                record.update({"steps": steps, "metrics": rows, "pass": True})
            finally:
                (d / "receipt.json").write_text(
                    json.dumps(report, indent=2, allow_nan=False) + "\n"
                )
            print(
                f"{report['versions']['trl']} {case}: train + fresh forward passed",
                flush=True,
            )


if __name__ == "__main__":
    if sys.argv[1:2] == ["_dpo_worker"]:
        _dpo_worker(Path(sys.argv[2]), sys.argv[3])
    else:
        main()
