"""Isolated Accelerate DDP runs: baseline, views and fresh-process resume."""

import argparse
import json
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch_musa  # noqa: F401
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from transformers import Trainer, TrainingArguments

from training_musa_adaptor._engine import Engine
from training_musa_adaptor.patches.accelerate import ddp as patch


class Network(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(width, width),
            torch.nn.GELU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(width, width),
        )

    def forward(self, inputs):
        return torch.utils.checkpoint.checkpoint(
            self.layers, inputs, use_reentrant=False
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--with-lf-fp8", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--save-at", type=int, default=3)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--width", type=int, default=512)
    options = parser.parse_args()
    rank, local, world = (
        int(os.environ[key]) for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    )
    torch.musa.set_device(local)
    dist.init_process_group("mccl", timeout=timedelta(seconds=180))
    directory = Path(options.output)
    directory.mkdir(parents=True, exist_ok=True)
    engine = Engine()
    if not options.baseline:
        if options.with_lf_fp8:
            from training_musa_adaptor.patches import PATCHES

            ids = {patch.PATCHES[0].id, "llamafactory.fp8.trainer-recipe"}
            engine.register([p for p in PATCHES if p.id in ids])
        else:
            engine.register(patch.PATCHES)
        engine.install()
        assert engine.is_applied(patch.PATCHES[0].id)
        if options.with_lf_fp8:
            assert engine.is_applied("llamafactory.fp8.trainer-recipe")
    try:
        torch.manual_seed(20261030)
        torch.musa.manual_seed_all(20261030)
        model = Network(options.width).to("musa")
        # Real HF construction and real Accelerator.prepare_model/DDP consumer.
        args = TrainingArguments(
            output_dir=str(directory),
            per_device_train_batch_size=8,
            ddp_find_unused_parameters=False,
            report_to="none",
        )
        trainer = Trainer.__new__(Trainer)
        trainer.args, trainer.model = args, model
        accelerator_args = trainer._build_accelerator_args()
        handler = next(
            h
            for h in accelerator_args["kwargs_handlers"]
            if type(h) is DistributedDataParallelKwargs
        )
        assert handler.gradient_as_bucket_view is (not options.baseline)
        # Explicit options and user-owned/direct handlers remain untouched.
        explicit = patch.make_handler(
            trainer,
            DistributedDataParallelKwargs,
            {"gradient_as_bucket_view": False},
            {},
        )
        assert explicit.gradient_as_bucket_view is False and explicit.to_kwargs() == {}
        assert DistributedDataParallelKwargs().gradient_as_bucket_view is False
        model.layers[0].weight.requires_grad_(False)
        assert not patch._musa_full_ddp(trainer)
        frozen_args = trainer._build_accelerator_args()
        frozen_handler = next(
            h
            for h in frozen_args["kwargs_handlers"]
            if type(h) is DistributedDataParallelKwargs
        )
        assert frozen_handler.gradient_as_bucket_view is False
        model.layers[0].weight.requires_grad_(True)
        accelerator = Accelerator(**accelerator_args)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, foreach=False)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.9)
        ddp = accelerator.prepare_model(model)
        assert isinstance(ddp, torch.nn.parallel.DistributedDataParallel)
        assert ddp.gradient_as_bucket_view is (not options.baseline)
        torch.musa.manual_seed_all(20261030 + rank)
        start_step = 0
        if options.resume:
            saved = torch.load(
                Path(options.resume) / f"checkpoint-{rank}.pt",
                map_location="cpu",
                weights_only=False,
            )
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            torch.set_rng_state(saved["cpu_rng"])
            torch.musa.set_rng_state(saved["musa_rng"])
            start_step = saved["step"]
        times = []
        peak = 0
        for step in range(start_step, options.steps):
            optimizer.zero_grad(set_to_none=True)
            torch.musa.synchronize()
            if step == max(start_step, 2):
                torch.musa.reset_peak_memory_stats()
            began = time.perf_counter()
            with ddp.no_sync():
                for _ in range(2):
                    inputs = torch.randn(8, options.width, device="musa")
                    (ddp(inputs).square().mean() / 3).backward()
            inputs = torch.randn(8, options.width, device="musa")
            (ddp(inputs).square().mean() / 3).backward()
            assert all(p.grad is not None for p in model.parameters())
            assert all(
                (p.grad._base is not None) == (not options.baseline)
                for p in model.parameters()
            )
            optimizer.step()
            scheduler.step()
            torch.musa.synchronize()
            if step >= max(start_step, 2):
                times.append((time.perf_counter() - began) * 1000)
                peak = max(peak, torch.musa.max_memory_allocated())
            if step + 1 == options.save_at:
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "cpu_rng": torch.get_rng_state(),
                        "musa_rng": torch.musa.get_rng_state(),
                        "step": step + 1,
                    },
                    directory / f"checkpoint-{rank}.pt",
                )
        # Save the complete contract, including optimizer/RNG and next update.
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "cpu_rng": torch.get_rng_state(),
                "musa_rng": torch.musa.get_rng_state(),
            },
            directory / f"final-{rank}.pt",
        )
        print(
            json.dumps(
                {
                    "status": "ACCELERATE_DDP_PASS",
                    "rank": rank,
                    "world": world,
                    "start_step": start_step,
                    "steps": options.steps,
                    "bucket_view": not options.baseline,
                    "warm_iteration_ms": times,
                    "peak_allocated_bytes": peak,
                }
            ),
            flush=True,
        )
    finally:
        engine.uninstall()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
