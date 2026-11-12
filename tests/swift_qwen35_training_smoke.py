"""Audit real SwiftSft image training, visual gradients and optimization calls."""

import argparse
import json
import os
import random
from pathlib import Path
from unittest.mock import patch as mock_patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--checkpoint-roundtrip", action="store_true")
    parser.add_argument("--disable-gradient-checkpointing", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--stop-after", type=int)
    options = parser.parse_args()
    if options.resume and not options.checkpoint_roundtrip:
        parser.error("--resume requires --checkpoint-roundtrip")
    steps = (
        options.steps
        if options.steps is not None
        else (4 if options.checkpoint_roundtrip else 2)
    )
    if steps <= 0 or (options.checkpoint_roundtrip and steps < 2):
        parser.error("checkpoint round-trip needs at least two steps")
    if options.stop_after is not None and not 0 < options.stop_after <= steps:
        parser.error("--stop-after must be within --steps")
    expected_end_step = options.stop_after or steps

    import torch
    import torch.nn.functional as F
    from torch.overrides import TorchFunctionMode

    import training_musa_adaptor as tma

    tma.install()
    from swift.callbacks import callbacks_map
    from swift.callbacks.base import TrainerCallback
    from swift.pipelines.train.sft import SwiftSft

    from training_musa_adaptor.patches.transformers import (
        qwen_vision_shape_cache as cache_patch,
    )

    counters = {"linear": 0, "conv3d": 0, "cache_builds": 0, "cache_hits": 0}
    projection = []
    audits = []

    class Operations(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if projection and func in (F.linear, F.conv3d) and len(args) >= 2:
                weight = args[1]
                if (
                    isinstance(weight, torch.Tensor)
                    and weight.data_ptr() == projection[0].weight.data_ptr()
                ):
                    counters["linear" if func is F.linear else "conv3d"] += 1
            return func(*args, **(kwargs or {}))

    class Audit(TrainerCallback):
        def on_train_begin(self, args, state, control, model=None, **kwargs):
            self.start_step = state.global_step
            assert self.start_step == (2 if options.resume else 0)
            self.visual = {
                name: p
                for name, p in model.named_parameters()
                if ".visual." in "." + name
            }
            assert self.visual
            assert all(p.requires_grad for p in self.visual.values())
            self.before = {
                name: p.detach().cpu().clone() for name, p in self.visual.items()
            }
            candidates = [
                m.proj
                for name, m in model.named_modules()
                if name.endswith("visual.patch_embed")
            ]
            assert len(candidates) == 1
            projection.extend(candidates)
            self.projection_owner = candidates[0].forward.__module__
            self.upstream_linear = self.projection_owner == "swift.model.utils"
            assert tma.is_applied("transformers.qwen3_5.vision.patch-embed.linear") == (
                not options.baseline
            )
            if int(os.environ.get("WORLD_SIZE", "1")) > 1:
                assert tma.is_applied(
                    "accelerate.ddp.gradient-as-bucket-view.musa"
                ) == (not options.baseline)
            self.gradient_steps = []
            audits.append(self)

        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            norms = {}
            for name, parameter in self.visual.items():
                assert parameter.grad is not None, name
                grad = parameter.grad.detach().float()
                assert torch.isfinite(grad).all(), name
                norms[name] = grad.norm().item()
            assert any(
                v > 0 for k, v in norms.items() if k.endswith("patch_embed.proj.weight")
            )
            self.gradient_steps.append(norms)

        def on_step_end(self, args, state, control, **kwargs):
            if (
                options.stop_after is not None
                and state.global_step >= options.stop_after
            ):
                control.should_training_stop = True

        def on_train_end(
            self,
            args,
            state,
            control,
            model=None,
            optimizer=None,
            lr_scheduler=None,
            **kwargs,
        ):
            assert state.global_step == expected_end_step
            assert len(self.gradient_steps) == expected_end_step - self.start_step
            changed = [
                name
                for name, p in self.visual.items()
                if not torch.equal(p.detach().cpu(), self.before[name])
            ]
            assert any(name.endswith("patch_embed.proj.weight") for name in changed)
            if options.baseline:
                if self.upstream_linear:
                    assert counters["linear"] >= 2 and counters["conv3d"] == 0, counters
                else:
                    assert counters["conv3d"] >= 2 and counters["linear"] == 0, counters
                assert (
                    counters["cache_builds"] == 0 and counters["cache_hits"] == 0
                ), counters
            else:
                assert counters["linear"] >= 2 and counters["conv3d"] == 0, counters
                assert (
                    counters["cache_builds"] > 0 and counters["cache_hits"] > 0
                ), counters
            root = Path(args.output_dir)
            parameters = {
                name: p.detach().cpu() for name, p in model.named_parameters()
            }
            rank = int(os.environ.get("RANK", "0"))
            if rank == 0:
                torch.save(parameters, root / "audit-parameters.pt")
            if options.checkpoint_roundtrip:
                import numpy as np

                np_state = np.random.get_state()
                torch.save(
                    {
                        "parameters": parameters,
                        "optimizer": optimizer.state_dict(),
                        "scheduler": lr_scheduler.state_dict(),
                        "cpu_rng": torch.get_rng_state(),
                        "musa_rng": torch.musa.get_rng_state(),
                        "python_rng": random.getstate(),
                        "numpy_rng": (
                            np_state[0],
                            torch.from_numpy(np_state[1]),
                            *np_state[2:],
                        ),
                        "global_step": state.global_step,
                    },
                    root / f"audit-state-{rank}.pt",
                )
            (root / ("audit.json" if rank == 0 else f"audit-{rank}.json")).write_text(
                json.dumps(
                    {
                        "counters": counters,
                        "projection_forward_owner": self.projection_owner,
                        "upstream_linear": self.upstream_linear,
                        "changed_visual_parameters": changed,
                        "gradient_steps": self.gradient_steps,
                        "start_step": self.start_step,
                    },
                    indent=2,
                )
            )
            print("SWIFT_VISION_AUDIT_PASS", json.dumps(counters), flush=True)

    original_get, original_put = cache_patch._Cache.get, cache_patch._Cache.put

    def get(cache, key):
        result = original_get(cache, key)
        counters["cache_hits"] += result is not None
        return result

    def put(cache, key, metadata):
        counters["cache_builds"] += 1
        return original_put(cache, key, metadata)

    callback_name = "tma_vision_test_audit"
    assert callback_name not in callbacks_map
    callbacks_map[callback_name] = Audit
    try:
        distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
        local_rank = os.environ.get("LOCAL_RANK", "0")
        distributed_device = f"cuda:{local_rank}"
        model_args = [
            "--model",
            str(options.fixture_dir / "qwen35-tiny"),
            "--model_type",
            "qwen3_5",
            "--template",
            "qwen3_5",
        ]
        if distributed:
            model_args += ["--device_map", distributed_device]
        if options.resume:
            model_args += ["--resume_from_checkpoint", str(options.resume)]
        if options.checkpoint_roundtrip:
            model_args += [
                "--save_steps",
                "2",
                "--save_only_model",
                "false",
                "--seed",
                "20261030",
            ]
        pipeline = SwiftSft(
            model_args
            + [
                "--dataset",
                str(options.fixture_dir / "train.jsonl"),
                "--tuner_type",
                "full",
                "--freeze_vit",
                "false",
                "--freeze_aligner",
                "false",
                "--torch_dtype",
                "bfloat16",
                "--attn_impl",
                "sdpa",
                "--max_length",
                "128",
                "--max_steps",
                str(steps),
                "--learning_rate",
                "0.001",
                "--per_device_train_batch_size",
                "1",
                "--gradient_accumulation_steps",
                "2" if options.checkpoint_roundtrip else "1",
                "--gradient_checkpointing",
                (
                    "false"
                    if options.disable_gradient_checkpointing
                    else ("true" if options.checkpoint_roundtrip else "false")
                ),
                "--save_strategy",
                "steps" if options.checkpoint_roundtrip else "no",
                "--eval_strategy",
                "no",
                "--report_to",
                "none",
                "--dataloader_num_workers",
                "0",
                "--dataloader_persistent_workers",
                "false",
                "--dataset_num_proc",
                "1",
                "--logging_steps",
                "1",
                "--callbacks",
                callback_name,
                "--output_dir",
                str(options.output_dir),
            ]
        )
        with (
            mock_patch.object(cache_patch._Cache, "get", get),
            mock_patch.object(cache_patch._Cache, "put", put),
            Operations(),
        ):
            try:
                pipeline.main()
            finally:
                if distributed:
                    import torch.distributed as dist

                    if dist.is_initialized():
                        torch.musa.set_device(int(local_rank))
                        dist.destroy_process_group()
        assert len(audits) == 1
    finally:
        callbacks_map.pop(callback_name)


if __name__ == "__main__":
    main()
