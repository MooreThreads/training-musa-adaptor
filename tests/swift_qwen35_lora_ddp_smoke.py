"""Real Swift LoRA/DDP negative path for the full-parameter bucket-view policy."""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline", action="store_true")
    options = parser.parse_args()

    import torch
    import torch.distributed as dist

    import training_musa_adaptor as tma

    tma.install()
    from accelerate import Accelerator
    from swift.callbacks import callbacks_map
    from swift.callbacks.base import TrainerCallback
    from swift.pipelines.train.sft import SwiftSft

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    ddp_models = []
    prepare_model = Accelerator.prepare_model

    def audit_prepare(self, *args, **kwargs):
        result = prepare_model(self, *args, **kwargs)
        if isinstance(result, torch.nn.parallel.DistributedDataParallel):
            assert result.gradient_as_bucket_view is False
            ddp_models.append(result)
        return result

    class Audit(TrainerCallback):
        def on_train_begin(self, args, state, control, model=None, **kwargs):
            assert len(ddp_models) == 1
            # The factory installs, but this frozen-base call must decline
            # injection. Applied status alone does not prove a runtime policy.
            assert tma.is_applied("accelerate.ddp.gradient-as-bucket-view.musa") == (
                not options.baseline
            )
            self.parameters = dict(model.named_parameters())
            self.trainable = {
                name for name, p in self.parameters.items() if p.requires_grad
            }
            assert self.trainable and len(self.trainable) < len(self.parameters)
            assert all("lora_" in name for name in self.trainable)
            self.before = {
                name: p.detach().cpu().clone() for name, p in self.parameters.items()
            }
            self.steps = 0

        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            nonzero = False
            for name, parameter in self.parameters.items():
                if name not in self.trainable:
                    assert parameter.grad is None, name
                    continue
                assert parameter.grad is not None, name
                assert torch.isfinite(parameter.grad).all(), name
                assert parameter.grad._base is None, name
                nonzero |= bool(torch.count_nonzero(parameter.grad))
            assert nonzero
            self.steps += 1

        def on_train_end(self, args, state, control, optimizer=None, **kwargs):
            assert state.global_step == self.steps == 2
            values = {name: p.detach().cpu() for name, p in self.parameters.items()}
            changed = {n for n in values if not torch.equal(values[n], self.before[n])}
            assert changed and changed <= self.trainable, sorted(
                changed - self.trainable
            )
            torch.save(
                {
                    "parameters": values,
                    "optimizer": optimizer.state_dict(),
                    "cpu_rng": torch.get_rng_state(),
                    "musa_rng": torch.musa.get_rng_state(),
                },
                options.output_dir / f"audit-{rank}.pt",
            )
            print(
                "SWIFT_LORA_DDP_PASS",
                json.dumps(
                    {"rank": rank, "updated": sorted(changed), "steps": self.steps}
                ),
                flush=True,
            )

    callback = "tma_lora_ddp_audit"
    assert callback not in callbacks_map
    callbacks_map[callback] = Audit
    options.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        pipeline = SwiftSft(
            [
                "--model",
                str(options.fixture_dir / "qwen35-tiny"),
                "--model_type",
                "qwen3_5",
                "--template",
                "qwen3_5",
                "--device_map",
                f"cuda:{local_rank}",
                "--dataset",
                str(options.fixture_dir / "train.jsonl"),
                "--tuner_type",
                "lora",
                "--target_modules",
                "q_proj",
                "v_proj",
                "--freeze_vit",
                "true",
                "--freeze_aligner",
                "true",
                "--torch_dtype",
                "bfloat16",
                "--attn_impl",
                "sdpa",
                "--max_length",
                "128",
                "--max_steps",
                "2",
                "--learning_rate",
                "0.001",
                "--per_device_train_batch_size",
                "1",
                "--gradient_accumulation_steps",
                "2",
                "--gradient_checkpointing",
                "false",
                "--save_strategy",
                "no",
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
                callback,
                "--output_dir",
                str(options.output_dir),
            ]
        )
        with patch.object(Accelerator, "prepare_model", audit_prepare):
            pipeline.main()
    finally:
        callbacks_map.pop(callback)
        if dist.is_initialized():
            torch.musa.set_device(local_rank)
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
