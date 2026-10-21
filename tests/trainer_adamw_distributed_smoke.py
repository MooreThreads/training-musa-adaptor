"""Two-rank Trainer/ZeRO optimizer updates and fresh-process resume parity."""

import argparse
import os
from pathlib import Path

import torch


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_copy(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_copy(item) for item in value)
    return value


def equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            equal(left, right)
    else:
        assert actual == expected, (actual, expected)


class Regression(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Linear(4, 2)
        with torch.no_grad():
            self.projection.weight.fill_(0.125)
            self.projection.bias.zero_()

    def forward(self, input_ids, labels):
        prediction = self.projection(input_ids.to(self.projection.weight.dtype))
        return {"loss": (prediction.float() - labels.float()).square().mean()}


class Dataset(torch.utils.data.Dataset):
    def __len__(self):
        return 32

    def __getitem__(self, index):
        inputs = torch.arange(4, dtype=torch.float32) / 8 + (index % 7) / 16
        return {"input_ids": inputs, "labels": inputs[:2] * 0.75 + 0.25}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("save", "resume"))
    parser.add_argument("--stage", type=int, choices=(2, 3), required=True)
    parser.add_argument("--dtype", choices=("fp16", "bf16"), required=True)
    parser.add_argument("--path", type=Path, required=True)
    options = parser.parse_args()
    import deepspeed
    from torch_musa.optim import FusedAdamW
    from transformers import Trainer, TrainingArguments

    rank = int(os.environ["RANK"])
    torch.musa.set_device(int(os.environ["LOCAL_RANK"]))
    config = {
        "train_micro_batch_size_per_gpu": "auto",
        "train_batch_size": "auto",
        "gradient_accumulation_steps": "auto",
        "gradient_clipping": "auto",
        "zero_optimization": {"stage": options.stage},
        "zero_allow_untested_optimizer": True,
        "fp16": {"enabled": options.dtype == "fp16", "loss_scale": 1.0},
        "bf16": {"enabled": options.dtype == "bf16"},
        "scheduler": {
            "type": "WarmupDecayLR",
            "params": {
                "warmup_min_lr": 0,
                "warmup_max_lr": "auto",
                "warmup_num_steps": "auto",
                "total_num_steps": "auto",
            },
        },
    }
    arguments = TrainingArguments(
        output_dir=str(options.path / options.mode),
        optim="adamw_torch_fused",
        deepspeed=config,
        fp16=options.dtype == "fp16",
        bf16=options.dtype == "bf16",
        learning_rate=0.01,
        warmup_steps=1,
        max_steps=4,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=2,
        save_steps=2,
        save_strategy="steps" if options.mode == "save" else "no",
        logging_steps=1,
        report_to="none",
        disable_tqdm=True,
        seed=42,
        data_seed=42,
    )
    trainer = Trainer(model=Regression(), args=arguments, train_dataset=Dataset())
    cls, _ = trainer.get_optimizer_cls_and_kwargs(arguments)
    assert cls is FusedAdamW
    checkpoint = str(options.path / "save" / "checkpoint-2")
    trainer.train(
        resume_from_checkpoint=checkpoint if options.mode == "resume" else None
    )
    assert torch.distributed.get_world_size() == 2
    engine = trainer.model_wrapped
    assert isinstance(engine.optimizer.optimizer, FusedAdamW)
    parameters = list(engine.module.parameters())
    with deepspeed.zero.GatheredParameters(parameters, modifier_rank=None):
        weights = [parameter.detach().cpu().clone() for parameter in parameters]
    assert not torch.equal(weights[0], torch.full_like(weights[0], 0.125))
    assert trainer.state.global_step == 4
    # ZeRO-3 clears base optimizer param_groups between steps. Its public
    # exporter temporarily restores that mapping before packing the state.
    if options.stage == 3:
        from deepspeed.checkpoint.constants import (
            FP32_FLAT_GROUPS,
            OPTIMIZER_STATE_DICT,
        )

        zero_state = engine.optimizer.state_dict()
        optimizer_state = zero_state[OPTIMIZER_STATE_DICT]
        master_weights = zero_state[FP32_FLAT_GROUPS]
    else:
        optimizer_state = engine.optimizer.optimizer.state_dict()
        master_weights = engine.optimizer.single_partition_of_fp32_groups
    steps = [state["step"].item() for state in optimizer_state["state"].values()]
    assert steps and all(step == 4 for step in steps)
    actual = {
        "weights": weights,
        "master_weights": cpu_copy(master_weights),
        "optimizer": cpu_copy(optimizer_state),
        "loss_scaler": cpu_copy(vars(engine.optimizer.loss_scaler)),
        "scheduler": cpu_copy(engine.lr_scheduler.state_dict()),
        "global_steps": engine.global_steps,
    }
    target = options.path / f"expected-rank{rank}.pt"
    if options.mode == "save":
        torch.save(actual, target)
    else:
        equal(actual, torch.load(target, weights_only=False))
    torch.distributed.barrier()
    print(
        f"PASS rank={rank} stage={options.stage} dtype={options.dtype} mode={options.mode}",
        flush=True,
    )
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
