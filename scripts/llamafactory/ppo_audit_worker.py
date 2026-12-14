#!/usr/bin/env python3
"""Opt-in PPO training receipt. Use a YAML/JSON file with optional LF overrides, not a raw CLI list.

This process-local observer calls the installed native trainer unchanged, records rank-zero
parameter witnesses at train boundaries, and restores its own hook on exceptions. Normal LF
training does not install a profiler, copy parameter slices to CPU, or write audit JSON.
"""

import hashlib
from functools import wraps
from pathlib import Path


def _witnesses(policy, critic, reward, ref):
    """Read bounded slices on rank zero, twice per run (never on the training hot path)."""
    for role, model in (("reward", reward), ("ref", ref)):
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise RuntimeError(
                f"native PPO {role} must be frozen and in evaluation mode"
            )
    result = {}
    for label, module, contains in (
        ("policy_lora", policy, ".lora_B."),
        ("critic_lora", critic, ".lora_B."),
        ("critic_head", critic.summary, "weight"),
        ("reward_head", reward.summary, "weight"),
        ("reward_lora", reward, ".lora_B."),
        ("reference", ref, ""),
    ):
        name, param = next(
            (n, p) for n, p in module.named_parameters() if contains in n
        )
        result[label] = (
            name,
            list(param.shape),
            param.detach().flatten()[:2048].to(device="cpu", dtype=None, copy=True),
        )
    return result


def _record_deltas(before, after, output):
    import json

    import torch

    deltas = {}
    for key, (name, shape, initial) in before.items():
        final_name, final_shape, final = after[key]
        if final_name != name or shape != final_shape or initial.dtype != final.dtype:
            raise RuntimeError(
                f"parameter changed identity across native PPO training: {name}"
            )
        deltas[key] = {
            "parameter": name,
            "saved_key": (
                "v_head.summary." + name
                if key.endswith("_head")
                else name.removeprefix("backbone.").replace(
                    ".lora_B.default.", ".lora_B."
                )
            ),
            "shape": shape,
            "dtype": str(final.dtype),
            "offset": 0,
            "final_sha256": hashlib.sha256(
                bytes(final.contiguous().view(torch.uint8).tolist())
            ).hexdigest(),
            "sampled_elements": final.numel(),
            "max_abs_delta": (final.float() - initial.float()).abs().max().item(),
        }
    with (output / "ppo_parameter_witnesses.json").open("x", encoding="utf-8") as file:
        json.dump(
            {"schema": 2, "reward_and_ref_frozen_eval": True, "samples": deltas},
            file,
            indent=2,
            allow_nan=False,
        )


def _audit_config():
    import sys

    from llamafactory.hparams.parser import read_args

    if len(sys.argv) > 1 and sys.argv[1].endswith(".json"):
        # LF 0.9.5 passes a Path to json.load. Use a stream here, keeping
        # the same OmegaConf overrides and the exact mapping we validate.
        import json

        from omegaconf import OmegaConf

        with Path(sys.argv[1]).open(encoding="utf-8") as stream:
            config = OmegaConf.create(json.load(stream))
        return OmegaConf.to_container(
            OmegaConf.merge(config, OmegaConf.from_cli(sys.argv[2:]))
        )
    return read_args(None)


def main():
    # Validate an initial binary adapter before LF starts training. Resolve the
    # adjacent tool by path so the audited CLI also works under python -I.
    import runpy

    from llamafactory.train.tuner import run_exp

    from training_musa_adaptor.integrations.llamafactory import ppo

    raw = _audit_config()
    if not isinstance(raw, dict):
        raise ValueError(
            "PPO audit requires a YAML or JSON training config; use llamafactory-cli for raw CLI arguments"
        )
    if raw.get("stage") != "ppo":
        raise ValueError(
            "PPO audit requires stage=ppo after applying configuration overrides"
        )
    preflight = runpy.run_path(str(Path(__file__).with_name("forward_check.py")))[
        "check_initial_adapters"
    ]
    preflight(raw)
    original = ppo._train_native

    @wraps(original)
    def audited_train(self):
        acc = self.accelerator
        if not acc.is_main_process:
            return original(self)
        model = acc.unwrap_model(self.model)
        roles = (
            model.policy,
            model.value_model,
            acc.unwrap_model(self.reward_model),
            acc.unwrap_model(self.ref_model),
        )
        initial = _witnesses(*roles)
        result = original(self)
        dest = Path(self.args.output_dir)
        dest.mkdir(parents=True, exist_ok=True)
        _record_deltas(initial, _witnesses(*roles), dest)
        return result

    ppo._train_native = audited_train
    try:
        run_exp(args=raw)
    finally:
        if ppo._train_native is audited_train:
            ppo._train_native = original


if __name__ == "__main__":
    main()
