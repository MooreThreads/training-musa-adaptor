#!/usr/bin/env python3
"""Generate portable LF 0.9.5 six-function configs and a manifest.

No LF/TMA import, package installation, network access, or GPU use occurs here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import yaml


def dump_yaml(values: dict[str, object]) -> str:
    # Let PyYAML preserve scalar types (in particular small float learning rates).
    return yaml.safe_dump(values, sort_keys=False, allow_unicode=True)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lf-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument(
        "--reward-model", help="local LF RM adapter/value-head for RM/PPO cases"
    )
    parser.add_argument("--deepspeed-z2", type=Path)
    parser.add_argument("--trl-version", choices=("0.24.0", "0.29.1"), default=None)
    args = parser.parse_args()
    lf_root = args.lf_root.resolve()
    dataset_dir = args.dataset_dir.resolve()
    model = str(Path(args.model).resolve())
    if not lf_root.is_dir() or not dataset_dir.is_dir():
        parser.error("--lf-root and --dataset-dir must exist")
    args.run_root = args.run_root.resolve()
    if args.run_root.exists():
        parser.error(f"refusing to overwrite existing run root: {args.run_root}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.run_root.name):
        parser.error("run-root basename must be a safe run id")
    args.run_root.mkdir(parents=True)
    config_dir = args.run_root / "configs"
    config_dir.mkdir()
    data_dir = args.run_root / "data"
    data_dir.mkdir()
    v1_jsonl = data_dir / "v1_sft_local.jsonl"
    v1_yaml = data_dir / "v1_sft_local.yaml"
    # The sample must contain enough distinct rows for eight ranks and three steps.
    rows = json.loads((dataset_dir / "alpaca_en_demo.json").read_text())[:96]
    if len(rows) < 48:
        parser.error(
            "the local upstream alpaca_en_demo fixture must have at least 48 examples"
        )
    v1_jsonl.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    )
    v1_yaml.write_text(
        dump_yaml(
            {
                "local": {
                    "path": str(v1_jsonl),
                    "source": "local",
                    "converter": "alpaca",
                    "size": len(rows),
                }
            }
        )
    )
    common: dict[str, object] = {
        "model_name_or_path": model,
        "dataset_dir": str(dataset_dir),
        "template": "qwen",
        "cutoff_len": 256,
        "max_samples": 48,
        "max_steps": 3,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 1,
        "gradient_checkpointing": False,
        "disable_gradient_checkpointing": True,
        "bf16": True,
        "fp16": False,
        "learning_rate": 1e-5,
        "lr_scheduler_type": "constant",
        "warmup_ratio": 0.0,
        "logging_steps": 1,
        "save_strategy": "no",
        "report_to": "none",
        "overwrite_cache": True,
        "overwrite_output_dir": False,
        "preprocessing_num_workers": 1,
        "lora_rank": 8,
        "lora_target": "all",
        "top_p": 1.0,
        "top_k": 0,
        "do_train": True,
    }
    cases: dict[str, dict[str, object]] = {
        "sft": {"stage": "sft", "finetuning_type": "lora", "dataset": "alpaca_zh_demo"},
        "dpo": {
            "stage": "dpo",
            "finetuning_type": "lora",
            "dataset": "dpo_en_demo",
            "pref_loss": "sigmoid",
            "pref_beta": 0.1,
        },
        "packing": {
            "stage": "sft",
            "finetuning_type": "lora",
            "dataset": "alpaca_zh_demo",
            "packing": True,
            "neat_packing": True,
            "flash_attn": "sdpa",
        },
        "qlora": {
            "stage": "sft",
            "finetuning_type": "lora",
            "dataset": "alpaca_zh_demo",
            "quantization_bit": 4,
            "quantization_method": "bnb",
            "quantization_type": "nf4",
        },
        "cp": {
            "model": model,
            "model_class": "llm",
            "flash_attn": "flash_attention_2",
            "peft_config": {
                "name": "lora",
                "r": 8,
                "lora_alpha": 16,
                "target_modules": "all",
            },
            "template": "qwen3_nothink",
            "dist_config": {
                "name": "fsdp2",
                "dcp_path": None,
                "cp_mode": "ulysses",
                "cp_size": 2,
            },
            "train_dataset": str(v1_yaml),
            "micro_batch_size": 1,
            "cutoff_len": 2048,
            "learning_rate": 1e-4,
            "bf16": True,
            "max_steps": 3,
        },
        "fp8": {
            "stage": "sft",
            "finetuning_type": "lora",
            "dataset": "alpaca_zh_demo",
            "fp8": True,
            "fp8_backend": "te",
        },
    }
    if args.reward_model:
        cases["rm"] = {
            "stage": "rm",
            "finetuning_type": "lora",
            "dataset": "dpo_en_demo",
            "max_steps": 5,
        }
        cases["ppo"] = {
            "stage": "ppo",
            "finetuning_type": "lora",
            "dataset": "alpaca_zh_demo",
            "reward_model": str(Path(args.reward_model).resolve()),
            "reward_model_type": "lora",
            "ppo_epochs": 2,
            "ppo_buffer_size": 1,
            "max_new_tokens": 16,
            "save_strategy": "no",
        }
    manifest: dict[str, object] = {
        "schema": 1,
        "lf_root": str(lf_root),
        "model": model,
        "dataset_dir": str(dataset_dir),
        "trl_version": args.trl_version,
        "cases": {},
    }
    for name, overrides in cases.items():
        values = overrides if name == "cp" else common | overrides
        for world in ((2, 8) if name == "cp" else (1, 8)):
            if name == "ppo" and world > 1 and not args.deepspeed_z2:
                continue  # Native multi-rank PPO requires an explicit ZeRO-2 config.
            case_values = dict(values)
            if name == "cp":
                case_values["dist_config"] = dict(
                    values["dist_config"], dp_size=world // 2
                )
                case_values["global_batch_size"] = world
            if name == "ppo" and world > 1 and args.deepspeed_z2:
                case_values["deepspeed"] = str(args.deepspeed_z2.resolve())
            case_values["output_dir"] = str(
                args.run_root / "outputs" / f"{name}_{world}gpu"
            )
            path = config_dir / f"{name}_{world}gpu.yaml"
            path.write_text(dump_yaml(case_values), encoding="utf-8")
            manifest["cases"][path.name] = {
                "config": str(path),
                "sha256": sha(path),
                "output_dir": case_values["output_dir"],
                "world_size": world,
                "requires": ({"USE_V1": "1"} if name == "cp" else {}),
            }
    (args.run_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(args.run_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
