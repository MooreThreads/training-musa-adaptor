#!/usr/bin/env python3
"""Fresh-process MUSA forward, fixed-score, and optional parameter witness gate.

Example: MUSA_VISIBLE_DEVICES=0 python -I scripts/llamafactory/forward_check.py --yaml train.yaml \
    --output-dir /path/to/output --case ppo_8gpu --evidence /path/to/evidence
Use --case pre-rm with a PPO YAML to check its reward_model *before* starting PPO.
No training, package changes, distributed initialization, or device fallback.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

# Distinct lengths deliberately exercise both left-padded prompts and right-padded completions.
FIXTURES = (
    ("The capital of France is", " Paris."),
    ("请用一句话说明水的用途。", "水可以用来灌溉农作物。"),
    ("Complete the sequence: 2, 4, 6,", " 8, 10."),
)


def compare_fixed_rewards(
    scorer: Any,
    lf_reward_wrapper: Any,
    query_responses: Any,
    pad_token_id: int,
    context_length: int,
    *,
    rtol: float,
    atol: float,
) -> tuple[Any, Any]:
    """Compare native TRL endpoint scores with an independently loaded LF value-head model."""
    import torch

    from training_musa_adaptor.integrations.llamafactory.trl_api import native_ppo_api

    if not 0 < context_length < query_responses.shape[1]:
        raise ValueError("context_length must leave a response region")
    mask = query_responses.ne(pad_token_id)
    if not mask[:, context_length].all():
        raise ValueError("every fixed response must be non-empty")
    with torch.no_grad():
        _, scores, ends = native_ppo_api().get_reward(
            scorer.eval(), query_responses, pad_token_id, context_length
        )
        values = lf_reward_wrapper.eval()(
            input_ids=query_responses.masked_fill(~mask, 0),
            attention_mask=mask,
            position_ids=mask.long().cumsum(1) - mask.long(),
            use_cache=False,
            return_dict=True,
        )[-1]
        expected_ends = (
            torch.arange(mask.shape[1], device=mask.device)
            .expand_as(mask)
            .masked_fill(~mask, -1)
            .amax(1)
        )
        expected = values.gather(1, expected_ends[:, None]).squeeze(1)
        torch.testing.assert_close(ends, expected_ends)
        torch.testing.assert_close(
            scores.float(), expected.float(), rtol=rtol, atol=atol
        )
    return scores, expected


def fixture(tokenizer, torch, device, *, reward_scoring=False):
    pad, eos = tokenizer.pad_token_id, tokenizer.eos_token_id
    if eos is None or (reward_scoring and (pad is None or pad == eos)):
        raise ValueError(
            "endpoint reward scoring requires distinct tokenizer PAD and EOS"
            if reward_scoring
            else "fixture needs a defined EOS"
        )
    # Padding is a storage detail for policy logits: carry an explicit validity
    # mask, rather than guessing validity from token IDs (Llama can reuse EOS).
    filler = eos if pad is None else pad
    prompts = [tokenizer.encode(q, add_special_tokens=False) for q, _ in FIXTURES]
    replies = [
        tokenizer.encode(a, add_special_tokens=False) + [eos] for _, a in FIXTURES
    ]
    if any(not row or (reward_scoring and pad in row) for row in prompts + replies):
        raise ValueError("empty row or in-band PAD in reward fixture")
    context, length = max(map(len, prompts)), max(map(len, replies))
    query_ids = [[filler] * (context - len(p)) + p for p in prompts]
    mask = [[False] * (context - len(p)) + [True] * len(p) for p in prompts]
    full_ids = [
        q + a + [filler] * (length - len(a))
        for q, a in zip(query_ids, replies, strict=True)
    ]
    return (
        torch.tensor(query_ids, device=device),
        torch.tensor(full_ids, device=device),
        torch.tensor(mask, device=device, dtype=torch.bool),
        context,
        pad,
    )


def initial_adapter(directory):
    """PEFT prefers safetensors; only use restricted CPU loading for .bin."""
    import torch

    if (directory / "adapter_model.safetensors").is_file():
        return None
    file = directory / "adapter_model.bin"
    if not file.is_file():
        raise FileNotFoundError(f"missing local initial adapter in {directory}")
    weights = torch.load(file, map_location="cpu", weights_only=True)
    if (
        not isinstance(weights, dict)
        or not weights
        or not all(
            isinstance(k, str) and isinstance(t, torch.Tensor)
            for k, t in weights.items()
        )
    ):
        raise ValueError(f"expected an adapter tensor mapping in {file}")
    return weights


def check_initial_adapters(cfg):
    for field in ("reward_model", "adapter_name_or_path"):
        directory = cfg.get(field)
        if not directory:
            continue
        if isinstance(directory, list):
            if len(directory) != 1:
                raise ValueError("expected exactly one initial adapter")
            directory = directory[0]
        initial_adapter(Path(directory))


def check_ppo_outputs(out):
    """Require native final exports even when training witnesses are absent."""
    for name in (
        "adapter_model.safetensors",
        "critic/adapter_model.safetensors",
        "critic/value_head.safetensors",
    ):
        if not (out / name).is_file():
            raise FileNotFoundError(f"missing final PPO export: {out/name}")


def sample_tensor(file, key, count, *, allow_bin=False):
    """Retain the full shape but compare only a bounded prefix."""
    from safetensors import safe_open

    if allow_bin and file.name == "adapter_model.safetensors" and not file.is_file():
        weights = initial_adapter(file.parent)
        tensor = weights[key]
    else:
        with safe_open(str(file), framework="pt", device="cpu") as reader:
            if key not in reader.keys():
                raise KeyError(f"missing training witness tensor {key!r} in {file}")
            tensor = reader.get_tensor(key)
    vec = tensor.reshape(-1)[:count]
    if vec.numel() != count:
        raise ValueError(f"training witness length mismatch: {file}, {key}")
    return list(tensor.shape), vec


def verify_training_witnesses(torch, cfg, out):
    """Compare independent on-disk final-minus-initial slices to the actual runtime deltas.

    Native ZeRO-2 may downcast fp32 inputs, hence first round initial weights to
    the saved trained tensor's dtype, then compute deltas in fp32 just as the
    training receipt did. This is not full-checkpoint or pre-save forward parity.
    """
    receipt = json.loads((out / "ppo_parameter_witnesses.json").read_text())
    if receipt.get("schema") != 2:
        raise ValueError("PPO content unverified: missing version 2 training receipt")
    rows = receipt["samples"]
    if receipt["reward_and_ref_frozen_eval"] is not True:
        raise AssertionError("missing frozen eval confirmation")
    for name in ("reference", "reward_lora", "reward_head"):
        if rows[name]["max_abs_delta"] != 0:
            raise AssertionError(f"frozen {name} changed in training")
    rm = Path(cfg["reward_model"])
    report = {}
    for role in ("policy_lora", "critic_lora", "critic_head"):
        row = rows[role]
        count = row["sampled_elements"]
        if type(count) is not int or not 0 < count <= 2048:
            raise ValueError("unexpected witness size")
        parent = out if role == "policy_lora" else out / "critic"
        name = row["parameter"]
        if role == "critic_head":
            key, filename = "v_head.summary." + name, "value_head.safetensors"
        else:
            key, filename = (
                name.removeprefix("backbone.").replace(".lora_B.default.", ".lora_B."),
                "adapter_model.safetensors",
            )
        shape, final = sample_tensor(parent / filename, key, count)
        digest = hashlib.sha256(
            bytes(final.contiguous().view(torch.uint8).tolist())
        ).hexdigest()
        if (
            row.get("saved_key") != key
            or type(row.get("offset")) is not int
            or row.get("offset") != 0
            or row.get("shape") != shape
            or row.get("dtype") != str(final.dtype)
            or count != min(2048, math.prod(shape))
            or row.get("final_sha256") != digest
        ):
            raise ValueError(f"PPO final weight witness mismatch: {role} {key}")
        if role == "policy_lora" and not cfg.get("adapter_name_or_path"):
            # The supported policy's freshly initialized vanilla LF LoRA uses zero B.
            if cfg.get("pissa_init") or cfg.get("use_pissa"):
                raise ValueError("zero-B witness is not applicable to PiSSA")
            initial = torch.zeros_like(final)
        else:
            start = cfg["adapter_name_or_path"] if role == "policy_lora" else rm
            if isinstance(start, list):
                if len(start) != 1:
                    raise ValueError("expected exactly one initial adapter")
                start = start[0]
            initial_shape, initial = sample_tensor(
                Path(start) / filename, key, count, allow_bin=role != "critic_head"
            )
            if initial_shape != shape:
                raise ValueError(f"initial weight shape mismatch for {role}")
            initial = initial.to(final.dtype)
        delta = (final.float() - initial.float()).abs().max()
        expected = torch.tensor(row["max_abs_delta"], dtype=torch.float32)
        torch.testing.assert_close(delta, expected, rtol=0, atol=0)
        if not torch.isfinite(delta) or delta <= 0:
            raise AssertionError(
                f"no finite nonzero recorded update for {role} {key}: {delta}"
            )
        report[role] = {
            "key": key,
            "shape": shape,
            "offset": 0,
            "verified_content": True,
            "final_sha256": digest,
            "sample_size": count,
            "initial_to_saved_max_abs": delta.item(),
            "training_max_abs": expected.item(),
            "serialized_dtype": str(final.dtype),
        }
    return report


def run(args):
    import gc
    import importlib.metadata as md

    import yaml

    if int(os.environ.get("WORLD_SIZE", 1)) != 1:
        raise ValueError(
            "launch a single fresh process; do not use torchrun for the reload gate"
        )
    from packaging.version import Version

    from training_musa_adaptor.integrations.llamafactory.trl_api import (
        check_training_stack,
    )

    check_training_stack()
    installed = Version(md.version("trl")).public
    if args.trl_version is None:
        args.trl_version = installed
    if args.trl_version not in ("0.24.0", "0.29.1") or installed != args.trl_version:
        raise ValueError(
            f"requires TRL {args.trl_version}; installed {md.version('trl')}"
        )
    import torch
    from llamafactory.extras.misc import get_current_device

    # Match LF's default framework activation and device decision, not a forced
    # torchada CUDA capability override before bitsandbytes chooses its backend.
    if get_current_device().type != "musa" or not torch.musa.is_available():
        raise RuntimeError("no visible MUSA hardware, refusing a CPU fallback")
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.trl_version == "0.24.0":
        from trl.models.modeling_value_head import AutoModelForCausalLMWithValueHead
        from trl.trainer.utils import get_reward
    else:
        from trl.experimental.ppo import AutoModelForCausalLMWithValueHead
        from trl.experimental.utils import get_reward
    from training_musa_adaptor.integrations.llamafactory.scorer import load_scorer

    cfg = yaml.safe_load(args.yaml.read_text())
    stage = cfg["stage"]
    pre = args.case in ("pre-rm", "pre_rm")
    case_stage = args.case.lower().replace("-", "_").split("_")[0]
    if (
        stage not in ("sft", "dpo", "rm", "ppo")
        or (pre and stage != "ppo")
        or (not pre and case_stage != stage)
    ):
        raise ValueError(f"case {args.case} is not compatible with YAML stage {stage}")
    out = args.output_dir or Path(cfg["output_dir"])
    if stage == "ppo" and not pre:
        check_ppo_outputs(out)
    tokenizer_path = (
        out
        if not pre and (out / "tokenizer_config.json").is_file()
        else cfg["model_name_or_path"]
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    dtype_name = args.dtype or (
        "bfloat16" if cfg.get("bf16") else "float16" if cfg.get("fp16") else "float32"
    )
    dtype, device = getattr(torch, dtype_name), torch.device("musa:0")
    queries, full, mask, context, pad = fixture(
        tokenizer, torch, device, reward_scoring=pre or stage in ("ppo", "rm")
    )
    base_path = cfg["model_name_or_path"]
    attn = {
        "disabled": "eager",
        "sdpa": "sdpa",
        "fa2": "flash_attention_2",
        "auto": None,
    }[cfg.get("flash_attn", "auto")]

    def base():
        kwargs = {} if attn is None else {"attn_implementation": attn}
        if cfg.get("quantization_bit") == 4:
            from transformers import BitsAndBytesConfig

            quant = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_quant_storage=dtype,
                bnb_4bit_use_double_quant=cfg.get("double_quantization", True),
                bnb_4bit_quant_type=cfg.get("quantization_type", "nf4"),
            )
            model = AutoModelForCausalLM.from_pretrained(
                base_path,
                dtype=dtype,
                local_files_only=True,
                quantization_config=quant,
                device_map={"": device},
                **kwargs,
            )
            states = [
                module.weight.quant_state
                for module in model.modules()
                if type(module).__name__ == "Linear4bit"
            ]
            if not states or not all(
                x.quant_type == "nf4" and x.absmax.device.type == "musa" for x in states
            ):
                raise ValueError("missing NF4 quantization state or MUSA scales")
            result["nf4_reloaded_layers"] = len(states)
            return model.eval()
        return (
            AutoModelForCausalLM.from_pretrained(
                base_path, dtype=dtype, local_files_only=True, **kwargs
            )
            .to(device)
            .eval()
        )

    def release():
        gc.collect()
        torch.musa.empty_cache()

    result = {
        "case": args.case,
        "stage": stage,
        "base_model": str(base_path),
        "model_output": str(out),
        "tokenizer": str(tokenizer_path),
        "dtype": dtype_name,
        "device": str(device),
        "device_name": torch.musa.get_device_name(0),
        "versions": {
            n: md.version(n)
            for n in (
                "trl",
                "transformers",
                "peft",
                "training-musa-adaptor",
                "torch",
                "torch-musa",
            )
        },
        "fixed_input": {
            "full_ids": full.tolist(),
            "context_length": context,
            "prompt_mask": mask.tolist(),
            "pad": pad,
            "eos": tokenizer.eos_token_id,
        },
        "scope": "fresh base+adapter forward on exact inputs; PPO sampled parameter evidence, not optimizer/trainer resume or full pre/post-save logit parity",
    }
    with torch.inference_mode():
        if not pre and stage != "rm":
            model = PeftModel.from_pretrained(base(), out, is_trainable=False).eval()
            pos = mask.long().cumsum(1) - mask.long()
            inp = dict(
                input_ids=queries.masked_fill(~mask, 0),
                attention_mask=mask,
                position_ids=pos,
                use_cache=False,
            )
            values = model(**inp).logits[:, -1].float()
            with model.disable_adapter():
                reference = model(**inp).logits[:, -1].float()
            if not torch.isfinite(values).all() or not torch.isfinite(reference).all():
                raise AssertionError("nonfinite next-token logits")
            result["policy"] = {
                "path": str(out),
                "active_adapter": model.active_adapter,
                "next_token_argmax": values.argmax(-1).tolist(),
                "next_token_top_logit": values.amax(-1).tolist(),
                "adapter_minus_base_max_abs_per_sample": (values - reference)
                .abs()
                .amax(-1)
                .tolist(),
            }
            # Very small trained LoRA weights may round to identical BF16 logits at these two endpoints.
            # Check the saved low-rank branch directly instead of passing an inactive/zero adapter.
            from safetensors import safe_open

            with safe_open(
                str(out / "adapter_model.safetensors"), framework="pt", device="cpu"
            ) as saved:
                names = [key for key in saved.keys() if ".lora_B." in key]
                if not names:
                    raise ValueError("expected saved LoRA B weights")
                nonzero = False
                for key in names:
                    w = saved.get_tensor(key)
                    if not w.isfinite().all():
                        raise ValueError(f"nonfinite saved LoRA B weights: {key}")
                    nonzero |= bool(w.count_nonzero())
                if not nonzero:
                    raise ValueError("all saved LoRA B weights are still zero")
            result["policy"]["nonzero_saved_lora_B"] = nonzero
            del model, values, reference
            release()
        if pre or stage in ("rm", "ppo"):
            rm = Path(cfg["reward_model"]) if stage == "ppo" else out
            scorer = load_scorer(base(), rm).eval()
            # Independent reference: original TRL LMWithValueHead tuple contract used by LF,
            # independently reloaded PEFT model and strict value-head weight/bias assignment.
            legacy_shape = AutoModelForCausalLMWithValueHead.from_pretrained(
                PeftModel.from_pretrained(base(), rm, is_trainable=False)
            )
            wh = load_file(str(rm / "value_head.safetensors"), device="cpu")
            legacy_shape.v_head.summary.to(
                device=device, dtype=wh["v_head.summary.weight"].dtype
            )
            legacy_shape.v_head.summary.load_state_dict(
                {k: wh["v_head.summary." + k] for k in ("weight", "bias")}, strict=True
            )
            legacy_shape.eval()
            scores, expected = compare_fixed_rewards(
                scorer, legacy_shape, full, pad, context, rtol=args.rtol, atol=args.atol
            )
            if not torch.isfinite(scores).all() or not torch.isfinite(expected).all():
                raise AssertionError("nonfinite reward scores")
            result["reward"] = {
                "path": str(rm),
                "actual": scores.tolist(),
                "reference": expected.tolist(),
                "max_abs_delta": (scores.float() - expected.float()).abs().max().item(),
                "rtol": args.rtol,
                "atol": args.atol,
            }
            del legacy_shape, scorer
            release()
            if stage == "ppo" and not pre:
                critic = load_scorer(base(), out / "critic").eval()
                _, updated, ends = get_reward(critic, full, pad, context)
                delta = (updated.float() - scores.float()).abs()
                if not torch.isfinite(updated).all() or not delta.any():
                    raise AssertionError(
                        f"reloaded critic not finite or unchanged at all fixed response endpoints: {updated.tolist()}, RM {scores.tolist()}"
                    )
                result["critic"] = {
                    "path": str(out / "critic"),
                    "scores": updated.tolist(),
                    "ends": ends.tolist(),
                    "abs_delta_vs_initial_rm": delta.tolist(),
                }
                witness = out / "ppo_parameter_witnesses.json"
                if witness.is_file():
                    result["runtime_to_saved_weight_witnesses"] = (
                        verify_training_witnesses(torch, cfg, out)
                    )
                else:
                    result["runtime_to_saved_weight_witnesses"] = {
                        "status": "NOT_PROVIDED",
                        "note": "witness is an acceptance-tool option",
                    }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--yaml", "--config", dest="yaml", required=True, type=Path)
    p.add_argument("--output-dir", type=Path, help="defaults to YAML output_dir")
    p.add_argument(
        "--case", required=True, help="sft[, _single / _8gpu], dpo, rm, ppo, or pre-rm"
    )
    p.add_argument(
        "--evidence", type=Path, required=True, help="directory for a small JSON result"
    )
    p.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        help="otherwise derived from the YAML flags",
    )
    p.add_argument("--rtol", type=float, default=1e-5)
    p.add_argument("--atol", type=float, default=1e-5)
    p.add_argument("--trl-version", choices=("0.24.0", "0.29.1"), default=None)
    args = p.parse_args()
    if not args.case or not all(c.isalnum() or c in "_-" for c in args.case):
        p.error("unsafe case label")
    args.evidence.mkdir(parents=True, exist_ok=True)
    dest = args.evidence / (args.case + "_forward.json")
    with dest.open("x", encoding="utf-8") as stream:
        try:
            result = run(args)
            result["pass"] = True
            text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        except Exception as exc:
            json.dump(
                {
                    "pass": False,
                    "case": args.case,
                    "error": f"{type(exc).__name__}: {exc}",
                },
                stream,
                indent=2,
            )
            raise
        stream.write(text + "\n")
    print(f"PASS {args.case}: {dest}")


if __name__ == "__main__":
    main()
