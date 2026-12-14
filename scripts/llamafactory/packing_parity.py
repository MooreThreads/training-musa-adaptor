#!/usr/bin/env python3
"""Neat packing numerical check: perturb one segment of a real LF block-diagonal batch."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--backend", choices=("sdpa", "eager"), default="sdpa")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("refusing overwrite")
    import torch
    import torch_musa  # noqa: F401
    from llamafactory.data.collator import prepare_4d_attention_mask
    from transformers import AutoModelForCausalLM

    if not torch.musa.is_available():
        raise RuntimeError("MUSA is required")
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation=args.backend,
        )
        .to("musa:0")
        .eval()
    )
    if model.config._attn_implementation != args.backend:
        raise RuntimeError("model did not select the requested attention backend")
    length = 16
    tokens = torch.arange(11, 11 + 2 * length, device="musa:0")[None, :]
    changed = tokens.clone()
    changed[:, :length] += 81
    pos = torch.arange(length, device="musa:0")[None, :].repeat(1, 2)
    # LF's data collator builds the additive attention mask on CPU before moving it to the device.
    src = torch.tensor([[1] * length + [2] * length])
    block = prepare_4d_attention_mask(src, torch.bfloat16).to("musa:0")
    if not torch.all(block[0, 0, length:, :length] < -1e20):
        raise ValueError("packing mask allows cross-segment attention")
    with torch.no_grad():

        def run(x, mask, positions):
            return model(
                input_ids=x,
                attention_mask=mask,
                position_ids=positions,
                use_cache=False,
            ).logits.float()[:, length:]

        packed = run(tokens, block, pos)
        isolated = run(changed, block, pos)
        ref = model(
            input_ids=tokens[:, length:], position_ids=pos[:, length:], use_cache=False
        ).logits.float()
        unsegmented = torch.arange(2 * length, device=tokens.device)[None, :]
        leaky = run(tokens, None, unsegmented)
        leaky_changed = run(changed, None, unsegmented)
    if not all(
        torch.isfinite(a).all() for a in (packed, isolated, ref, leaky, leaky_changed)
    ):
        raise ValueError("nonfinite packing parity logits")
    delta = float((packed - isolated).abs().max())
    rel = float(
        torch.linalg.vector_norm(packed - ref) / (torch.linalg.vector_norm(ref) + 1e-9)
    )
    control = float((leaky - leaky_changed).abs().max())
    if not (delta == 0.0 and rel < 0.015 and control > 0):
        raise ValueError((delta, rel, control))
    result = dict(
        device=str(packed.device),
        backend=args.backend,
        source="synthetic_two_segment_control",
        model=str(args.model),
        segment_lengths=[length, length],
        mask_source=prepare_4d_attention_mask.__module__,
        isolated_perturbation_max_abs=delta,
        separate_reference_rel_l2=rel,
        unmasked_perturbation_max_abs=control,
        pass_check=True,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
