#!/usr/bin/env python3
"""Minimal real-device NF4/LoRA probe for the TMA QLoRA claim.

This deliberately does not import LLaMA-Factory or alter bitsandbytes. It checks
that the installed torchada/TMA compatibility layer can make a tiny 4-bit NF4
base train a LoRA delta on MUSA, and records provenance plus quant-state scales.

Usage inside the validated host/container:
  TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 MUSA_VISIBLE_DEVICES=0 \
    python -I scripts/llamafactory/qlora_nf4_musa_probe.py --output /tmp/qlora_probe.json
"""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
from pathlib import Path
from typing import Any


def _finite(x: Any) -> bool:
    try:
        import torch

        return bool(torch.isfinite(x).all().item())
    except Exception:
        return False


def _tensor_summary(value: Any, *, name: str = "") -> dict[str, Any] | None:
    import torch

    if isinstance(value, torch.Tensor):
        flat = value.detach().float().reshape(-1)
        if flat.numel() == 0:
            return None
        return {
            "name": name,
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "device": str(value.device),
            "numel": int(value.numel()),
            "finite": _finite(value),
            "min": float(flat.min().item()),
            "max": float(flat.max().item()),
            "mean_abs": float(flat.abs().mean().item()),
        }
    if isinstance(value, dict):
        for key, child in value.items():
            hit = _tensor_summary(child, name=f"{name}.{key}" if name else str(key))
            if hit is not None:
                return hit
    for key in ("absmax", "absmax_history", "scale", "state2", "quant_state"):
        if hasattr(value, key):
            hit = _tensor_summary(
                getattr(value, key), name=f"{name}.{key}" if name else key
            )
            if hit is not None:
                return hit
    return None


def _run() -> dict[str, Any]:
    import torch
    import torch_musa  # noqa: F401

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise RuntimeError("QLoRA NF4 probe requires a visible MUSA device")

    import training_musa_adaptor

    training_musa_adaptor.install()
    import bitsandbytes as bnb
    from bitsandbytes.nn import Linear4bit

    device = torch.device("musa:0")
    dtype = torch.bfloat16
    torch.manual_seed(20261211)

    # This is the same core contract used by PEFT QLoRA: a frozen 4-bit NF4
    # Linear4bit plus trainable low-rank A/B weights.  No fake quant state or
    # CPU fallback is accepted.
    base = Linear4bit(32, 16, bias=False, compute_dtype=dtype, quant_type="nf4").to(
        device
    )
    base.weight.requires_grad_(False)
    if getattr(base.weight, "quant_state", None) is None:
        raise RuntimeError("Linear4bit.to(musa) did not create quant_state")
    quant_state = _tensor_summary(base.weight.quant_state, name="weight.quant_state")
    if quant_state is None or not quant_state["finite"] or quant_state["mean_abs"] == 0:
        raise RuntimeError("NF4 quant_state has no finite nonzero scale/absmax tensor")

    lora_a = torch.nn.Parameter(torch.randn(32, 4, device=device, dtype=dtype) * 0.01)
    lora_b = torch.nn.Parameter(torch.zeros(4, 16, device=device, dtype=dtype))
    optimizer = torch.optim.SGD([lora_a, lora_b], lr=0.25)
    x = torch.randn(8, 32, device=device, dtype=dtype)
    target = torch.randn(8, 16, device=device, dtype=dtype)
    initial_b = lora_b.detach().clone()
    losses: list[float] = []
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        out = base(x) + (x @ lora_a) @ lora_b
        loss = (out.float() - target.float()).square().mean()
        if not torch.isfinite(loss):
            raise RuntimeError("NF4/LoRA loss is non-finite")
        loss.backward()
        if lora_a.grad is None or lora_b.grad is None:
            raise RuntimeError("LoRA gradients are missing")
        if not _finite(lora_a.grad) or not _finite(lora_b.grad):
            raise RuntimeError("LoRA gradients are non-finite")
        optimizer.step()
        losses.append(float(loss.item()))

    grad_a = float(lora_a.grad.abs().max())
    grad_b = float(lora_b.grad.abs().max())
    qt = base.weight.quant_state.quant_type
    if (
        qt != "nf4"
        or base.weight.device.type != "musa"
        or not quant_state["device"].startswith("musa")
        or min(grad_a, grad_b) <= 0
    ):
        raise RuntimeError("expected MUSA NF4 scales and nonzero LoRA gradients")
    delta = (lora_b.detach() - initial_b).abs().max()
    if not torch.isfinite(delta) or delta.item() <= 0:
        raise RuntimeError("LoRA B did not receive a finite nonzero update")
    result = {
        "status": "PASS",
        "device": str(device),
        "versions": {
            name: metadata.version(name)
            for name in (
                "torch",
                "torch-musa",
                "torchada",
                "bitsandbytes",
                "training-musa-adaptor",
            )
        },
        "imports": {"bitsandbytes": str(Path(bnb.__file__).resolve())},
        "quantization": {
            "module": type(base).__module__,
            "class": type(base).__name__,
            "quant_type": qt,
            "quant_state_scale": quant_state,
        },
        "training": {
            "steps": len(losses),
            "losses": losses,
            "lora_a_grad_abs_max": grad_a,
            "lora_b_grad_abs_max": grad_b,
            "lora_b_max_abs_update": float(delta.item()),
            "base_weight_requires_grad": bool(base.weight.requires_grad),
        },
        "scope": "tiny NF4 Linear4bit + LoRA A/B; not a full LF model-load or 8-GPU QLoRA acceptance",
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        try:
            result = _run()
            text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
        except Exception as exc:
            json.dump(
                {"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"},
                stream,
                indent=2,
            )
            raise
        stream.write(text + "\n")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
