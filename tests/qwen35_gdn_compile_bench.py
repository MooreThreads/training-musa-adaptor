"""Warm full GDN forward/backward timing with the same external kernel path."""

import argparse
import importlib
import json
import statistics
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import torch

# Installs platform/kernel repairs; the development compile patches are not
# in the default registry. The first measurement is the unchanged GDN path.
from qwen35_gdn_compile_smoke import Engine

from training_musa_adaptor.patches.transformers.qwen35_gdn_compile import PATCHES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--key-heads", type=int, default=2)
    parser.add_argument("--value-heads", type=int, default=4)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--moe", action="store_true")
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if min(args.batch, args.length, args.hidden, args.blocks, args.repeats) <= 0:
        parser.error("dimensions and timing counts must be positive")
    family = "qwen3_5_moe" if args.moe else "qwen3_5"
    prefix = "Qwen3_5Moe" if args.moe else "Qwen3_5"
    module = importlib.import_module(f"transformers.models.{family}.modeling_{family}")
    configs = importlib.import_module(
        f"transformers.models.{family}.configuration_{family}"
    )
    config_cls = getattr(configs, prefix + "TextConfig")
    model_cls = getattr(module, prefix + "GatedDeltaNet")
    torch.manual_seed(20261030)
    cfg = config_cls(
        hidden_size=args.hidden,
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        linear_num_key_heads=args.key_heads,
        linear_num_value_heads=args.value_heads,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    model = model_cls(cfg, 0).to(device="musa", dtype=torch.bfloat16)
    x = torch.randn(
        args.batch,
        args.length,
        args.hidden,
        device="musa",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    grad = torch.randn_like(x)
    engine = Engine()
    selected = tuple(p for p in PATCHES if p.target.startswith(module.__name__ + ":"))
    engine.register(selected)
    native = (model_cls.forward, type(model.norm).forward)

    def step():
        model.zero_grad(set_to_none=True)
        x.grad = None
        torch.musa.synchronize()
        begin = time.perf_counter()
        y = model(x)
        torch.musa.synchronize()
        middle = time.perf_counter()
        y.backward(grad)
        torch.musa.synchronize()
        end = time.perf_counter()
        return 1000 * (middle - begin), 1000 * (end - middle)

    try:
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "patches.toml"
            config.write_text(
                "[patches]\nonly = [{}]\n".format(
                    ", ".join(f'"{p.id}"' for p in selected)
                )
            )
            engine.install(config_path=str(config))
        assert all(r["status"] == "applied" for r in engine.report()["patches"])
        compiled = (model_cls.forward, type(model.norm).forward)
        # Keep one compiled bundle alive while alternating the two class
        # bindings outside measured steps. Both paths retain Module.__call__.
        engine.uninstall()
        paths = {"eager": native, "compiled": compiled}
        samples = {label: [] for label in paths}
        blocks = {label: [] for label in paths}
        peaks = {label: [] for label in paths}
        cold = {}
        for label, (forward, norm) in paths.items():
            with (
                patch.object(model_cls, "forward", forward),
                patch.object(type(model.norm), "forward", norm),
            ):
                cold[label] = sum(step())
                for _ in range(5):
                    step()
        for block in range(args.blocks):
            for label in tuple(paths) if block % 2 == 0 else tuple(reversed(paths)):
                forward, norm = paths[label]
                with (
                    patch.object(model_cls, "forward", forward),
                    patch.object(type(model.norm), "forward", norm),
                ):
                    torch.musa.reset_peak_memory_stats()
                    values = [step() for _ in range(args.repeats)]
                    samples[label].extend(values)
                    blocks[label].append(statistics.median(sum(v) for v in values))
                    peaks[label].append(torch.musa.max_memory_allocated())
        for label, values in samples.items():
            print(
                json.dumps(
                    {
                        "path": label,
                        "family": family,
                        "shape": list(x.shape),
                        "key_heads": args.key_heads,
                        "value_heads": args.value_heads,
                        "warmup": 5,
                        "repeats": len(values),
                        "first_step_ms": cold[label],
                        "block_total_ms": blocks[label],
                        "forward_ms": statistics.median(v[0] for v in values),
                        "backward_ms": statistics.median(v[1] for v in values),
                        "total_ms": statistics.median(sum(v) for v in values),
                        "peak_bytes": max(peaks[label]),
                    }
                ),
                flush=True,
            )
    finally:
        engine.uninstall()


if __name__ == "__main__":
    main()
