"""Check Qwen3.5 video encoding in the Trainer import context, without weights."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path

from prepare_dataset import convert_row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, default=Path("/home/mount/sam.chen/models/Qwen3.5-9B")
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("/home/mount/sam.chen/datasets/NeXTVideo_subset/train.jsonl"),
    )
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    model = args.model.resolve(strict=True)
    source = args.source.resolve(strict=True)
    for name, value in {
        "TORCH_DEVICE_BACKEND_AUTOLOAD": "1",
        "TRAINING_MUSA_ADAPTOR_AUTOLOAD": "1",
        "FORCE_QWENVL_VIDEO_READER": "torchcodec",
        "TORCHCODEC_NUM_THREADS": "1",
        "VIDEO_MAX_TOKEN_NUM": "128",
        "FPS_MAX_FRAMES": "16",
        "FPS": "1",
    }.items():
        os.environ.setdefault(name, value)

    # Reproduce the real worker's TE/torchada factory and default-device changes.
    # Importing the entry does not call sft_main() or load model weights.
    import torch
    import train_sft  # noqa: F401
    from swift.model import get_processor
    from swift.template import get_template

    print(
        f"torch={torch.__version__}, "
        f"torchcodec={importlib.metadata.version('torchcodec')}, "
        f"reported_default_device={torch.get_default_device()}",
        flush=True,
    )
    processor = get_processor(str(model), model_type="qwen3_5", download_model=False)
    template = get_template(processor, template_type="qwen3_5", max_length=4096)
    template.set_mode("train")
    lengths = []
    with source.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = convert_row(json.loads(line), source.parent)
            encoded = template.encode(row, return_length=True)
            pixels = encoded["pixel_values_videos"]
            if pixels.device.type != "cpu" or not pixels.numel():
                raise ValueError(
                    f"{source}:{line_number}: expected nonempty CPU video pixels"
                )
            if not encoded["input_ids"] or not any(
                v != -100 for v in encoded["labels"]
            ):
                raise ValueError(
                    f"{source}:{line_number}: missing tokens or assistant labels"
                )
            lengths.append(encoded["length"])
            print(f"encoded row={line_number} tokens={lengths[-1]}", flush=True)
            if args.limit is not None and len(lengths) >= args.limit:
                break
    if not lengths:
        raise ValueError(f"Empty dataset: {source}")
    print(
        f"VIDEO_PIPELINE_PASS samples={len(lengths)} "
        f"tokens={min(lengths)}..{max(lengths)}; no model weights or training",
        flush=True,
    )


if __name__ == "__main__":
    main()
