"""Build a local tiny Qwen3.5 image-SFT fixture; never download pretrained weights."""

import json
from pathlib import Path

import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2VLImageProcessor,
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)


def prepare(root: Path):
    model_dir = root / "qwen35-tiny"
    model_dir.mkdir(parents=True, exist_ok=True)
    special = [
        "<pad>",
        "<unk>",
        "<|im_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|im_start|>",
        "<think>",
        "</think>",
    ]
    words = special + [
        "user",
        "assistant",
        "system",
        "Describe",
        "this",
        "image",
        "red",
        "green",
        "blue",
        "square",
        ".",
        "The",
        "is",
        "a",
    ]
    words += ["token" + str(i) for i in range(len(words), 128)]
    backend = Tokenizer(
        models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>")
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        unk_token="<unk>",
        eos_token="<|im_end|>",
        additional_special_tokens=special[3:],
        model_max_length=256,
    )
    image = Qwen2VLImageProcessor(
        patch_size=2, temporal_patch_size=2, merge_size=2, min_pixels=64, max_pixels=256
    )
    video = Qwen3VLVideoProcessor(
        patch_size=2,
        temporal_patch_size=2,
        merge_size=2,
        size={"shortest_edge": 64, "longest_edge": 256},
    )
    processor = Qwen3VLProcessor(
        image_processor=image, tokenizer=tokenizer, video_processor=video
    )
    processor.save_pretrained(model_dir)
    config = Qwen3_5Config(
        text_config={
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "layer_types": ["linear_attention", "full_attention"],
            "vocab_size": 128,
            "use_cache": False,
            "max_position_embeddings": 256,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 4,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "out_hidden_size": 128,
            "num_position_embeddings": 64,
            "deepstack_visual_indexes": [],
        },
        image_token_id=3,
        video_token_id=4,
        vision_start_token_id=5,
        vision_end_token_id=6,
    )
    config.text_config.pad_token_id = 0
    config.text_config.eos_token_id = 2
    torch.manual_seed(20261030)
    model = Qwen3_5ForConditionalGeneration(config)
    model.save_pretrained(model_dir)
    rows = []
    for color in ("red", "green", "blue"):
        path = root / (color + ".png")
        Image.new("RGB", (16, 16), color).save(path)
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": "<image>Describe this image."},
                    {
                        "role": "assistant",
                        "content": "The image is a " + color + " square.",
                    },
                ],
                "images": [str(path)],
            }
        )
    (root / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows * 8))
    print(
        "TINY_FIXTURE",
        model_dir,
        sum(p.numel() for p in model.parameters()),
        flush=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    prepare(parser.parse_args().output_dir)
