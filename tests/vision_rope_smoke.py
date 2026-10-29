"""One-device Qwen3-VL/Qwen3.5 ViT forward/backward with the installed patch."""

import torch

import training_musa_adaptor as tma

tma.install()

from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel


def run(cls, config_cls):
    config = config_cls(
        depth=2,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        patch_size=2,
        temporal_patch_size=2,
        out_hidden_size=64,
        num_position_embeddings=64,
    )
    model = cls(config).to(device="musa", dtype=torch.bfloat16)
    grid = torch.tensor([[2, 2, 2]], device="musa")
    pixels = torch.randn(8, 3 * 2 * 2 * 2, device="musa", dtype=torch.bfloat16)
    output = model(pixels, grid_thw=grid).last_hidden_state
    assert torch.isfinite(output).all()
    output.float().mean().backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )


run(Qwen3VLVisionModel, Qwen3VLVisionConfig)
run(Qwen3_5VisionModel, Qwen3_5VisionConfig)
print("VISION_ROPE_PASS")
