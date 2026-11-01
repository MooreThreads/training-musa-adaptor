"""Capture/replay complete Qwen vision attention for all four model families."""

import importlib

import torch
import torch_musa  # noqa: F401

from training_musa_adaptor._engine import Engine
from training_musa_adaptor.patches.torch import graph_capture
from training_musa_adaptor.patches.transformers import qwen_vision_shape_cache as patch

_MODELS = (
    ("qwen3_vl", "Qwen3VLVisionConfig", "Qwen3VLVisionModel"),
    ("qwen3_vl_moe", "Qwen3VLMoeVisionConfig", "Qwen3VLMoeVisionModel"),
    ("qwen3_5", "Qwen3_5VisionConfig", "Qwen3_5VisionModel"),
    ("qwen3_5_moe", "Qwen3_5MoeVisionConfig", "Qwen3_5MoeVisionModel"),
)

for model_name, config_name, model_class_name in _MODELS:
    config_module = importlib.import_module(
        f"transformers.models.{model_name}.configuration_{model_name}"
    )
    model_module = importlib.import_module(
        f"transformers.models.{model_name}.modeling_{model_name}"
    )
    config = getattr(config_module, config_name)(
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        patch_size=2,
        temporal_patch_size=2,
        out_hidden_size=32,
        num_position_embeddings=64,
        deepstack_visual_indexes=[],
    )
    config._attn_implementation = "eager"
    model = (
        getattr(model_module, model_class_name)(config)
        .to(device="musa", dtype=torch.bfloat16)
        .eval()
    )
    grid = torch.tensor([[2, 4, 4]], device="musa")
    pixels = torch.randn(32, 24, device="musa", dtype=torch.bfloat16)
    stream = torch.musa.Stream()
    engine = Engine()
    engine.register(
        tuple(
            item
            for item in patch.PATCHES
            if item.target.startswith(model_module.__name__ + ":")
        )
        + patch.GRAPH_PATCHES
        + graph_capture.PATCHES
    )
    patch._MAX_ENTRIES = 1
    try:
        engine.install()
        assert all(row["status"] == "applied" for row in engine.report()["patches"])
        with torch.no_grad(), torch.musa.stream(stream):
            for _ in range(3):
                model(pixels, grid)
            expected = model(pixels, grid).pooler_output.clone()
        stream.synchronize()
        graph = torch.musa.MUSAGraph()
        with torch.no_grad(), torch.musa.graph(graph, stream=stream):
            actual = model(pixels, grid).pooler_output
        assert len(graph._training_musa_adaptor_vision_metadata) == 1
        graph.replay()
        torch.musa.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        print(f"VISION_GRAPH_ALL_PASS {model_name}", flush=True)
    finally:
        engine.uninstall()
