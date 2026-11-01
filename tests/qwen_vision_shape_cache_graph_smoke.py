"""Capture/replay the metadata consumer; attention is outside this acceptance."""

import torch
import torch_musa  # noqa: F401
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

from training_musa_adaptor._engine import Engine
from training_musa_adaptor.patches.torch import graph_capture
from training_musa_adaptor.patches.transformers import qwen_vision_shape_cache as patch

config = Qwen3VLVisionConfig(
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
model = Qwen3VLVisionModel(config).to(device="musa", dtype=torch.bfloat16).eval()
grid = torch.tensor([[2, 4, 4]], device="musa")
pixels = torch.randn(32, 24, device="musa", dtype=torch.bfloat16)
stream = torch.musa.Stream()
engine = Engine()
engine.register(
    (patch.MODEL_PATCHES[0],)
    + patch.ROTARY_PATCHES[:1]
    + patch.ATTENTION_PATCHES[:1]
    + patch.GRAPH_PATCHES
    + graph_capture.PATCHES
)
# Exercise eviction with two shapes; the graph must own its first entry.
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
    assert patch._CAPTURE_OWNERS.get() == ()
    with torch.no_grad(), torch.musa.stream(stream):
        other_grid = torch.tensor([[1, 4, 4]], device="musa")
        model(pixels[:16], other_grid)
    stream.synchronize()
    graph.replay()
    torch.musa.synchronize()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # Change pixels while keeping the warmed grid fixed; replay must use the
    # new data and still match an ordinary forward with the same metadata.
    pixels.mul_(0.5)
    graph.replay()
    torch.musa.synchronize()
    with torch.no_grad():
        expected = model(pixels, grid).pooler_output
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # Removing the wrapper must not free constants still used by this graph.
    engine.uninstall()
    graph.replay()
    torch.musa.synchronize()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    print("METADATA_GRAPH_PASS", flush=True)
finally:
    engine.uninstall()
