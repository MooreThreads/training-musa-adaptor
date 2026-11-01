"""Train-mode graph capture/replay for a Qwen vision metadata cache."""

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
model = Qwen3VLVisionModel(config).to(device="musa", dtype=torch.bfloat16).train()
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
patch._MAX_ENTRIES = 1

try:
    engine.install()
    assert all(row["status"] == "applied" for row in engine.report()["patches"])
    with torch.musa.stream(stream):
        for _ in range(3):
            model.zero_grad(set_to_none=True)
            model(pixels, grid).pooler_output.float().sum().backward()
        model.zero_grad(set_to_none=True)
        expected = model(pixels, grid).pooler_output
        expected.float().sum().backward()
        expected_output = expected.detach().clone()
        expected_grads = [
            parameter.grad.detach().clone()
            for parameter in model.parameters()
            if parameter.grad is not None
        ]
    stream.synchronize()

    graph = torch.musa.MUSAGraph()
    model.zero_grad(set_to_none=True)
    with torch.musa.graph(graph, stream=stream):
        actual = model(pixels, grid).pooler_output
        actual.float().sum().backward()
    torch.musa.synchronize()
    graph.replay()
    torch.musa.synchronize()
    torch.testing.assert_close(actual, expected_output, rtol=0, atol=0)
    actual_grads = [
        parameter.grad for parameter in model.parameters() if parameter.grad is not None
    ]
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
    print("METADATA_GRAPH_BACKWARD_PASS", flush=True)
finally:
    engine.uninstall()
