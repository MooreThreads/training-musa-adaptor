"""CPU opmath references for the two BF16 PLE coefficients and real PLE graph."""

import copy
import inspect
import json
from types import SimpleNamespace

import torch
import torch_musa  # noqa: F401
from torch.overrides import _get_current_function_mode_stack
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm, Gemma4TextModel

import training_musa_adaptor as adaptor
from training_musa_adaptor.patches.transformers.model_shapes import (
    replace_gemma4_ple_scalar_opmath,
)

# The test restricts ONLY to the graph-capture patch; the PLE contracts run natively.
adaptor.install()
if not torch.musa.is_available():
    raise SystemExit(77)
torch.ones(1, device="musa")
torch.backends.mudnn.allow_tf32 = False
scales = SimpleNamespace(
    hidden_size_per_layer_input=16,
    per_layer_model_projection_scale=32**-0.5,
    per_layer_input_scale=2**-0.5,
)


def scalar_chain(self, inputs_embeds, per_layer_inputs=None):
    return (
        inputs_embeds * self.per_layer_model_projection_scale
    ) * self.per_layer_input_scale


wrapped = replace_gemma4_ple_scalar_opmath(scalar_chain)
x = (torch.arange(-256, 256, device="musa").float() / 256).bfloat16().requires_grad_()
host = x.detach().cpu().double().requires_grad_()
expected = (
    (host * scales.per_layer_model_projection_scale).bfloat16().double()
    * scales.per_layer_input_scale
).bfloat16()
state = torch.musa.get_rng_state()
actual = wrapped(scales, x)
actual.sum().backward()
expected.sum().backward()
torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
torch.testing.assert_close(x.grad.cpu(), host.grad.bfloat16(), rtol=0, atol=0)
assert torch.equal(state, torch.musa.get_rng_state())
with torch.autocast("musa", dtype=torch.bfloat16):
    torch.testing.assert_close(wrapped(scales, x), actual, rtol=0, atol=0)
print("SCALARS: exact sequential rounding, gradients, AMP and RNG passed", flush=True)


stack = _get_current_function_mode_stack()
error = RuntimeError("original projection failed")


def broken(self, inputs_embeds, per_layer_inputs=None):
    _ = inputs_embeds * self.per_layer_model_projection_scale
    raise error


try:
    replace_gemma4_ple_scalar_opmath(broken)(scales, x)
except RuntimeError as caught:
    assert caught is error
else:
    raise AssertionError("original error was swallowed")
assert _get_current_function_mode_stack() == stack
with torch.no_grad():
    static = x.detach().clone()
    stream = torch.musa.Stream()
    stream.wait_stream(torch.musa.current_stream())
    with torch.musa.stream(stream):
        for _ in range(3):
            wrapped(scales, static)
    torch.musa.current_stream().wait_stream(stream)
    torch.musa.synchronize()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        captured = wrapped(scales, static)
    static.neg_()
    expected_graph = wrapped(scales, static)
    graph.replay()
    torch.musa.synchronize()
    torch.testing.assert_close(captured, expected_graph, rtol=0, atol=0)
print(
    "GRAPH/SCOPE: replay exact; original error and mode cleanup preserved", flush=True
)


class PLE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=4)
        self.hidden_size_per_layer_input = 16
        self.per_layer_model_projection_scale = 32**-0.5
        self.per_layer_input_scale = 2**-0.5
        self.per_layer_model_projection = torch.nn.Linear(32, 64, bias=False)
        self.per_layer_projection_norm = Gemma4RMSNorm(16, eps=0.001)


torch.manual_seed(38)
raw = inspect.unwrap(Gemma4TextModel.project_per_layer_inputs)
project = replace_gemma4_ple_scalar_opmath(raw)
for tokens in (False, True):
    model = PLE().to(device="musa", dtype=torch.bfloat16)
    cpu = copy.deepcopy(model).cpu()
    data = torch.randn(
        2, 3, 32, device="musa", dtype=torch.bfloat16, requires_grad=True
    )
    host = data.detach().cpu().requires_grad_()
    token = (
        torch.randn(
            2, 3, 4, 16, device="musa", dtype=torch.bfloat16, requires_grad=True
        )
        if tokens
        else None
    )
    host_token = token.detach().cpu().requires_grad_() if tokens else None
    actual = project(model, data, token)
    expected = raw(cpu, host, host_token)
    actual.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(actual.cpu(), expected)
    torch.testing.assert_close(data.grad.cpu(), host.grad)
    for (_, p), (_, h) in zip(
        model.named_parameters(), cpu.named_parameters(), strict=True
    ):
        torch.testing.assert_close(p.grad.cpu(), h.grad)
    if tokens:
        torch.testing.assert_close(token.grad.cpu(), host_token.grad)
    print(json.dumps(dict(tokens=tokens, status="passed")), flush=True)
