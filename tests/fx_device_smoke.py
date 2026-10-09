"""Real generated graphs, shadowing prevention, gradients and serialization."""

import json
import pickle

import torch
import torch_musa  # noqa: F401
from torch.fx import Graph, GraphModule

if not torch.musa.is_available():
    raise SystemExit(77)
torch.ones(1, device="musa")
for name in ("cpu", "musa"):
    graph = Graph()
    value = graph.placeholder("x")
    local = graph.call_function(torch.neg, args=(value,))
    local.name = "device"
    ones = graph.call_function(
        torch.ones, args=((3,),), kwargs={"device": torch.device(name)}
    )
    result = graph.call_function(torch.add, args=(local, ones))
    graph.output(result)
    module = GraphModule(torch.nn.Module(), graph)
    code = graph.python_code("self")
    assert "device" in code.globals
    assert "device_1 =" in module.code
    x = torch.zeros(3, device=name, requires_grad=True)
    y = module(x)
    torch.testing.assert_close(y, torch.ones_like(x), rtol=0, atol=0)
    y.sum().backward()
    torch.testing.assert_close(x.grad, -torch.ones_like(x), rtol=0, atol=0)
    restored = pickle.loads(pickle.dumps(module))
    torch.testing.assert_close(restored(x), y, rtol=0, atol=0)


class Allocate(torch.nn.Module):
    def forward(self, x):
        return x + torch.ones(3, device=torch.device("cpu"))


x = torch.zeros(3)
ep = torch.export.export(Allocate(), (x,), strict=False)
torch.testing.assert_close(ep.module()(x), torch.ones(3), rtol=0, atol=0)
print(
    json.dumps(
        dict(
            status="passed",
            devices=["cpu", "musa"],
            collision_reserved=True,
            pickle=True,
            non_strict_export=True,
        )
    ),
    flush=True,
)
