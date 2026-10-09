"""Own eager wrappers retain native TorchScript builtin resolution."""

import pickle

import torch
import torch_musa  # noqa: F401

if not torch.musa.is_available():
    raise SystemExit(77)

# This import scripts make_log_bucket_position during real model import.
from transformers.models.deberta_v2.modeling_deberta_v2 import (  # noqa: E402
    make_log_bucket_position,
)


def operations(value: torch.Tensor, condition: torch.Tensor):
    return torch.where(
        condition, torch.softmax(value, dim=-1), torch.mean(value, dim=-1, keepdim=True)
    )


def methods(value: torch.Tensor, condition: torch.Tensor):
    return value.softmax(-1).where(condition, value.mean(-1, keepdim=True))


class StoredOperators(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.select = torch.where
        self.normalize = torch.softmax
        self.average = torch.mean

    def forward(self, value: torch.Tensor, condition: torch.Tensor):
        return self.select(
            condition,
            self.normalize(value, dim=-1),
            self.average(value, dim=-1, keepdim=True),
        )


from torch.jit import _builtins, _recursive  # noqa: E402

assert _recursive._find_builtin is _builtins._find_builtin
for operator in (torch.where, torch.softmax, torch.mean):
    assert pickle.loads(pickle.dumps(operator)) is operator


for function in (operations, methods, StoredOperators()):
    compiled = torch.jit.script(function)
    graph = str(compiled.graph)
    assert all(name in graph for name in ("aten::where", "aten::softmax", "aten::mean"))
    assert "PythonOp" not in graph
    host = torch.tensor([[0.1, 0.2, 0.3], [-0.4, 0.5, 0.6]])
    condition = torch.tensor([[True, False, True], [False, True, False]])
    actual = compiled(host.to("musa"), condition.to("musa"))
    torch.testing.assert_close(actual.cpu(), function(host, condition))
    torch.testing.assert_close(
        compiled(host.double(), condition), function(host.double(), condition)
    )
positions = torch.arange(-31, 32)
torch.testing.assert_close(
    make_log_bucket_position(positions.to("musa"), 32, 128).cpu(),
    make_log_bucket_position(positions, 32, 128),
)
print(
    "JIT: real DeBERTa import, native graphs, CPU double and MUSA fp32 outputs passed",
    flush=True,
)
