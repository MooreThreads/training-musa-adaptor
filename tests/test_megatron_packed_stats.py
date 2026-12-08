import sys
from types import SimpleNamespace

import torch

from training_musa_adaptor.patches.megatron import training


def test_binding_requires_loaded_target_module(monkeypatch):
    monkeypatch.setattr(training, "musa_available", lambda: True)
    name = "megatron.training.logging.packed_sequence_stats"
    monkeypatch.delitem(sys.modules, name, raising=False)
    assert training._packed_stats_torch(torch) is None
    target = SimpleNamespace(consume_packed_sequence_stats_in_iteration=lambda: None)
    monkeypatch.setitem(sys.modules, name, target)
    assert training._packed_stats_torch(torch).distributed is torch.distributed


def test_stats_namespace_delegates_cpu_kw_args_and_out():
    local = training._PackedStatsTorch(torch)
    assert local.distributed is torch.distributed
    data = torch.tensor([[1, 7, 8], [0, 2, 4]], dtype=torch.float64)
    dest = torch.empty(2, 1, dtype=torch.float64)
    result = local.quantile(
        data, 0.75, dim=1, keepdim=True, interpolation="lower", out=dest
    )
    assert result is dest
    torch.testing.assert_close(result, torch.tensor([[7.0], [2.0]], dtype=data.dtype))


def test_stats_median_preserves_large_integer_precision_and_returns_to_input_device():
    device = SimpleNamespace(type="musa")
    host = torch.tensor([2**26 + 1, 2**26 + 2], dtype=torch.float64)

    class Lengths:
        dtype = torch.float64
        ndim = 1
        requires_grad = False

        def cpu(self):
            return host

    lengths = Lengths()
    lengths.device = device
    calls = []

    def quantile(value, q):
        assert value is host
        median = torch.quantile(value, q).item()
        calls.append(median)
        return SimpleNamespace(to=lambda target: (target, median))

    api = SimpleNamespace(
        Tensor=Lengths,
        float64=torch.float64,
        quantile=quantile,
        musa=SimpleNamespace(get_device_capability=lambda target: (3, 1)),
    )
    assert training._PackedStatsTorch(api).quantile(lengths, 0.5) == (
        device,
        2**26 + 1.5,
    )
    assert len(calls) == 1
