import inspect
from types import SimpleNamespace

import pytest
import torch

from training_musa_adaptor.patches.megatron import deterministic_embedding as patch


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("ids", [[[3, 1, -1], [3, 0, 1]], [[], []]])
def test_repeated_lookup_values_gradient_and_double_backward(dtype, ids):
    ids = torch.tensor(ids, dtype=dtype).T
    weight = torch.arange(20, dtype=torch.bfloat16).view(5, 4).requires_grad_()
    lookup = patch._make_lookup(torch)
    out = lookup(weight, ids, "index")
    torch.testing.assert_close(out, weight.detach()[ids])
    delta = torch.arange(out.numel(), dtype=torch.bfloat16).reshape(4, *ids.shape)
    grad = delta.movedim(0, -1).requires_grad_()
    result = torch.autograd.grad(out, weight, grad, create_graph=True)[0]
    expected = torch.zeros_like(weight, dtype=torch.float64)
    for token, row in zip(
        ids.flatten().tolist(), grad.detach().reshape(-1, 4), strict=True
    ):
        expected[token] += row.double()
    torch.testing.assert_close(result, expected.bfloat16(), rtol=0, atol=0)
    upstream = weight.detach().flip([1])
    second = torch.autograd.grad(result, grad, upstream)[0]
    torch.testing.assert_close(second, upstream[ids], rtol=0, atol=0)


def test_original_index_validation():
    lookup = patch._make_lookup(torch)
    with pytest.raises(IndexError):
        lookup(torch.ones(2, 4, requires_grad=True), torch.tensor([2]), "index")
    # The ordinary embedding API does not accept Python-style negative indices.
    with pytest.raises(IndexError):
        lookup(torch.ones(2, 4, requires_grad=True), torch.tensor([-1]), "dense")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_short_ddp_accumulates_only_touched_rows_and_keeps_unfused_gradient(dtype):
    lookup = patch._make_lookup(torch)
    weight = torch.arange(35, dtype=torch.bfloat16).reshape(7, 5).requires_grad_()
    ids = torch.tensor([[5, 1, 1, 3, 5, 5]])
    differences = torch.randn(
        1, 6, 5, generator=torch.Generator().manual_seed(31)
    ).bfloat16()
    prior = torch.arange(35, dtype=dtype).reshape(7, 5) / 3
    expected = torch.zeros_like(weight, dtype=torch.float64)
    expected.index_add_(0, ids.flatten(), differences.view(6, 5).double())
    expected = expected.bfloat16()
    weight.main_grad = prior.clone()
    weight.grad_added_to_main_grad = False
    result = torch.autograd.grad(lookup(weight, ids, "dense"), weight, differences)[0]
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert not weight.grad_added_to_main_grad
    torch.testing.assert_close(weight.main_grad, prior, rtol=0, atol=0)
    for _ in range(2):
        zero = torch.autograd.grad(
            lookup(weight, ids, "accumulate"), weight, differences
        )[0]
        assert torch._is_zerotensor(zero)
        prior.add_(expected)
        torch.testing.assert_close(weight.main_grad, prior, rtol=0, atol=0)
        assert weight.grad_added_to_main_grad


def test_cpu_delegates_and_preserves_signature(monkeypatch):
    from types import FunctionType

    def _raw(self, input_):
        return input_

    monkeypatch.setattr(patch, "musa_available", lambda: True)
    assert patch._replace_forward(_raw) is None
    original = FunctionType(
        _raw.__code__,
        {
            "InferenceMode": SimpleNamespace(is_active=lambda: False),
            "reduce_scatter_to_sequence_parallel_region": lambda x, group=None: x,
            "reduce_from_tensor_model_parallel_region": lambda x, group=None: x,
        },
    )
    fn = patch._replace_forward(original)
    assert str(inspect.signature(fn, follow_wrapped=False)) == "(self, input_)"
    module = torch.nn.Embedding(3, 4)
    module.deterministic_mode = True
    token = torch.tensor([1, 1])
    assert fn(module, token) is token


@pytest.mark.parametrize(
    "package,version,expected",
    [
        ("megatron-core", "0.20.1", True),
        ("megatron-core", "0.20.2", True),
        ("megatron-core", "0.19.1", False),
        ("megatron-core", "0.21.0", False),
        ("torch-musa", "2.9.0.post1", False),
        ("torch-musa", "2.13.0.post1", True),
        ("torch-musa", "2.14.0", False),
    ],
)
def test_gate(engine, stub_module, monkeypatch, package, version, expected):
    from types import FunctionType

    from training_musa_adaptor._engine import compat as engine_compat

    versions = {
        "megatron-core": "0.20.1",
        "torch-musa": "2.13.0.post1",
    }
    versions[package] = version
    monkeypatch.setattr(engine_compat, "distribution_version", versions.get)
    monkeypatch.setattr(patch, "musa_available", lambda: True)

    def _raw_fwd(self, input_):
        return input_

    class Embedding:
        forward = FunctionType(
            _raw_fwd.__code__,
            {
                "InferenceMode": SimpleNamespace(is_active=lambda: False),
                "reduce_scatter_to_sequence_parallel_region": lambda x, group=None: x,
                "reduce_from_tensor_model_parallel_region": lambda x, group=None: x,
            },
        )

    original = Embedding.forward
    stub_module(
        "megatron.core.tensor_parallel.layers", VocabParallelEmbedding=Embedding
    )
    engine.register(patch.PATCHES)
    engine.install()
    (result,) = engine.report()["patches"]
    assert result["status"] == ("applied" if expected else "skipped")
    assert (Embedding.forward is not original) == expected
    if not expected:
        assert "version gate" in result["detail"]
    engine.uninstall()
    assert Embedding.forward is original
