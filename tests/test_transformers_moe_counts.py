"""Independent per-token/per-expert reference, including inactive tails."""

from types import SimpleNamespace

import pytest
import torch

from training_musa_adaptor.patches.transformers import moe_counts as patch


def grouped_linear(x, weights, offsets, bias=None, is_transposed=False):
    start = 0
    pieces = []
    for expert, end in enumerate(offsets.tolist()):
        w = weights[expert] if is_transposed else weights[expert].T
        pieces.append(x[start:end] @ w)
        start = end
    out_width = weights.shape[2] if is_transposed else weights.shape[1]
    # Model the upstream native grouped kernel's uninitialized inactive tail.
    pieces.append(
        torch.full(
            (x.shape[0] - start, out_width),
            float("nan"),
            dtype=x.dtype,
            device=x.device,
        )
    )
    output = torch.cat(pieces)
    return output + bias if bias is not None else output


def make_case(gate, bias, transposed, *, dtype=torch.float64, device="cpu"):
    torch.manual_seed(416)
    hidden = torch.randn(5, 4, dtype=dtype, device=device, requires_grad=True)
    routing = torch.randn(5, 2, dtype=dtype, device=device, requires_grad=True)
    indices = torch.tensor([[0, 2], [2, 0], [3, 0], [3, 3], [0, 2]], device=device)
    width = 10 if gate else 5
    up = torch.randn(
        (3, 4, width) if transposed else (3, width, 4),
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    down = torch.randn(
        (3, 5, 4) if transposed else (3, 4, 5),
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    up_bias = torch.randn(3, width, dtype=dtype, device=device, requires_grad=True)
    down_bias = torch.randn(3, 4, dtype=dtype, device=device, requires_grad=True)
    model = SimpleNamespace(
        num_experts=3,
        has_gate=gate,
        has_bias=bias,
        is_transposed=transposed,
        up_proj=up,
        gate_up_proj=up,
        down_proj=down,
        up_proj_bias=up_bias,
        gate_up_proj_bias=up_bias,
        down_proj_bias=down_bias,
        act_fn=torch.nn.functional.silu,
    )
    model._apply_gate = lambda x: model.act_fn(x.chunk(2, -1)[0]) * x.chunk(2, -1)[1]
    params = [hidden, routing, up, down] + ([up_bias, down_bias] if bias else [])
    return model, hidden, indices, routing, params


def per_token_reference(model, hidden, indices, routing):
    outputs = []
    for token, row in enumerate(indices.tolist()):
        value = hidden[token] * 0
        for choice, expert in enumerate(row):
            if expert >= model.num_experts:
                continue
            up = model.gate_up_proj[expert] if model.has_gate else model.up_proj[expert]
            x = hidden[token] @ (up if model.is_transposed else up.T)
            if model.has_bias:
                x = x + (
                    model.gate_up_proj_bias[expert]
                    if model.has_gate
                    else model.up_proj_bias[expert]
                )
            x = model._apply_gate(x) if model.has_gate else model.act_fn(x)
            down = model.down_proj[expert]
            x = x @ (down if model.is_transposed else down.T)
            if model.has_bias:
                x = x + model.down_proj_bias[expert]
            value = value + routing[token, choice] * x
        outputs.append(value)
    return torch.stack(outputs)


@pytest.mark.parametrize(
    "gate,bias,transposed",
    [
        (False, False, False),
        (True, False, False),
        (False, True, True),
        (True, True, True),
    ],
)
def test_grouped_matches_independent_reference_and_all_gradients(
    gate, bias, transposed
):
    model, hidden, indices, routing, params = make_case(gate, bias, transposed)
    original_indices = indices.clone()
    actual = patch.grouped_with_integer_counts(
        grouped_linear, model, hidden, indices, routing
    )
    expected = per_token_reference(model, hidden, indices, routing)
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    for a, b in zip(
        torch.autograd.grad(actual, params, grad),
        torch.autograd.grad(expected, params, grad),
        strict=True,
    ):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b)
    assert torch.equal(indices, original_indices)
    assert torch.count_nonzero(actual[3]) == 0


def test_interface_respects_local_registration_and_cpu(monkeypatch):
    import types

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    sentinel = object()

    def grouped(*args):
        return sentinel

    def original(self, key, default):
        return self.mapping.get(key, default)

    grouped = types.FunctionType(
        grouped.__code__,
        dict(grouped.__globals__, _grouped_linear=grouped_linear),
        closure=grouped.__closure__,
    )
    patched_grouped = patch.replace_grouped_forward(grouped)
    original = types.FunctionType(
        original.__code__,
        dict(
            original.__globals__,
            grouped_mm_experts_forward=patched_grouped,
            _grouped_linear=grouped_linear,
        ),
    )
    wrapped = patch.replace_grouped_interface(original)
    instance = SimpleNamespace(mapping={"grouped_mm": grouped})
    x, idx = torch.zeros(1, 2), torch.zeros(1, 1, dtype=torch.int64)
    assert wrapped(instance, "grouped_mm", None)(None, x, idx, x[:, :1]) is sentinel
    custom = lambda: None
    instance.mapping["grouped_mm"] = custom
    assert wrapped(instance, "grouped_mm", None) is custom
    assert wrapped(instance, "eager", sentinel) is sentinel


def test_expert_parallel_flag_gates_sentinel_handling():
    """5.18 made the sentinel mask/clamp expert-parallel-only.

    The synthetic model has no ``_is_expert_parallel`` (the 5.16/5.17 line), so
    the audited default keeps masking; declaring it False must reproduce the
    upstream 5.18+ path: no mask, no clamp, and no NaN tail when every id is a
    real expert.
    """
    model, hidden, indices, routing, params = make_case(False, False, False)
    valid = torch.tensor([[0, 2], [2, 0], [1, 0], [2, 1], [0, 2]])
    expected = per_token_reference(model, hidden, valid, routing)
    for flag in (True, False):
        model._is_expert_parallel = flag
        actual = patch.grouped_with_integer_counts(
            grouped_linear, model, hidden, valid.clone(), routing
        )
        torch.testing.assert_close(actual, expected)
        grads = torch.autograd.grad(actual, params, torch.randn_like(actual))
        assert all(torch.isfinite(g).all() for g in grads)


def test_non_expert_parallel_skips_sentinel_masking():
    """Outside EP the audited 5.18+ path applies no sentinel mask or clamp.

    The synthetic grouped kernel models upstream's uninitialized inactive tail,
    so the difference is observable: under EP the sentinel tail is zeroed,
    while the non-EP path leaves exactly what the kernel returned.
    """
    model, hidden, indices, routing, params = make_case(False, False, False)
    sentinel_ids = torch.tensor([[0, 3], [3, 3], [1, 0], [2, 1], [0, 2]])
    model._is_expert_parallel = True
    masked = patch.grouped_with_integer_counts(
        grouped_linear, model, hidden, sentinel_ids.clone(), routing
    )
    assert torch.isfinite(masked).all()
    assert torch.count_nonzero(masked[1]) == 0
    model._is_expert_parallel = False
    unmasked = patch.grouped_with_integer_counts(
        grouped_linear, model, hidden, sentinel_ids.clone(), routing
    )
    assert not torch.isfinite(unmasked).all()
