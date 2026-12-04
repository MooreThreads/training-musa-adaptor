"""Independent recurrence oracle and differentiability tests for basic KDA."""

import pytest
import torch
from torch.nn import functional as F

from training_musa_adaptor.ops.kda_basic import RMSNormGated, causal_conv1d, chunk_kda


def recurrence(q, k, v, g, beta):
    # Independent token recurrence: no block inverse/Gram construction.
    state = q.new_zeros(q.shape[0], q.shape[2], q.shape[-1], v.shape[-1])
    output = []
    for t in range(q.shape[1]):
        state = state * g[:, t].exp().unsqueeze(-1)
        residual = v[:, t] - torch.einsum("bhk,bhkv->bhv", k[:, t], state)
        state = state + torch.einsum(
            "bhk,bhv->bhkv", k[:, t], beta[:, t, :, None] * residual
        )
        output.append(
            torch.einsum("bhk,bhkv->bhv", q[:, t], state) * q.shape[-1] ** -0.5
        )
    return torch.stack(output, dim=1)


def inputs(length, dtype=torch.float64):
    gen = torch.Generator().manual_seed(71)
    shape = (1, length, 2, 4)
    q = torch.randn(shape, generator=gen, dtype=dtype) * 0.2
    k = torch.randn(shape, generator=gen, dtype=dtype) * 0.2
    v = torch.randn((*shape[:-1], 3), generator=gen, dtype=dtype) * 0.2
    g = -torch.rand(shape, generator=gen, dtype=dtype) * 5
    beta = torch.rand(shape[:-1], generator=gen, dtype=dtype)
    return tuple(t.requires_grad_() for t in (q, k, v, g, beta))


@pytest.mark.parametrize("length", [1, 7, 31, 32, 33, 63, 64, 65])
def test_output_and_all_input_gradients(length):
    args = inputs(length)
    expected = recurrence(*args)
    actual, state = chunk_kda(*args, safe_gate=True)
    assert state is None
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
    upstream = torch.randn_like(expected)
    ref_grads = torch.autograd.grad(expected, args, upstream, retain_graph=True)
    grads = torch.autograd.grad(actual, args, upstream)
    for a, b in zip(grads, ref_grads, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-8, atol=1e-10)


def test_gradcheck_and_varlen_reset():
    args = inputs(3)
    assert torch.autograd.gradcheck(
        lambda *a: chunk_kda(*a, disable_recompute=True)[0], args
    )
    args = inputs(7)
    actual, _ = chunk_kda(*args, cu_seqlens=torch.tensor([0, 1, 1, 7]))
    ref = torch.cat(
        [recurrence(*(x[:, :1] for x in args)), recurrence(*(x[:, 1:] for x in args))],
        1,
    )
    torch.testing.assert_close(actual, ref)


def test_autocast_does_not_lower_recurrent_state_math():
    args = inputs(65, torch.float32)
    ref, _ = chunk_kda(*args)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual, _ = chunk_kda(*args)
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)


def test_boundary_gate_and_unsupported_contract():
    args = list(inputs(65, torch.float32))
    args[3] = torch.full_like(args[3], -5, requires_grad=True)
    output, _ = chunk_kda(*args)
    assert torch.isfinite(output).all()
    assert all(torch.isfinite(x).all() for x in torch.autograd.grad(output.sum(), args))
    for opts in (
        {"output_final_state": True},
        {"initial_state": torch.zeros(1)},
        {"cp_context": object()},
    ):
        with pytest.raises(NotImplementedError):
            chunk_kda(*args, **opts)
    with pytest.raises(ValueError):
        chunk_kda(*args, cu_seqlens=torch.tensor([0, 66]))


def test_convolution_singleton_and_document_boundaries():
    x = torch.randn(1, 7, 3, dtype=torch.double, requires_grad=True)
    w = torch.randn(3, 4, dtype=torch.double, requires_grad=True)
    out, _ = causal_conv1d(x, w, cu_seqlens=torch.tensor([0, 1, 1, 7]))
    expected = []
    for a, b in [(0, 1), (1, 7)]:
        seq = x[:, a:b]
        values = []
        for t in range(b - a):
            z = sum(
                seq[:, t - offset] * w[:, 3 - offset] for offset in range(min(t + 1, 4))
            )
            values.append(F.silu(z))
        expected.append(torch.stack(values, 1))
    torch.testing.assert_close(out, torch.cat(expected, 1))
    dx, dw = torch.autograd.grad(out.sum(), (x, w))
    assert dx.abs().sum() > 0 and dw.abs().sum() > 0
    assert torch.autograd.gradcheck(
        lambda a, b: causal_conv1d(a, b)[0], (x[:, :1].detach().requires_grad_(), w)
    )


def test_norm_keys_and_gradients():
    norm = RMSNormGated(4, dtype=torch.double, activation="sigmoid")
    assert list(norm.state_dict()) == ["weight"]
    x = torch.randn(2, 3, 4, dtype=torch.double, requires_grad=True)
    g = torch.randn_like(x, requires_grad=True)
    torch.testing.assert_close(
        norm(x, g), F.rms_norm(x, (4,), norm.weight, norm.eps) * g.sigmoid()
    )
    assert torch.autograd.gradcheck(norm, (x, g))
    assert all(
        t.abs().sum() > 0
        for t in torch.autograd.grad(norm(x, g).sum(), (x, g, norm.weight))
    )


@pytest.mark.parametrize("disable_recompute", [False, True])
def test_packed_fp32_first_gate_is_exactly_zero(disable_recompute):
    torch.manual_seed(11)
    q, k, v = [torch.randn(1, 19, 2, 8, requires_grad=True) for _ in range(3)]
    gate = -torch.rand_like(q, requires_grad=True)
    beta = torch.rand(1, 19, 2, requires_grad=True)
    values = (q, k, v, gate, beta)
    result = chunk_kda(
        *values,
        cu_seqlens=torch.tensor([0, 8, 19], dtype=torch.int32),
        disable_recompute=disable_recompute,
    )[0]
    expected = torch.cat(
        [recurrence(*(x[:, a:b] for x in values)) for a, b in ((0, 8), (8, 19))], dim=1
    )
    torch.testing.assert_close(result, expected, rtol=4e-5, atol=1e-5)
    gradients = torch.autograd.grad(result[:, 8:].square().sum(), values)
    reference = torch.autograd.grad(expected[:, 8:].square().sum(), values)
    for actual, target in zip(gradients, reference, strict=True):
        assert torch.isfinite(actual).all()
        assert actual[:, :8].count_nonzero() == 0
        torch.testing.assert_close(actual, target, rtol=2e-4, atol=6e-5)
    assert gradients[3][:, 8].count_nonzero() == 0


@pytest.mark.parametrize("length", [33, 65])
@pytest.mark.parametrize("disable_recompute", [False, True])
def test_later_blocks_preserve_state_gradients(length, disable_recompute):
    shape = (2, length, 2, 3)
    values = (
        torch.full(shape, 0.2, requires_grad=True),
        torch.full(shape, 0.2, requires_grad=True),
        torch.full((*shape[:-1], 5), 0.3, requires_grad=True),
        torch.full(shape, -0.1, requires_grad=True),
        torch.full(shape[:-1], 0.3, requires_grad=True),
    )
    actual = chunk_kda(*values, disable_recompute=disable_recompute)[0]
    expected = recurrence(*values)
    gradients = torch.autograd.grad(actual[:, -1:].square().sum(), values)
    reference = torch.autograd.grad(expected[:, -1:].square().sum(), values)
    torch.testing.assert_close(actual, expected, rtol=4e-5, atol=1e-5)
    for a, b in zip(gradients, reference, strict=True):
        torch.testing.assert_close(a, b, rtol=2e-4, atol=6e-5)
    assert gradients[3][:, 0].count_nonzero() == 0
    for start in range(32, length, 32):
        assert reference[3][:, start].abs().min() > 1e-6
        assert gradients[3][:, start].abs().min() > 1e-6
    assert gradients[2][:, :32].count_nonzero() > 0


@pytest.mark.parametrize("disable_recompute", [False, True])
@pytest.mark.parametrize("grad_input", [0, 1, 2, 3, 4])
def test_single_input_gradient_and_singleton(disable_recompute, grad_input):
    for length in (1, 33):
        values = tuple(
            x.detach().requires_grad_(i == grad_input)
            for i, x in enumerate(inputs(length))
        )
        actual = chunk_kda(*values, disable_recompute=disable_recompute)[0]
        expected = recurrence(*values)
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
        target = torch.autograd.grad(expected.sum(), values[grad_input])[0]
        derivative = (
            torch.autograd.grad(actual.sum(), values[grad_input], allow_unused=True)[0]
            if actual.requires_grad
            else None
        )
        if derivative is None:
            assert target.count_nonzero() == 0
        else:
            torch.testing.assert_close(derivative, target, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize(
    "bounds", [[0, 31, 64], [0, 32, 65], [0, 33, 98], [0, 0, 33, 33, 98]]
)
@pytest.mark.parametrize("disable_recompute", [False, True])
def test_document_starts_and_isolation_across_blocks(bounds, disable_recompute):
    values = inputs(bounds[-1])
    actual = chunk_kda(
        *values,
        cu_seqlens=torch.tensor(bounds, dtype=torch.int32),
        disable_recompute=disable_recompute,
    )[0]
    expected = torch.cat(
        [
            recurrence(*(x[:, a:b] for x in values))
            for a, b in zip(bounds, bounds[1:], strict=False)
            if a < b
        ],
        dim=1,
    )
    start = bounds[-2]
    gradients = torch.autograd.grad(actual[:, start:].square().sum(), values)
    reference = torch.autograd.grad(expected[:, start:].square().sum(), values)
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
    for a, b in zip(gradients, reference, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-8, atol=1e-10)
        assert a[:, :start].count_nonzero() == 0
    for start, end in zip(bounds, bounds[1:], strict=False):
        if start < end:
            assert gradients[3][:, start].count_nonzero() == 0


def test_explicit_scale_and_normalization():
    values = inputs(33, torch.float32)
    q, k, v, g, beta = values
    scale = 0.75

    def fla_l2norm(value):
        return value / torch.sqrt(value.square().sum(-1, keepdim=True) + 1e-6)

    expected = recurrence(fla_l2norm(q), fla_l2norm(k), v, g, beta) * (
        scale / q.shape[-1] ** -0.5
    )
    actual = chunk_kda(*values, scale=scale, use_qk_l2norm_in_kernel=True)[0]
    torch.testing.assert_close(actual, expected, rtol=4e-5, atol=1e-5)
    for a, b in zip(
        torch.autograd.grad(actual.sum(), values),
        torch.autograd.grad(expected.sum(), values),
        strict=True,
    ):
        torch.testing.assert_close(a, b, rtol=2e-4, atol=6e-5)
    with torch.no_grad():
        assert not chunk_kda(*values)[0].requires_grad
    empty = tuple(x[:, :0] for x in values)
    for bounds in (None, torch.tensor([0, 0, 0])):
        out, state = chunk_kda(*empty, cu_seqlens=bounds)
        assert out.shape == empty[2].shape and state is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("q_value", [0.0001, 0.0])
def test_small_norm_and_zero_gradient_oracle(dtype, q_value):
    # Two independent one-token documents. For each, the recurrence reduces
    # to out = dot(normalized_q, normalized_k) / sqrt(4).
    q = torch.full((1, 2, 1, 4), q_value, dtype=dtype, requires_grad=True)
    k = torch.full_like(q, 0.0001, requires_grad=True)
    v = torch.ones_like(q[..., :1])
    result, _ = chunk_kda(
        q,
        k,
        v,
        torch.zeros_like(q),
        v[..., 0],
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=torch.tensor([0, 1, 2]),
    )

    def reference(value):
        work = value.double()
        return (
            (work / (work.square().sum(-1, keepdim=True) + 1e-6).sqrt())
            .to(dtype)
            .double()
        )

    expected = (0.5 * (reference(q) * reference(k)).sum(-1, keepdim=True)).to(dtype)
    torch.testing.assert_close(result, expected)
    grads = torch.autograd.grad(result.sum(), (q, k))
    reference_grads = torch.autograd.grad(expected.sum(), (q, k))
    for grad, wanted in zip(grads, reference_grads, strict=True):
        torch.testing.assert_close(grad, wanted)
    assert torch.all(grads[0] > 0)
    if not q_value:
        assert not result.count_nonzero() and not grads[1].count_nonzero()


@pytest.mark.parametrize("kind", ["integer", "zero-width", "bias", "device"])
def test_invalid_convolution_operands(kind):
    x = torch.ones(1, 3, 2)
    w = torch.ones(2, 2)
    bias = torch.ones(2)
    if kind == "integer":
        x = x.int()
    elif kind == "zero-width":
        w = w[:, :0]
    elif kind == "bias":
        bias = bias.unsqueeze(0)
    else:
        bias = bias.to("meta")
    with pytest.raises(TypeError if kind == "integer" else ValueError):
        causal_conv1d(x, w, bias)
