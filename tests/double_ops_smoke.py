"""Strict FP64 value/gradient references for the CPU bridge."""

from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401

if not torch.musa.is_available():
    raise SystemExit(77)


def close(actual, expected):
    torch.testing.assert_close(
        actual.cpu(),
        torch.as_tensor(expected, dtype=torch.float64),
        atol=1e-13,
        rtol=1e-13,
    )


def softmax():
    data = np.array(
        [[1000.0, 1000.0 + 1e-8, -1000.0], [1.23456789012, -1.23456789, 0.1]]
    ).T
    exponential = np.exp(data - data.max(axis=0, keepdims=True))
    expected = exponential / exponential.sum(axis=0, keepdims=True)
    gradient = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    wanted_grad = expected * (
        gradient - (gradient * expected).sum(axis=0, keepdims=True)
    )
    for api in (
        lambda x: torch.softmax(x, 0),
        lambda x: x.softmax(0),
        lambda x: F.softmax(x, dim=0),
    ):
        value = (
            torch.from_numpy(data.copy())
            .to("musa")
            .T.contiguous()
            .T.detach()
            .requires_grad_()
        )
        before = torch.musa.get_rng_state()
        actual = api(value)
        assert actual.device == value.device and actual.dtype == torch.float64
        assert torch.equal(before, torch.musa.get_rng_state())
        close(actual, expected)
        actual.backward(torch.from_numpy(gradient).to("musa"))
        close(value.grad, wanted_grad)
    source = torch.tensor([[1.0, 2.0]], device="musa", requires_grad=True)
    result = torch.softmax(source, dim=1, dtype=torch.float64)
    assert result.dtype == torch.float64
    close(result, [[1 / (1 + np.e), np.e / (1 + np.e)]])
    out = torch.empty(0, device="musa", dtype=torch.float64)
    assert torch.softmax(value.detach(), 0, out=out) is out
    close(out, expected)
    # Preserve native CPU nonfinite semantics, including NaN rows.
    special = torch.tensor(
        [[float("-inf"), float("-inf")], [float("nan"), 1.0]], dtype=torch.float64
    )
    torch.testing.assert_close(
        F.softmax(special.to("musa"), -1).cpu(), F.softmax(special, -1), equal_nan=True
    )
    print(
        "SOFTMAX: strict double values/gradients, APIs, dtype, out, nonfinite and RNG passed",
        flush=True,
    )


def mean_and_where():
    x_cpu = np.array([[0.123456789123, 2.0], [3.0, 4.0], [5.0, 6.0]])
    x = torch.from_numpy(x_cpu).to("musa").requires_grad_()
    result = x.mean(dim=0, keepdim=True)
    close(result, x_cpu.mean(axis=0, keepdims=True))
    result.backward(torch.ones_like(result))
    close(x.grad, np.ones_like(x_cpu) / 3)
    integers = torch.tensor([[1, 0, 1], [0, 1, 0]], dtype=torch.int64, device="musa")
    close(integers.mean(dim=(0, 1), dtype=torch.float64), np.array(0.5))
    out = torch.empty(0, device="musa", dtype=torch.float64)
    assert torch.mean(x.detach(), dim=0, keepdim=True, out=out) is out
    close(out, x_cpu.mean(axis=0, keepdims=True))
    mask_cpu = np.array([[True], [False], [True]])
    mask = torch.from_numpy(mask_cpu).to("musa")
    y_cpu = np.array([[0.125000000001, -0.333333333333]])
    for method in (False, True):
        x = torch.from_numpy(x_cpu).to("musa").requires_grad_()
        y = torch.from_numpy(y_cpu).to("musa").requires_grad_()
        actual = x.where(mask, y) if method else torch.where(mask, input=x, other=y)
        close(actual, np.where(mask_cpu, x_cpu, y_cpu))
        actual.backward(torch.ones_like(actual))
        close(x.grad, np.broadcast_to(mask_cpu, x_cpu.shape).astype(float))
        close(y.grad, np.array([[1.0, 1.0]]))
    assert (
        torch.where(mask, x.detach(), y.detach(), out=torch.empty_like(x)).dtype
        == torch.float64
    )
    close(
        torch.where(mask, x.detach(), 0.125000000001),
        np.where(mask_cpu, x_cpu, 0.125000000001),
    )
    print(
        "MEAN/WHERE: strict values/gradients, integer dtype promotion, broadcasting, scalar/out passed",
        flush=True,
    )


def rejection():
    value = torch.ones(2, 3, device="musa", dtype=torch.float64)
    before = torch.musa.get_rng_state()
    with (
        patch.object(torch.musa, "is_current_stream_capturing", return_value=True),
        patch.object(
            torch.Tensor,
            "cpu",
            side_effect=AssertionError("copied before capture rejection"),
        ),
    ):
        for call in (
            lambda: value.softmax(1),
            lambda: value.mean(),
            lambda: torch.where(value > 0, value, 0.0),
        ):
            try:
                call()
            except RuntimeError as exc:
                assert "eager" in str(exc)
            else:
                raise AssertionError("capture was accepted")
    assert torch.equal(before, torch.musa.get_rng_state())
    print("CAPTURE: rejection before copies/RNG passed", flush=True)


if __name__ == "__main__":
    softmax()
    mean_and_where()
    rejection()
