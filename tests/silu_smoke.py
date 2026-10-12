"""Real MUSA SiLU precision, native autograd, ownership and graph acceptance."""

import argparse
import json

import torch
from torch.nn import functional as F

import training_musa_adaptor as adaptor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    args = parser.parse_args()
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    rtol = 0.016 if args.dtype == "bf16" else 0.001
    mismatches = 1 if args.dtype == "bf16" else 2
    adaptor.install()
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise SystemExit(77)
    values = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(dtype)
    values = values[torch.isfinite(values)]
    device_values = values.to("musa")
    expected = F.silu(values)
    actual = F.silu(device_values).cpu()
    # Use fixed dtype tolerances and retain the measured rounding-tie mismatches.
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=1e-5)
    independent = (values.double() / (1 + (-values.double()).exp())).to(values.dtype)
    torch.testing.assert_close(actual, independent, rtol=rtol, atol=1e-5)
    assert int((actual != expected).sum()) == mismatches
    assert torch.equal(
        torch.signbit(actual[actual == 0]), torch.signbit(expected[actual == 0])
    )

    # Independent double precision reference, varied upstream gradients and
    # second derivatives. Avoid overflow in the independent exp expression.
    cpu_x = torch.linspace(-10, 10, 1025).to(dtype)
    cpu_dy = torch.linspace(-1, 1, 1025).to(dtype)
    double_x = cpu_x.double().requires_grad_()
    double_y = double_x / (1 + (-double_x).exp())
    double_g = torch.autograd.grad(
        double_y, double_x, cpu_dy.double(), create_graph=True
    )[0]
    double_gg = torch.autograd.grad(double_g.sum(), double_x)[0]
    device_x = cpu_x.to("musa").requires_grad_()
    g = torch.autograd.grad(
        F.silu(device_x), device_x, cpu_dy.to("musa"), create_graph=True
    )[0]
    gg = torch.autograd.grad(g.float().sum(), device_x)[0]
    torch.testing.assert_close(g.cpu(), double_g.to(cpu_x.dtype), rtol=rtol, atol=1e-5)
    torch.testing.assert_close(
        gg.cpu(), double_gg.to(cpu_x.dtype), rtol=rtol, atol=1e-5
    )

    specials = torch.tensor(
        [float("nan"), float("inf"), -float("inf"), 0.0, -0.0], dtype=dtype
    )
    torch.testing.assert_close(
        F.silu(specials.to("musa")).cpu(), F.silu(specials), equal_nan=True
    )
    layouts = [
        torch.randn(3, 4).to(dtype).t(),
        torch.randn(4, 8).to(dtype)[:, ::2],
        torch.randn(2, 3, 4, 5).to(dtype).to(memory_format=torch.channels_last),
        torch.empty(0, dtype=dtype),
    ]
    for value in layouts:
        inp = value.to("musa")
        before, version = inp.clone(), inp._version
        rng = torch.musa.get_rng_state()
        with torch.autocast("musa", dtype=dtype):
            out = F.silu(inp)
        torch.testing.assert_close(out.cpu(), F.silu(value), rtol=rtol, atol=1e-5)
        assert out.dtype == inp.dtype and out.device == inp.device
        assert out.stride() == F.silu(value).stride()
        assert inp._version == version and torch.equal(inp, before)
        assert torch.equal(rng, torch.musa.get_rng_state())
        if inp.numel():
            assert out.data_ptr() != inp.data_ptr()
    inplace_input = torch.tensor([-1.0, 2.0], device="musa", dtype=dtype)
    assert F.silu(inplace_input, inplace=True) is inplace_input

    from training_musa_adaptor.patches.torch.silu import replace_fp16_silu, replace_silu

    factory = replace_silu if args.dtype == "bf16" else replace_fp16_silu

    failure = RuntimeError("provider execution failure")
    calls = []

    def failing(input, inplace=False):
        calls.append((input.dtype, inplace))
        raise failure

    try:
        factory(failing)(device_values)
    except RuntimeError as error:
        assert error is failure
    else:
        raise AssertionError("provider exception was swallowed")
    assert calls == [(torch.float32, False)]

    static = torch.randn(128, device="musa", dtype=dtype)
    stream = torch.musa.Stream()
    stream.wait_stream(torch.musa.current_stream())
    with torch.musa.stream(stream):
        for _ in range(3):
            F.silu(static)
    torch.musa.current_stream().wait_stream(stream)
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        captured = F.silu(static)
    static.copy_(torch.linspace(-4, 4, 128, device="musa").to(dtype))
    graph.replay()
    torch.testing.assert_close(captured, F.silu(static), rtol=0, atol=0)
    state = {r["id"]: r["status"] for r in adaptor.report()["patches"]}
    assert state[f"torch.ops.silu.{args.dtype}-fp32-intermediates"] == "applied"
    print(
        json.dumps(
            {
                "finite_inputs": values.numel(),
                "cpu_mismatches": mismatches,
                "dtype": args.dtype,
                "first_second_gradients": True,
                "layouts": len(layouts),
                "graph_exact": True,
            }
        )
    )


if __name__ == "__main__":
    main()
