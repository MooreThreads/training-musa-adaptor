"""Native extern baddbmm layout, arithmetic, gradients, out and graph replay."""

import argparse
from unittest.mock import Mock

import torch
import torch._inductor.kernel.bmm  # noqa: F401
from torch._inductor.select_algorithm import extern_kernels


def main():
    import training_musa_adaptor as adaptor

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dtype", choices=("all", "float32", "float16", "bfloat16"), default="all"
    )
    parser.add_argument("--native-parity", action="store_true")
    options = parser.parse_args()

    assert adaptor.is_applied("torch.inductor.baddbmm.musa-singleton-strides")
    fn = extern_kernels.baddbmm
    assert fn is not torch.baddbmm
    torch.backends.mudnn.allow_tf32 = False
    torch.manual_seed(193)
    count = 0
    dtypes = (
        (torch.float32, torch.float16, torch.bfloat16)
        if options.dtype == "all"
        else (getattr(torch, options.dtype),)
    )
    for dtype in dtypes:
        for kind in ("reported", "broadcast", "bias_vector", "offset"):
            storage = torch.randn(140, device="musa", dtype=dtype)
            stride = (0, 0, 1) if kind == "broadcast" else (16, 0, 1)
            left = storage.as_strided(
                (8, 1, 8), stride, 3 if kind == "offset" else 0
            ).requires_grad_()
            right = (
                torch.randn(8, 11, 8, device="musa", dtype=dtype)
                .transpose(1, 2)
                .requires_grad_()
            )
            shape = (11,) if kind == "bias_vector" else (8, 1, 11)
            bias = torch.randn(shape, device="musa", dtype=dtype, requires_grad=True)
            if options.native_parity:
                canonical = (
                    left.detach().clone(memory_format=torch.contiguous_format)
                    if kind == "broadcast"
                    else left.detach().as_strided(
                        left.shape, (16, 8, 1), left.storage_offset()
                    )
                )
                refs = [
                    bias.detach().clone().requires_grad_(),
                    canonical.requires_grad_(),
                    right.detach().clone().requires_grad_(),
                ]
            else:
                refs = [
                    x.detach().cpu().clone().requires_grad_()
                    for x in (bias, left, right)
                ]
            alpha, beta = (
                (0.35355339059327373, 1) if kind == "reported" else (0.5, -0.5)
            )
            actual = fn(bias, left, right, alpha=alpha, beta=beta)
            expected = torch.baddbmm(*refs, alpha=alpha, beta=beta)
            tolerance = {"rtol": 0, "atol": 0} if options.native_parity else {}
            torch.testing.assert_close(actual.cpu(), expected.cpu(), **tolerance)
            gradient = torch.randn(expected.shape, dtype=dtype, device="cpu")
            actual.backward(gradient.to("musa"))
            expected.backward(gradient.to(expected.device))
            for a, b in zip((bias, left, right), refs, strict=True):
                torch.testing.assert_close(a.grad.cpu(), b.grad.cpu(), **tolerance)
            target = torch.empty(100, device="musa", dtype=dtype).as_strided(
                (8, 1, 11), (11, 0, 1), 2
            )
            metadata = target.stride(), target.storage_offset(), target.data_ptr()
            with torch.no_grad():
                assert (
                    fn(bias, left, right, alpha=alpha, beta=beta, out=target) is target
                )
            assert metadata == (
                target.stride(),
                target.storage_offset(),
                target.data_ptr(),
            )
            torch.testing.assert_close(
                target.cpu(), expected.detach().cpu(), **tolerance
            )
            count += 1
    left = torch.randn(8, 8, device="musa").as_strided((8, 1, 8), (8, 0, 1))
    right = torch.randn(8, 8, 11, device="musa")
    bias = torch.full((8, 1, 11), float("nan"), device="musa")
    output = fn(bias, left, right, alpha=0.5, beta=0)
    torch.testing.assert_close(
        output.cpu(),
        torch.baddbmm(bias.cpu(), left.cpu(), right.cpu(), alpha=0.5, beta=0),
    )
    assert torch.isfinite(output).all()
    bias.zero_()
    from training_musa_adaptor.patches.torch.bmm import replace_baddbmm

    failure = RuntimeError("selected native baddbmm failed")
    provider = Mock(side_effect=failure)
    try:
        replace_baddbmm(provider)(bias, left, right)
    except RuntimeError as caught:
        assert caught is failure
    else:
        raise AssertionError("selected provider error was lost")
    assert provider.call_count == 1
    target = torch.empty_like(output)
    for _ in range(3):
        fn(bias, left, right, alpha=0.5, beta=1, out=target)
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        fn(bias, left, right, alpha=0.5, beta=1, out=target)
    left.add_(0.25)
    bias.add_(1)
    graph.replay()
    torch.testing.assert_close(
        target.cpu(),
        torch.baddbmm(bias.cpu(), left.cpu(), right.cpu(), alpha=0.5, beta=1),
    )
    print(
        f"PASS {count} {'native parity' if options.native_parity else 'CPU accuracy'} dtype/layout cases, gradients/out identity, FP32 beta=0 NaN and graph replay"
    )


if __name__ == "__main__":
    main()
