"""P08 independent CPU linear reference and original module-hook contracts."""

import sys
from types import SimpleNamespace

import torch
import torch_musa  # noqa: F401

from training_musa_adaptor.patches.transformers.pooling_query import (
    replace_timm_pool_query,
    replace_videoprism_pool_query,
)


def main():
    linear_class = torch.nn.Linear
    native_linear = torch.nn.functional.linear
    if "--zero-linear" in sys.argv:
        from deepspeed.runtime.zero.linear import zero3_linear_wrap

        class ZeroLinear(torch.nn.Linear):
            def forward(self, input):
                return zero3_linear_wrap(input, self.weight, self.bias)

        linear_class = ZeroLinear
        native_linear = zero3_linear_wrap
    torch.manual_seed(41)
    cases = 0
    discrepancies = []

    def check_cpu(actual, expected, case, field):
        try:
            torch.testing.assert_close(actual.cpu(), expected)
        except AssertionError as error:
            discrepancies.append((case, field, str(error)))

    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for batch, length, strided in (
            (1, 1, False),
            (4, 1, False),
            (4, 3, False),
            (4, 1, True),
        ):
            for bias in (False, True):
                for factory in (replace_timm_pool_query, replace_videoprism_pool_query):
                    query = torch.randn(1, length, 16, dtype=dtype, requires_grad=True)
                    weight = torch.randn(8, 16, dtype=dtype, requires_grad=True)
                    offset = (
                        torch.randn(8, dtype=dtype, requires_grad=True)
                        if bias
                        else None
                    )
                    device_query = query.detach().to("musa")
                    if strided:
                        backing = torch.empty(1, length, 32, device="musa", dtype=dtype)
                        backing[..., ::2].copy_(device_query)
                        device_query = backing[..., ::2]
                    model = SimpleNamespace()
                    model.latent = model.pooling_attention_query = torch.nn.Parameter(
                        device_query
                    )
                    model.q = linear_class(16, 8, bias=bias, device="musa", dtype=dtype)
                    with torch.no_grad():
                        model.q.weight.copy_(weight)
                        if bias:
                            model.q.bias.copy_(offset)
                    seen = []
                    model.q.register_forward_pre_hook(
                        lambda m, a, seen=seen: seen.append(a[0].stride())
                    )

                    def original(self, x, mask=None, **kwargs):
                        return self.q(self.latent.expand(x.shape[0], -1, -1))

                    x = torch.empty(batch, 2, 16, device="musa", dtype=dtype)
                    actual = factory(original)(model, x)
                    # Independent same-dtype CPU linear retains intermediate
                    # rounding before expand-backward accumulation.
                    cpu_input = query.expand(batch, -1, -1)
                    if batch > 1 and length == 1:
                        cpu_input = cpu_input.contiguous()
                    if "--zero-linear" in sys.argv:
                        # DS uses unfused matmul then bias for rank-three inputs.
                        expected = cpu_input @ weight.T
                        if offset is not None:
                            expected = expected + offset
                    else:
                        expected = torch.nn.functional.linear(cpu_input, weight, offset)
                    case = (str(dtype), batch, length, strided, bias, factory.__name__)
                    check_cpu(actual, expected, case, "output")
                    # Native device control isolates the layout transformation
                    # from unrelated CPU/vendor arithmetic differences.
                    native_query = model.latent.detach().clone().requires_grad_()
                    native_weight = model.q.weight.detach().clone().requires_grad_()
                    native_bias = (
                        model.q.bias.detach().clone().requires_grad_() if bias else None
                    )
                    native_input = native_query.expand(batch, -1, -1)
                    if batch > 1 and length == 1:
                        native_input = native_input.contiguous()
                    native = native_linear(
                        native_input,
                        native_weight,
                        native_bias,
                    )
                    torch.testing.assert_close(actual, native, rtol=0, atol=0)
                    grad = torch.randn(actual.shape, dtype=dtype) / 8
                    actual.backward(grad.to("musa"))
                    expected.backward(grad)
                    native.backward(grad.to("musa"))
                    for a, b in (
                        (model.latent.grad, query.grad),
                        (model.q.weight.grad, weight.grad),
                    ):
                        check_cpu(a, b, case, "gradient")
                    if bias:
                        check_cpu(model.q.bias.grad, offset.grad, case, "bias gradient")
                        torch.testing.assert_close(
                            model.q.bias.grad, native_bias.grad, rtol=0, atol=0
                        )
                    torch.testing.assert_close(
                        model.latent.grad, native_query.grad, rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        model.q.weight.grad, native_weight.grad, rtol=0, atol=0
                    )
                    assert len(seen) == 1
                    if batch > 1 and length == 1:
                        assert seen[0][0] != 0
                    cases += 1
    print(f"{cases} native-control forward/backward/hook cases passed", flush=True)
    for case, field, error in discrepancies:
        print(case, field, error, flush=True)
    assert not discrepancies, f"{len(discrepancies)} CPU comparison failures remain"


if __name__ == "__main__":
    main()
