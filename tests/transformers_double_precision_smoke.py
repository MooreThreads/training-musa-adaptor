"""Isolated MUSA acceptance: exact double fallback and original model contracts."""

import inspect
import json
import math
import time
from importlib.metadata import version
from types import SimpleNamespace

import torch
import torch_musa  # noqa: F401

from training_musa_adaptor.patches.transformers import model_initialization as patch
from training_musa_adaptor.patches.transformers import model_shapes


def check_residual_training(original_forward, original_backward, device):
    class ResidualFixedPointMul(torch.autograd.Function):
        forward = staticmethod(patch.replace_fixed_point_double_round(original_forward))
        backward = staticmethod(
            patch.replace_fixed_point_residual_backward(original_backward)
        )

    for broadcast in (False, True):
        values = (
            torch.arange(12, dtype=torch.float32, device="cpu").reshape(2, 3, 2) / 8
        )
        residual_values = (
            torch.ones((1, 1, 2) if broadcast else (2, 3, 2), device="cpu") / 4
        )
        x = torch.nn.Parameter(values.to(device))
        residual = torch.nn.Parameter(residual_values.to(device))
        scales = [
            torch.tensor([0.125, 0.25], device=device, requires_grad=True)
            for _ in range(3)
        ]
        optimizer = torch.optim.SGD([x, residual], lr=0.125)
        output = ResidualFixedPointMul.apply(
            x, scales[0], 8, scales[1], residual, scales[2]
        )
        reference = original_forward(
            SimpleNamespace(),
            values,
            scales[0].detach().cpu(),
            8,
            scales[1].detach().cpu(),
            residual_values,
            scales[2].detach().cpu(),
        )
        torch.testing.assert_close(output.cpu(), reference, rtol=0, atol=0)
        incoming = (
            torch.arange(12, dtype=torch.float32, device="cpu").reshape(2, 3, 2) / 16
        )
        loss = (output * incoming.to(device)).sum()
        loss.backward(retain_graph=True)
        loss.backward()
        expected_x_grad = 2 * incoming / scales[1].detach().cpu()
        expected_residual_grad = (
            expected_x_grad.sum((0, 1), keepdim=True) if broadcast else expected_x_grad
        )
        torch.testing.assert_close(x.grad.cpu(), expected_x_grad, rtol=0, atol=0)
        torch.testing.assert_close(
            residual.grad.cpu(), expected_residual_grad, rtol=0, atol=0
        )
        assert all(scale.grad is None for scale in scales)
        optimizer.step()
        torch.testing.assert_close(
            x.detach().cpu(), values - 0.125 * expected_x_grad, rtol=0, atol=0
        )
        torch.testing.assert_close(
            residual.detach().cpu(),
            residual_values - 0.125 * expected_residual_grad,
            rtol=0,
            atol=0,
        )


def check_zaya_norm(device):
    from transformers import ZayaConfig
    from transformers.models.zaya.modeling_zaya import ZayaQKNorm

    original = inspect.unwrap(ZayaQKNorm.forward)
    wrapped = model_shapes.replace_zaya_qk_norm(original)
    torch.manual_seed(173)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        # Real CCA strides: (224, 1, 112, 7), with zero and clamped tiny rows.
        query = torch.randn(13, 2, 16, 7, device="cpu", dtype=dtype).permute(0, 3, 1, 2)
        key = torch.randn_like(query)
        for value in (query, key):
            value[0, 0] = 0
            value[0, 1] = torch.finfo(dtype).eps / 16
        results = []
        for target, fn in (("cpu", original), (device, wrapped)):
            q = query.to(target).detach().requires_grad_()
            k = key.to(target).detach().requires_grad_()
            module = ZayaQKNorm(ZayaConfig(head_dim=16, num_key_value_heads=2)).to(
                device=target, dtype=dtype
            )
            with torch.no_grad():
                module.temp.copy_(torch.tensor([0.5, 1.5], device=target, dtype=dtype))
            output = fn(module, q, k)
            assert q.stride() == query.stride() and k.stride() == key.stride()
            assert (
                output[0].stride() == query.stride()
                and output[1].stride() == key.stride()
            )
            # Scale incoming gradients to avoid half overflow at epsilon clamp.
            incoming = torch.full_like(q, 1 / 32)
            torch.autograd.backward(output, (incoming, incoming))
            results.append(
                [
                    *(x.detach().cpu() for x in output),
                    q.grad.cpu(),
                    k.grad.cpu(),
                    module.temp.grad.cpu(),
                ]
            )
        for actual, expected in zip(results[1], results[0], strict=True):
            torch.testing.assert_close(actual, expected)


def main():
    if not torch.musa.is_available():
        raise SystemExit(77)
    from transformers.models.ibert.quant_modules import FixedPointMul
    from transformers.models.oneformer.modeling_oneformer import OneFormerLoss

    double = torch.float64
    cpu = torch.device("cpu")
    device = torch.device("musa:0")
    # Values straddling half ties are lost by double -> float -> double.
    ties = torch.tensor([-2.5, -0.5, 0.5, 2.5], dtype=double, device=cpu)
    values = torch.cat(
        [
            torch.nextafter(ties, torch.full_like(ties, -math.inf)),
            ties,
            torch.nextafter(ties, torch.full_like(ties, math.inf)),
            torch.tensor(
                [2**24 + 1, -(2**24 + 1), -0.0, math.inf, -math.inf, math.nan],
                dtype=double,
                device=cpu,
            ),
        ]
    )

    def round_forward(
        ctx,
        pre_act,
        pre_act_scaling_factor,
        bit_num,
        z_scaling_factor,
        identity=None,
        identity_scaling_factor=None,
    ):
        return torch.round(pre_act, decimals=ctx.decimals)

    scoped_round = patch.replace_fixed_point_double_round(round_forward)

    def round_wrapper(input, decimals=0):
        return scoped_round(SimpleNamespace(decimals=decimals), input, 1.0, 8, 1.0)

    for decimals in (0, 1):
        result = round_wrapper(input=values.to(device), decimals=decimals)
        expected = torch.round(values, decimals=decimals)
        assert result.device == device and result.dtype == double
        torch.testing.assert_close(
            result.cpu(), expected, rtol=0, atol=0, equal_nan=True
        )
        assert torch.equal(torch.signbit(result.cpu()), torch.signbit(expected))
    # Native unsupported operation still fails outside the wrapper.
    try:
        torch.round(values.to(device))
    except RuntimeError:
        pass
    else:
        raise AssertionError(
            "Native double round now works: review workaround retirement"
        )

    # Unwrap any process entrypoint patch to obtain the independent CPU reference.
    original = inspect.unwrap(FixedPointMul.forward)
    fixed_forward = patch.replace_fixed_point_double_round(original)
    pre = torch.tensor([[[-2.7, 1.7], [4.1, -5.5]]], device=cpu)
    scale = torch.tensor([0.125, 0.25], device=cpu)
    output_scale = torch.tensor([0.0625, 0.125], device=cpu)
    identity = torch.tensor([[[0.5, -0.75], [0.125, 0.25]]], device=cpu)
    for residual in (None, identity):
        context, reference_context = SimpleNamespace(), SimpleNamespace()
        expected = original(
            reference_context, pre, scale, 8, output_scale, residual, scale
        )
        actual = fixed_forward(
            context,
            pre.to(device),
            scale.to(device),
            8,
            output_scale.to(device),
            None if residual is None else residual.to(device),
            scale.to(device),
        )
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        grad = torch.ones_like(expected)
        expected_grads = FixedPointMul.backward(reference_context, grad)
        actual_grads = FixedPointMul.backward(context, grad.to(device))
        for a, b in zip(actual_grads, expected_grads, strict=True):
            if b is None:
                assert a is None
            else:
                torch.testing.assert_close(a.cpu(), b, rtol=0, atol=0)
        assert context.z_scaling_factor.device == device

    check_residual_training(original, inspect.unwrap(FixedPointMul.backward), device)

    # Actual custom Function backward, keeping the upstream STE implementation.
    class LocalFixedPointMul(torch.autograd.Function):
        forward = staticmethod(fixed_forward)
        backward = staticmethod(FixedPointMul.backward)

    activation = pre.to(device).requires_grad_()
    LocalFixedPointMul.apply(
        activation, scale.to(device), 8, output_scale.to(device)
    ).sum().backward()
    torch.testing.assert_close(
        activation.grad.cpu(), torch.ones_like(pre) / output_scale, rtol=0, atol=0
    )

    def exp_forward(self, contrastive_queries_logits, text_queries):
        return contrastive_queries_logits.exp().clamp(max=100)

    scoped_exp = patch.replace_double_exp_scope(exp_forward)

    def exp_wrapper(value):
        return scoped_exp(None, value, None)

    for number in (
        -20.125,
        0.2500000001,
        math.log(100) - 1e-10,
        math.log(100),
        math.log(100) + 1e-10,
        10.0,
    ):
        reference = torch.tensor(number, dtype=double, device=cpu, requires_grad=True)
        param = torch.nn.Parameter(reference.detach().to(device))
        expected = reference.exp().clamp(max=100)
        actual = exp_wrapper(param)
        expected.backward()
        actual.backward()
        assert actual.device == device and actual.dtype == double
        assert param.is_leaf and param.dtype == double and param.device == device
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(param.grad.cpu(), reference.grad, rtol=0, atol=0)

    # Compare full float32 loss with TF32 disabled in this isolated reference test.
    # The production patch does not alter the user's precision settings.
    torch.backends.mudnn.allow_tf32 = False
    loss_original = inspect.unwrap(OneFormerLoss.loss_contrastive)
    loss_wrapper = patch.replace_contrastive_cross_entropy_scope(
        patch.replace_double_exp_scope(loss_original)
    )
    torch.manual_seed(17)
    queries = torch.randn(3, 2, 4, device=cpu)
    texts = torch.randn(3, 2, 4, device=cpu)
    results = []
    for target, fn in ((cpu, loss_original), (device, loss_wrapper)):
        scale_param = torch.nn.Parameter(
            torch.tensor(0.2500000001, dtype=double, device=target)
        )
        image, text = (x.to(target).detach().requires_grad_() for x in (queries, texts))
        loss = fn(SimpleNamespace(logit_scale=scale_param), image, text)[
            "loss_contrastive"
        ]
        loss.backward()
        results.append(
            [
                loss.detach().cpu(),
                image.grad.cpu(),
                text.grad.cpu(),
                scale_param.grad.cpu(),
            ]
        )
    for actual, expected in zip(results[1], results[0], strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    check_zaya_norm(device)

    # Host transfer must fail explicitly before capture, without poisoning modes.
    native_capture = torch.musa.is_current_stream_capturing
    torch.musa.is_current_stream_capturing = lambda: True
    try:
        for fn, value in (
            (round_wrapper, values.to(device)),
            (exp_wrapper, torch.tensor(0.25, device=device, dtype=double)),
        ):
            try:
                fn(value)
            except RuntimeError as error:
                assert "outside graph capture" in str(error)
            else:
                raise AssertionError("CPU fallback was permitted during capture")
    finally:
        torch.musa.is_current_stream_capturing = native_capture
    round_wrapper(values.to(device))

    # End-to-end synchronous timing includes both transfers; no speedup claim.
    timings = {}
    for name, fn, value in (
        (
            "round_4096_double",
            round_wrapper,
            torch.zeros(4096, dtype=double, device=device),
        ),
        (
            "scalar_exp_clamp_double",
            exp_wrapper,
            torch.tensor(0.25, dtype=double, device=device),
        ),
    ):
        for _ in range(10):
            fn(value)
        torch.musa.synchronize()
        start = time.perf_counter()
        for _ in range(100):
            fn(value)
        torch.musa.synchronize()
        timings[name] = (time.perf_counter() - start) * 1e6 / 100
    print(
        json.dumps(
            {
                "status": "passed",
                "torch": torch.__version__,
                "torch_musa": version("torch_musa"),
                "transformers": version("transformers"),
                "device": torch.musa.get_device_name(0),
                "mean_microseconds_100_iterations": timings,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
