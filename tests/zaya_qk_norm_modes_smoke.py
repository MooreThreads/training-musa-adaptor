"""Actual Zaya patch under fullgraph training and explicit graph replay."""

import torch
from torch._dynamo.utils import counters
from transformers import ZayaConfig
from transformers.models.zaya.modeling_zaya import ZayaQKNorm

import training_musa_adaptor as adaptor


def Norm(dtype):
    assert adaptor.is_applied("transformers.zaya.qk-norm.precise-musa.torch29")
    model = ZayaQKNorm(ZayaConfig(head_dim=16, num_key_value_heads=2)).to(
        device="musa", dtype=dtype
    )
    with torch.no_grad():
        model.temp.copy_(torch.tensor([0.5, 1.5], device="musa", dtype=dtype))
    return model


def reference(q, k, t, dtype):
    eps = torch.finfo(dtype).eps

    def norm(x):
        return x * 4 / x.square().sum(-1, keepdim=True).clamp_min(eps**2).sqrt()

    return norm(q).to(dtype), (norm(k) * t[None, None, :, None]).to(dtype)


def main():
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        torch.manual_seed(143)
        module = Norm(dtype)
        fn = torch.compile(module, fullgraph=True)
        counters.clear()
        q = (
            torch.randn(2, 2, 16, 3, device="musa", dtype=dtype)
            .permute(0, 3, 1, 2)
            .requires_grad_()
        )
        k = torch.randn_like(q, requires_grad=True)
        with torch.no_grad():
            q[0, 0].zero_()
            k[0, 1].mul_(1e-5)
        qr, kr, tr = [
            x.detach().cpu().double().requires_grad_() for x in (q, k, module.temp)
        ]
        expected = reference(qr, kr, tr, dtype)
        out = fn(q, k)
        g = tuple(torch.ones_like(x) / 16 for x in out)
        actual_grad = torch.autograd.grad(out, (q, k, module.temp), g)
        expected_grad = torch.autograd.grad(
            expected, (qr, kr, tr), tuple(x.cpu() for x in g)
        )
        for a, b in zip(out, expected, strict=True):
            torch.testing.assert_close(a.cpu(), b)
        for a, b in zip(actual_grad, expected_grad, strict=True):
            torch.testing.assert_close(a.cpu(), b.to(dtype))
        assert counters["stats"]["unique_graphs"] > 0
        print("PASS fullgraph forward/backward", dtype, flush=True)
        torch.compiler.reset()

    module = Norm(torch.float32)
    q = torch.ones(2, 3, 2, 16, device="musa", requires_grad=True)
    k = torch.ones_like(q, requires_grad=True)

    def step():
        out = module(q, k)
        return out, torch.autograd.grad(
            out, (q, k, module.temp), tuple(torch.ones_like(x) / 16 for x in out)
        )

    stream = torch.musa.Stream()
    stream.wait_stream(torch.musa.current_stream())
    with torch.musa.stream(stream):
        for _ in range(3):
            step()
    torch.musa.current_stream().wait_stream(stream)
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        out, grads = step()
    for value in (1.0, 2.0):
        with torch.no_grad():
            pattern = (
                torch.arange(16, device="musa", dtype=torch.float32).view(1, 1, 1, 16)
                / 16
            )
            q.copy_(pattern + value)
            k.copy_(pattern.flip(-1) + value * 0.5)
        graph.replay()
        torch.musa.synchronize()
        qr, kr, tr = [
            x.detach().cpu().double().requires_grad_() for x in (q, k, module.temp)
        ]
        expected = reference(qr, kr, tr, torch.float32)
        eg = torch.autograd.grad(
            expected, (qr, kr, tr), tuple(torch.ones_like(x) / 16 for x in expected)
        )
        for a, b in zip(out, expected, strict=True):
            torch.testing.assert_close(a.cpu(), b)
        for a, b in zip(grads, eg, strict=True):
            torch.testing.assert_close(a.cpu(), b.float())
    print(
        "PASS eager capture/replay forward and gradients with changed inputs",
        flush=True,
    )


if __name__ == "__main__":
    main()
