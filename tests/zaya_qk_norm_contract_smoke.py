"""Formal Zaya entry: derivatives, function transforms and device profiler."""
import math

import torch
from transformers import ZayaConfig
from transformers.models.zaya.modeling_zaya import ZayaQKNorm

import training_musa_adaptor as adaptor


def main():
    assert adaptor.is_applied("transformers.zaya.qk-norm.precise-musa.torch29")
    model = ZayaQKNorm(ZayaConfig(head_dim=16, num_key_value_heads=2)).to("musa")

    def actual(q, k, t):
        return torch.func.functional_call(model, {"temp": t}, (q, k))

    def reference(q, k, t):
        eps = torch.finfo(q.dtype).eps

        def norm(x):
            v = x.double()
            return v * 4 / v.square().sum(-1, keepdim=True).clamp_min(eps**2).sqrt()

        return (
            norm(q).to(q.dtype),
            (norm(k) * t.double()[None, None, :, None]).to(k.dtype),
        )

    torch.manual_seed(701)
    q = torch.randn(2, 2, 16, 3).permute(0, 3, 1, 2)
    k = torch.randn(2, 2, 16, 3).permute(0, 3, 1, 2)
    t = torch.tensor([0.5, 1.5])
    q[0, 0].zero_()
    k[0, 0].zero_()
    q[0, 1].mul_(1e-05)
    k[0, 1].zero_()
    k[0, 1, 0, 0] = torch.finfo(q.dtype).eps
    k[0, 1, 1, 0] = torch.finfo(q.dtype).eps / 2
    cpu = tuple(x.requires_grad_() for x in (q, k, t))
    gpu = tuple(x.detach().to("musa").requires_grad_() for x in cpu)
    y = actual(*gpu)
    yr = reference(*cpu)
    for a, b in zip(y, yr, strict=True):
        torch.testing.assert_close(a.cpu(), b)
    print("strides", [x.stride() for x in y], [x.stride() for x in yr], flush=True)
    g = tuple(torch.randn_like(v) for v in yr)
    for order in (1, 2, 3):
        yg = torch.autograd.grad(
            y, gpu, tuple(v.to("musa") for v in g), create_graph=True
        )
        rg = torch.autograd.grad(yr, cpu, g, create_graph=True)
        for a, b in zip(yg, rg, strict=True):
            assert torch.isfinite(a).all() and torch.isfinite(b).all()
            torch.testing.assert_close(a.cpu(), b)
        print("PASS derivative order", order, flush=True)
        (y, yr) = (yg, rg)
        g = tuple(torch.randn_like(v) for v in rg)
    primals = tuple(x.detach() for x in gpu)
    pr = tuple(x.detach() for x in cpu)
    tangents = tuple(torch.randn_like(x) for x in pr)
    (_, ja) = torch.func.jvp(actual, primals, tuple(v.to("musa") for v in tangents))
    (_, jr) = torch.func.jvp(reference, pr, tangents)
    for a, b in zip(ja, jr, strict=True):
        torch.testing.assert_close(a.cpu(), b)
    print("PASS forward AD", flush=True)
    qb = torch.stack((pr[0], pr[0] + 0.125))
    kb = torch.stack((pr[1], pr[1] - 0.125))
    a = torch.func.vmap(actual, in_dims=(0, 0, None))(
        qb.to("musa"), kb.to("musa"), pr[2].to("musa")
    )
    b = tuple(
        torch.stack(v)
        for v in zip(
            *(reference(qi, ki, pr[2]) for (qi, ki) in zip(qb, kb, strict=True)),
            strict=True,
        )
    )
    for x, y in zip(a, b, strict=True):
        torch.testing.assert_close(x.cpu(), y)
    print("PASS vmap", flush=True)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True
    ) as prof:
        out = actual(*gpu)
        first = torch.autograd.grad(
            out, gpu, tuple(torch.ones_like(x) for x in out), create_graph=True
        )
        torch.autograd.grad(first, gpu, tuple(torch.ones_like(x) for x in first))
    metadata = []
    host_copies = []

    def collect(x, name):
        if isinstance(x, (list, tuple)):
            for value in x:
                collect(value, name)
        elif hasattr(x, "device") and hasattr(x, "sizes"):
            metadata.append(
                {"op": name, "device": str(x.device), "sizes": list(x.sizes)}
            )

    def walk(event):
        inputs = getattr(event.extra_fields, "inputs", ())
        collect(inputs, event.name)
        if (
            event.name == "aten::copy_"
            and len(inputs) >= 2
            and all(hasattr(x, "device") for x in inputs[:2])
            and str(inputs[0].device).startswith("cpu")
            and str(inputs[1].device).startswith("musa")
        ):
            host_copies.append(list(inputs[0].sizes))
        for child in event.children:
            walk(child)

    for root in prof.profiler.kineto_results.experimental_event_tree():
        walk(root)
    assert metadata
    bad = [
        x
        for x in metadata
        if x["device"].startswith("cpu") and math.prod(x["sizes"]) > 1
    ]
    assert not bad, bad
    assert not host_copies, host_copies
    print(
        "PASS profiler tensor metadata: no CPU activation/gradient operations",
        len(metadata),
        flush=True,
    )
    (q, k, t) = tuple(x.detach().requires_grad_() for x in gpu)
    y = actual(q, k, t)
    g = torch.autograd.grad(y[0].sum(), (q, k, t), allow_unused=True)
    assert g[0] is not None and g[1] is None and (g[2] is None)
    assert not actual(q.detach(), k, t)[0].requires_grad
    print("PASS independent query/key gradient edges and frozen query")


if __name__ == "__main__":
    main()
