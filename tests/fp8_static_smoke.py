"""Static v4 FP8 saturation, scaling order and autograd boundary acceptance."""

import inspect
import json

import torch

import training_musa_adaptor as adaptor


def reference(a, w, scales, activation, block, bias):
    bn, bk = block
    scalar = activation.float().reshape(())
    q = (a.reshape(-1, a.shape[-1]).float() / scalar).clamp(-448, 448)
    q = q.to(torch.float8_e4m3fn).float().double()
    result = torch.zeros(q.shape[0], w.shape[0], dtype=torch.float64)
    for k in range(0, w.shape[1], bk):
        for n in range(w.shape[0]):
            result[:, n] += (
                q[:, k : k + bk] * w[n, k : k + bk].float().double()[None]
            ).sum(-1) * scales[n // bn, k // bk].double()
    result = (result * scalar.double()).reshape(*a.shape[:-1], w.shape[0]).to(a.dtype)
    result.add_(bias)
    return result


def main():
    adaptor.install()
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise SystemExit(77)
    from transformers.integrations import finegrained_fp8 as fg

    records = []
    for case in [
        "block32",
        "block64",
        "block256",
        "scalar0d",
        "scalar_nd",
        "fp32",
        "fp16",
        "bf16",
        "tail",
        "saturation",
        "negative",
        "zero",
        "inf",
        "nan",
        "amp",
    ]:
        torch.manual_seed(771)
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(case, torch.float32)
        n, k = (193, 173) if case == "tail" else (256, 256)
        block = int(case.removeprefix("block")) if case.startswith("block") else 128
        if block == 256:
            n, k = 384, 384
        a = torch.randn(2, 3, k).to(dtype)
        w = (torch.randn(n, k) * 0.2).to(torch.float8_e4m3fn)
        scales = torch.rand((n + block - 1) // block, (k + block - 1) // block) * 0.1
        value = {
            "saturation": 0.0001,
            "negative": -0.01,
            "zero": 0.0,
            "inf": float("inf"),
            "nan": float("nan"),
        }.get(case, 0.01)
        activation = torch.tensor([value], dtype=dtype)
        if case == "scalar0d":
            activation = activation.reshape(())
        if case == "scalar_nd":
            activation = activation.reshape(1, 1, 1)
        if case == "zero":
            a[0, 0, 0] = 0
        bias = torch.randn(n).to(dtype) * 0.03
        expected = reference(a, w, scales, activation, (block, block), bias)
        x, b, s, scale, bi = [t.to("musa") for t in (a, w, scales, activation, bias)]
        rng = torch.musa.get_rng_state().clone()
        with torch.autocast("musa", dtype=torch.bfloat16, enabled=case == "amp"):
            probe = (
                {"output_dtype": torch.float64}
                if "output_dtype"
                in inspect.signature(fg.finegrained_fp8_linear).parameters
                else {}
            )
            actual = fg.finegrained_fp8_linear(
                x, b, s, [block, block], bi, scale, **probe
            )
        assert actual.dtype == dtype
        torch.testing.assert_close(
            actual.cpu(), expected, atol=2e-6, rtol=2e-5, equal_nan=True
        )
        assert torch.equal(rng, torch.musa.get_rng_state())
        finite = torch.isfinite(expected)
        error = (
            (actual.cpu().float()[finite] - expected.float()[finite]).abs().max().item()
            if finite.any()
            else None
        )
        records.append(dict(case=case, max_error=error))
    x, b, s, scale, bi = [
        t.to("musa") for t in (a, w, scales, torch.tensor([0.01]), bias)
    ]
    bi.requires_grad_()
    out = fg.finegrained_fp8_linear(x, b, s, [128, 128], bi, scale)
    out.sum().backward()
    torch.testing.assert_close(bi.grad.cpu(), torch.full_like(bias, 6), atol=0, rtol=0)
    scale.requires_grad_()
    out = fg.finegrained_fp8_linear(x, b, s, [128, 128], activation_scale=scale)
    try:
        out.sum().backward()
    except RuntimeError as error:
        assert "no registered autograd formula" in str(error)
    else:
        raise AssertionError("activation scale gradient silently fabricated")
    with torch.no_grad():
        scale = scale.detach()
        static = x.detach().clone()
        stream = torch.musa.Stream()
        stream.wait_stream(torch.musa.current_stream())
        with torch.musa.stream(stream):
            for _ in range(3):
                fg.finegrained_fp8_linear(
                    static, b, s, [128, 128], activation_scale=scale
                )
        torch.musa.current_stream().wait_stream(stream)
        torch.musa.synchronize()
        graph = torch.musa.MUSAGraph()
        with torch.musa.graph(graph):
            captured = fg.finegrained_fp8_linear(
                static, b, s, [128, 128], activation_scale=scale
            )
        static.neg_()
        scale.mul_(2)
        expected = fg.finegrained_fp8_linear(
            static, b, s, [128, 128], activation_scale=scale
        )
        graph.replay()
        torch.musa.synchronize()
        torch.testing.assert_close(captured, expected, atol=0, rtol=0)
    from training_musa_adaptor.patches.transformers.fp8_block import (
        replace_static_linear,
    )

    marker = object()
    calls = []

    def original(
        input,
        weight,
        weight_scale_inv,
        block_size=None,
        bias=None,
        activation_scale=None,
        output_dtype=None,
    ):
        calls.append((input, weight, weight_scale_inv, activation_scale))
        return marker

    namespace = original.__globals__
    loader = lambda: None
    # Match the audited native-loader identity for this dispatch-only stub.
    loader.__module__ = "transformers.integrations.finegrained_fp8"
    loader.__name__ = "load_finegrained_fp8_kernel"
    namespace["load_finegrained_fp8_kernel"] = loader
    namespace["_FINEGRAINED_FP8"] = None
    routed = replace_static_linear(original)
    for case in ("none", "cpu", "shape", "dtype", "cached", "replaced", "tensor_wide"):
        namespace["load_finegrained_fp8_kernel"] = loader
        namespace["_FINEGRAINED_FP8"] = None
        act, block, sf = scale, [128, 128], s
        if case == "none":
            act = None
        if case == "cpu":
            act = scale.cpu()
        if case == "shape":
            act = scale.expand(2)
        if case == "dtype":
            act = scale.to(torch.int64)
        if case == "cached":
            namespace["_FINEGRAINED_FP8"] = object()
        if case == "replaced":
            namespace["load_finegrained_fp8_kernel"] = lambda: object()
        if case == "tensor_wide":
            block, sf = [256, 256], s[:1, :1]
        assert routed(x, b, sf, block, activation_scale=act) is marker
    assert len(calls) == 7
    states = {r["id"]: r["status"] for r in adaptor.report()["patches"]}
    assert states["transformers.fp8.static-block-musa"] == "applied"
    print(
        json.dumps(
            dict(
                status="passed",
                cases=records,
                bias_gradient=True,
                scale_backward_rejected=True,
                graph_replay_exact=True,
                guard_cases=7,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
