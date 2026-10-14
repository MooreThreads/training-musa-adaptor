"""Explicit dynamic-block FP8 numerical and autograd contract acceptance."""

import inspect
import json

import torch

import training_musa_adaptor as adaptor


def output_dtype_probe(module):
    """Keep the deprecated-argument contract on the lines that still declare it."""
    if "output_dtype" in inspect.signature(module.finegrained_fp8_linear).parameters:
        return {"output_dtype": torch.float64}
    return {}


def reference(a, w, s, block, bias=None):
    x = a.reshape(-1, a.shape[-1]).float()
    y = torch.zeros(x.shape[0], w.shape[0], dtype=torch.float64)
    bn, bk = block
    for k in range(0, w.shape[1], bk):
        v = x[:, k : k + bk]
        scale = v.abs().amax(-1) / 448.0
        q = (
            (v / scale.clamp_min(1e-12)[:, None])
            .to(torch.float8_e4m3fn)
            .float()
            .double()
        )
        for n in range(w.shape[0]):
            y[:, n] += (
                (q * w[n, k : k + bk].float().double()[None]).sum(-1)
                * scale.double()
                * s[n // bn, k // bk].double()
            )
    y = y.reshape(*a.shape[:-1], w.shape[0]).to(a.dtype)
    if bias is not None:
        y.add_(bias)
    return y


def main():
    adaptor.install()
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise SystemExit(77)
    from transformers.integrations import finegrained_fp8 as fg

    torch.manual_seed(918)
    records = []
    for case in [
        "block32",
        "block64",
        "block256",
        "fp32",
        "bf16",
        "fp16",
        "tail",
        "tiny",
        "zero",
        "amp",
    ]:
        n, k = (193, 173) if case == "tail" else (256, 256)
        block = int(case.removeprefix("block")) if case.startswith("block") else 128
        if block == 256:
            n, k = 384, 384
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(case, torch.float32)
        a = torch.randn(2, 3, k).to(dtype)
        if case == "tiny":
            a *= 1e-11
        if case == "zero":
            a.zero_()
        w = (torch.randn(n, k) * 0.2).to(torch.float8_e4m3fn)
        s = torch.rand((n + block - 1) // block, (k + block - 1) // block) * 0.1
        if case == "tiny":
            s *= 1e11
        bias = torch.randn(n).to(dtype) * 0.1
        expected = reference(a, w, s, (block, block), bias)
        tensors = [t.to("musa") for t in (a, w, s, bias)]
        rng = torch.musa.get_rng_state().clone()
        with torch.autocast("musa", dtype=torch.bfloat16, enabled=case == "amp"):
            actual = fg.finegrained_fp8_linear(
                *tensors[:3],
                block_size=[block, block],
                bias=tensors[3],
                **output_dtype_probe(fg),
            )
        assert actual.dtype == dtype
        torch.testing.assert_close(actual.cpu(), expected, rtol=2e-5, atol=2e-6)
        assert torch.equal(rng, torch.musa.get_rng_state())
        records.append(
            dict(
                case=case,
                error=(actual.cpu().float() - expected.float()).abs().max().item(),
            )
        )
    a, w, s, bias = tensors
    bias = bias.detach().requires_grad_()
    output = fg.finegrained_fp8_linear(a, w, s, [128, 128], bias)
    output.sum().backward()
    torch.testing.assert_close(
        bias.grad.cpu(), torch.full_like(bias.cpu(), 6), rtol=0, atol=0
    )
    a = a.detach().requires_grad_()
    output = fg.finegrained_fp8_linear(a, w, s, [128, 128])
    assert output.requires_grad
    try:
        output.sum().backward()
    except RuntimeError as error:
        assert "no registered autograd formula" in str(error)
    else:
        raise AssertionError("core backward was silently enabled")
    # Explicit provider ownership: even its error must be preserved without retry.
    previous = fg._FINEGRAINED_FP8

    class Provider:
        def matmul(self, *args, **kwargs):
            raise ValueError("explicit provider failure")

    fg._FINEGRAINED_FP8 = Provider()
    try:
        try:
            fg.finegrained_fp8_linear(a, w, s, [128, 128])
        except ValueError as error:
            assert str(error) == "explicit provider failure"
        else:
            raise AssertionError("provider replaced")
    finally:
        fg._FINEGRAINED_FP8 = previous
    # Exercise routing with real MUSA tensors in this isolated process.
    from training_musa_adaptor.patches.transformers.fp8_block import replace_linear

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
        calls.append((input, weight, weight_scale_inv))
        return marker

    state = original.__globals__
    test_loader = lambda: None
    # Match the audited native-loader identity for this dispatch-only stub.
    test_loader.__module__ = "transformers.integrations.finegrained_fp8"
    test_loader.__name__ = "load_finegrained_fp8_kernel"
    state["load_finegrained_fp8_kernel"] = test_loader
    state["_FINEGRAINED_FP8"] = None
    routed = replace_linear(original)
    for case in (
        "static",
        "tensor_wide",
        "dtype",
        "scale_dtype",
        "scale_shape",
        "layout",
        "empty",
        "subclass",
        "cached",
        "replaced",
    ):
        state["load_finegrained_fp8_kernel"] = test_loader
        state["_FINEGRAINED_FP8"] = None
        x, weight, scale = a.detach(), w, s
        block, activation = [128, 128], None
        if case == "static":
            activation = torch.ones((), device="musa")
        if case == "tensor_wide":
            block, scale = [256, 256], s[:1, :1]
        if case == "dtype":
            weight = w.float()
        if case == "scale_dtype":
            scale = s.half()
        if case == "scale_shape":
            scale = s[:1]
        if case == "layout":
            x = x.transpose(-1, -2).contiguous().transpose(-1, -2)
        if case == "empty":
            x = x[:0]
        if case == "subclass":
            x = x.as_subclass(type("Child", (torch.Tensor,), {}))
        if case == "cached":
            state["_FINEGRAINED_FP8"] = object()
        if case == "replaced":
            state["load_finegrained_fp8_kernel"] = lambda: object()
        assert (
            routed(x, weight, scale, block, activation_scale=activation) is marker
        ), case
    assert len(calls) == 10
    with torch.no_grad():
        static = a.detach().clone()
        stream = torch.musa.Stream()
        stream.wait_stream(torch.musa.current_stream())
        with torch.musa.stream(stream):
            for _ in range(3):
                fg.finegrained_fp8_linear(static, w, s, [128, 128])
        torch.musa.current_stream().wait_stream(stream)
        torch.musa.synchronize()
        graph = torch.musa.MUSAGraph()
        with torch.musa.graph(graph):
            captured = fg.finegrained_fp8_linear(static, w, s, [128, 128])
        static.neg_()
        expected = fg.finegrained_fp8_linear(static, w, s, [128, 128])
        graph.replay()
        torch.musa.synchronize()
        torch.testing.assert_close(captured, expected, rtol=0, atol=0)
    statuses = {r["id"]: r["status"] for r in adaptor.report()["patches"]}
    assert statuses["transformers.fp8.dynamic-block-musa"] == "applied"
    print(
        json.dumps(
            dict(
                status="passed",
                cases=records,
                bias_gradient=True,
                core_backward_rejected=True,
                provider_error_preserved=True,
                guard_cases=10,
                graph_replay_exact=True,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
