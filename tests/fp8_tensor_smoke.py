"""Per-row activation quantization with a single FP32 weight scale."""

import inspect
import json

import torch

import training_musa_adaptor as adaptor


def reference(a, w, s, bias):
    rows = a.reshape(-1, a.shape[-1]).float()
    # The recorded MUSA Triton probe matches rounded reciprocal multiplication
    # for these inputs; exact CPU division differs at E4M3 rounding ties.
    scale = rows.abs().amax(-1) * torch.tensor(1.0 / 448.0, dtype=torch.float32)
    q = (
        (rows / scale.clamp_min(1e-12)[:, None])
        .to(torch.float8_e4m3fn)
        .float()
        .double()
    )
    result = torch.stack(
        [(q * w[n].float().double()[None]).sum(-1) for n in range(w.shape[0])], dim=-1
    )
    result = result * scale.double()[:, None] * s.reshape(()).double()
    result = result.reshape(*a.shape[:-1], w.shape[0]).to(a.dtype)
    result.add_(bias)
    return result


def main():
    adaptor.install()
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise SystemExit(77)
    from transformers.integrations import finegrained_fp8 as fg

    records = []
    for case in [
        "fp32",
        "fp16",
        "bf16",
        "tail",
        "full_block",
        "scale_vector",
        "scale_nd",
        "zero",
        "tiny",
        "zero_scale",
        "negative_scale",
        "nan_scale",
        "amp",
    ]:
        torch.manual_seed(821)
        n, k = (193, 173) if case == "tail" else (256, 256)
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(case, torch.float32)
        a = torch.randn(2, 3, k).to(dtype)
        if case == "zero":
            a.zero_()
        if case == "tiny":
            a *= 1e-11
        w = (torch.randn(n, k) * 0.2).to(torch.float8_e4m3fn)
        value = {
            "tiny": 1e10,
            "zero_scale": 0.0,
            "negative_scale": -0.03,
            "nan_scale": float("nan"),
        }.get(case, 0.03)
        scale = torch.tensor(value)
        if case == "scale_vector":
            scale = scale.reshape(1)
        if case == "scale_nd":
            scale = scale.reshape(1, 1, 1)
        bias = torch.randn(n).to(dtype) * 0.03
        expected = reference(a, w, scale, bias)
        x, b, s, bi = [t.to("musa") for t in (a, w, scale, bias)]
        block = [n, k] if case == "full_block" else None
        rng = torch.musa.get_rng_state().clone()
        with torch.autocast("musa", dtype=torch.bfloat16, enabled=case == "amp"):
            probe = (
                {"output_dtype": torch.float64}
                if "output_dtype"
                in inspect.signature(fg.finegrained_fp8_linear).parameters
                else {}
            )
            actual = fg.finegrained_fp8_linear(x, b, s, block, bi, **probe)
        assert actual.dtype == dtype
        torch.testing.assert_close(
            actual.cpu(), expected, atol=2e-6, rtol=2e-5, equal_nan=True
        )
        assert torch.equal(torch.musa.get_rng_state(), rng)
        finite = torch.isfinite(expected)
        error = (
            (actual.cpu().float()[finite] - expected.float()[finite]).abs().max().item()
            if finite.any()
            else None
        )
        records.append(dict(case=case, error=error))
    bi.requires_grad_()
    fg.finegrained_fp8_linear(x, b, s, bias=bi).sum().backward()
    torch.testing.assert_close(bi.grad.cpu(), torch.full_like(bias, 6), atol=0, rtol=0)
    s.requires_grad_()
    try:
        fg.finegrained_fp8_linear(x, b, s).sum().backward()
    except RuntimeError as error:
        assert "no registered autograd formula" in str(error)
    else:
        raise AssertionError("core gradient fabricated")
    with torch.no_grad():
        s = s.detach()
        static = x.detach().clone()
        stream = torch.musa.Stream()
        stream.wait_stream(torch.musa.current_stream())
        with torch.musa.stream(stream):
            for _ in range(3):
                fg.finegrained_fp8_linear(static, b, s)
        torch.musa.current_stream().wait_stream(stream)
        torch.musa.synchronize()
        graph = torch.musa.MUSAGraph()
        with torch.musa.graph(graph):
            out = fg.finegrained_fp8_linear(static, b, s)
        static.neg_()
        s.mul_(2)
        expected = fg.finegrained_fp8_linear(static, b, s)
        graph.replay()
        torch.musa.synchronize()
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
    from training_musa_adaptor.patches.transformers.fp8_block import (
        replace_tensor_linear,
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

    state = original.__globals__
    loader = lambda: None
    # Match the audited native-loader identity for this dispatch-only stub.
    loader.__module__ = "transformers.integrations.finegrained_fp8"
    loader.__name__ = "load_finegrained_fp8_kernel"
    state["load_finegrained_fp8_kernel"] = loader
    state["_FINEGRAINED_FP8"] = None
    wrapped = replace_tensor_linear(original)
    for case in (
        "activation",
        "block",
        "scales",
        "scale_dtype",
        "layout",
        "cached",
        "replaced",
    ):
        state["load_finegrained_fp8_kernel"] = loader
        state["_FINEGRAINED_FP8"] = None
        act, block, sf, inp = None, None, s, x
        if case == "activation":
            act = torch.ones((), device="musa", requires_grad=True)
        if case == "block":
            block = [128, 128]
        if case == "scales":
            sf = s.expand(2)
        if case == "scale_dtype":
            sf = s.half()
        if case == "layout":
            inp = x.transpose(-1, -2).contiguous().transpose(-1, -2)
        if case == "cached":
            state["_FINEGRAINED_FP8"] = object()
        if case == "replaced":
            state["load_finegrained_fp8_kernel"] = lambda: object()
        assert wrapped(inp, b, sf, block, activation_scale=act) is marker
    assert len(calls) == 7
    states = {r["id"]: r["status"] for r in adaptor.report()["patches"]}
    assert states["transformers.fp8.tensor-scale-musa"] == "applied"
    print(
        json.dumps(
            dict(
                status="passed",
                cases=records,
                bias_gradient=True,
                core_backward_rejected=True,
                graph_exact=True,
                guard_cases=7,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
