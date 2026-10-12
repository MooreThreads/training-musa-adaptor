"""UE8M0 scale decoding and dynamic block linear numerical/graph contracts."""

import json
from types import SimpleNamespace

import torch

import training_musa_adaptor as adaptor
from training_musa_adaptor.patches.transformers.fp8_block import _decode_block_scale


def main():
    adaptor.install()
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise SystemExit(77)
    from transformers.integrations.finegrained_fp8 import finegrained_fp8_linear

    raw = torch.arange(256, dtype=torch.int16).to(torch.uint8)
    for payload in (raw, raw.reshape(16, 16).t(), raw[::2], raw[0], raw[:0]):
        scales = payload.to("musa").view(torch.float8_e8m0fnu)
        before = scales._version
        state = torch.musa.get_rng_state()
        actual = _decode_block_scale(torch, scales)
        expected = payload.view(torch.float8_e8m0fnu).float()
        assert torch.equal(actual.cpu().view(torch.int32), expected.view(torch.int32))
        assert scales._version == before
        assert torch.equal(state, torch.musa.get_rng_state())
    torch.manual_seed(331)
    x = torch.randn(4, 64, device="musa")
    weight = torch.randn(64, 64).to(torch.float8_e4m3fn).to("musa")
    payload = torch.tensor([[121, 123], [125, 127]], dtype=torch.uint8)
    scales = payload.to("musa").view(torch.float8_e8m0fnu)
    reference_scales = payload.view(torch.float8_e8m0fnu).float().to("musa")
    actual = finegrained_fp8_linear(x, weight, scales, (32, 32))
    expected = finegrained_fp8_linear(x, weight, reference_scales, (32, 32))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # Independent CPU quantization and double accumulation; not the decoder.
    cpu = x.cpu()
    reference = torch.zeros(4, 64, dtype=torch.float64)
    for k in (0, 32):
        part = cpu[:, k : k + 32]
        scale = part.abs().amax(-1) / 448.0
        quantized = (part / scale.clamp_min(1e-12)[:, None]).to(torch.float8_e4m3fn)
        for n in (0, 32):
            product = (
                quantized.double() @ weight.cpu()[n : n + 32, k : k + 32].double().t()
            )
            reference[:, n : n + 32] += (
                product
                * scale.double()[:, None]
                * reference_scales.cpu()[n // 32, k // 32].double()
            )
    torch.testing.assert_close(actual.cpu(), reference.float(), rtol=1e-5, atol=1e-5)
    grad_input = x.detach().requires_grad_()
    try:
        finegrained_fp8_linear(grad_input, weight, scales, (32, 32)).sum().backward()
    except RuntimeError as exc:
        assert "no registered autograd formula" in str(exc)
    else:
        raise AssertionError("core backward unexpectedly accepted")
    # Warm up and replay with a changed scale payload: no host conversion.
    stream = torch.musa.Stream()
    stream.wait_stream(torch.musa.current_stream())
    with torch.musa.stream(stream):
        for _ in range(3):
            finegrained_fp8_linear(x, weight, scales, (32, 32))
    torch.musa.current_stream().wait_stream(stream)
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        captured = finegrained_fp8_linear(x, weight, scales, (32, 32))
    scales.view(torch.uint8).copy_(
        torch.tensor([[120, 122], [124, 126]], dtype=torch.uint8, device="musa")
    )
    graph.replay()
    torch.testing.assert_close(
        captured, finegrained_fp8_linear(x, weight, scales, (32, 32)), rtol=0, atol=0
    )
    from fp8_expert_block_smoke import reference
    from transformers.integrations.finegrained_fp8 import (
        ALL_FP8_EXPERTS_FUNCTIONS,
        FP8Experts,
    )

    config = SimpleNamespace(
        hidden_size=64, intermediate_size=64, num_experts=3, hidden_act="relu"
    )
    model = FP8Experts(config, block_size=(32, 32), scale_fmt="ue8m0").to("musa")
    for name, param in model.named_parameters():
        values = (
            torch.rand(param.shape) * 0.1
            if "scale" in name
            else torch.randn(param.shape) * 0.2
        )
        encoded = values.to(param.dtype)
        if param.dtype == torch.float8_e8m0fnu:
            param.data.view(torch.uint8).copy_(encoded.view(torch.uint8).to("musa"))
        else:
            param.data.copy_(encoded.to("musa"))
        param.requires_grad_(False)
    ids = torch.tensor([[0, 1], [2, 99], [1, 1], [99, 99]])
    routing = torch.randn(4, 2)
    expected = reference(model, x.cpu(), ids, routing)
    mi, mr = ids.to("musa"), routing.to("musa")
    for mode in ("batched_mm", "grouped_mm"):
        fn = ALL_FP8_EXPERTS_FUNCTIONS[mode]
        actual = fn(model, x, mi, mr)
        torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=1e-6)
        stream.wait_stream(torch.musa.current_stream())
        with torch.musa.stream(stream):
            for _ in range(3):
                fn(model, x, mi, mr)
        torch.musa.current_stream().wait_stream(stream)
        expert_graph = torch.musa.MUSAGraph()
        with torch.musa.graph(expert_graph):
            replayed = fn(model, x, mi, mr)
        model.down_proj_scale_inv.view(torch.uint8).fill_(123)
        expert_graph.replay()
        torch.testing.assert_close(replayed, fn(model, x, mi, mr), rtol=0, atol=0)
        expected = reference(model, x.cpu(), ids, routing)

    print(
        json.dumps(
            {
                "all_codes": 256,
                "layouts": 5,
                "expert_modes": 2,
                "independent_reference": True,
                "graph_changed_scales": True,
                "core_backward_rejected": True,
            }
        )
    )


if __name__ == "__main__":
    main()
