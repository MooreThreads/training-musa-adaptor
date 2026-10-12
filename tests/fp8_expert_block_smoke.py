"""Actual FP8 expert registry/model dispatch against a CPU double reference."""

import argparse
import json
from types import SimpleNamespace

import torch

import training_musa_adaptor as adaptor


def reference_linear(x, w, scale, block=32):
    result = torch.zeros(x.shape[0], w.shape[0], dtype=torch.float64)
    for k in range(0, w.shape[1], block):
        values = x[:, k : k + block].float()
        s = values.abs().amax(-1) * torch.tensor(1 / 448, dtype=torch.float32)
        q = (values / s.clamp_min(1e-12)[:, None]).to(torch.float8_e4m3fn).double()
        for n in range(w.shape[0]):
            result[:, n] += (
                (q * w[n, k : k + block].double()).sum(-1)
                * s.double()
                * scale[n // block, k // block].double()
            )
    return result.to(x.dtype)


def reference(model, x, ids, routing, native_gate=False):
    up = (model.gate_up_proj if model.has_gate else model.up_proj).detach().cpu()
    us = (
        (model.gate_up_proj_scale_inv if model.has_gate else model.up_proj_scale_inv)
        .detach()
        .cpu()
        .float()
    )
    down, ds = (
        model.down_proj.detach().cpu(),
        model.down_proj_scale_inv.detach().cpu().float(),
    )
    slots = torch.zeros(*ids.shape, x.shape[-1], dtype=x.dtype)
    for token in range(x.shape[0]):
        for slot in range(ids.shape[1]):
            expert = int(ids[token, slot])
            if expert >= model.num_experts:
                continue
            value = reference_linear(
                x[token : token + 1], up[expert], us[expert], model.block_size[0]
            )
            if native_gate:
                value = value.to("musa")
            if model.has_gate:
                gate, other = value.chunk(2, -1)
                value = (
                    getattr(torch.nn.functional, model.config.hidden_act)(gate) * other
                )
            else:
                value = getattr(torch.nn.functional, model.config.hidden_act)(value)
            value = reference_linear(
                value.cpu(), down[expert], ds[expert], model.block_size[0]
            )
            slots[token, slot] = value[0] * routing[token, slot].to(value.dtype)
    return slots.sum(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--activation", choices=("silu", "relu"), default="relu")
    parser.add_argument("--native-gate-reference", action="store_true")
    parser.add_argument("--block-size", type=int, choices=(32, 128), default=32)
    args = parser.parse_args()
    dimension = 2 * args.block_size
    adaptor.install()
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise SystemExit(77)
    from transformers.integrations import finegrained_fp8 as fg

    original_init, original_forward = fg.FP8Experts.__init__, fg.FP8Experts.forward
    records = []
    for has_gate in (False, True):
        fg.FP8Experts.__init__, fg.FP8Experts.forward = original_init, original_forward
        cls = fg.use_experts_implementation(
            experts_class=fg.FP8Experts,
            experts_interface=fg.ALL_FP8_EXPERTS_FUNCTIONS,
            has_gate=has_gate,
        )
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for implementation in ("batched_mm", "grouped_mm"):
                torch.manual_seed(319)
                config = SimpleNamespace(
                    hidden_size=dimension,
                    num_experts=3,
                    intermediate_size=dimension,
                    hidden_act=args.activation,
                    _experts_implementation=implementation,
                )
                model = cls(
                    config,
                    block_size=(args.block_size, args.block_size),
                    has_gate=has_gate,
                ).to("musa")
                for name, param in model.named_parameters():
                    values = (
                        torch.rand(param.shape) * 0.1
                        if "scale" in name
                        else torch.randn(param.shape) * 0.2
                    )
                    param.data.copy_(values.to(param.dtype).to("musa"))
                    param.requires_grad_(False)
                x = torch.randn(4, dimension).to(dtype)
                ids = torch.tensor([[0, 1], [2, 99], [1, 1], [99, 99]])
                routing = torch.randn(4, 2).to(dtype)
                expected = reference(model, x, ids, routing, args.native_gate_reference)
                mx, mi, mr = x.to("musa"), ids.to("musa"), routing.to("musa")
                rng = torch.musa.get_rng_state()
                versions = [p._version for p in model.parameters()]
                with torch.autocast("musa", dtype=torch.bfloat16):
                    actual = model(mx, mi, mr)
                tolerance = (1e-5, 1e-6) if dtype == torch.float32 else (0.016, 1e-5)
                torch.testing.assert_close(
                    actual.cpu(),
                    expected,
                    rtol=tolerance[0],
                    atol=tolerance[1],
                    msg=f"gate={has_gate} dtype={dtype} implementation={implementation}",
                )
                assert actual.dtype == dtype and actual.device == mx.device
                assert torch.equal(rng, torch.musa.get_rng_state())
                assert versions == [p._version for p in model.parameters()]
                assert torch.count_nonzero(actual[-1]) == 0
                records.append(
                    {
                        "gate": has_gate,
                        "dtype": str(dtype),
                        "implementation": implementation,
                        "max_error": (actual.cpu() - expected).abs().max().item(),
                    }
                )

    # Zero and tiny activations exercise the raw-scale/floored-denominator
    # distinction. Amplify up-projection scales so a zero output cannot pass
    # solely because the absolute tolerance is larger than the signal.
    original_scale = model.gate_up_proj_scale_inv.detach().clone()
    for edge in ("zero", "tiny"):
        edge_x = (
            torch.zeros_like(x, dtype=torch.float32)
            if edge == "zero"
            else x.float() * 1e-11
        )
        if edge == "tiny":
            model.gate_up_proj_scale_inv.data.mul_(1e12)
        try:
            expected = reference(
                model, edge_x, ids, routing, args.native_gate_reference
            )
            if edge == "tiny":
                assert expected.abs().max() > 1e-4
            for implementation in ("batched_mm", "grouped_mm"):
                model.config._experts_implementation = implementation
                actual = model(edge_x.to("musa"), mi, mr)
                torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=1e-6)
                records.append(
                    {
                        "edge": edge,
                        "implementation": implementation,
                        "max_error": (actual.cpu() - expected).abs().max().item(),
                    }
                )
        finally:
            model.gate_up_proj_scale_inv.data.copy_(original_scale)

    # Selected native provider errors must propagate; registry and direct
    # helper ownership must not be rewritten by the patch.
    assert (
        fg.fp8_batched_mm_experts_forward
        is fg.FP8ExpertsInterface._global_mapping["batched_mm"]
    )
    marker = lambda *args: None
    local = fg.FP8ExpertsInterface()
    local["batched_mm"] = marker
    assert local["batched_mm"] is marker
    local["batched_mm"] = fg.fp8_batched_mm_experts_forward
    assert local["batched_mm"] is fg.fp8_batched_mm_experts_forward
    failure = RuntimeError("provider failure")
    loader = fg.load_finegrained_fp8_kernel

    def failing():
        raise failure

    fg.load_finegrained_fp8_kernel = failing
    try:
        try:
            model(mx, mi, mr)
        except RuntimeError as error:
            assert error is failure
        else:
            raise AssertionError("provider error swallowed")
    finally:
        fg.load_finegrained_fp8_kernel = loader
    # Native core backward is intentionally unavailable, including weight
    # and scale gradients; no silent detach or invented gradient.
    for selected in ("input", "weight", "scale"):
        leaf = (
            mx.detach().requires_grad_()
            if selected == "input"
            else (
                model.down_proj if selected == "weight" else model.down_proj_scale_inv
            )
        )
        leaf.requires_grad_(True)
        try:
            model(leaf if selected == "input" else mx, mi, mr).float().sum().backward()
        except RuntimeError as error:
            assert "no registered autograd formula" in str(error)
        else:
            raise AssertionError("core backward unexpectedly accepted")
        leaf.requires_grad_(False)
    # Every unsupported request must reach the captured original unchanged,
    # before invoking the loader or the composite projection.
    from training_musa_adaptor.patches.transformers.fp8_block import _expert_forward

    marker = object()
    delegated = []

    def original_guard(self, hidden_states, top_k_index, top_k_weights):
        delegated.append((self, hidden_states, top_k_index, top_k_weights))
        return marker

    namespace = original_guard.__globals__
    namespace["load_finegrained_fp8_kernel"] = lambda: None
    namespace["_FINEGRAINED_FP8"] = None
    core_error = RuntimeError("composite projection failure")
    core_calls = []

    class Trap:
        @staticmethod
        def apply(*args):
            core_calls.append(1)
            raise core_error

    guarded = _expert_forward(original_guard, fg.FP8Experts, Trap, grouped=False)
    guard_cases = []

    def check(name, h=mx, i=mi, r=mr):
        before = len(delegated)
        assert guarded(model, h, i, r) is marker
        assert len(delegated) == before + 1
        assert delegated[-1][1] is h and delegated[-1][2] is i and delegated[-1][3] is r
        assert not core_calls
        guard_cases.append(name)

    check("cpu", h=mx.cpu())
    check("empty", h=mx[:0], i=mi[:0], r=mr[:0])
    check("input_dtype", h=mx.int())
    check("index_dtype", i=mi.float())
    check("index_shape", i=mi.flatten())
    check("routing_shape", r=mr.flatten())
    check("routing_gradient", r=mr.detach().requires_grad_())
    check("subclass", h=mx.as_subclass(type("TensorSubclass", (torch.Tensor,), {})))
    for field, replacement, label in (
        ("activation_scheme", "static", "static"),
        ("act_fn", torch.nn.Softmax(dim=0), "custom_activation"),
        ("act_fn", torch.nn.ReLU(inplace=True), "inplace_activation"),
        ("block_size", (dimension, dimension), "tensor_scale"),
        ("block_size", (32, 48), "block_format"),
        (
            "down_proj_scale_inv",
            torch.nn.Parameter(model.down_proj_scale_inv.half(), requires_grad=False),
            "scale_dtype",
        ),
        (
            "down_proj_scale_inv",
            torch.nn.Parameter(
                model.down_proj_scale_inv[:, :1, :1].contiguous(), requires_grad=False
            ),
            "scale_shape",
        ),
        (
            "gate_up_proj",
            torch.nn.Parameter(
                model.gate_up_proj[:, :-1].contiguous(), requires_grad=False
            ),
            "unaligned_weight",
        ),
    ):
        saved = getattr(model, field)
        try:
            setattr(model, field, replacement)
            check(label)
        finally:
            setattr(model, field, saved)
    namespace["_FINEGRAINED_FP8"] = object()
    check("cached_provider")
    namespace["_FINEGRAINED_FP8"] = None
    saved = namespace["load_finegrained_fp8_kernel"]
    namespace["load_finegrained_fp8_kernel"] = lambda: object()
    check("replaced_loader")
    namespace["load_finegrained_fp8_kernel"] = saved
    before = len(delegated)
    try:
        guarded(model, mx, mi, mr)
    except RuntimeError as error:
        assert error is core_error
    else:
        raise AssertionError("composite failure swallowed")
    assert len(core_calls) == 1 and len(delegated) == before

    def provider_failure(*args, **kwargs):
        raise failure

    fg._FINEGRAINED_FP8 = SimpleNamespace(
        batched_matmul=provider_failure, grouped_matmul=provider_failure
    )
    try:
        for implementation in ("batched_mm", "grouped_mm"):
            model.config._experts_implementation = implementation
            try:
                model(mx, mi, mr)
            except RuntimeError as error:
                assert error is failure
            else:
                raise AssertionError("loaded provider failure swallowed")
    finally:
        fg._FINEGRAINED_FP8 = None

    # Fixed-size routing is captured once and replayed after IDs change.
    for implementation in ("batched_mm", "grouped_mm"):
        model.config._experts_implementation = implementation
        mi.copy_(ids.to("musa"))
        for _ in range(3):
            model(mx, mi, mr)
        torch.musa.synchronize()
        graph = torch.musa.MUSAGraph()
        with torch.musa.graph(graph):
            captured = model(mx, mi, mr)
        mi.copy_(torch.tensor([[2, 0], [1, 1], [3, 0], [2, 2]], device="musa"))
        mr.add_(0.125)
        graph.replay()
        torch.testing.assert_close(captured, model(mx, mi, mr), rtol=0, atol=0)
    assert fg._FINEGRAINED_FP8 is None
    state = {p["id"]: p["status"] for p in adaptor.report()["patches"]}
    assert state["transformers.fp8.experts-block-musa"] == "applied"
    print(
        json.dumps(
            {
                "cases": records,
                "reference_gate": (
                    "native MUSA" if args.native_gate_reference else "CPU"
                ),
                "guard_cases": guard_cases,
                "provider_errors_preserved": True,
                "core_backward_rejected": True,
                "graph_exact": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
