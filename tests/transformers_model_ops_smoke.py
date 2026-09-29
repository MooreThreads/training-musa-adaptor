"""Explicit MUSA reference/gradient/RNG acceptance for model-local patches."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch_musa  # noqa: F401

import training_musa_adaptor as tma

tma.install()
from transformers.integrations.moe import (  # noqa: E402
    ALL_EXPERTS_FUNCTIONS,
    grouped_mm_experts_forward,
)
from transformers.models.glpn.modeling_glpn import SiLogLoss  # noqa: E402

from tests.test_transformers_moe_counts import (  # noqa: E402
    make_case,
    per_token_reference,
)
from training_musa_adaptor.patches.transformers import (  # noqa: E402
    model_initialization,
)


def init_and_loss():
    public_log, public_arange = torch.log, torch.arange
    previous_dtype = torch.get_default_dtype()
    try:
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            torch.set_default_dtype(dtype)
            holder = SimpleNamespace(loaded=False)

            def original(obj):
                if not obj.loaded:
                    obj.a = torch.log(torch.arange(1, 17))
                obj.random = torch.rand(7)

            wrapped = model_initialization.replace_log_arange_scope(original)
            torch.manual_seed(702)
            torch.musa.manual_seed(701)
            before_cpu = torch.get_rng_state()
            with torch.device("musa"):
                wrapped(holder)
            state = torch.musa.get_rng_state()
            reference = torch.arange(1, 17, device="cpu").log()
            tol = {torch.float32: 1e-6, torch.float16: 0.002, torch.bfloat16: 0.02}[
                dtype
            ]
            torch.testing.assert_close(holder.a.cpu(), reference, rtol=tol, atol=tol)
            assert holder.a.dtype == dtype and holder.a.device.type == "musa"
            torch.musa.manual_seed(701)
            expected_draw = torch.rand(7, device="musa")
            torch.testing.assert_close(holder.random, expected_draw, rtol=0, atol=0)
            assert torch.equal(state, torch.musa.get_rng_state())
            assert torch.equal(before_cpu, torch.get_rng_state())
            holder.loaded = True
            loaded = holder.a
            with torch.device("musa"):
                wrapped(holder)
            assert holder.a is loaded
            assert torch.log is public_log and torch.arange is public_arange
            # Labels include masked negative/zero depths; integer promotion
            # should match the independent CPU loss and prediction gradient.
            pred = torch.tensor(
                [1.2, 2.1, 3.4, 4.5, 6.1],
                dtype=torch.float32,
                device="musa",
                requires_grad=True,
            )
            labels = torch.tensor([1, 0, -2, 5, 7], dtype=torch.int64, device="musa")
            actual = SiLogLoss()(pred, labels)
            hp = pred.detach().cpu().requires_grad_()
            target_log = labels.cpu()[[0, 3, 4]].to(dtype).log()
            delta = target_log - hp[[0, 3, 4]].log()
            expected = (delta.square().mean() - 0.5 * delta.mean().square()).sqrt()
            torch.testing.assert_close(actual.cpu(), expected, atol=tol, rtol=tol)
            actual.backward()
            expected.backward()
            torch.testing.assert_close(pred.grad.cpu(), hp.grad, atol=tol, rtol=tol)
            assert torch.count_nonzero(pred.grad[[1, 2]]) == 0
            print(
                f"PASS initializer/GLPN {dtype}: values, prediction gradient, RNG, loaded guard and unchanged operators",
                flush=True,
            )
    finally:
        torch.set_default_dtype(previous_dtype)
    from transformers.models.deberta.modeling_deberta import build_relative_position
    from transformers.models.deberta_v2.modeling_deberta_v2 import (
        make_log_bucket_position,
    )

    print("PASS DeBERTa/DeBERTaV2 scripted imports", flush=True)
    assert callable(build_relative_position) and callable(make_log_bucket_position)


def moe():
    torch.backends.mudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    fn = ALL_EXPERTS_FUNCTIONS.get_interface("grouped_mm", None)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for gate, bias, transposed in [
            (False, False, False),
            (True, False, False),
            (False, True, True),
            (True, True, True),
        ]:
            model, hidden, indices, routing, params = make_case(
                gate, bias, transposed, dtype=dtype, device="musa"
            )
            # Independent reference uses exactly the quantized input values.
            reference_dtype = torch.float64 if dtype == torch.float32 else dtype
            copies = [
                p.detach().cpu().to(reference_dtype).requires_grad_() for p in params
            ]
            ref_model = SimpleNamespace(**vars(model))
            ref_model.up_proj = ref_model.gate_up_proj = copies[2]
            ref_model.down_proj = copies[3]
            if bias:
                ref_model.up_proj_bias = ref_model.gate_up_proj_bias = copies[4]
                ref_model.down_proj_bias = copies[5]
            ref_model._apply_gate = (
                lambda x: torch.nn.functional.silu(x.chunk(2, -1)[0])
                * x.chunk(2, -1)[1]
            )
            expected = per_token_reference(
                ref_model, copies[0], indices.cpu(), copies[1]
            )
            # Compare to the captured original on device as well: this is a
            # histogram repair, so valid routes must preserve its arithmetic.
            # Disable determinism only for this diagnostic reference call.
            torch.use_deterministic_algorithms(False)
            try:
                baseline = grouped_mm_experts_forward.__wrapped__(
                    model, hidden, indices, routing
                )
                grad = torch.randn_like(baseline)
                baseline_grads = torch.autograd.grad(baseline, params, grad)
            finally:
                torch.use_deterministic_algorithms(True)
            actual = fn(model, hidden, indices, routing)
            torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
            tol = {torch.float32: 4e-5, torch.float16: 0.01, torch.bfloat16: 0.03}[
                dtype
            ]
            torch.testing.assert_close(
                actual.cpu().double(), expected.double(), rtol=tol, atol=tol
            )
            actual_grads = torch.autograd.grad(actual, params, grad)
            reference_grads = torch.autograd.grad(
                expected, copies, grad.cpu().to(reference_dtype)
            )
            for got, wanted in zip(actual_grads, reference_grads, strict=True):
                assert torch.isfinite(got).all()
                torch.testing.assert_close(
                    got.cpu().double(), wanted.double(), rtol=tol, atol=tol
                )
            for got, wanted in zip(actual_grads, baseline_grads, strict=True):
                torch.testing.assert_close(got, wanted, rtol=0, atol=0)
            second = fn(model, hidden, indices, routing)
            again = torch.autograd.grad(second, params, grad)
            for got, wanted in zip(again, actual_grads, strict=True):
                torch.testing.assert_close(got, wanted, rtol=0, atol=0)
            assert torch.are_deterministic_algorithms_enabled()
            assert torch.count_nonzero(actual[3]) == 0
            print(
                f"PASS MoE {dtype} gate={gate} bias={bias} transposed={transposed}: output/all gradients/repeatability",
                flush=True,
            )


if __name__ == "__main__":
    init_and_loss()
    moe()
