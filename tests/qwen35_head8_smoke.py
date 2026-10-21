"""Native MUSA head8 dispatch against an independent CPU recurrent oracle."""

import sys

sys.modules["torchada"] = None

import torch

import training_musa_adaptor as adaptor


class ReferenceRsqrt(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        # CPU BF16 rsqrt has a scalar tail with extra rounding; use FP64 to
        # define the correctly rounded primitive independently of either SDK.
        result = value.double().rsqrt().to(value.dtype)
        ctx.save_for_backward(result)
        return result

    @staticmethod
    def backward(ctx, gradient):
        (result,) = ctx.saved_tensors
        # Native rsqrt derivative, retaining each BF16 operator boundary.
        cube = result.double().pow(3).to(result.dtype)
        return -0.5 * gradient * cube


def recurrent(q, k, v, g, beta, state, normalize):
    # HF 5.16 normalizes before widening; preserve that BF16 input contract.
    if normalize:
        q = q * ReferenceRsqrt.apply((q * q).sum(-1, keepdim=True) + 1e-6)
        k = k * ReferenceRsqrt.apply((k * k).sum(-1, keepdim=True) + 1e-6)
    q, k, v, g, beta = (x.double() for x in (q, k, v, g, beta))
    state = state.double()
    outputs = []
    for t in range(q.shape[1]):
        state = state * g[:, t].exp()[..., None, None]
        residual = v[:, t] - (k[:, t, :, :, None] * state).sum(-2)
        state = (
            state
            + beta[:, t, :, None, None] * k[:, t, :, :, None] * residual[..., None, :]
        )
        outputs.append((q[:, t, :, :, None] * state).sum(-2) / q.shape[-1] ** 0.5)
    return torch.stack(outputs, dim=1).to(torch.bfloat16), state.float()


def main():
    from transformers.models.qwen3_5 import modeling_qwen3_5
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe

    assert adaptor.is_applied("transformers.qwen35.gdn-head8.torch-reference")
    torch.manual_seed(127)
    cases = 0
    for model in (modeling_qwen3_5, modeling_qwen3_5_moe):
        for length, normalize in ((9, False), (65, True)):
            shape = (1, length, 2, 8)
            data = [(torch.randn(shape) * 0.2).to(torch.bfloat16) for _ in range(3)]
            data += [
                -torch.rand(shape[:3]) * 0.2,
                torch.rand(shape[:3]).to(torch.bfloat16),
                torch.randn(1, 2, 8, 8) * 0.1,
            ]
            cpu = [x.detach().clone().requires_grad_() for x in data]
            expected, expected_state = recurrent(*cpu, normalize)
            dout, dstate = torch.randn_like(expected), torch.randn_like(expected_state)
            expected_grads = torch.autograd.grad(
                (expected, expected_state), cpu, (dout, dstate)
            )
            for _ in range(2):
                device = [x.to("musa").requires_grad_() for x in data]
                rng = torch.musa.get_rng_state()
                actual, state = model.torch_chunk_gated_delta_rule(
                    *device[:5],
                    initial_state=device[5],
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=normalize,
                    cu_seqlens=None,
                    use_cache=True,
                )
                grads = torch.autograd.grad(
                    (actual, state), device, (dout.to("musa"), dstate.to("musa"))
                )
                for got, want in zip(
                    (actual, state, *grads),
                    (expected, expected_state, *expected_grads),
                    strict=True,
                ):
                    assert torch.isfinite(got).all()
                    torch.testing.assert_close(
                        got.cpu().float(), want.float(), rtol=0.03, atol=5e-4
                    )
                assert actual.dtype == torch.bfloat16 and state.dtype == torch.float32
                assert torch.equal(rng, torch.musa.get_rng_state())
                for got, want in zip(device, data, strict=True):
                    torch.testing.assert_close(got.detach().cpu(), want, rtol=0, atol=0)
            cases += 1
            print(
                model.__name__,
                length,
                normalize,
                "values/state/all-gradients/repeat/RNG PASS",
                flush=True,
            )
    print(f"HEAD8_ORACLE_PASS {cases}", flush=True)


if __name__ == "__main__":
    main()
