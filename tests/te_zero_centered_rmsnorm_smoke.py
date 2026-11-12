"""Independent CPU normalization oracle for the vendor zero-centered gap."""

import torch
import transformer_engine.pytorch as te
from transformer_engine.pytorch import cpp_extensions as tex

import training_musa_adaptor as adaptor


def close(actual, expected, dtype):
    torch.testing.assert_close(
        actual.detach().float().cpu(),
        expected.detach().float().cpu(),
        rtol=(
            2e-2
            if dtype == torch.bfloat16
            else 2e-3 if dtype == torch.float16 else 2e-5
        ),
        atol=(
            2e-3
            if dtype == torch.bfloat16
            else 3e-4 if dtype == torch.float16 else 2e-6
        ),
    )


def main():
    assert adaptor.is_applied("transformer_engine.rmsnorm.zero-centered-gamma")
    torch.manual_seed(41)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for width in (128, 2048, 5120):
            for zero in (False, True):
                module = te.RMSNorm(
                    width,
                    eps=1e-6,
                    device="musa",
                    dtype=dtype,
                    zero_centered_gamma=zero,
                )
                with torch.no_grad():
                    module.weight.copy_(
                        torch.linspace(-0.25, 0.25, width, device="musa", dtype=dtype)
                        + (0 if zero else 1)
                    )
                x = torch.randn(
                    2, 8, width, device="musa", dtype=dtype, requires_grad=True
                )
                dy = torch.randn_like(x) / 32
                y = module(x)
                y.backward(dy)
                xr = x.detach().double().cpu().requires_grad_()
                wr = module.weight.detach().double().cpu().requires_grad_()
                ref = (
                    xr
                    * torch.rsqrt(xr.square().mean(-1, keepdim=True) + 1e-6)
                    * (wr + 1 if zero else wr)
                )
                ref.backward(dy.double().cpu())
                close(y, ref, dtype)
                close(x.grad, xr.grad, dtype)
                close(module.weight.grad, wr.grad, dtype)
                print(
                    f"PASS rmsnorm dtype={dtype} width={width} zero={zero}", flush=True
                )

    for dtype, enum in (
        (torch.float32, tex.DType.kFloat32),
        (torch.bfloat16, tex.DType.kBFloat16),
    ):
        x = torch.randn(8, 128, device="musa", dtype=dtype)
        w = torch.zeros(128, device="musa", dtype=dtype)
        out = torch.empty_like(x)
        result = tex.rmsnorm_fwd(x, w, 1e-6, out, None, enum, 0, True)
        assert isinstance(result, list) and result[0] is out and result[1] is None
        ref = x.double().cpu() * torch.rsqrt(
            x.double().cpu().square().mean(-1, keepdim=True) + 1e-6
        )
        close(out, ref, dtype)
        assert result[2].dtype == torch.float32 and result[2].shape == (8,)
        print(f"PASS zero gamma identity and explicit output dtype={dtype}", flush=True)

    module = te.LayerNormLinear(
        2048,
        256,
        normalization="RMSNorm",
        zero_centered_gamma=True,
        device="musa",
        params_dtype=torch.bfloat16,
        bias=False,
    )
    with torch.no_grad():
        module.layer_norm_weight.copy_(
            torch.linspace(-0.25, 0.25, 2048, device="musa", dtype=torch.bfloat16)
        )
    x = torch.randn(16, 2048, device="musa", dtype=torch.bfloat16, requires_grad=True)
    actual = module(x)
    normalized = x.float() * torch.rsqrt(
        x.float().square().mean(-1, keepdim=True) + module.eps
    )
    normalized = (normalized * (module.layer_norm_weight.float() + 1)).to(x.dtype)
    expected = torch.nn.functional.linear(normalized, module.weight)
    close(actual, expected, x.dtype)
    # The fused module's backward reaches transformer_engine_torch directly;
    # compare whole gradients with an FP32 reference (bf16 GEMM rounding
    # rules out elementwise tolerances, a dropped gamma+1 gives ~0.9).
    xr = x.detach().float().requires_grad_()
    gr = module.layer_norm_weight.detach().float().requires_grad_()
    ref = torch.nn.functional.linear(
        xr * torch.rsqrt(xr.square().mean(-1, keepdim=True) + module.eps) * (gr + 1),
        module.weight.detach().float(),
    )
    dy = torch.randn_like(actual)
    actual.backward(dy)
    ref.backward(dy.float())
    for got, want in ((x.grad, xr.grad), (module.layer_norm_weight.grad, gr.grad)):
        error = ((got.float() - want).norm() / want.norm()).item()
        assert error < 2e-2, error
    print("PASS fused LayerNormLinear normalization and backward", flush=True)


if __name__ == "__main__":
    main()
