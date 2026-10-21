"""Zero-centered RMSNorm through TE's own modules on a real device, fwd + bwd."""

import json

import torch

import training_musa_adaptor as adaptor

PATCH_ID = "transformer_engine.rmsnorm.zero-centered-gamma"
H = 2560


def reference(x, gamma, dy, linear=None):
    xf = x.detach().float().requires_grad_()
    gf = gamma.detach().float().requires_grad_()
    y = torch.nn.functional.rms_norm(xf, (H,), eps=1e-6) * (1 + gf)
    if linear is not None:
        y = y @ linear.detach().float().t()
    y.backward(dy.float())
    return y.detach(), xf.grad, gf.grad


def relative(got, want):
    return ((got.float() - want).abs().max() / want.abs().max().clamp_min(1e-6)).item()


def main():
    adaptor.install()
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise SystemExit(77)
    import transformer_engine.pytorch as te

    (record,) = [r for r in adaptor.report()["patches"] if r["id"] == PATCH_ID]
    assert record["status"] == "applied", record
    torch.manual_seed(0)
    x = torch.randn(512, H, device="musa", dtype=torch.bfloat16, requires_grad=True)
    for gamma_value in (0.0, 0.5, "random"):
        norm = te.RMSNorm(
            H, eps=1e-6, zero_centered_gamma=True, params_dtype=torch.bfloat16
        )
        lnl = te.LayerNormLinear(
            H,
            256,
            normalization="RMSNorm",
            eps=1e-6,
            zero_centered_gamma=True,
            bias=False,
            params_dtype=torch.bfloat16,
        )
        for module, gamma in ((norm, norm.weight), (lnl, lnl.layer_norm_weight)):
            with torch.no_grad():
                if gamma_value == "random":
                    gamma.copy_(torch.randn_like(gamma) * 0.05)
                else:
                    gamma.fill_(gamma_value)
            x.grad = None
            y = module(x)
            dy = torch.randn_like(y)
            y.backward(dy)
            want_y, want_dx, want_dg = reference(
                x, gamma, dy, lnl.weight if module is lnl else None
            )
            errors = {
                "y": relative(y, want_y),
                "dx": relative(x.grad, want_dx),
                "dgamma": relative(gamma.grad, want_dg),
            }
            assert all(e < 3e-2 for e in errors.values()), (
                type(module).__name__,
                gamma_value,
                errors,
            )
            print(
                json.dumps(
                    dict(
                        module=type(module).__name__,
                        gamma=str(gamma_value),
                        status="passed",
                        **errors,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
