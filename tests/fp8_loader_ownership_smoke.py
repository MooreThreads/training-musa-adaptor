"""Install after an application selects its own FP8 provider; keep ownership."""

import functools
import json

import torch

import training_musa_adaptor as adaptor


def make_provider(output, calls, loads):
    class Provider:
        def matmul(self, *args, **kwargs):
            calls.append((args, kwargs))
            return output

    provider = Provider()

    def custom_loader():
        loads.append(1)
        return provider

    return provider, custom_loader


def main():
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise SystemExit(77)
    from transformers.integrations import finegrained_fp8 as fg

    original, original_loader = (
        fg.finegrained_fp8_linear,
        fg.load_finegrained_fp8_kernel,
    )
    patch_ids = [
        f"transformers.fp8.{name}-musa"
        for name in ("dynamic-block", "static-block", "tensor-scale")
    ]
    x = torch.randn(2, 64, device="musa", requires_grad=True)
    w = torch.zeros(64, 64, device="musa").to(torch.float8_e4m3fn)
    s = torch.ones(2, 2, device="musa")
    activation = torch.tensor(2.0, device="musa")
    records = []
    for wrapped in (False, True):
        calls, loads = [], []
        x.grad = None
        output = x * 2 + (7.0 + wrapped)

        provider, custom_loader = make_provider(output, calls, loads)

        if wrapped:
            custom_loader = functools.wraps(original_loader)(custom_loader)
        fg.load_finegrained_fp8_kernel = custom_loader
        adaptor.install()
        states = {r["id"]: r for r in adaptor.report()["patches"]}
        assert all(states[key]["status"] == "skipped" for key in patch_ids)
        assert fg.finegrained_fp8_linear is original
        assert not calls and not loads
        for name, block, scale, act in (
            ("dynamic", [32, 32], s, None),
            ("static", [32, 32], s, activation),
            ("tensor", None, s[:1, :1], None),
        ):
            result = fg.finegrained_fp8_linear(x, w, scale, block, activation_scale=act)
            assert result is output
            args, kwargs = calls[-1]
            assert (
                args[0] is x and args[1] is w and args[2] is scale and args[3] is block
            )
            assert kwargs["activation_scale"] is act
            records.append(
                {
                    "wrapped_provider": wrapped,
                    "format": name,
                    "output_identity_preserved": True,
                }
            )
        assert len(calls) == len(loads) == 3
        output.sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 2), rtol=0, atol=0)
        adaptor.uninstall()
        assert fg.load_finegrained_fp8_kernel is custom_loader
        assert fg.finegrained_fp8_linear is original
    fg.load_finegrained_fp8_kernel = original_loader
    print(
        json.dumps(
            {
                "status": "passed",
                "cases": records,
                "factories_did_not_probe": True,
                "provider_gradient_preserved": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
