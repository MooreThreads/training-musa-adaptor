"""Independent width, mixed dtype, offsets and scalar-temperature coverage."""

import math
from types import SimpleNamespace

import torch


def main():
    from transformers.models.zaya.modeling_zaya import ZayaQKNorm

    import training_musa_adaptor as adaptor

    assert adaptor.is_applied("transformers.zaya.qk-norm.precise-musa.torch29")
    cases = [
        (1, torch.float32, torch.float32, "plain"),
        (3, torch.float16, torch.float16, "plain"),
        (17, torch.float32, torch.float32, "plain"),
        (128, torch.float32, torch.float32, "plain"),
        (256, torch.bfloat16, torch.bfloat16, "plain"),
        (16, torch.float16, torch.float32, "plain"),
        (16, torch.bfloat16, torch.float32, "plain"),
        (16, torch.float32, torch.float32, "offset"),
        (16, torch.float32, torch.float32, "expanded"),
        (16, torch.float32, torch.float32, "temperature"),
    ]
    for width, dtype, temp_dtype, layout in cases:
        torch.manual_seed(143)
        model = ZayaQKNorm(SimpleNamespace(head_dim=width, num_key_value_heads=2)).to(
            "musa"
        )
        values = torch.tensor([0.5, 1.5], dtype=temp_dtype, device="musa")
        if layout == "temperature":
            storage = torch.zeros(5, dtype=temp_dtype, device="musa")
            storage[1::2] = values
            values = storage[1::2]
        model.temp = torch.nn.Parameter(values)
        inputs = []
        for heads in (4, 2):
            if layout == "offset":
                x = torch.randn(2, 3, heads, width * 2 + 1, device="musa", dtype=dtype)[
                    ..., 1::2
                ]
                assert x.storage_offset() == 1 and x.stride(-1) == 2
            elif layout == "expanded":
                x = torch.randn(1, 3, heads, width, device="musa", dtype=dtype).expand(
                    2, -1, -1, -1
                )
                assert x.stride(0) == 0
            else:
                x = torch.randn(2, heads, width, 3, device="musa", dtype=dtype).permute(
                    0, 3, 1, 2
                )
            inputs.append(x.detach().requires_grad_())
        q, k = inputs
        qr, kr, tr = [
            x.detach().cpu().double().requires_grad_() for x in (q, k, model.temp)
        ]
        eps = torch.finfo(dtype).eps
        expected = tuple(
            x * (math.sqrt(width) / x.norm(dim=-1, keepdim=True).clamp_min(eps))
            for x in (qr, kr)
        )
        expected = expected[0].to(dtype), (expected[1] * tr[None, None, :, None]).to(
            torch.promote_types(dtype, temp_dtype)
        )
        out = model(q, k)
        for actual, ref in zip(out, expected, strict=True):
            torch.testing.assert_close(actual.cpu(), ref)
        grads = tuple(torch.randn_like(x) / 16 for x in out)
        observed = torch.autograd.grad(out, (q, k, model.temp), grads)
        reference = torch.autograd.grad(
            expected, (qr, kr, tr), tuple(x.cpu() for x in grads)
        )
        for actual, ref in zip(observed, reference, strict=True):
            torch.testing.assert_close(actual.cpu(), ref.to(actual.dtype))
        print(
            f"PASS width={width} input={dtype} temperature={temp_dtype} layout={layout}",
            flush=True,
        )


if __name__ == "__main__":
    main()
