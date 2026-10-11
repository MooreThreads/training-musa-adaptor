"""Independent gradients for SDPA feature layout and odd half heads."""

import json

import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401
from torch.nn.attention import SDPBackend, sdpa_kernel

from training_musa_adaptor.patches.torch import ops as torch_ops

if not torch.musa.is_available():
    raise SystemExit(77)

torch.backends.mudnn.allow_tf32 = False
native = F.scaled_dot_product_attention
wrapped = torch_ops.replace_sdpa_odd_half_head(
    torch_ops.replace_sdpa_last_dim_layout(native)
)


def check(dtype, width, causal=False, autocast=False):
    torch.manual_seed(839)
    host = [
        torch.randn(2, 3, length, width).to(dtype).double().requires_grad_()
        for length in (5, 7, 7)
    ]
    device = [
        x.detach()
        .to(device="musa", dtype=dtype)
        .transpose(-1, -2)
        .contiguous()
        .transpose(-1, -2)
        .requires_grad_()
        for x in host
    ]
    hm = None if causal else torch.randn(2, 3, 5, 7).to(dtype).double().requires_grad_()
    dm = (
        None
        if hm is None
        else hm.detach().to(device="musa", dtype=dtype).requires_grad_()
    )
    before = torch.musa.get_rng_state()
    with (
        sdpa_kernel(SDPBackend.MATH),
        torch.autocast("musa", dtype=dtype, enabled=autocast),
    ):
        actual = wrapped(*device, attn_mask=dm, is_causal=causal, scale=0.27)
    assert actual.dtype == dtype and torch.equal(before, torch.musa.get_rng_state())
    expected = native(*host, attn_mask=hm, is_causal=causal, scale=0.27)
    torch.testing.assert_close(actual.cpu(), expected.to(dtype))
    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected.backward(grad.cpu().double())
    for d, h in zip(
        device + ([] if dm is None else [dm]),
        host + ([] if hm is None else [hm]),
        strict=True,
    ):
        torch.testing.assert_close(d.grad.cpu(), h.grad.to(d.dtype))
    print(
        json.dumps(
            dict(
                dtype=str(dtype),
                width=width,
                causal=causal,
                autocast=autocast,
                status="passed",
            )
        ),
        flush=True,
    )


def delegation():
    calls = []

    def record(*args, **kwargs):
        calls.append((args, kwargs))
        return args[0]

    fn = torch_ops.replace_sdpa_odd_half_head(record)
    q = torch.ones(1, 2, 3, 9, device="musa", dtype=torch.float16)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        assert fn(q, q, q) is q
    assert calls[-1][0][0] is q
    with sdpa_kernel(SDPBackend.MATH):
        assert fn(q, q, q, dropout_p=0.1) is q
    assert calls[-1][0][3:] == (None, 0.1, False)
    assert calls[-1][1] == {"scale": None, "enable_gqa": False}
    print(
        "DELEGATION: explicit Flash-only and nonzero dropout remain upstream",
        flush=True,
    )


if __name__ == "__main__":
    delegation()
    check(torch.float32, 16)
    for dtype in (torch.float16, torch.bfloat16):
        for width in (1, 3, 9, 16, 17, 129):
            check(dtype, width)
        check(dtype, 3, causal=True, autocast=True)
        check(dtype, 16, autocast=True)
