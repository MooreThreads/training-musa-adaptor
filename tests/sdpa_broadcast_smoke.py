"""Independent SDPA broadcast values and gradients, including learned bias."""

import json

import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401
from torch.nn.attention import SDPBackend, sdpa_kernel

from training_musa_adaptor.patches.torch import ops as torch_ops

if not torch.musa.is_available():
    raise SystemExit(77)

torch.backends.mudnn.allow_tf32 = False
# Include the existing bool-mask repair when exercising its composition.
original = torch_ops.replace_half_sdpa(
    torch_ops.replace_sdpa(F.scaled_dot_product_attention)
)
wrapped = torch_ops.replace_sdpa_broadcast_mask(original)


def check(dtype, axes, binary=False):
    torch.manual_seed(142)
    shapes = [(2, 3, 5, 8), (2, 3, 7, 8), (2, 3, 7, 8)]
    host = [torch.randn(shape).to(dtype).double().requires_grad_() for shape in shapes]
    dev = [x.detach().to(device="musa", dtype=dtype).requires_grad_() for x in host]
    mask_shape = tuple(1 if i in axes else d for i, d in enumerate((2, 3, 5, 7)))
    if binary:
        hm = torch.ones(mask_shape, dtype=torch.bool)
        hm[..., 0, :] = False
        dm = hm.to("musa")
    else:
        hm = torch.randn(mask_shape).to(dtype).double().requires_grad_()
        dm = (
            hm.detach()
            .to(device="musa", dtype=dtype)
            .transpose(-1, -2)
            .contiguous()
            .transpose(-1, -2)
            .requires_grad_()
        )
    before = torch.musa.get_rng_state()
    with sdpa_kernel(SDPBackend.MATH):
        actual = wrapped(*dev, dm, 0.0, False, scale=0.37)
    expected = F.scaled_dot_product_attention(*host, attn_mask=hm, scale=0.37)
    torch.testing.assert_close(actual.cpu(), expected.to(dtype))
    assert torch.equal(before, torch.musa.get_rng_state())
    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected.backward(grad.cpu().double())
    for d, h in zip(
        dev + ([] if binary else [dm]), host + ([] if binary else [hm]), strict=True
    ):
        torch.testing.assert_close(d.grad.cpu(), h.grad.to(d.dtype))
    print(
        json.dumps(dict(dtype=str(dtype), axes=axes, binary=binary, status="passed")),
        flush=True,
    )


def singleton_layout():
    q = torch.randn(1, 3, 1, 8, device="musa", requires_grad=True)
    mask = torch.randn(1, 1, 1, 3, device="musa").permute(0, 3, 1, 2).requires_grad_()
    assert mask.is_contiguous() and mask.stride()[-1] != 1
    with sdpa_kernel(SDPBackend.MATH):
        output = wrapped(q, q, q, mask)
    torch.testing.assert_close(output, q)
    output.sum().backward()
    torch.testing.assert_close(q.grad, torch.ones_like(q))
    torch.testing.assert_close(mask.grad, torch.zeros_like(mask))
    print(
        "SINGLETON: canonical full-shape mask stride and gradients passed", flush=True
    )


def backend_contract():
    seen = []

    def record(q, k, v, attn_mask, dropout_p=0.0, is_causal=False, **kwargs):
        seen.append((q, attn_mask, dropout_p, is_causal, kwargs))
        return torch.zeros_like(q)

    fn = torch_ops.replace_sdpa_broadcast_mask(record)
    q = torch.ones(2, 3, 5, 8, device="musa", dtype=torch.float16)
    mask = torch.ones(1, 3, 5, 5, device="musa", dtype=torch.float16)
    for backend, dropout in ((SDPBackend.FLASH_ATTENTION, 0.0), (SDPBackend.MATH, 0.2)):
        with sdpa_kernel(backend):
            fn(q, q, q, mask, dropout, False, scale=0.3)
        assert seen[-1][0] is q
        torch.testing.assert_close(seen[-1][1], mask.expand(2, 3, 5, 5))
        assert seen[-1][1].stride() == (75, 25, 5, 1)
        assert seen[-1][2:] == (dropout, False, {"scale": 0.3, "enable_gqa": False})
    print("BACKEND: Flash-only and dropout arguments/dtypes preserved", flush=True)


if __name__ == "__main__":
    backend_contract()
    singleton_layout()
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for axes in ((0,), (1,), (2,), (0, 1, 2)):
            check(dtype, axes)
    check(torch.float32, (0,), binary=True)
