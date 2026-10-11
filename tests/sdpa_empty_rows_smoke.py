"""Empty additive rows follow CPU safe-softmax values and derivatives."""

import json

import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401
from torch.nn.attention import SDPBackend, sdpa_kernel

from training_musa_adaptor.patches.torch.ops import replace_sdpa_empty_additive_rows

if not torch.musa.is_available():
    raise SystemExit(77)

torch.backends.mudnn.allow_tf32 = False
wrapped = replace_sdpa_empty_additive_rows(F.scaled_dot_product_attention)


def check(dtype, random=False):
    torch.manual_seed(235)
    shape = (2, 2, 4, 64)
    if random:
        host = [torch.randn(shape).double().requires_grad_() for _ in range(3)]
    else:
        q, k, v = [torch.zeros(shape, dtype=torch.float64) for _ in range(3)]
        q[..., 0] = 1
        k[..., 0] = 1
        k[..., 1] = torch.arange(4)[None, None, :]
        v[..., 0] = torch.arange(4)[None, None, :]
        v[..., 1] = 2 * torch.arange(4)[None, None, :]
        host = [x.requires_grad_() for x in (q, k, v)]
    mask = torch.zeros(1, 2, 4, 4, dtype=torch.float64)
    mask[:, :, 0, :] = -float("inf")
    mask[:, :, 1, 2:] = -float("inf")
    # Keep the large finite-bias contract in the exact, representable cases.
    # Random FP32 logits plus -1000 have a separate native cancellation error.
    mask[:, :, 3, :] = -4 if random else -1000
    mask.requires_grad_()
    device = [x.detach().to(device="musa", dtype=dtype).requires_grad_() for x in host]
    dm = mask.detach().to(device="musa", dtype=dtype).requires_grad_()
    with sdpa_kernel(SDPBackend.MATH):
        actual = wrapped(*device, attn_mask=dm)
    expected = F.scaled_dot_product_attention(*host, attn_mask=mask)
    torch.testing.assert_close(actual.cpu(), expected.to(dtype))
    assert torch.count_nonzero(actual[:, :, 0]) == 0
    actual.backward(torch.ones_like(actual))
    expected.backward(torch.ones_like(expected))
    for d, h in zip(device + [dm], host + [mask], strict=True):
        torch.testing.assert_close(d.grad.cpu(), h.grad.to(dtype))
    assert torch.count_nonzero(device[0].grad[:, :, 0]) == 0
    assert torch.count_nonzero(dm.grad[:, :, 0]) == 0
    invalid = device[0].detach().clone()
    invalid[:, :, 0, :] = float("nan")
    with sdpa_kernel(SDPBackend.MATH):
        bad = wrapped(invalid, device[1], device[2], attn_mask=dm.detach())
    assert bad[:, :, 0].isnan().all()
    print(
        json.dumps(dict(dtype=str(dtype), random=random, status="passed")), flush=True
    )


def rng_and_backend():
    q = torch.ones(1, 2, 4, 64, device="musa")
    mask = torch.zeros(1, 2, 4, 4, device="musa")
    mask[:, :, 0, :] = -float("inf")
    safe = mask.clone()
    safe[:, :, 0, :] = 0
    with sdpa_kernel(SDPBackend.MATH):
        torch.manual_seed(56)
        actual = wrapped(q, q, q, mask, 0.25, False, scale=0.125)
        after = torch.musa.get_rng_state()
        torch.manual_seed(56)
        reference = F.scaled_dot_product_attention(
            q, q, q, safe, 0.25, False, scale=0.125
        )
        reference[:, :, 0, :] = 0
        assert torch.equal(after, torch.musa.get_rng_state())
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    huge = torch.full_like(q, 1e20)
    all_empty = torch.full_like(mask, -float("inf"))
    with sdpa_kernel(SDPBackend.MATH):
        overflow = wrapped(huge, huge, q, attn_mask=all_empty)
    assert overflow.isnan().all()
    large_half = torch.full_like(q, 300, dtype=torch.float16, requires_grad=True)
    half_mask = torch.full_like(mask, -float("inf"), dtype=torch.float16)
    with sdpa_kernel(SDPBackend.MATH):
        zero = wrapped(large_half, large_half, large_half, attn_mask=half_mask)
    assert torch.count_nonzero(zero) == 0
    zero.backward(torch.ones_like(zero))
    assert torch.count_nonzero(large_half.grad) == 0
    calls = []

    def observe(*args, **kwargs):
        calls.append(
            (
                torch.backends.cuda.math_sdp_enabled(),
                torch.backends.cuda.flash_sdp_enabled(),
                args,
                kwargs,
            )
        )
        return torch.ones_like(args[0])

    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        replace_sdpa_empty_additive_rows(observe)(q, q, q, mask, scale=0.125)
    assert calls[0][0:2] == (False, True)
    assert calls[0][2][0].dtype == q.dtype and calls[0][3]["scale"] == 0.125
    print(
        "RNG/BACKEND: original dropout stream and explicit backend selection preserved",
        flush=True,
    )


if __name__ == "__main__":
    rng_and_backend()
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        check(dtype)
    check(torch.float32, random=True)
