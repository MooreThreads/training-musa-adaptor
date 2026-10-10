"""Explicit MUSA single-query FP32 SDPA forward/backward acceptance."""

import itertools
from unittest.mock import Mock

import torch
import torch.nn.functional as F

import training_musa_adaptor as tma
from training_musa_adaptor.patches.torch_ops import replace_sdpa_fp32_decode


def main():
    tma.install()
    torch.ones(1, device="musa")
    torch.backends.mudnn.allow_tf32 = False
    torch.manual_seed(41)
    count = 0
    for length, width, scale in itertools.product(
        (11, 12, 16), (3, 8), (None, 1.0, -0.7)
    ):
        shape = (2, 3, 1, width)
        refs = [
            torch.randn(shape, dtype=torch.double),
            torch.randn(2, 3, length, width, dtype=torch.double),
            torch.randn(2, 3, length, 5, dtype=torch.double),
            torch.randn(1, 3, 1, length, dtype=torch.double) * 0.1,
        ]
        refs[-1][:, 0] = -float("inf")
        refs = [x.float().double().requires_grad_() for x in refs]
        inputs = [x.detach().float().to("musa").requires_grad_() for x in refs]
        state = torch.musa.get_rng_state().clone()
        out = F.scaled_dot_product_attention(
            *inputs[:3], attn_mask=inputs[3], scale=scale
        )
        assert torch.equal(state, torch.musa.get_rng_state())
        expected = F.scaled_dot_product_attention(
            *refs[:3], attn_mask=refs[3], scale=scale
        )
        torch.testing.assert_close(out.cpu().double(), expected, atol=3e-6, rtol=3e-5)
        gradient = torch.randn_like(expected)
        got_grad = torch.autograd.grad(out, inputs, gradient.float().to("musa"))
        ref_grad = torch.autograd.grad(expected, refs, gradient)
        for got, ref in zip(got_grad, ref_grad, strict=True):
            torch.testing.assert_close(got.cpu().double(), ref, atol=4e-6, rtol=5e-5)
        assert torch.count_nonzero(out[:, 0]).item() == 0
        count += 1
    # Delegate unsupported requests before executing any replacement operations.
    native = Mock(return_value=object())
    wrapped = replace_sdpa_fp32_decode(native)
    q, k, v, mask = inputs
    for kwargs in [
        dict(dropout_p=0.1),
        dict(enable_gqa=True),
        dict(is_causal=True),
        dict(scale=float("nan")),
    ]:
        assert wrapped(q, k, v, mask, **kwargs) is native.return_value
    with torch.autocast("musa", dtype=torch.bfloat16):
        assert wrapped(q, k, v, mask) is native.return_value
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
        assert wrapped(q, k, v, mask) is native.return_value
    assert native.call_count == 6
    print(f"PASS {count} forward/backward/RNG cases and 6 delegation cases", flush=True)


if __name__ == "__main__":
    main()
