"""Reduction gradients for the validated dense FA2 MATE head widths."""

import json
from importlib.metadata import version

import torch
import torch_musa  # noqa: F401
from mate import flash_attn_varlen_func
from packaging.version import Version

import training_musa_adaptor as adaptor
from training_musa_adaptor.patches.transformers.local_flash_attention import _run_mate

# The test restricts ONLY to the mate suite: the native MATE baseline needs its
# RC5 backward compatibility layer, while every other patch stays off.
adaptor.install()
if not torch.musa.is_available():
    raise SystemExit(77)
torch.ones(1, device="musa")
for dtype in (torch.float16, torch.bfloat16):
    for width in (64, 128):
        q = torch.zeros(1, 4, 2, width, device="musa", dtype=dtype)
        k = torch.zeros(1, 4, 1, width, device="musa", dtype=dtype)
        v = torch.zeros_like(k)
        q[..., 0] = 1
        k[..., 0] = 1
        k[0, :, 0, 1] = torch.arange(4, device="musa")
        v[0, :, 0, 0] = torch.arange(4, device="musa")
        v[0, :, 0, 1] = 2 * torch.arange(4, device="musa")
        values = [t.requires_grad_() for t in (q, k, v)]
        reference = [t.detach().cpu().double().requires_grad_() for t in values]
        native_values = [t.detach().clone().requires_grad_() for t in values]
        if Version(version("mate")) < Version("0.2.5"):
            offsets = torch.tensor([0, 4], device="musa", dtype=torch.int32)
            native = flash_attn_varlen_func(
                *(t.reshape(4, *t.shape[2:]) for t in native_values),
                cu_seqlens_q=offsets,
                cu_seqlens_k=offsets,
                max_seqlen_q=4,
                max_seqlen_k=4,
                causal=False,
                softmax_scale=0.125,
            ).reshape(1, 4, 2, width)
        else:
            native = flash_attn_varlen_func(
                *native_values, causal=False, softmax_scale=0.125
            )
        native.backward(torch.ones_like(native))
        before = torch.musa.get_rng_state()
        actual = _run_mate(
            flash_attn_varlen_func, *values, causal=False, softmax_scale=0.125
        )
        actual.sum().backward()
        assert torch.equal(before, torch.musa.get_rng_state())
        expected = torch.nn.functional.scaled_dot_product_attention(
            *(t.transpose(1, 2) for t in reference), scale=0.125, enable_gqa=True
        ).transpose(1, 2)
        expected.sum().backward()
        torch.testing.assert_close(actual.cpu(), expected.to(dtype))
        torch.testing.assert_close(actual, native, rtol=0, atol=0)
        for value, host, original in zip(values, reference, native_values, strict=True):
            torch.testing.assert_close(value.grad.cpu(), host.grad.to(dtype))
            torch.testing.assert_close(value.grad, original.grad, rtol=0, atol=0)
        print(
            json.dumps(dict(dtype=str(dtype), width=width, status="passed")), flush=True
        )
