"""EOMT FP32 masks: independent math reference and backend ownership."""

import inspect
import json
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.overrides import TorchFunctionMode

from training_musa_adaptor.patches.transformers.model_shapes import (
    replace_eomt_sdpa_mask_dtype,
)

if not torch.musa.is_available():
    raise SystemExit(77)

torch.backends.mudnn.allow_tf32 = False


def original(self, hidden_states, attention_mask=None, **kwargs):
    return F.scaled_dot_product_attention(
        hidden_states, self.key, self.value, attn_mask=attention_mask, **kwargs
    )


wrapped = replace_eomt_sdpa_mask_dtype(original)


def numerical(dtype, length, width, scale, amp=False, fully_masked=False):
    torch.manual_seed(147)
    host = [
        torch.randn(2, 2, length, width).to(dtype).double().requires_grad_()
        for _ in range(3)
    ]
    dev = [
        x.detach()
        .to(device="musa", dtype=dtype)
        .transpose(1, 2)
        .contiguous()
        .transpose(1, 2)
        .requires_grad_()
        for x in host
    ]
    mask = torch.randint(2, (2, 2, length, length)).bool()
    mask.diagonal(dim1=-2, dim2=-1).fill_(True)
    mask = mask.float().masked_fill(~mask, -1e9)
    if fully_masked:
        mask[0, 0, 0].fill_(-1e9)
    dm = mask.to("musa")
    before = torch.musa.get_rng_state()
    with sdpa_kernel(SDPBackend.MATH), torch.autocast("musa", enabled=amp, dtype=dtype):
        actual = wrapped(
            SimpleNamespace(key=dev[1], value=dev[2]), dev[0], dm, scale=scale
        )
    if fully_masked:
        # Retain FP32 addition/softmax rounding for the large finite bias;
        # FP64 cancellation would describe different intermediate arithmetic.
        q, k, v = (t.float() for t in host)
        scores = (q @ k.transpose(-1, -2)) * (
            scale if scale is not None else width**-0.5
        )
        expected = (scores + mask).softmax(-1) @ v
    else:
        expected = F.scaled_dot_product_attention(
            *host, attn_mask=mask.double(), scale=scale
        )
    torch.testing.assert_close(dm.cpu(), mask, rtol=0, atol=0)
    torch.testing.assert_close(actual.cpu(), expected.to(dtype))
    assert actual.shape == dev[0].shape and actual.dtype == dtype
    assert torch.equal(before, torch.musa.get_rng_state())
    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected.backward(grad.cpu().to(expected.dtype))
    for d, h in zip(dev, host, strict=True):
        torch.testing.assert_close(d.grad.cpu(), h.grad.to(dtype))
    print(
        json.dumps(
            dict(
                dtype=str(dtype),
                length=length,
                width=width,
                scale=scale,
                autocast=amp,
                fully_masked=fully_masked,
                status="passed",
            )
        ),
        flush=True,
    )


def ownership():
    native = inspect.unwrap(F.scaled_dot_product_attention)
    q = torch.ones(1, 2, 7, 4, device="musa", dtype=torch.float16)
    mask = torch.ones(1, 2, 7, 7, device="musa", dtype=torch.float32)
    observed = []

    class Observe(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func is native:
                value = args[0] if args else kwargs["query"]
                observed.append((value.dtype, kwargs["attn_mask"], kwargs))
                return torch.zeros_like(value)
            return func(*args, **kwargs)

    for backend, kwargs, promoted in (
        (SDPBackend.MATH, {}, True),
        (SDPBackend.FLASH_ATTENTION, {}, False),
        (SDPBackend.MATH, {"dropout_p": 0.1}, False),
        (SDPBackend.MATH, {"is_causal": True}, False),
    ):
        with sdpa_kernel(backend), Observe():
            result = wrapped(SimpleNamespace(key=q, value=q), q, mask, **kwargs)
        assert observed[-1][0] == (torch.float32 if promoted else torch.float16)
        assert observed[-1][1] is mask
        assert result.dtype == q.dtype
        for key, value in kwargs.items():
            assert observed[-1][2][key] == value
    print(
        "OWNERSHIP: math promotion, Flash-only/dropout/causal delegation and exact mask identity passed",
        flush=True,
    )


if __name__ == "__main__":
    ownership()
    for dtype in (torch.float16, torch.bfloat16):
        for length, width, scale in ((7, 4, None), (7, 32, 0.27), (425, 4, 0.5)):
            for amp in (False, True):
                numerical(dtype, length, width, scale, amp=amp)
        for amp in (False, True):
            numerical(dtype, 7, 4, None, amp=amp, fully_masked=True)
