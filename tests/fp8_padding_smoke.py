"""Verify FP8 row routing against an independent CPU byte oracle."""

import json

import torch
import torch_musa  # noqa: F401

from training_musa_adaptor.patches.transformers.hub_kernels import (
    replace_deepgemm_fp8_padding,
)

if not torch.musa.is_available():
    raise SystemExit(77)


def original(x, sorted_to_padded, total_padded_rows):
    out = torch.empty((total_padded_rows, *x.shape[1:]), dtype=x.dtype, device=x.device)
    out[sorted_to_padded] = x
    return out


wrapped = replace_deepgemm_fp8_padding(original)
checks = 0
for dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
    for layout in ("dense", "strided", "empty"):
        raw = torch.arange(256, dtype=torch.int64).to(torch.uint8).reshape(16, 16)
        if layout == "strided":
            raw = raw.repeat_interleave(2, dim=1)[:, ::2]
        elif layout == "empty":
            raw = raw[:0]
        # Move underlying storage before slicing to keep the tested device strides.
        if layout == "strided":
            value = raw.repeat_interleave(2, dim=1).to("musa")[:, ::2].view(dtype)
        else:
            value = raw.to("musa").view(dtype)
        index = (
            torch.arange(len(raw) - 1, -1, -1) * 3
            if len(raw)
            else torch.empty(0, dtype=torch.long)
        )
        actual = wrapped(value, index.to("musa"), 49)
        assert actual.dtype == dtype and actual.device == value.device
        assert actual.shape == (49, 16) and actual.is_contiguous()
        # Check assigned bytes only: padding remains intentionally uninitialized.
        selected = actual.view(torch.uint8).cpu()[index]
        torch.testing.assert_close(selected, raw, rtol=0, atol=0)
        torch.testing.assert_close(value.view(torch.uint8).cpu(), raw, rtol=0, atol=0)
        assert actual.data_ptr() != value.data_ptr()
        checks += 1

# Guarded paths retain original object identity, including an FP8 grad leaf.
calls = []


def passthrough(x, sorted_to_padded, total_padded_rows):
    calls.append(x)
    return x


guarded = replace_deepgemm_fp8_padding(passthrough)
for value in (
    torch.ones(2, device="musa"),
    torch.ones(2).to(torch.float8_e4m3fn),
    torch.ones(2, device="musa").to(torch.float8_e4m3fn).requires_grad_(),
    torch.nn.Parameter(
        torch.ones(2, device="musa").to(torch.float8_e4m3fn), requires_grad=False
    ),
):
    assert guarded(value, None, 2) is value
    assert calls[-1] is value
print(json.dumps(dict(status="passed", bitwise_layout_checks=checks)), flush=True)
