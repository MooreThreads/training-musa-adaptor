"""Explicit ViTMAE fp64-noise ordering/gradient/RNG hardware acceptance."""

from __future__ import annotations

import types

import torch
import torch_musa  # noqa: F401

import training_musa_adaptor as tma

tma.install()
from transformers.models.vit_mae.modeling_vit_mae import ViTMAEEmbeddings  # noqa: E402

owner = types.SimpleNamespace(config=types.SimpleNamespace(mask_ratio=0.5))
# These values collapse to one fp32 value, so a float downcast is detectably wrong.
noise = torch.tensor(
    [[1 + i * 2.0**-40 for i in (7, 0, 6, 1, 5, 2, 4, 3)]],
    dtype=torch.float64,
    device="cpu",
)
sequence = (
    torch.arange(24, device="cpu", dtype=torch.float32)
    .reshape(1, 8, 3)
    .requires_grad_()
)
reference = ViTMAEEmbeddings.random_masking(owner, sequence, noise)
for dtype in (torch.float32, torch.float16, torch.bfloat16):
    actual_input = sequence.detach().to(device="musa", dtype=dtype).requires_grad_()
    noise_device = noise.to("musa")
    rng_before = torch.musa.get_rng_state()
    actual = ViTMAEEmbeddings.random_masking(owner, actual_input, noise_device)
    assert torch.equal(rng_before, torch.musa.get_rng_state())
    for got, ref in zip(actual, reference, strict=True):
        torch.testing.assert_close(got.cpu().to(ref.dtype), ref, rtol=0, atol=0)
    actual[0].sum().backward()
    wanted = torch.zeros_like(sequence)
    wanted[:, [1, 3, 5, 7]] = 1
    torch.testing.assert_close(actual_input.grad.cpu().float(), wanted, rtol=0, atol=0)
    torch.testing.assert_close(noise_device.cpu(), noise, rtol=0, atol=0)
    print(
        f"PASS {dtype}: exact near-tie order, mask/restore, gradients, unchanged RNG/noise",
        flush=True,
    )

from transformers.models.glm5_next.modeling_glm5_next import (  # noqa: E402
    Glm5NextTextAttention,
)

rows = [
    [[-1, 0, 0, 3, 9], [-1, -1, -1, -1, -1], [2, 1, 2, 4, 4]],
    [[4, 4, 4, 4, 4], [0, 1, 2, 3, 4], [9, -1, 9, -1, 9]],
]
indices = torch.tensor(rows, device="musa", dtype=torch.int32)
expected = torch.zeros(2, 1, 3, 5, device="cpu", dtype=torch.bool)
for batch, sample in enumerate(rows):
    for row, selected in enumerate(sample):
        for index in selected:
            if 0 <= index < 5:
                expected[batch, 0, row, index] = True
for dtype in (torch.float32, torch.float16, torch.bfloat16):
    query = torch.empty(2, 4, 3, 8, device="musa", dtype=dtype)
    for backend in ("sdpa", "eager"):
        owner = types.SimpleNamespace(
            config=types.SimpleNamespace(_attn_implementation=backend)
        )
        actual = Glm5NextTextAttention.build_attention_mask_from_topk(
            owner, indices, query, 5
        )
        wanted = (
            expected
            if backend == "sdpa"
            else torch.where(
                expected,
                torch.tensor(0, dtype=dtype, device="cpu"),
                torch.finfo(dtype).min,
            )
        )
        torch.testing.assert_close(actual.cpu(), wanted, rtol=0, atol=0)
        assert indices.dtype == torch.int32
        torch.testing.assert_close(
            indices.cpu(),
            torch.tensor(rows, dtype=torch.int32, device="cpu"),
            rtol=0,
            atol=0,
        )
        print(
            f"PASS GLM5 {dtype}/{backend}: invalid/sentinel/duplicate indices and unchanged input",
            flush=True,
        )
