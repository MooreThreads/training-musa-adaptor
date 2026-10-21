"""Actual HF/native FA2 dispatch with CPU FP64 values and gradients."""

import argparse
import functools
from unittest.mock import Mock
from unittest.mock import patch as mock_patch

import torch
from torch.utils.checkpoint import checkpoint


def reference(inputs, causal, scale):
    q, k, v = [tensor.transpose(1, 2) for tensor in inputs]
    ratio = q.shape[1] // k.shape[1]
    k, v = (tensor.repeat_interleave(ratio, 1) for tensor in (k, v))
    scores = q @ k.transpose(-1, -2) * scale
    if causal:
        nq, nk = q.shape[-2], k.shape[-2]
        mask = torch.arange(nk)[None, :] <= torch.arange(nq)[:, None] + nk - nq
        safe = mask.any(-1, keepdim=True)
        scores = scores.masked_fill(~mask, float("-inf"))
        scores = torch.where(safe, scores, torch.zeros_like(scores))
        probabilities = scores.softmax(-1) * safe
    else:
        probabilities = scores.softmax(-1)
    return (probabilities @ v).transpose(1, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), required=True)
    args = parser.parse_args()
    from transformers import modeling_flash_attention_utils as fa

    import training_musa_adaptor as adaptor

    (dense, varlen, kv, _, _), _ = fa.lazy_import_flash_attention("flash_attention_2")
    assert adaptor.is_applied("transformers.flash-attention.fa2-dense-unequal.musa")
    assert dense.__wrapped__.__module__ == "flash_attn.flash_attn_interface"
    assert varlen.__module__ == "flash_attn.flash_attn_interface" and kv is not None
    dtype = getattr(torch, args.dtype)
    tolerance = (
        0.005 if dtype == torch.float16 else 0.04
    )  # Existing FA2 acceptance limits.
    cases = (
        ("decode", 1, 7, 4, True),
        ("short", 3, 7, 12, True),
        ("zero_rows", 7, 3, 48, True),
        ("noncausal", 3, 7, 64, False),
        ("wide_decode", 1, 7, 128, True),
        ("checkpoint", 3, 7, 16, True),
        ("offset", 3, 7, 64, True),
        ("short128", 3, 7, 128, True),
        ("mha", 1, 7, 32, True),
        ("long_decode", 1, 257, 64, True),
    )
    for index, (name, nq, nk, width, causal) in enumerate(cases):
        torch.manual_seed(100 + index)
        heads = 2 if name == "mha" else 4
        shapes = ((2, nq, heads, width), (2, nk, 2, width), (2, nk, 2, width))
        host = [
            torch.randn(shape).to(dtype).double().requires_grad_() for shape in shapes
        ]
        device = [
            value.detach().to(device="musa", dtype=dtype).requires_grad_()
            for value in host
        ]
        if name == "offset":
            views = []
            for value in device:
                view = torch.empty(
                    (*value.shape[:-1], 2 * width + 1), device="musa", dtype=dtype
                )[..., 1::2]
                with torch.no_grad():
                    view.copy_(value)
                views.append(view.detach().requires_grad_())
            device = views
        scale = 0.17 if name == "noncausal" else width**-0.5
        options = dict(
            causal=causal,
            deterministic=True,
            softmax_scale=0.17 if name == "noncausal" else None,
        )
        if name == "checkpoint":
            actual = checkpoint(
                functools.partial(dense, **options), *device, use_reentrant=True
            )
        else:
            actual = dense(*device, **options)
        expected = reference(host, causal, scale)
        torch.testing.assert_close(
            actual.cpu().double(), expected, atol=tolerance, rtol=tolerance
        )
        assert actual.shape == (2, nq, heads, width) and actual.is_contiguous()
        incoming = torch.randn_like(actual)
        actual.backward(incoming)
        expected.backward(incoming.cpu().double())
        for got, wanted in zip(device, host, strict=True):
            torch.testing.assert_close(
                got.grad.cpu().double(), wanted.grad, atol=tolerance, rtol=tolerance
            )
        again = dense(*device, **options)
        gradients = torch.autograd.grad(again, device, incoming)
        for got, first in zip(gradients, device, strict=True):
            torch.testing.assert_close(got, first.grad, atol=0, rtol=0)
        print(f"PASS {args.dtype} {name} values/gradients/repeat", flush=True)

    from training_musa_adaptor.patches.transformers.fa2_unequal import replace_dense

    marker = object()
    raw, packed = Mock(return_value=marker), Mock()
    candidate = replace_dense(raw, packed)
    q, k, v = (tensor.detach().contiguous() for tensor in device)
    q = q[:, :1].contiguous()
    for unsupported in (
        {"dropout_p": 0.1},
        {"softcap": 2.0},
        {"window_size": (2, 0)},
        {"alibi_slopes": object()},
        {"return_attn_probs": True},
    ):
        assert candidate(q, k, v, **unsupported) is marker
    packed.assert_not_called()
    gpu_bool = torch.tensor(True, device="musa")
    with mock_patch.object(
        torch.Tensor, "item", side_effect=AssertionError("selection synchronized")
    ):
        assert candidate(q, k, v, causal=gpu_bool) is marker
    assert raw.call_args.kwargs["causal"] is gpu_bool
    raw.reset_mock()
    error = RuntimeError("selected kernel failed")
    packed.side_effect = error
    try:
        candidate(q, k, v, causal=True)
    except RuntimeError as caught:
        assert caught is error
    else:
        raise AssertionError("kernel error was lost")
    raw.assert_not_called()
    print("PASS unsupported/scalar delegation and no execution retry", flush=True)


if __name__ == "__main__":
    main()
