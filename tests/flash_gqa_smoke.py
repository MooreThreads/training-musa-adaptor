"""Dense GQA gradients against an independent CPU FP64 SDPA reference."""

import argparse
from pathlib import Path

import torch
from flash_attn import flash_attn_func

import training_musa_adaptor as adaptor


def check(
    source,
    dy,
    causal,
    scale=None,
    window=(-1, -1),
    implementation=flash_attn_func,
    recompute=False,
    deterministic=False,
):
    reference = [t.double().requires_grad_() for t in source]
    expected = torch.nn.functional.scaled_dot_product_attention(
        *[t.transpose(1, 2) for t in reference],
        is_causal=causal,
        enable_gqa=True,
        scale=scale,
    ).transpose(1, 2)
    expected.backward(dy.double())
    # FlashAttention's upstream tests compare max error against an independent
    # low-precision PyTorch ordering, rather than a fixed per-element absolute
    # tolerance. Real Qwen activations have cancellation and a much wider range
    # than unit random inputs. Retain an additional 2% relative-L2 ceiling.
    low = [t.detach().clone().requires_grad_() for t in source]
    lq, lk, lv = [t.transpose(1, 2) for t in low]
    repeats = lq.shape[1] // lk.shape[1]
    lk, lv = lk.repeat_interleave(repeats, 1), lv.repeat_interleave(repeats, 1)
    scores = lq @ (
        lk * (scale if scale is not None else lq.shape[-1] ** -0.5)
    ).transpose(-1, -2)
    if causal:
        mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device="cpu").triu(1)
        scores = scores.masked_fill(mask, float("-inf"))
    low_out = (scores.softmax(-1) @ lv).transpose(1, 2)
    low_out.backward(dy)
    for iteration in range(3):
        actual = [t.to("musa").detach().requires_grad_() for t in source]

        def forward(*tensors):
            return implementation(
                *tensors,
                causal=causal,
                softmax_scale=scale,
                window_size=window,
                deterministic=deterministic,
            )

        if recompute:
            from torch.utils.checkpoint import checkpoint

            out = checkpoint(forward, *actual, use_reentrant=True)
        else:
            out = forward(*actual)
        out.backward(dy.to("musa"))
        errors = []
        for name, value, target, baseline in zip(
            ("out", "dq", "dk", "dv"),
            (out, *[t.grad for t in actual]),
            (expected, *[t.grad for t in reference]),
            (low_out, *[t.grad for t in low]),
            strict=True,
        ):
            value, target = value.detach().float().cpu(), target.detach().float().cpu()
            assert torch.isfinite(value).all(), name
            error = float((value - target).norm() / target.norm().clamp_min(1e-12))
            assert error < 0.02, (name, error)
            baseline = baseline.detach().float().cpu()
            native_error = float((value - target).abs().max())
            baseline_error = float((baseline - target).abs().max())
            factor = 2 if name == "out" else 3
            assert native_error <= factor * baseline_error + 1e-5, (
                name,
                native_error,
                baseline_error,
            )
            errors.append(error)
        print(
            "PASS GQA",
            tuple(source[0].shape),
            tuple(source[1].shape),
            causal,
            iteration,
            "recompute",
            recompute,
            "deterministic",
            deterministic,
            errors,
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-dir", type=Path)
    options = parser.parse_args()
    assert adaptor.is_applied("flash-attn.dense-gqa.native-mate.musa")
    torch.manual_seed(811)
    for batch, length, qheads, kvheads, width, causal in (
        (1, 128, 16, 2, 256, True),
        (1, 1114, 16, 2, 256, True),
        (2, 127, 8, 2, 128, False),
        (1, 257, 8, 1, 128, True),
        (1, 129, 24, 4, 256, True),
        (1, 129, 64, 8, 128, True),
    ):
        source = [
            torch.randn(batch, length, h, width, device="cpu", dtype=torch.bfloat16) / 4
            for h in (qheads, kvheads, kvheads)
        ]
        dy = torch.randn(source[0].shape, device="cpu", dtype=torch.bfloat16) / 32
        check(source, dy, causal, window=(-1, 0) if causal else (-1, -1))
    for width in (128, 256):
        torch.manual_seed(821)
        source = [
            torch.randn(2, 129, h, width, device="cpu", dtype=torch.bfloat16) / 4
            for h in (8, 2, 2)
        ]
        dy = torch.randn(source[0].shape, device="cpu", dtype=torch.bfloat16) / 32
        check(
            source,
            dy,
            True,
            scale=0.2,
            window=(-1, 0),
            recompute=True,
            deterministic=True,
        )
    if options.capture_dir:
        name = "attention-rank1-layer8"
        saved = torch.load(
            options.capture_dir / f"{name}-input.pt",
            map_location="cpu",
            weights_only=True,
        )
        dout = torch.load(
            options.capture_dir / f"{name}-do.pt", map_location="cpu", weights_only=True
        )
        assert torch.isfinite(dout).all()
        source = [saved[k].transpose(0, 1) for k in ("q", "k", "v")]
        dy = dout.reshape(saved["q"].shape).transpose(0, 1)
        check(source, dy, True, window=(-1, 0))
        print("PASS original Qwen layer8 captured QKV/dO", flush=True)


if __name__ == "__main__":
    main()
