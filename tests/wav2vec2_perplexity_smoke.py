"""Explicit MUSA perplexity values, gradients, mask and RNG acceptance."""

import json

import torch

import training_musa_adaptor as tma


def main():
    tma.install()
    torch.ones(1, device="musa")
    from transformers.models.wav2vec2.modeling_wav2vec2 import (
        Wav2Vec2GumbelVectorQuantizer,
    )

    fn = Wav2Vec2GumbelVectorQuantizer._compute_perplexity
    reference = fn.__wrapped__
    torch.manual_seed(72)
    logits = torch.randn(455, 2, 320, dtype=torch.double) * 4
    logits[:, :, 0] -= 30
    base = logits.softmax(-1).float().double()
    records = []
    for mode in ("none", "all", "partial", "single", "noncontiguous"):
        mask = None if mode == "none" else torch.ones(13, 35, dtype=torch.bool)
        if mode == "partial":
            mask[:, ::2] = False
        elif mode == "single":
            mask.zero_()
            mask[0, 0] = True
        probs = base.clone().requires_grad_()
        musa = probs.detach().float().to("musa")
        if mode == "noncontiguous":
            musa = musa.movedim(0, -1).contiguous().movedim(-1, 0)
        musa.requires_grad_()
        copy = musa.detach().clone()
        state = torch.musa.get_rng_state().clone()
        actual = fn(musa, mask.to("musa") if mask is not None else None)
        expected = reference(probs, mask)
        assert actual.dtype == torch.float32 and actual.device.type == "musa"
        assert torch.equal(state, torch.musa.get_rng_state())
        assert torch.equal(copy, musa)
        torch.testing.assert_close(
            actual.cpu().double(), expected, rtol=2e-5, atol=3e-6
        )
        ga = torch.autograd.grad(actual, musa)[0].cpu().double()
        ge = torch.autograd.grad(expected, probs)[0]
        torch.testing.assert_close(ga, ge, rtol=5e-5, atol=3e-6)
        if mask is not None:
            assert torch.count_nonzero(ga[~mask.flatten()]) == 0
        records.append(
            dict(
                mode=mode,
                output_error=(actual.cpu().double() - expected).abs().item(),
                gradient_error=(ga - ge).abs().max().item(),
            )
        )
    # Undefined empty-mask entropy remains NaN, as in upstream.
    empty_mask = torch.zeros(13, 35, dtype=torch.bool)
    assert torch.isnan(fn(base.float().to("musa"), empty_mask.to("musa")))
    assert torch.isnan(reference(base, empty_mask))
    # A zero-probability code must retain xlogy(0,0)=0 rather than be clamped.
    one_hot = torch.zeros(5, 2, 320, device="musa")
    one_hot[:, :, 4] = 1
    assert fn(one_hot).item() == 2
    print(
        json.dumps(
            dict(
                status="passed",
                cases=records,
                empty_mask="preserved NaN",
                zero_probabilities="preserved",
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
