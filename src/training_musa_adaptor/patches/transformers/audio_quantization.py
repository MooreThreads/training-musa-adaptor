"""Bounded audio-codebook probability reduction repairs."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch


def replace_wav2vec2_perplexity(original: Any) -> Any:
    """Reduce the sample axis contiguously before computing codebook entropy."""
    import torch

    @functools.wraps(original)
    def compute_perplexity(probs, mask=None):
        if not (
            type(probs) is torch.Tensor
            and probs.device.type == "musa"
            and probs.dtype == torch.float32
            and probs.ndim == 3
            and probs.layout == torch.strided
            and probs.numel() > 0
            and (
                mask is None
                or (
                    type(mask) is torch.Tensor
                    and mask.device == probs.device
                    and mask.dtype == torch.bool
                    and mask.numel() == probs.shape[0]
                )
            )
        ):
            return original(probs, mask=mask)
        if mask is not None:
            expanded = mask.flatten()[:, None, None].expand(probs.shape)
            masked = torch.where(expanded, probs, torch.zeros_like(probs))
            marginal = masked.movedim(0, -1).contiguous().sum(dim=-1) / mask.sum()
        else:
            marginal = probs.movedim(0, -1).contiguous().mean(dim=-1)
        # Keep the original entropy, including zero-probability and invalid
        # input semantics. No clamping, probability renormalization or RNG use.
        return torch.exp(-torch.sum(torch.xlogy(marginal, marginal), dim=-1)).sum()

    return compute_perplexity


PATCHES = (
    AttrPatch(
        id="transformers.wav2vec2.perplexity-contiguous-reduction",
        target="transformers.models.wav2vec2.modeling_wav2vec2:Wav2Vec2GumbelVectorQuantizer._compute_perplexity",
        replace=replace_wav2vec2_perplexity,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "torch >=2.7.1,<2.7.2",
            "torch_musa >=2.7.1,<2.7.2",
        ),
        rationale="MUSA FP32 sum over the sample axis of positive [455,2,320] codebook probabilities produces negative marginal values, making xlogy and the pretraining diversity loss NaN.",
        strategy="Only for plain nonempty 3D FP32 MUSA probabilities and an optional matching bool mask, move the sample axis to a contiguous last axis for sum/mean. Preserve the mask denominator and original xlogy entropy, dtype, device, gradients, invalid-value behavior and RNG; delegate other inputs.",
        upstream="Wav2Vec2GumbelVectorQuantizer._compute_perplexity/forward and Wav2Vec2ForPreTraining.forward audited at Transformers v5.15.1/v5.16.0/v5.16.1/v5.17.0; identical perplexity body. Only 5.16.1 with torch/torch_musa 2.7.1 is device verified; see TRANSFORMERS_MUSA_WAV2VEC2_PERPLEXITY_2026-10-10.md.",
        remove_when="Remove when native sample-axis reduction preserves nonnegative probability sums and matches independent perplexity gradients, including the captured Wav2Vec2 pretraining input.",
    ),
)
