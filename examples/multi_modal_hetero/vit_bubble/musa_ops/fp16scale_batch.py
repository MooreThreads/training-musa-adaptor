"""Batched (torch._foreach_*) replacement for TE FusedAdam's per-parameter fp16 state unscale/rescale.

Same ops in the same order per element (fp16->fp32 then *scale; absmax; scale=absmax/range;
rscale=where(scale>0,1/scale,0); unscaled*=rscale; copy to fp16), only batched across parameters.
"""

import torch

_INF = float("inf")


def batch_unscale(states16, scales):
    """states16: list of fp16 tensors, scales: list of fp32 [1] tensors -> list of fp32 tensors."""
    out = [torch.empty_like(t, dtype=torch.float32) for t in states16]
    torch._foreach_copy_(out, states16)
    sv = torch.cat([s.reshape(1) for s in scales]).tolist()
    torch._foreach_mul_(out, sv)
    return out


def batch_rescale(unscaled, scaled, scales, max_range):
    """In-place: scales[i] <- absmax(unscaled[i])/max_range; scaled[i] <- unscaled[i]*rscale (unscaled modified)."""
    amax = torch.stack(torch._foreach_norm(unscaled, _INF))
    s = torch.div(amax, max_range.reshape(()))
    torch._foreach_copy_(scales, list(s.reshape(-1, 1).unbind(0)))
    r = torch.where(s > 0, s.reciprocal(), 0.0)
    torch._foreach_mul_(unscaled, r.tolist())
    torch._foreach_copy_(scaled, unscaled)
