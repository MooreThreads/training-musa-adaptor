"""Differentiable KDA training primitives using ordinary PyTorch operations.

The delta-rule contract follows fla-core 0.4.2 (MIT), ``fla/ops/kda/naive.py``.
This implementation solves each causal block by out-of-place forward substitution;
no FLA import, fused kernel, inference cache or device fallback is used.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _segments(cu_seqlens, batch, length):
    if cu_seqlens is None:
        return None
    if (
        batch != 1
        or cu_seqlens.ndim != 1
        or cu_seqlens.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("varlen requires batch=1 and one-dimensional integer offsets")
    # Only document metadata crosses to CPU. Values/gradients stay on their device.
    offsets = cu_seqlens.detach().cpu().tolist()
    if (
        len(offsets) < 2
        or offsets[0] != 0
        or offsets[-1] != length
        or any(a > b for a, b in zip(offsets, offsets[1:], strict=False))
    ):
        raise ValueError("offsets must partition the complete token stream")
    return list(zip(offsets, offsets[1:], strict=False))


def _block_math(q, k, v, g, beta, state):
    """Inputs are [B,H,T,D]; state is None or [B,H,K,V]."""
    size = q.shape[-2]
    # A block's first gate cancels from every within-block interval.
    relative = torch.cat(
        (torch.zeros_like(g[..., :1, :]), g[..., 1:, :]), dim=-2
    ).cumsum(-2)
    causal = torch.ones(size, size, dtype=torch.bool, device=q.device).tril()
    delta = relative.unsqueeze(-2) - relative.unsqueeze(-3)
    # Never exponentiate positive noncausal differences (they can overflow).
    decay = delta.masked_fill(~causal[..., None], 0).exp() * causal[..., None]
    kk = (k.unsqueeze(-2) * k.unsqueeze(-3) * decay).sum(-1)
    lower = (beta[..., None] * kk).tril(-1)
    if state is None:
        rhs = beta[..., None] * v
    else:
        state_decay = g.cumsum(-2).exp()
        rhs = beta[..., None] * (v - (k * state_decay) @ state)
    rows: list[torch.Tensor] = []
    for i in range(size):
        row = rhs[..., i, :]
        if i:
            row = row - (lower[..., i, :i, None] * torch.stack(rows, dim=-2)).sum(-2)
        rows.append(row)
    updates = torch.stack(rows, dim=-2)
    qk = (q.unsqueeze(-2) * k.unsqueeze(-3) * decay).sum(-1)
    output = qk @ updates
    tail_decay = (relative[..., -1:, :] - relative).exp()
    final = (k * tail_decay).transpose(-1, -2) @ updates
    if state is not None:
        output = (q * state_decay) @ state + output
        final = state * state_decay[..., -1, :, None] + final
    return output, final


def _block(q, k, v, g, beta, state):
    with torch.autocast(device_type=q.device.type, enabled=False):
        return _block_math(q, k, v, g, beta, state)


def _dense(q, k, v, g, beta, scale, recompute):
    # Pairwise decay uses [B,H,T,T,K] scratch; cap each block at T=32.
    state = None
    outputs = []
    for start in range(0, q.shape[-2], 32):
        args = tuple(x[..., start : start + 32, :] for x in (q, k, v, g)) + (
            beta[..., start : start + 32],
            state,
        )
        if (
            recompute
            and torch.is_grad_enabled()
            and any(isinstance(x, torch.Tensor) and x.requires_grad for x in args)
        ):
            out, state = checkpoint(
                _block, *args, use_reentrant=False, preserve_rng_state=False
            )
        else:
            out, state = _block(*args)
        outputs.append(out * scale)
    return torch.cat(outputs, dim=-2) if outputs else v[..., :0, :]


def chunk_kda(
    q,
    k,
    v,
    g,
    beta,
    scale=None,
    initial_state=None,
    output_final_state=False,
    cu_seqlens=None,
    use_qk_l2norm_in_kernel=False,
    safe_gate=False,
    transpose_state_layout=True,
    disable_recompute=False,
    cp_context=None,
):
    """Kimi's bounded, equal-head chunk training call; returns ``(output, None)``.

    ``g`` is an already computed FP32 log decay and ``beta`` an already sigmoid
    probability. No second sigmoid/gate transform is performed. State export,
    cached decoding and context parallelism deliberately have no implementation.
    """
    if cp_context is not None or initial_state is not None or output_final_state:
        raise NotImplementedError(
            "basic KDA supports fresh CP1 training without exported state"
        )
    if not isinstance(transpose_state_layout, bool) or not isinstance(safe_gate, bool):
        raise TypeError("state-layout and gate selectors must be bool")
    if (
        q.ndim != 4
        or k.shape != q.shape
        or g.shape != q.shape
        or v.shape[:3] != q.shape[:3]
        or beta.shape != q.shape[:3]
    ):
        raise ValueError("expected q/k/g[B,T,H,K], v[B,T,H,V], beta[B,T,H]")
    if any(x.device != q.device for x in (k, v, g, beta)):
        raise ValueError("all KDA operands must share a device")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise TypeError("floating KDA inputs required")
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    if use_qk_l2norm_in_kernel:
        # FLA 0.4.2 l2norm_fwd accumulates in FP32 and stores in the input
        # dtype before KDA consumes the normalized operands.
        def normalize(value):
            work = value.to(dtype)
            return (work * torch.rsqrt(work.square().sum(-1, keepdim=True) + 1e-6)).to(
                value.dtype
            )

        q, k = normalize(q), normalize(k)
    segments = _segments(cu_seqlens, q.shape[0], q.shape[1])
    output_dtype = v.dtype
    q, k, v, g = (x.transpose(1, 2).to(dtype) for x in (q, k, v, g))
    b = beta.transpose(1, 2).to(dtype)
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    if segments is None:
        out = _dense(q, k, v, g, b, scale, not disable_recompute)
    else:
        out = torch.cat(
            [
                _dense(
                    q[..., start:end, :],
                    k[..., start:end, :],
                    v[..., start:end, :],
                    g[..., start:end, :],
                    b[..., start:end],
                    scale,
                    not disable_recompute,
                )
                for start, end in segments
            ],
            dim=-2,
        )
    return out.transpose(1, 2).to(output_dtype), None


def causal_conv1d(
    x,
    weight,
    bias=None,
    initial_state=None,
    output_final_state=False,
    activation="silu",
    backend="triton",
    cu_seqlens=None,
    cp_context=None,
):
    """Depthwise causal training convolution with explicit document boundaries."""
    if initial_state is not None or output_final_state or cp_context is not None:
        raise NotImplementedError("basic convolution supports fresh CP1 training only")
    if activation != "silu" or backend not in ("triton", "cuda"):
        raise ValueError("unsupported upstream convolution contract")
    if (
        x.ndim != 3
        or weight.ndim != 2
        or weight.shape[0] != x.shape[-1]
        or weight.shape[1] < 1
    ):
        raise ValueError("expected x[B,T,C] and weight[C,K] with K >= 1")
    if bias is not None and bias.shape != (x.shape[-1],):
        raise ValueError("expected bias[C]")
    operands = (x, weight) if bias is None else (x, weight, bias)
    if not all(t.is_floating_point() for t in operands):
        raise TypeError("floating convolution inputs required")
    if not all(t.device == x.device for t in operands):
        raise ValueError("all convolution operands must share a device")
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32

    def run(value):
        if value.shape[1] == 0:
            return value
        # Explicit FP32 island; native autocast must not lower convolution weights.
        with torch.autocast(device_type=x.device.type, enabled=False):
            result = F.conv1d(
                value.to(dtype).transpose(1, 2),
                weight.to(dtype).unsqueeze(1),
                None if bias is None else bias.to(dtype),
                padding=weight.shape[1] - 1,
                groups=x.shape[-1],
            )[..., : value.shape[1]]
            return F.silu(result).transpose(1, 2).to(x.dtype)

    segments = _segments(cu_seqlens, x.shape[0], x.shape[1])
    return (
        run(x)
        if segments is None
        else torch.cat([run(x[:, a:b]) for a, b in segments], dim=1)
    ), None


class RMSNormGated(nn.Module):
    weight: nn.Parameter | None
    bias: nn.Parameter | None

    """Unfused FLA-compatible Kimi norm; weight remains in its FP32 FSDP holder."""

    def __init__(
        self,
        hidden_size,
        elementwise_affine=True,
        eps=1e-5,
        activation="swish",
        device=None,
        dtype=None,
    ):
        super().__init__()
        if activation not in ("swish", "silu", "sigmoid"):
            raise ValueError("unsupported gate activation")
        self.hidden_size, self.elementwise_affine = hidden_size, elementwise_affine
        self.eps, self.activation = eps, activation
        self.register_parameter(
            "weight",
            (
                nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))
                if elementwise_affine
                else None
            ),
        )
        self.register_parameter("bias", None)

    def reset_parameters(self):
        if self.weight is not None:
            nn.init.ones_(self.weight)

    def forward(self, x, g, residual=None, prenorm=False, residual_in_fp32=False):
        if residual is not None or prenorm or residual_in_fp32:
            raise NotImplementedError(
                "Kimi basic norm supports the no-residual call only"
            )
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=x.device.type, enabled=False):
            value = x.to(dtype)
            value = value * torch.rsqrt(
                value.square().mean(-1, keepdim=True) + self.eps
            )
            if self.weight is not None:
                value = value * self.weight.to(dtype)
            gate = (
                g.to(dtype).sigmoid()
                if self.activation == "sigmoid"
                else F.silu(g.to(dtype))
            )
            return (value * gate).to(x.dtype)
