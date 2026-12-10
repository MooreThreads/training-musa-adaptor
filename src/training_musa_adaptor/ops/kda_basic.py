"""Differentiable KDA training primitives using ordinary PyTorch operations.

The delta-rule contract follows fla-core 0.4.2 (MIT), ``fla/ops/kda/naive.py``.
This implementation evaluates all 32-token causal blocks of a sequence together:
factored decayed Gram terms, one batched unit lower-triangular solve and a linear
state recursion across blocks; no FLA import, fused kernel, inference cache or
device fallback is used.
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


_BLOCK = 32
_SOLVE_TRIANGULAR_AVAILABLE: dict[str, bool] = {}


def _can_use_solve_triangular(device: torch.device) -> bool:
    """Probe whether ``torch.linalg.solve_triangular`` works on this device type."""
    key = device.type
    cached = _SOLVE_TRIANGULAR_AVAILABLE.get(key)
    if cached is not None:
        return cached
    try:
        with torch.no_grad():
            probe_a = torch.zeros((1, 1), dtype=torch.float32, device=device)
            probe_b = torch.zeros((1, 1), dtype=torch.float32, device=device)
            torch.linalg.solve_triangular(
                probe_a, probe_b, upper=False, unitriangular=True
            )
    except (RuntimeError, NotImplementedError):
        available = False
    else:
        available = True
    _SOLVE_TRIANGULAR_AVAILABLE[key] = available
    return available


def _solve_unit_lower_triangular_rows(
    lower: torch.Tensor, rhs: torch.Tensor
) -> torch.Tensor:
    """Exact forward substitution for ``(I + lower) @ x = rhs`` without CPU BLAS."""
    rows: list[torch.Tensor] = []
    for index in range(lower.shape[-2]):
        row = rhs[..., index : index + 1, :]
        if index:
            row = row - lower[..., index : index + 1, :index] @ torch.cat(rows, dim=-2)
        rows.append(row)
    return torch.cat(rows, dim=-2)


def _solve_unit_lower_triangular(
    lower: torch.Tensor, rhs: torch.Tensor
) -> torch.Tensor:
    """Solve ``(I + lower) @ x = rhs`` with a BLAS-free fallback when unavailable."""
    if _can_use_solve_triangular(lower.device):
        return torch.linalg.solve_triangular(
            lower, rhs, upper=False, unitriangular=True
        )
    return _solve_unit_lower_triangular_rows(lower, rhs)


def _causal_products(q, k, cumulative):
    """Decayed causal Gram terms of every block; inputs are [..., 32, K].

    Returns ``kk`` (strictly lower) and ``qk`` (lower, with diagonal), both
    [..., 32, 32]; entry (i, j) is ``sum_d x[i, d] k[j, d] exp(c[i, d] - c[j, d])``
    with x = k or q.
    The triangle is filled by divide and conquer: for two adjacent halves and
    m = c at the last row of the lower half, the decay factors as
    ``exp(c_i - m) * exp(m - c_j)``, so each off-diagonal quadrant is one matmul of
    two [half, K] factors and no [32, 32, K] tensor is formed. Both exponents are
    exponents of causal pairs, so nothing is exponentiated that the pairwise
    formula would not exponentiate.
    """
    kk = k.new_zeros(*k.shape[:-1], 1, 1)
    qk = (q * k).sum(-1)[..., None, None]
    half = 1
    while half < _BLOCK:
        pairs = _BLOCK // (2 * half)
        c2, k2, q2 = (x.unflatten(-2, (pairs, 2, half)) for x in (cumulative, k, q))
        low_c, up_c = c2[..., 0, :, :], c2[..., 1, :, :]
        mid = low_c[..., -1:, :]
        right = k2[..., 0, :, :] * (mid - low_c).exp()
        up_decay = (up_c - mid).exp()
        left = torch.cat(
            [k2[..., 1, :, :] * up_decay, q2[..., 1, :, :] * up_decay], dim=-2
        )
        quadrant = left @ right.transpose(-1, -2)
        joined: list[torch.Tensor] = []
        for previous, lower_left in (
            (kk, quadrant[..., :half, :]),
            (qk, quadrant[..., half:, :]),
        ):
            split = previous.unflatten(-3, (pairs, 2))
            low, up = split[..., 0, :, :], split[..., 1, :, :]
            top = torch.cat([low, torch.zeros_like(low)], dim=-1)
            bottom = torch.cat([lower_left, up], dim=-1)
            joined.append(torch.cat([top, bottom], dim=-2))
        kk, qk = joined
        half *= 2
    return kk[..., 0, :, :], qk[..., 0, :, :]


def _segment_math(q, k, v, g, beta):
    """One fresh sequence of N full blocks; inputs are [B,H,N*32,D].

    Everything that does not depend on the running state is evaluated for all
    blocks at once. With ``updates = u0 - m @ state`` the block recursion is
    ``state' = f @ state + g0`` and the outputs are ``a @ state + o0``.
    """
    blocks = q.shape[-2] // _BLOCK
    qb, kb, vb, gb = (x.unflatten(-2, (blocks, _BLOCK)) for x in (q, k, v, g))
    bb = beta.unflatten(-1, (blocks, _BLOCK))[..., None]
    # A block's first gate cancels from every within-block interval and tail.
    relative = torch.cat(
        (torch.zeros_like(gb[..., :1, :]), gb[..., 1:, :]), dim=-2
    ).cumsum(-2)
    # Block 0 starts from a zero state, so its first gate has zero effect;
    # later blocks decay a non-zero incoming state across all 32 steps.
    inter_gb = gb.clone()
    inter_gb[:, :, 0, 0, :] = 0
    cumulative = inter_gb.cumsum(-2)
    kk, qk = _causal_products(qb, kb, relative)
    gate = cumulative.exp()
    width = vb.shape[-1]
    # (I + lower) @ updates = rhs with rhs = beta * (v - (k * gate) @ state), solved
    # for both right-hand sides at once. `lower` is strictly lower triangular and
    # the solver assumes a unit diagonal, so no identity is added.
    solved = _solve_unit_lower_triangular(
        bb * kk,
        torch.cat([bb * vb, bb * (kb * gate)], dim=-1),
    )
    u0, m = solved[..., :width], solved[..., width:]
    tail = (kb * (relative[..., -1:, :] - relative).exp()).transpose(-1, -2)
    a = qb * gate - qk @ m
    o0 = qk @ u0
    f = torch.diag_embed(cumulative[..., -1, :].exp()) - tail @ m
    g0 = tail @ u0
    state = q.new_zeros(q.shape[0], q.shape[1], q.shape[-1], width)
    states = [state]
    for f_n, g_n in zip(f.unbind(2)[:-1], g0.unbind(2)[:-1], strict=True):
        state = f_n @ state + g_n
        states.append(state)
    return (a @ torch.stack(states, dim=2) + o0).flatten(2, 3)


def _segment(q, k, v, g, beta):
    with torch.autocast(device_type=q.device.type, enabled=False):
        return _segment_math(q, k, v, g, beta)


def _dense(q, k, v, g, beta, scale, recompute):
    length = q.shape[-2]
    if length == 0:
        return v[..., :0, :]
    pad = -length % _BLOCK
    if pad:
        # A zero-padded tail (k = q = v = beta = g = 0) leaves the real rows unchanged.
        q, k, v, g = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v, g))
        beta = F.pad(beta, (0, pad))
    args = (q, k, v, g, beta)
    if recompute and torch.is_grad_enabled() and any(x.requires_grad for x in args):
        out = checkpoint(_segment, *args, use_reentrant=False, preserve_rng_state=False)
    else:
        out = _segment(*args)
    return out[..., :length, :] * scale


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
