"""Tiled MUSA attention for the audited HF FA2 feature adapter.

Online softmax stores only output/LSE, never a full attention matrix. Independent
Q and KV backward grids avoid atomic gradient reductions for deterministic GQA.
Offsets stay on device. Softcap is applied before bottom-right causal/window
masking and its derivative is included in both Q/K gradients.

The adapter checks tensor/option metadata before selecting this backend. Packed
cumulative lengths and their maxima must satisfy the native FA2 data contract.
Inputs are made contiguous locally; offsets remain device resident.
"""

import torch
import triton as tr
import triton.language as tl


@tr.jit
def scores(
    q,
    k,
    m,
    n,
    nq,
    nk,
    SCALE: tl.constexpr,
    CAP: tl.constexpr,
    CAUSAL: tl.constexpr,
    WL: tl.constexpr,
    WR: tl.constexpr,
):
    s = tl.dot(q, k) * SCALE
    t = tl.full(s.shape, 0, tl.float32)
    if CAP > 0:
        t = 2.0 / (1.0 + tl.exp(2.0 * (-s / CAP))) - 1.0
        s = CAP * t
    valid = (m[:, None] < nq) & (n[None, :] < nk)
    if CAUSAL:
        valid = valid & (n[None, :] <= m[:, None] + nk - nq)
    if WL >= 0:
        valid = valid & (n[None, :] >= m[:, None] + nk - nq - WL)
    if WR >= 0:
        valid = valid & (n[None, :] <= m[:, None] + nk - nq + WR)
    return tl.where(valid, s, float("-inf")), t


@tr.jit
def forward(
    Q,
    K,
    V,
    CQ,
    CK,
    OUT,
    OF,
    L,
    H: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    SCALE: tl.constexpr,
    CAP: tl.constexpr,
    CAUSAL: tl.constexpr,
    WL: tl.constexpr,
    WR: tl.constexpr,
    B: tl.constexpr,
):
    pid, h, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    qs = tl.load(CQ + b).to(tl.int64)
    ks = tl.load(CK + b).to(tl.int64)
    nq = tl.load(CQ + b + 1) - qs
    nk = tl.load(CK + b + 1) - ks
    m = pid * B + tl.arange(0, B)
    d = tl.arange(0, BD)
    q = tl.load(
        Q + (qs + m[:, None]) * H * D + h * D + d[None, :],
        (m[:, None] < nq) & (d[None, :] < D),
        0,
    )
    mx = tl.full((B,), float("-inf"), tl.float32)
    den = tl.full((B,), 0, tl.float32)
    acc = tl.full((B, BD), 0, tl.float32)
    for start in range(0, tl.cdiv(nk, B)):
        n = start * B + tl.arange(0, B)
        k = tl.load(
            K + (ks + n[None, :]) * HK * D + (h // (H // HK)) * D + d[:, None],
            (n[None, :] < nk) & (d[:, None] < D),
            0,
        )
        v = tl.load(
            V + (ks + n[:, None]) * HK * D + (h // (H // HK)) * D + d[None, :],
            (n[:, None] < nk) & (d[None, :] < D),
            0,
        )
        s, _ = scores(q, k, m, n, nq, nk, SCALE, CAP, CAUSAL, WL, WR)
        new = tl.maximum(mx, tl.max(s, 1))
        safe = tl.where(new == float("-inf"), 0, new)
        alpha = tl.exp(mx - safe)
        p = tl.exp(s - safe[:, None])
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        den = den * alpha + tl.sum(p, 1)
        mx = new
    result = acc / tl.where(den > 0, den, 1)[:, None]
    ptr = (qs + m[:, None]) * H * D + h * D + d[None, :]
    mask = (m[:, None] < nq) & (d[None, :] < D)
    tl.store(OUT + ptr, result, mask)
    tl.store(OF + ptr, result, mask)
    tl.store(
        L + (qs + m) * H + h, tl.where(den > 0, mx + tl.log(den), float("inf")), m < nq
    )


@tr.jit
def backward_q(
    Q,
    K,
    V,
    CQ,
    CK,
    OF,
    L,
    GO,
    DQ,
    H: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    SCALE: tl.constexpr,
    CAP: tl.constexpr,
    CAUSAL: tl.constexpr,
    WL: tl.constexpr,
    WR: tl.constexpr,
    B: tl.constexpr,
):
    pid, h, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    qs = tl.load(CQ + b).to(tl.int64)
    ks = tl.load(CK + b).to(tl.int64)
    nq = tl.load(CQ + b + 1) - qs
    nk = tl.load(CK + b + 1) - ks
    m = pid * B + tl.arange(0, B)
    d = tl.arange(0, BD)
    ptr = (qs + m[:, None]) * H * D + h * D + d[None, :]
    mask = (m[:, None] < nq) & (d[None, :] < D)
    q = tl.load(Q + ptr, mask, 0)
    go = tl.load(GO + ptr, mask, 0)
    of = tl.load(OF + ptr, mask, 0)
    delta = tl.sum(of * go.to(tl.float32), 1)
    lse = tl.load(L + (qs + m) * H + h, m < nq, float("inf"))
    dq = tl.full((B, BD), 0, tl.float32)
    for start in range(0, tl.cdiv(nk, B)):
        n = start * B + tl.arange(0, B)
        pk = (ks + n[:, None]) * HK * D + (h // (H // HK)) * D + d[None, :]
        mk = (n[:, None] < nk) & (d[None, :] < D)
        k = tl.load(K + pk, mk, 0)
        v = tl.load(V + pk, mk, 0)
        s, t = scores(q, tl.trans(k), m, n, nq, nk, SCALE, CAP, CAUSAL, WL, WR)
        p = tl.exp(s - lse[:, None])
        dp = tl.dot(go, tl.trans(v))
        ds = p * (dp - delta[:, None]) * SCALE
        if CAP > 0:
            ds = ds * (1.0 - t * t)
        dq += tl.dot(ds.to(k.dtype), k)
    tl.store(DQ + ptr, dq, mask)


@tr.jit
def backward_kv(
    Q,
    K,
    V,
    CQ,
    CK,
    OF,
    L,
    GO,
    DK,
    DV,
    H: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    SCALE: tl.constexpr,
    CAP: tl.constexpr,
    CAUSAL: tl.constexpr,
    WL: tl.constexpr,
    WR: tl.constexpr,
    B: tl.constexpr,
):
    pid, hk, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    qs = tl.load(CQ + b).to(tl.int64)
    ks = tl.load(CK + b).to(tl.int64)
    nq = tl.load(CQ + b + 1) - qs
    nk = tl.load(CK + b + 1) - ks
    n = pid * B + tl.arange(0, B)
    d = tl.arange(0, BD)
    pk = (ks + n[:, None]) * HK * D + hk * D + d[None, :]
    mk = (n[:, None] < nk) & (d[None, :] < D)
    k = tl.load(K + pk, mk, 0)
    v = tl.load(V + pk, mk, 0)
    dk = tl.full((B, BD), 0, tl.float32)
    dv = tl.full((B, BD), 0, tl.float32)
    for group in range(H // HK):
        h = hk * (H // HK) + group
        for start in range(0, tl.cdiv(nq, B)):
            m = start * B + tl.arange(0, B)
            ptr = (qs + m[:, None]) * H * D + h * D + d[None, :]
            mask = (m[:, None] < nq) & (d[None, :] < D)
            q = tl.load(Q + ptr, mask, 0)
            go = tl.load(GO + ptr, mask, 0)
            of = tl.load(OF + ptr, mask, 0)
            delta = tl.sum(of * go.to(tl.float32), 1)
            lse = tl.load(L + (qs + m) * H + h, m < nq, float("inf"))
            s, t = scores(q, tl.trans(k), m, n, nq, nk, SCALE, CAP, CAUSAL, WL, WR)
            p = tl.exp(s - lse[:, None])
            dp = tl.dot(go, tl.trans(v))
            ds = p * (dp - delta[:, None]) * SCALE
            if CAP > 0:
                ds = ds * (1.0 - t * t)
            dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
            dv += tl.dot(tl.trans(p.to(go.dtype)), go)
    tl.store(DK + pk, dk, mk)
    tl.store(DV + pk, dv, mk)


class TiledFlash(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cq, ck, maxq, maxk, scale, cap, causal, wl, wr):
        q, k, v = [x.contiguous() for x in (q, k, v)]
        h, d = q.shape[1:]
        hk = k.shape[1]
        batch = cq.numel() - 1
        o = torch.empty_like(q)
        of = torch.empty(q.shape, device=q.device, dtype=torch.float32)
        lse = torch.empty(q.shape[:2], device=q.device, dtype=torch.float32)
        meta = dict(
            H=h,
            HK=hk,
            D=d,
            BD=max(64, tr.next_power_of_2(d)),
            SCALE=scale,
            CAP=cap,
            CAUSAL=causal,
            WL=wl,
            WR=wr,
            B=32,
        )
        forward[(tr.cdiv(maxq, 32), h, batch)](q, k, v, cq, ck, o, of, lse, **meta)
        ctx.save_for_backward(q, k, v, cq, ck, of, lse)
        ctx.meta = meta
        ctx.sizes = maxq, maxk, batch
        return o

    @staticmethod
    def backward(ctx, go):
        q, k, v, cq, ck, of, lse = ctx.saved_tensors
        go = go.contiguous()
        maxq, maxk, batch = ctx.sizes
        dq, dk, dv = [torch.empty_like(x) for x in (q, k, v)]
        backward_q[(tr.cdiv(maxq, 32), q.shape[1], batch)](
            q, k, v, cq, ck, of, lse, go, dq, **ctx.meta
        )
        backward_kv[(tr.cdiv(maxk, 32), k.shape[1], batch)](
            q, k, v, cq, ck, of, lse, go, dk, dv, **ctx.meta
        )
        return dq, dk, dv, None, None, None, None, None, None, None, None, None
