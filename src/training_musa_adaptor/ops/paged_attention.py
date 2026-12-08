"""Triton operator to repair nonfinite rows from MATE paged attention on S5000.

Actual paged attention runs in ``mate.mha_interface.flash_attn_varlen_func``;
this op only recomputes rows polluted by uninitialized KV cache slots.
"""

import triton
import triton.language as tl


@triton.jit
def _repair_rows(
    query,
    keys,
    values,
    offsets,
    lengths,
    pages,
    output,
    lse,
    q_s,
    q_h,
    q_d,
    k_p,
    k_s,
    k_h,
    k_d,
    v_p,
    v_s,
    v_h,
    v_d,
    c_s,
    length_s,
    table_b,
    table_p,
    o_s,
    o_h,
    o_d,
    lse_h,
    lse_s,
    batches,
    scale,
    left,
    GROUP: tl.constexpr,
    WIDTH: tl.constexpr,
    HAS_LSE: tl.constexpr,
    TILE: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    channels = tl.arange(0, WIDTH)
    dest = output + token * o_s + head * o_h + channels * o_d
    original = tl.load(dest).to(tl.float32)
    inf = float("inf")
    repair = (
        tl.max(((original != original) | (tl.abs(original) == inf)).to(tl.int32), 0)
        != 0
    )
    if HAS_LSE:
        report = lse + head * lse_h + token * lse_s
        old_lse = tl.load(report)
        repair = repair | (old_lse != old_lse) | (tl.abs(old_lse) == inf)

    if repair:
        # upper_bound on the end offsets also handles empty requests. Only a
        # row affected by nonfinite storage pays for the search and the scan.
        low = 0
        high = batches
        while low < high:
            middle = (low + high) // 2
            after = tl.load(offsets + (middle + 1) * c_s) <= token
            low = tl.where(after, middle + 1, low)
            high = tl.where(after, high, middle)
        batch = low
        active = batch < batches
        end_q = tl.load(offsets + (batch + 1) * c_s, mask=active, other=0)
        nkeys = tl.load(lengths + batch * length_s, mask=active, other=0)
        # Bottom-right causal alignment. end is exclusive.
        end = tl.where(active, nkeys + token - end_q + 1, 0)
        start = tl.where(left >= 0, tl.maximum(0, end - 1 - left), 0)
        q = tl.load(query + token * q_s + head * q_h + channels * q_d).to(tl.float32)
        maximum = -inf
        denominator = 0.0
        weighted = tl.full((WIDTH,), 0, tl.float32)
        invalid_score = 0
        cursor = start
        while cursor < end:
            pos = cursor + tl.arange(0, TILE)
            visible = pos < end
            page = tl.load(
                pages + batch * table_b + (pos // 256) * table_p,
                mask=visible,
                other=0,
            ).to(tl.int64)
            lane = pos % 256
            kptr = keys + page * k_p + lane * k_s + (head // GROUP) * k_h
            vptr = values + page * v_p + lane * v_s + (head // GROUP) * v_h
            k = tl.load(
                kptr[:, None] + channels[None, :] * k_d,
                mask=visible[:, None],
                other=0.0,
            ).to(tl.float32)
            v = tl.load(
                vptr[:, None] + channels[None, :] * v_d,
                mask=visible[:, None],
                other=0.0,
            ).to(tl.float32)
            logits = tl.sum(k * q[None, :], 1) * scale
            invalid_score |= tl.max(((logits != logits) & visible).to(tl.int32), 0)
            logits = tl.where(visible, logits, -inf)
            next_max = tl.maximum(maximum, tl.max(logits, 0))
            prior = tl.exp(maximum - next_max)
            weight = tl.where(visible, tl.exp(logits - next_max), 0.0)
            weighted = weighted * prior + tl.sum(weight[:, None] * v, 0)
            denominator = denominator * prior + tl.sum(weight, 0)
            maximum = next_max
            cursor += TILE
        value = tl.where(end > start, weighted / denominator, 0.0)
        tl.store(dest, tl.where(invalid_score != 0, float("nan"), value))
        if HAS_LSE:
            normalizer = tl.where(end > start, maximum + tl.log(denominator), inf)
            tl.store(report, tl.where(invalid_score != 0, float("nan"), normalizer))


def repair_nonfinite(q, k, v, cu_q, lengths, pages, out, lse, scale, window_left):
    if q.size(0) == 0:
        return
    width = q.size(-1)
    _repair_rows[(q.size(0), q.size(1))](
        q,
        k,
        v,
        cu_q,
        lengths,
        pages,
        out,
        lse if lse is not None else out,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        cu_q.stride(0),
        lengths.stride(0),
        *pages.stride(),
        *out.stride(),
        *(lse.stride() if lse is not None else (0, 0)),
        pages.size(0),
        width**-0.5 if scale is None else scale,
        window_left,
        GROUP=q.size(1) // k.size(2),
        WIDTH=width,
        HAS_LSE=lse is not None,
        TILE=32,
    )
