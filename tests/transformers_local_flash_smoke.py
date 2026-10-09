"""Explicit hardware acceptance of the ordinary Transformers FA2 bridge.

Run with MUSA_VISIBLE_DEVICES=<idle card> TORCH_DEVICE_BACKEND_AUTOLOAD=1.
References use the quantized inputs on CPU double, including bottom-right
causal masks. This does not validate paged KV cache or distributed attention.
"""

from __future__ import annotations

import json

import torch
import torch_musa  # noqa: F401
from torch.utils.checkpoint import checkpoint

import training_musa_adaptor as tma

tma.install()
from transformers import modeling_flash_attention_utils as fa  # noqa: E402


def reference(q, k, v, causal=False, scale=0.17, window=(-1, -1), softcap=0.0):
    q, k, v = (t.transpose(0, 1) for t in (q, k, v))
    k = k.repeat_interleave(q.shape[0] // k.shape[0], dim=0)
    v = v.repeat_interleave(q.shape[0] // v.shape[0], dim=0)
    logits = (q @ k.transpose(-1, -2)) * scale
    if softcap:
        logits = softcap * (logits / softcap).tanh()
    nq, nk = q.shape[-2], k.shape[-2]
    row = torch.arange(nq, device="cpu")[:, None] + nk - nq
    col = torch.arange(nk, device="cpu")[None, :]
    mask = torch.ones(nq, nk, dtype=torch.bool, device="cpu")
    if causal:
        mask &= col <= row
    if window[0] >= 0:
        mask &= col >= row - window[0]
    if window[1] >= 0:
        mask &= col <= row + window[1]
    probs = logits.masked_fill(~mask, float("-inf")).softmax(-1)
    probs = probs.masked_fill(~mask.any(-1)[None, :, None], 0)
    return (probs @ v).transpose(0, 1)


def numerical():
    (dense, varlen, kv, _, _), _ = fa.lazy_import_flash_attention("flash_attention_2")
    assert kv is None
    records = []
    for dtype in (torch.float16, torch.bfloat16):
        cases = [
            ("narrow", d, [5, 5], [5, 5], False, False) for d in (4, 8, 12, 16, 32, 48)
        ]
        cases += [
            ("mla_scale", 48, [5, 5], [7, 7], False, True),
            ("mla_decode", 48, [1, 1], [7, 7], False, True),
            ("mla_packed", 48, [3, 5], [5, 7], True, True),
            ("mla_zero_rows", 48, [5, 7], [3, 5], True, True),
            ("dense", 128, [7, 7], [7, 7], False, False),
            ("causal_gqa", 64, [5, 5], [7, 7], False, True),
            ("decode", 64, [1, 1], [7, 7], False, True),
            ("packed_gqa", 64, [3, 5], [5, 7], True, True),
            ("empty_member", 64, [0, 5], [0, 7], True, True),
            ("zero_rows", 64, [5, 7], [3, 5], True, True),
            ("window_softcap", 64, [3, 5], [5, 7], True, True),
        ]
        cases += [
            (name, 12, lq, lk, packed, causal)
            for name, dim, lq, lk, packed, causal in cases
            if dim == 48 and name.startswith("mla_")
        ]
        for name, dim, lq, lk, packed, causal in cases:
            print("START", name, dim, str(dtype), flush=True)
            torch.manual_seed(891)
            shape_q = (sum(lq), 4, dim) if packed else (2, lq[0], 4, dim)
            shape_k = (sum(lk), 2, dim) if packed else (2, lk[0], 2, dim)
            host = [
                torch.randn(s, device="cpu").to(dtype).double().requires_grad_()
                for s in (shape_q, shape_k, shape_k)
            ]
            dev = [
                x.detach().to(device="musa", dtype=dtype).requires_grad_() for x in host
            ]
            if dim in (12, 48) and not packed:
                dev = [
                    x.detach()
                    .transpose(1, 2)
                    .contiguous()
                    .transpose(1, 2)
                    .requires_grad_()
                    for x in dev
                ]
            window = (2, 0) if name == "window_softcap" else (-1, -1)
            cap = 2.0 if name == "window_softcap" else 0.0
            default_scale = dim in (12, 48) and name != "mla_scale"
            scale = dim**-0.5 if default_scale else 0.17
            kw = dict(
                causal=causal,
                softmax_scale=None if default_scale else scale,
                window_size=window,
                softcap=cap,
                deterministic=True,
            )
            if packed:
                cq, ck = [0], [0]
                for x, y in zip(lq, lk, strict=True):
                    cq.append(cq[-1] + x)
                    ck.append(ck[-1] + y)
                offsets = [
                    torch.tensor(c, device="musa", dtype=torch.int32) for c in (cq, ck)
                ]
                actual = varlen(*dev, *offsets, max(lq), max(lk), **kw)
                expected = torch.cat(
                    [
                        reference(
                            host[0][cq[i] : cq[i + 1]],
                            host[1][ck[i] : ck[i + 1]],
                            host[2][ck[i] : ck[i + 1]],
                            causal,
                            scale,
                            window,
                            cap,
                        )
                        for i in range(2)
                    ]
                )
            else:
                actual = dense(*dev, **kw)
                expected = torch.stack(
                    [
                        reference(*(x[i] for x in host), causal, scale, window, cap)
                        for i in range(2)
                    ]
                )
            tol = 0.005 if dtype == torch.float16 else 0.04
            torch.testing.assert_close(
                actual.cpu().double(), expected, atol=tol, rtol=tol
            )
            grad = torch.randn_like(actual)
            actual.backward(grad)
            expected.backward(grad.cpu().double())
            for got, ref in zip(dev, host, strict=True):
                torch.testing.assert_close(
                    got.grad.cpu().double(), ref.grad, atol=tol, rtol=tol
                )
            again = (
                varlen(*dev, *offsets, max(lq), max(lk), **kw)
                if packed
                else dense(*dev, **kw)
            )
            repeated = torch.autograd.grad(again, dev, grad)
            for got, ref in zip(repeated, dev, strict=True):
                torch.testing.assert_close(got, ref.grad, atol=0, rtol=0)
            records.append(
                dict(
                    name=name,
                    width=dim,
                    dtype=str(dtype),
                    output_max_error=(
                        actual.detach().cpu().double() - expected.detach()
                    )
                    .abs()
                    .max()
                    .item(),
                    status="passed",
                )
            )
            print(json.dumps(records[-1]), flush=True)
    print("NUMERICAL", json.dumps(records), flush=True)


def checkpoint_training_and_rejections(width=8):
    torch.manual_seed(70)
    start = [
        torch.randn(2, 5, 4, width, device="musa", dtype=torch.float32) * 0.1
        for _ in range(3)
    ]
    all_runs = []
    for recompute in (False, True):
        values = [torch.nn.Parameter(x.clone()) for x in start]
        opt = torch.optim.Adam(values, lr=0.001)
        torch.manual_seed(86)
        torch.musa.manual_seed(86)
        losses = []

        def forward(*args):
            result = fa._flash_attention_forward(
                *(arg.to(torch.float16) for arg in args),
                attention_mask=None,
                query_length=5,
                is_causal=True,
                deterministic=True,
                attn_implementation="flash_attention_2",
            )
            return torch.nn.functional.dropout(result, p=0.2, training=True)

        for _ in range(3):
            opt.zero_grad()
            output = (
                checkpoint(forward, *values, use_reentrant=False)
                if recompute
                else forward(*values)
            )
            loss = output.float().square().mean()
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        all_runs.append((values, losses, torch.musa.get_rng_state()))
    for expected, actual in zip(
        all_runs[0][0] + all_runs[0][1], all_runs[1][0] + all_runs[1][1], strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(all_runs[0][2], all_runs[1][2])
    before = torch.musa.get_rng_state()
    try:
        fa._flash_attention_forward(
            *(arg.to(torch.float16) for arg in start),
            attention_mask=None,
            query_length=5,
            is_causal=False,
            dropout=0.1,
            attn_implementation="flash_attention_2",
        )
    except NotImplementedError as exc:
        assert "dropout" in str(exc)
    else:
        raise AssertionError("nonzero FA2 dropout was silently discarded")
    assert torch.equal(before, torch.musa.get_rng_state())
    print(
        f"CHECKPOINT width={width}: Adam parameters/loss/RNG identical over three steps; dropout rejection preserves RNG",
        flush=True,
    )


if __name__ == "__main__":
    numerical()
    for width in (8, 12, 48):
        checkpoint_training_and_rejections(width)
