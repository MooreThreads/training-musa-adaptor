"""Standalone packed attention values, gradients and repeatability reference."""

import argparse

import torch

from training_musa_adaptor.backends.flash_attention import TiledFlash as Flash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "kind",
        choices=(
            "softcap",
            "window",
            "both",
            "noncausal",
            "empty",
            "window_noncausal",
            "left_window",
            "right_window",
        ),
    )
    parser.add_argument("dtype", choices=("float16", "bfloat16"))
    parser.add_argument("width", type=int)
    parser.add_argument("--dispatch", action="store_true")
    parser.add_argument("--strided", action="store_true")
    args = parser.parse_args()
    kind, dtype, width = args.kind, getattr(torch, args.dtype), args.width
    qs, ks = ([35, 1, 67], [67, 129, 35])
    if kind == "empty":
        qs, ks = [0, 5, 35], [7, 0, 67]
    causal = kind not in (
        "noncausal",
        "window_noncausal",
        "left_window",
        "right_window",
    )
    cap = 2.0 if kind in ("softcap", "both") else 0.0
    window = (13, 2) if kind in ("window", "both", "window_noncausal") else (-1, -1)
    if kind == "left_window":
        window = (13, -1)
    elif kind == "right_window":
        window = (-1, 2)
    cq = [0]
    ck = [0]
    for q, k in zip(qs, ks, strict=True):
        cq.append(cq[-1] + q)
        ck.append(ck[-1] + k)
    torch.manual_seed(111)
    host = [
        torch.randn(s).to(dtype).double().requires_grad_()
        for s in ((sum(qs), 4, width), (sum(ks), 2, width), (sum(ks), 2, width))
    ]
    dev = [t.detach().to(device="musa", dtype=dtype).requires_grad_() for t in host]
    if args.strided:
        views = []
        for value in dev:
            view = torch.empty(
                (*value.shape[:-1], width * 2 + 1), device=value.device, dtype=dtype
            )[..., 1::2]
            view.copy_(value.detach())
            views.append(view.detach().requires_grad_())
        dev = views
    cu = [torch.tensor(x, device="musa", dtype=torch.int32) for x in (cq, ck)]
    if args.dispatch:
        from transformers import modeling_flash_attention_utils as fa

        import training_musa_adaptor as adaptor

        (_, packed, *_), _ = fa.lazy_import_flash_attention("flash_attention_2")
        assert adaptor.is_applied("transformers.flash-attention.fa2-features.musa")

        def compute():
            return packed(
                *dev,
                *cu,
                max(qs),
                max(ks),
                softmax_scale=width**-0.5,
                softcap=cap,
                causal=causal,
                window_size=window,
                deterministic=True,
            )

    else:

        def compute():
            return Flash.apply(
                *dev, *cu, max(qs), max(ks), width**-0.5, cap, causal, *window
            )

    y = compute()
    refs = []
    for i, (nq, nk) in enumerate(zip(qs, ks, strict=True)):
        q = host[0][cq[i] : cq[i + 1]].transpose(0, 1)
        k = host[1][ck[i] : ck[i + 1]].transpose(0, 1).repeat_interleave(2, 0)
        v = host[2][ck[i] : ck[i + 1]].transpose(0, 1).repeat_interleave(2, 0)
        scores = q @ k.transpose(-1, -2) * width**-0.5
        if cap:
            scores = cap * (scores / cap).tanh()
        row = torch.arange(nq)[:, None] + nk - nq
        col = torch.arange(nk)[None, :]
        mask = torch.ones(nq, nk, dtype=torch.bool)
        if causal:
            mask &= col <= row
        if window[0] >= 0:
            mask &= col >= row - window[0]
        if window[1] >= 0:
            mask &= col <= row + window[1]
        safe = mask.any(-1, keepdim=True)
        scores = scores.masked_fill(~mask, float("-inf"))
        scores = torch.where(safe, scores, 0.0)
        p = scores.softmax(-1) * safe
        refs.append((p @ v).transpose(0, 1))
    ref = torch.cat(refs)
    incoming = torch.randn_like(y)
    y.backward(incoming)
    ref.backward(incoming.cpu().double())
    tol = 0.005 if dtype == torch.float16 else 0.04
    for name, a, b in [("out", y, ref)] + [
        (n, a.grad, b.grad) for n, a, b in zip(("q", "k", "v"), dev, host, strict=True)
    ]:
        print(
            kind,
            str(dtype),
            width,
            name,
            "maxabs",
            (a.cpu().double() - b).abs().max().item(),
            flush=True,
        )
        torch.testing.assert_close(a.cpu().double(), b, atol=tol, rtol=tol)
    again = Flash.apply(
        *dev, *cu, max(qs), max(ks), width**-0.5, cap, causal, *window
    )
    gs = torch.autograd.grad(again, dev, incoming)
    for a, b in zip(gs, dev, strict=True):
        torch.testing.assert_close(a, b.grad, atol=0, rtol=0)
    print("PASS", kind, str(dtype), width, "forward backward deterministic", flush=True)


if __name__ == "__main__":
    main()
