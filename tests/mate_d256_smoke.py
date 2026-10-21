"""TE DotProductAttention with head dim 256 on a real device: mate is chosen
and forward + backward match an fp32 reference."""

import json

import torch

import training_musa_adaptor as adaptor


def reference(q, k, v, scale):
    # sbhd, GQA by repeat, causal, fp32
    hq, hk = q.shape[2], k.shape[2]
    qf, kf, vf = (t.detach().float().requires_grad_() for t in (q, k, v))
    qb, kb, vb = (t.permute(1, 2, 0, 3) for t in (qf, kf, vf))
    kb, vb = (t.repeat_interleave(hq // hk, dim=1) for t in (kb, vb))
    s = (qb @ kb.transpose(-1, -2)) * scale
    n = s.shape[-1]
    s = s.masked_fill(
        torch.ones(n, n, dtype=torch.bool, device=s.device).triu(1), float("-inf")
    )
    o = (s.softmax(-1) @ vb).permute(2, 0, 1, 3).reshape(q.shape[0], q.shape[1], -1)
    return o, (qf, kf, vf)


def relative(got, want):
    return ((got.float() - want).norm() / want.norm()).item()


def main():
    adaptor.install()
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise SystemExit(77)
    import transformer_engine.pytorch as te

    from training_musa_adaptor.ops.attention import dispatch_report

    hq, hk, d = 16, 4, 256
    attention = te.DotProductAttention(
        hq, d, num_gqa_groups=hk, attn_mask_type="causal", qkv_format="sbhd"
    )
    for seq in (240, 1024):
        torch.manual_seed(seq)
        q = torch.randn(
            seq, 2, hq, d, device="musa", dtype=torch.bfloat16, requires_grad=True
        )
        k = torch.randn(
            seq, 2, hk, d, device="musa", dtype=torch.bfloat16, requires_grad=True
        )
        v = torch.randn(
            seq, 2, hk, d, device="musa", dtype=torch.bfloat16, requires_grad=True
        )
        out = attention(q, k, v)
        dout = torch.randn_like(out)
        out.backward(dout)
        chosen = {site: r["implementation"] for site, r in dispatch_report().items()}
        assert "mate" in chosen.values(), chosen
        want, (qf, kf, vf) = reference(q, k, v, d**-0.5)
        want.backward(dout.float())
        errors = {
            "out": relative(out, want),
            "dq": relative(q.grad, qf.grad),
            "dk": relative(k.grad, kf.grad),
            "dv": relative(v.grad, vf.grad),
        }
        assert all(e < 1e-2 for e in errors.values()), (seq, errors)
        print(
            json.dumps(dict(seq=seq, implementation="mate", status="passed", **errors)),
            flush=True,
        )


if __name__ == "__main__":
    main()
