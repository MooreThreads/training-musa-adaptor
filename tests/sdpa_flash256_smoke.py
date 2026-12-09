"""Flash-only SDPA head256 against independent CPU attention."""

import json

import torch

import training_musa_adaptor as adaptor


def main():
    adaptor.install()
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise SystemExit(77)
    from torch.nn.attention import SDPBackend, sdpa_kernel

    torch.manual_seed(711)
    torch.set_num_threads(4)
    records = []
    for dtype, autocast in (
        (torch.float16, False),
        (torch.bfloat16, False),
        (torch.float32, True),
    ):
        for causal, length in ((True, 16), (False, 5)):
            q = torch.randn(
                1, 8, 16, 256, dtype=dtype, device="musa", requires_grad=True
            )
            k = torch.randn(
                1, 2, length, 256, dtype=dtype, device="musa", requires_grad=True
            )
            v = torch.randn_like(k, requires_grad=True)
            effective = torch.bfloat16 if autocast else dtype
            refs = [
                t.detach().to(effective).cpu().double().requires_grad_()
                for t in (q, k, v)
            ]
            cq, ck, cv = refs
            score = cq @ ck.repeat_interleave(4, 1).transpose(-1, -2) * 0.125
            if causal:
                score = score.masked_fill(
                    ~torch.ones(16, length, dtype=torch.bool).tril(), float("-inf")
                )
            ref = score.softmax(-1) @ cv.repeat_interleave(4, 1)
            rng = torch.musa.get_rng_state()
            with (
                sdpa_kernel(SDPBackend.FLASH_ATTENTION),
                torch.autocast("musa", dtype=torch.bfloat16, enabled=autocast),
            ):
                out = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, is_causal=causal, scale=0.125, enable_gqa=True
                )
            assert out.dtype == effective
            tol = 0.002 if effective == torch.float16 else 0.02
            torch.testing.assert_close(
                out.cpu().float(), ref.float(), rtol=tol, atol=tol
            )
            assert torch.equal(rng, torch.musa.get_rng_state())
            dy = torch.randn_like(out)
            out.backward(dy)
            ref.backward(dy.cpu().double())
            for t, r in zip((q, k, v), refs, strict=True):
                torch.testing.assert_close(
                    t.grad.cpu().float(),
                    r.grad.to(effective).float(),
                    rtol=0.03,
                    atol=0.03,
                )
            records.append(
                {"dtype": str(dtype), "autocast": autocast, "causal": causal}
            )
    torch.manual_seed(913)
    for enable_gqa in (True, False):
        dq = torch.randn(
            1, 8, 16, 256, dtype=torch.bfloat16, device="musa", requires_grad=True
        )
        dk = torch.randn(
            1, 2, 16, 256, dtype=torch.bfloat16, device="musa", requires_grad=True
        )
        dv = torch.randn_like(dk, requires_grad=True)
        refs = [t.detach().cpu().double().requires_grad_() for t in (dq, dk, dv)]
        cq, ck, cv = refs
        score = cq @ ck.repeat_interleave(4, 1).transpose(-1, -2) * 0.125
        score = score.masked_fill(
            ~torch.ones(16, 16, dtype=torch.bool).tril(), float("-inf")
        )
        ref = score.softmax(-1) @ cv.repeat_interleave(4, 1)
        out = torch.nn.functional.scaled_dot_product_attention(
            dq, dk, dv, is_causal=True, scale=0.125, enable_gqa=enable_gqa
        )
        torch.testing.assert_close(out.cpu().float(), ref.float(), rtol=0.02, atol=0.02)
        dy = torch.randn_like(out)
        out.backward(dy)
        ref.backward(dy.cpu().double())
        for t, r in zip((dq, dk, dv), refs, strict=True):
            torch.testing.assert_close(
                t.grad.cpu().float(),
                r.grad.float(),
                rtol=0.03,
                atol=0.03,
            )
    q, k, v = (t.detach().to(torch.float16) for t in (q, k, v))
    stream = torch.musa.Stream()
    stream.wait_stream(torch.musa.current_stream())
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        with torch.musa.stream(stream):
            for _ in range(3):
                torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, enable_gqa=True
                )
        torch.musa.current_stream().wait_stream(stream)
        graph = torch.musa.MUSAGraph()
        with torch.musa.graph(graph):
            captured = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, enable_gqa=True
            )
        q.mul_(0.5)
        graph.replay()
        torch.testing.assert_close(
            captured,
            torch.nn.functional.scaled_dot_product_attention(q, k, v, enable_gqa=True),
            rtol=0,
            atol=0,
        )
    print(
        json.dumps(
            {
                "cases": len(records),
                "forward_backward": True,
                "graph_exact": True,
                "default_context_rescue": True,
            }
        )
    )


if __name__ == "__main__":
    main()
