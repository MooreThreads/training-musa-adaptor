"""FlexAttention value tails: independent CPU values/gradients and cache reuse."""

import argparse

import torch

from training_musa_adaptor.backends.torch_cuda import ensure_cuda_compat


def make_mask(mode):
    def mask_mod(b, h, q, k):
        allowed = q >= k
        return allowed & (q != 2) if mode == "empty_row" else allowed

    return mask_mod


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=int)
    parser.add_argument("--dtype", choices=("fp32", "fp16", "bf16"))
    parser.add_argument("--boundaries", action="store_true")
    parser.add_argument("--expect-cache-hit", action="store_true")
    args = parser.parse_args()
    ensure_cuda_compat()
    from torch._dynamo.utils import counters
    from torch._inductor.kernel.flex import common, flex_decoding
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    owner = flex_decoding.flex_decoding_template
    source = "".join(
        common.load_template(name) for name in ("flex_decode", "utilities", "common")
    )
    expected_template = owner.template.environment.from_string(
        source.replace(
            "acc = acc.reshape(G, BLOCK_M_PER_HQ, V_HEAD_DIM)",
            "acc = acc.reshape(G, BLOCK_M_PER_HQ, V_HEAD_DIM_ROUNDED)",
        )
    )
    assert (
        owner.template.root_render_func.__code__
        == expected_template.root_render_func.__code__
    )

    if args.boundaries:
        from torch._inductor.exc import InductorError

        for qk_dim, v_dim in ((3, 16), (4, 16), (8, 16), (16, 3), (16, 4), (16, 8)):
            torch.compiler.reset()
            inputs = [
                torch.ones(shape, device="musa")
                for shape in ((1, 1, 2, qk_dim), (1, 1, 3, qk_dim), (1, 1, 3, v_dim))
            ]
            try:
                torch.compile(flex_attention, fullgraph=True)(*inputs)
            except InductorError as error:
                assert "must be at least 16" in str(error), str(error)
            else:
                raise AssertionError("native minimum-head rejection was lost")
            print(f"PASS native rejection qk={qk_dim} v={v_dim}", flush=True)
        return

    cases = [
        (16, 16, 2, 2, 5, 13, "dense", torch.float32),
        (18, 18, 2, 2, 5, 13, "dense", torch.float32),
        (16, 18, 4, 2, 7, 17, "dense", torch.float32),
        (18, 32, 4, 2, 9, 17, "causal", torch.float32),
        (32, 33, 4, 2, 5, 139, "dense", torch.float32),
        (18, 18, 4, 2, 129, 133, "causal", torch.float32),
        (18, 18, 2, 2, 5, 13, "causal", torch.float16),
        (18, 18, 2, 2, 5, 13, "causal", torch.bfloat16),
        (18, 18, 2, 2, 5, 13, "empty_row", torch.float32),
        (18, 18, 4, 2, 1, 13, "dense", torch.float32),
    ]
    for index, (qk_dim, v_dim, heads, kv_heads, q_len, k_len, mode, dtype) in enumerate(
        cases
    ):
        if args.case is not None and index != args.case:
            continue
        if (
            args.dtype
            and dtype
            != {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[
                args.dtype
            ]
        ):
            continue
        torch.compiler.reset()
        torch.manual_seed(71 + index)

        mask_mod = make_mask(mode)

        def score_mod(score, b, h, q, k):
            return score + (q - k) * 0.01 + (h % 2) * k * 0.003

        block = (
            None
            if mode == "dense"
            else create_block_mask(mask_mod, 2, 1, q_len, k_len, device="musa")
        )
        compiled = torch.compile(flex_attention, fullgraph=True)
        scale = 0.23
        counts = []
        for _repeat in range(2):
            inputs = [
                (torch.randn(shape, device="musa", dtype=dtype) * 0.2).requires_grad_()
                for shape in (
                    (2, heads, q_len, qk_dim),
                    (2, kv_heads, k_len, qk_dim),
                    (2, kv_heads, k_len, v_dim),
                )
            ]
            refs = [value.detach().cpu().double().requires_grad_() for value in inputs]
            result = compiled(
                *inputs,
                block_mask=block,
                score_mod=score_mod,
                scale=scale,
                enable_gqa=heads != kv_heads,
            )
            q, k, v = refs
            k = k.repeat_interleave(heads // kv_heads, dim=1)
            v = v.repeat_interleave(heads // kv_heads, dim=1)
            q_index = torch.arange(q_len)[None, None, :, None]
            k_index = torch.arange(k_len)[None, None, None, :]
            h_index = torch.arange(heads)[None, :, None, None]
            scores = q @ k.transpose(-1, -2) * scale
            scores = (
                scores + (q_index - k_index) * 0.01 + (h_index % 2) * k_index * 0.003
            )
            if mode != "dense":
                allowed = q_index >= k_index
                if mode == "empty_row":
                    allowed = allowed & (q_index != 2)
                scores = scores.masked_fill(~allowed, float("-inf"))
                safe = allowed.any(dim=-1, keepdim=True)
                scores = torch.where(safe, scores, torch.zeros_like(scores))
                probabilities = torch.softmax(scores, dim=-1) * safe
            else:
                probabilities = torch.softmax(scores, dim=-1)
            expected = probabilities @ v
            upstream = torch.randn_like(result)
            result.backward(upstream)
            expected.backward(upstream.cpu().double())
            torch.testing.assert_close(result.cpu(), expected.detach().to(dtype))
            for actual, reference in zip(inputs, refs, strict=True):
                torch.testing.assert_close(actual.grad.cpu(), reference.grad.to(dtype))
            counts.append(counters["stats"]["unique_graphs"])
        assert counts[0] == counts[1], counts
        print(
            f"PASS case={index} qk={qk_dim} v={v_dim} heads={heads}/{kv_heads} seq={q_len}/{k_len} mask={mode} dtype={dtype} forward/backward/reuse",
            flush=True,
        )

    hits = (
        counters["aot_autograd"]["autograd_cache_hit"]
        + counters["inductor"]["fxgraph_cache_hit"]
    )
    print(f"persistent graph cache hits={hits}", flush=True)
    if args.expect_cache_hit:
        assert hits > 0, dict(counters)


if __name__ == "__main__":
    main()
