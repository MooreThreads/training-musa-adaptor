"""Checkpoint, compile and native graph checks for the candidate tiled backend."""

import argparse

import torch
from torch.utils.checkpoint import checkpoint

from training_musa_adaptor.backends.flash_attention import TiledFlash


def reference(inputs):
    qs, ks = (35, 1, 67), (67, 129, 35)
    qparts, kparts, vparts = (
        value.split(lengths)
        for value, lengths in zip(inputs, (qs, ks, ks), strict=True)
    )
    result = []
    for q, k, v in zip(qparts, kparts, vparts, strict=True):
        nq, nk = q.shape[0], k.shape[0]
        q = q.transpose(0, 1)
        k, v = (value.transpose(0, 1).repeat_interleave(2, 0) for value in (k, v))
        scores = 2.0 * (q @ k.transpose(-1, -2) * 0.125 / 2.0).tanh()
        row, col = torch.arange(nq)[:, None] + nk - nq, torch.arange(nk)[None, :]
        mask = (col <= row) & (col >= row - 13)
        safe = mask.any(-1, keepdim=True)
        scores = scores.masked_fill(~mask, float("-inf"))
        probabilities = torch.where(safe, scores, 0.0).softmax(-1) * safe
        result.append((probabilities @ v).transpose(0, 1))
    return torch.cat(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=("capture", "compile", "checkpoint", "checkpoint_reentrant")
    )
    parser.add_argument("dtype", choices=("float16", "bfloat16"))
    parser.add_argument("--dispatch", action="store_true")
    args = parser.parse_args()
    dtype = getattr(torch, args.dtype)
    tolerance = 0.005 if dtype == torch.float16 else 0.04
    torch.manual_seed(442)
    inputs = [
        torch.randn(shape, device="musa", dtype=dtype, requires_grad=True)
        for shape in ((103, 4, 64), (231, 2, 64), (231, 2, 64))
    ]
    cq = torch.tensor([0, 35, 36, 103], device="musa", dtype=torch.int32)
    ck = torch.tensor([0, 67, 196, 231], device="musa", dtype=torch.int32)
    incoming = torch.randn_like(inputs[0])

    if args.dispatch:
        from transformers import modeling_flash_attention_utils as fa

        import training_musa_adaptor as adaptor

        (_, packed, *_), _ = fa.lazy_import_flash_attention("flash_attention_2")
        assert adaptor.is_applied("transformers.flash-attention.fa2-features.musa")

        def attention(q, k, v):
            return packed(
                q,
                k,
                v,
                cq,
                ck,
                67,
                129,
                softmax_scale=0.125,
                softcap=2.0,
                causal=True,
                window_size=(13, 2),
                deterministic=True,
            )

    else:

        def attention(q, k, v):
            return TiledFlash.apply(q, k, v, cq, ck, 67, 129, 0.125, 2.0, True, 13, 2)

    if args.mode == "compile":
        from torch._dynamo.utils import counters

        assert not torch._dynamo.config.suppress_errors
        graphs_before = counters["stats"]["unique_graphs"]
        attention = torch.compile(attention, fullgraph=True)

    def call():
        if args.mode == "checkpoint_reentrant":
            for value in inputs:
                value.grad = None
            output = checkpoint(attention, *inputs, use_reentrant=True)
            output.backward(incoming)
            return output, tuple(value.grad for value in inputs)
        output = (
            checkpoint(attention, *inputs, use_reentrant=False)
            if args.mode == "checkpoint"
            else attention(*inputs)
        )
        return output, torch.autograd.grad(output, inputs, incoming)

    if args.mode == "capture":
        stream = torch.musa.Stream()
        stream.wait_stream(torch.musa.current_stream())
        with torch.musa.stream(stream):
            for _ in range(3):
                call()
        torch.musa.current_stream().wait_stream(stream)
        torch.musa.synchronize()
        graph = torch.musa.MUSAGraph()
        with torch.musa.graph(graph):
            output, gradients = call()
    for iteration in range(2):
        with torch.no_grad():
            for value in inputs:
                value.copy_(torch.randn_like(value))
            incoming.copy_(torch.randn_like(incoming))
        rng = torch.musa.get_rng_state()
        if args.mode == "capture":
            graph.replay()
        else:
            output, gradients = call()
        torch.musa.synchronize()
        torch.testing.assert_close(torch.musa.get_rng_state(), rng, atol=0, rtol=0)
        host = [value.detach().cpu().double().requires_grad_() for value in inputs]
        expected = reference(host)
        expected.backward(incoming.cpu().double())
        torch.testing.assert_close(
            output.cpu().double(), expected, atol=tolerance, rtol=tolerance
        )
        for actual, wanted in zip(gradients, host, strict=True):
            torch.testing.assert_close(
                actual.cpu().double(), wanted.grad, atol=tolerance, rtol=tolerance
            )
        print(
            "PASS", args.mode, args.dtype, iteration, "values/gradients/RNG", flush=True
        )

    if args.mode == "compile":
        assert counters["stats"]["unique_graphs"] > graphs_before
        print("PASS actual Dynamo graph recorded, suppress_errors disabled", flush=True)


if __name__ == "__main__":
    main()
