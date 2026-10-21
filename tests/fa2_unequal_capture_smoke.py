"""Native unequal FA2 graph replay, with independent CPU values and gradients."""

import argparse

import torch
from fa2_unequal_smoke import reference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), required=True)
    args = parser.parse_args()
    from transformers import modeling_flash_attention_utils as fa

    import training_musa_adaptor as adaptor

    (dense, varlen, *_), _ = fa.lazy_import_flash_attention("flash_attention_2")
    assert adaptor.is_applied("transformers.flash-attention.fa2-dense-unequal.musa")
    assert dense.__wrapped__.__module__ == "flash_attn.flash_attn_interface"
    assert varlen.__module__ == "flash_attn.flash_attn_interface"
    dtype = getattr(torch, args.dtype)
    tolerance = 0.005 if dtype == torch.float16 else 0.04
    cases = ((1, 7, True), (3, 7, True), (7, 3, True), (3, 7, False))
    for width in (12, 128):
        for nq, nk, causal in cases:
            torch.manual_seed(772)
            inputs = [
                torch.randn(shape, device="musa", dtype=dtype, requires_grad=True)
                for shape in (
                    (2, nq, 4, width),
                    (2, nk, 2, width),
                    (2, nk, 2, width),
                )
            ]
            incoming = torch.randn(2, nq, 4, width, device="musa", dtype=dtype)

            def call(inputs=inputs, causal=causal, incoming=incoming):
                output = dense(*inputs, causal=causal, deterministic=True)
                return output, torch.autograd.grad(output, inputs, incoming)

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
            for replay in range(2):
                with torch.no_grad():
                    for value in inputs:
                        value.copy_(torch.randn_like(value))
                    incoming.copy_(torch.randn_like(incoming))
                graph.replay()
                torch.musa.synchronize()
                host = [
                    value.detach().cpu().double().requires_grad_() for value in inputs
                ]
                expected = reference(host, causal, width**-0.5)
                expected.backward(incoming.cpu().double())
                torch.testing.assert_close(
                    output.cpu().double(), expected, atol=tolerance, rtol=tolerance
                )
                for actual, wanted in zip(gradients, host, strict=True):
                    torch.testing.assert_close(
                        actual.cpu().double(),
                        wanted.grad,
                        atol=tolerance,
                        rtol=tolerance,
                    )
                print(
                    f"PASS {args.dtype} width={width} q={nq} k={nk} "
                    f"causal={causal} replay={replay} values/qkv-gradients",
                    flush=True,
                )
            del graph, output, gradients


if __name__ == "__main__":
    main()
