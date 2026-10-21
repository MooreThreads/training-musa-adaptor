"""Diagnostic of native low-precision error; only power-of-two parity is asserted.

A successful exit does not certify FP64 accuracy: inspect strict_default_close
and upstream_1p1 in every JSON result. The main value-tail smoke keeps its strict
FP64 comparisons unchanged.
"""

import json

import torch

from training_musa_adaptor.backends.torch_cuda import ensure_cuda_compat

ensure_cuda_compat()
from torch._higher_order_ops.flex_attention import math_attention
from torch.nn.attention.flex_attention import create_block_mask, flex_attention


def mask(b, h, q, k):
    return q >= k


def score(s, b, h, q, k):
    return s + (q - k) * 0.01 + (h % 2) * k * 0.003


def main():
    reports = []
    for dtype, seed in ((torch.float16, 77), (torch.bfloat16, 78)):
        torch.compiler.reset()
        torch.manual_seed(seed)
        shapes = ((2, 2, 5, 18), (2, 2, 13, 18), (2, 2, 13, 18))
        xs = [
            (torch.randn(shape, device="musa", dtype=dtype) * 0.2).requires_grad_()
            for shape in shapes
        ]
        refs = [x.detach().cpu().requires_grad_() for x in xs]
        gold = [x.detach().cpu().double().requires_grad_() for x in xs]
        control = [x.detach().clone().requires_grad_() for x in xs[:2]] + [
            torch.nn.functional.pad(xs[2].detach(), (0, 14)).requires_grad_()
        ]
        cpu_block = create_block_mask(mask, 2, 1, 5, 13, device="cpu")
        gpu_block = cpu_block.to("musa")
        compiled = torch.compile(flex_attention, fullgraph=True)
        out = compiled(*xs, block_mask=gpu_block, score_mod=score, scale=0.23)
        padded = compiled(*control, block_mask=gpu_block, score_mod=score, scale=0.23)[
            ..., :18
        ]
        ref = math_attention(*refs, score, cpu_block.as_tuple(), 0.23, {})[0]
        oracle = math_attention(*gold, score, cpu_block.as_tuple(), 0.23, {})[0]
        grad = torch.randn_like(out)
        out.backward(grad)
        padded.backward(grad)
        ref.backward(grad.cpu())
        oracle.backward(grad.cpu().double())
        actual = [out.cpu(), *[x.grad.cpu() for x in xs]]
        baseline = [
            padded.cpu(),
            control[0].grad.cpu(),
            control[1].grad.cpu(),
            control[2].grad.cpu()[..., :18],
        ]
        eager = [ref, *[x.grad for x in refs]]
        golden = [oracle, *[x.grad for x in gold]]
        entries = []
        for label, a, b, e, g in zip(
            ("out", "dq", "dk", "dv"), actual, baseline, eager, golden, strict=True
        ):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
            err = (a.double() - g).abs().mean().item()
            eager_err = (e.double() - g).abs().mean().item()
            try:
                torch.testing.assert_close(a, g.to(dtype))
                strict = True
            except AssertionError:
                strict = False
            entries.append(
                {
                    "name": label,
                    "power2_bitwise_equal": True,
                    "strict_default_close": strict,
                    "compiled_mae": err,
                    "eager_mae": eager_err,
                    "ratio": err / eager_err if eager_err else None,
                    "upstream_1p1": err <= 1.1 * eager_err,
                }
            )
        reports.append({"dtype": str(dtype), "comparisons": entries})
        print(json.dumps(reports[-1]), flush=True)


if __name__ == "__main__":
    main()
