"""Explicit single-device numerical/gradient/checkpoint acceptance for this round.

Run with MUSA_VISIBLE_DEVICES=<idle card> TORCH_DEVICE_BACKEND_AUTOLOAD=1.
This is an executable validation artifact, not an automatically collected test.
"""

from __future__ import annotations

import importlib

import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401
from torch.utils.checkpoint import checkpoint

import training_musa_adaptor as tma

tma.install()
assert torch.musa.is_available()
torch.backends.mudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False


def sdpa_acceptance():
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for width, value_width in ((16, 16), (48, 32)):
            torch.manual_seed(71)
            host = [
                torch.randn(2, 2, 4, d, device="cpu").to(dtype) * 0.1
                for d in (width, width, value_width)
            ]
            mask = torch.tensor(
                [
                    [False] * 4,
                    [True, False, False, False],
                    [True, True, True, False],
                    [True] * 4,
                ],
                device="cpu",
            )
            device = [t.to("musa").detach().requires_grad_() for t in host]
            reference = [t.double().requires_grad_() for t in host]
            actual = F.scaled_dot_product_attention(*device, mask.to("musa"), scale=0.2)
            expected = F.scaled_dot_product_attention(*reference, mask, scale=0.2)
            tol = {
                torch.float32: (2e-5, 2e-6),
                torch.float16: (4e-3, 2e-4),
                torch.bfloat16: (3e-2, 2e-3),
            }[dtype]
            torch.testing.assert_close(
                actual.cpu().double(), expected, rtol=tol[0], atol=tol[1]
            )
            assert torch.count_nonzero(actual[..., 0, :]) == 0
            actual.float().square().sum().backward()
            expected.square().sum().backward()
            for got, ref in zip(device, reference, strict=True):
                assert torch.isfinite(got.grad).all()
                torch.testing.assert_close(
                    got.grad.cpu().double(), ref.grad, rtol=tol[0] * 2, atol=tol[1]
                )
    print(
        "SDPA six dtype/width cases: CPU fp64 output and gradients passed", flush=True
    )


def checkpoint_step():
    torch.manual_seed(31)
    params = [
        torch.nn.Parameter(torch.randn(2, 2, 4, d, device="musa") * 0.1)
        for d in (48, 48, 32)
    ]
    replica = [torch.nn.Parameter(p.detach().clone()) for p in params]
    mask = torch.ones(4, 4, dtype=torch.bool, device="musa")
    mask[0] = False

    def forward(*values):
        return F.scaled_dot_product_attention(*values, mask, dropout_p=0.2)

    for values, use_checkpoint in [(params, False), (replica, True)]:
        torch.musa.manual_seed(53)
        result = (
            checkpoint(forward, *values, use_reentrant=False)
            if use_checkpoint
            else forward(*values)
        )
        result.square().sum().backward()
        torch.optim.SGD(values, lr=0.1).step()
    for a, b in zip(params, replica, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
    print(
        "SDPA dropout/checkpoint recompute/optimizer step equivalence passed",
        flush=True,
    )


def positions_and_pad():
    for model in (
        "deimv2",
        "d_fine",
        "pp_doclayout_v2",
        "pp_doclayout_v3",
        "rt_detr",
        "rt_detr_v2",
        "vit_mae",
    ):
        module = importlib.import_module(
            f"transformers.models.{model}.modeling_{model}"
        )
        fn = module.build_2d_sinusoidal_position_embedding
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for cls in (False, True):
                expected = fn(2, 3, 16, 1234.0, cls, torch.device("cpu"), dtype)
                actual = fn(2, 3, 16, 1234.0, cls, torch.device("musa"), dtype)
                torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        try:
            fn(2, 3, 7, device=torch.device("musa"))
        except ValueError:
            pass
        else:
            raise AssertionError("invalid embed_dim accepted")
        assert tma.is_applied(f"transformers.{model}.position-embedding.cpu-fp64")
    ids = torch.tensor(
        [[2**40, 2**40 + 1, 2**40 + 2]], dtype=torch.long, device="cpu"
    )
    for padding in (0, 1, 7):
        torch.testing.assert_close(
            F.pad(ids.to("musa"), (0, padding), "replicate").cpu(),
            F.pad(ids, (0, padding), "replicate"),
            rtol=0,
            atol=0,
        )
    print(
        "Position constants: seven models, 42 exact dtype/CLS cases; Long padding passed",
        flush=True,
    )


def flash_head_acceptance():
    from torch.nn.attention import SDPBackend, sdpa_kernel

    for dtype in (torch.float16, torch.bfloat16):
        for dim in (4, 8, 16, 32):
            torch.manual_seed(79)
            qlen = 3 if dim == 4 else 7
            host = [
                (torch.randn(2, 2, length, dim, device="cpu") * 0.1).to(dtype)
                for length in (qlen, 7, 7)
            ]
            device = [x.to("musa").requires_grad_() for x in host]
            reference = [x.double().requires_grad_() for x in host]
            mask = torch.ones(qlen, 7, dtype=torch.bool, device="cpu").tril()
            mask[0] = False
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                actual = F.scaled_dot_product_attention(*device, mask.to("musa"))
            expected = F.scaled_dot_product_attention(*reference, mask)
            rtol, atol = (0.02, 0.002) if dtype == torch.bfloat16 else (0.003, 0.0002)
            torch.testing.assert_close(
                actual.cpu().double(), expected, rtol=rtol, atol=atol
            )
            actual.float().square().sum().backward()
            expected.square().sum().backward()
            for got, want in zip(device, reference, strict=True):
                torch.testing.assert_close(
                    got.grad.cpu().double(), want.grad, rtol=rtol * 2, atol=atol
                )
    print(
        "Explicit Flash eight dtype/head cases: CPU fp64 outputs and gradients passed",
        flush=True,
    )


if __name__ == "__main__":
    sdpa_acceptance()
    checkpoint_step()
    flash_head_acceptance()
    positions_and_pad()
