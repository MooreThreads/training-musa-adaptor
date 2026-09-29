"""MUSA checkpoint RNG/gradient/optimizer acceptance for both checkpoint modes."""

from __future__ import annotations

import torch
import torch_musa  # noqa: F401
from torch.utils.checkpoint import checkpoint

import training_musa_adaptor as tma

tma.install()
start = torch.linspace(-1, 1, 512, device="cpu").to("musa")


def run(mode, preserve=True):
    param = torch.nn.Parameter(start.clone())
    opt = torch.optim.Adam([param], lr=0.001)
    torch.manual_seed(631)
    torch.musa.manual_seed(882)
    losses = []

    def function(x):
        # Both CPU and MUSA generators must be restored by checkpoint.
        scalar = torch.rand((), device="cpu").to("musa")
        return torch.nn.functional.dropout(x + scalar, p=0.25, training=True).sin()

    for _ in range(3):
        opt.zero_grad()
        out = (
            function(param)
            if mode is None
            else checkpoint(
                function, param, use_reentrant=mode, preserve_rng_state=preserve
            )
        )
        loss = out.square().sum()
        loss.backward()
        losses.append(loss.detach())
        assert torch.isfinite(param.grad).all()
        opt.step()
    return (
        param.detach(),
        torch.stack(losses),
        torch.get_rng_state(),
        torch.musa.get_rng_state(),
    )


expected = run(None)
for mode in (False, True):
    actual = run(mode)
    for got, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, ref, atol=0, rtol=0)
    uncontrolled = run(mode, preserve=False)
    assert not torch.equal(uncontrolled[0], expected[0])
    print(
        f"PASS reentrant={mode}: parameters/loss/CPU+MUSA RNG exact; preserve_rng_state=False remains effective",
        flush=True,
    )
