"""Use native FP32 SiLU intermediates for out-of-place MUSA reduced-precision calls."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch


def _replace_silu(original: Any, dtype: Any) -> Any:
    import torch

    @functools.wraps(original)
    def silu(input, inplace=False):
        if (
            inplace is not False
            or type(input) not in (torch.Tensor, torch.nn.Parameter)
            or input.device.type != "musa"
            or input.dtype != dtype
            or input.layout != torch.strided
            or input.is_nested
        ):
            return original(input, inplace=inplace)
        # Keep the native autograd formula, including higher derivatives. There
        # is no custom backward, CPU transfer, provider probe or exception retry.
        with torch.autocast("musa", enabled=False):
            return original(input.float(), inplace=False).to(dtype=input.dtype)

    return silu


def replace_silu(original: Any) -> Any:
    import torch

    return _replace_silu(original, torch.bfloat16)


def replace_fp16_silu(original: Any) -> Any:
    import torch

    return _replace_silu(original, torch.float16)


# 2.7.1, 2.9.0.post1 and 2.13.0.post1 targets/callers audited (PyTorch
# functional.silu input/inplace contract unchanged; muDNN SiLU still has no
# FP32-intermediate path). Both native reduced-precision defects reproduce
# on 2.13.0.post1 (870/4096 bf16 and
# 859/4096 fp16 forward mismatches vs the fp32-intermediate reference;
# backward already bitwise) and verified the fix path (wrappers: 0/4096
# forward and backward, fp32/CPU delegation bitwise), so both gates extend
# to <2.14; no torch_musa 2.8/2.10/2.12 line exists. <2.14 is an
# unaudited-release boundary, not a proven incompatibility. Evidence:
# docs/PATCH_LEDGER.md.
PATCHES: tuple[AttrPatch, ...] = (
    AttrPatch(
        id="torch.ops.silu.bf16-fp32-intermediates",
        target="torch.nn.functional:silu",
        replace=replace_silu,
        version_gates=("torch_musa >=2.7.1,<2.14",),
        rationale="Native BF16 muDNN SiLU rounding changes FP8 expert activation quantization; native FP32 intermediates reduce the observed forward and gradient errors.",
        strategy="For plain dense MUSA BF16 out-of-place calls, invoke captured SiLU on FP32 and cast back, with autocast disabled around intermediates. Preserve native autograd and errors; inplace, subclasses and other devices/dtypes/layouts delegate. No CPU transfers or retries. CPU bitwise equality is not guaranteed.",
        upstream="PyTorch v2.6.0/v2.7.1/v2.8.0 functional.silu and CUDA ActivationSiluKernel use the same input/inplace API and opmath intermediates; exact MUSA 2.7.1 scope, see SiLU validation record.",
        remove_when="Remove after native BF16 SiLU passes the recorded FP8 expert, independent numerical/gradient, layout and graph regressions without FP32 casts.",
    ),
)


PATCHES += (
    AttrPatch(
        id="torch.ops.silu.fp16-fp32-intermediates",
        target="torch.nn.functional:silu",
        replace=replace_fp16_silu,
        version_gates=("torch_musa >=2.7.1,<2.14",),
        rationale="Native FP16 SiLU rounding changes gated FP8 expert activation quantization; FP32 intermediates substantially reduce the observed forward error and preserve native autograd.",
        strategy="For plain dense MUSA FP16 out-of-place calls, invoke captured SiLU on FP32 with autocast disabled, then cast back. Inplace, subclasses, other devices/dtypes/layouts and all exceptions retain original behavior. Independent of the BF16 ID; CPU bitwise equality is not guaranteed.",
        upstream="Same audited PyTorch v2.6.0/v2.7.1/v2.8.0 SiLU API and opmath CUDA kernels as the BF16 repair; finite FP16 and expert-gating counterexamples on exact torch/torch_musa2.7.1, see FP16 SiLU record.",
        remove_when="Remove after native FP16 SiLU meets the recorded forward, first/second gradient, layout, graph and expert-gating comparisons without casts.",
    ),
)
