"""Keep SGLang's host helper usable by eager Triton constexpr evaluation."""

from __future__ import annotations

import functools
from typing import Any

from .._engine import AttrPatch


def replace_sglang_next_power(original: Any) -> Any:
    import torch

    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available() or torch.version.cuda is not None:
        return None
    from triton.language import constexpr

    @functools.wraps(original)
    def next_power_of_2(n):
        # SGLang's ordinary Python helper uses int.bit_length. The Triton
        # frontend passes a constexpr wrapper here, not a runtime tensor.
        return original(n.value if isinstance(n, constexpr) else n)

    return next_power_of_2


PATCHES = (
    AttrPatch(
        id="triton.sglang.next-power-of-two.constexpr",
        target="sglang.srt.utils.common:next_power_of_2",
        replace=replace_sglang_next_power,
        rebind_prefixes=("triton",),
        version_gates=("sglang ==0.5.6.post2", "triton ==3.2.0", "torch_musa ==2.7.1"),
        rationale="SGLang overwrites triton.next_power_of_2 with an int.bit_length helper that rejects tl.constexpr, breaking eager FLA KDA JIT compilation.",
        strategy="Unwrap only actual Triton constexpr arguments and call the captured host helper; preserve ordinary integer/error behavior and repair the proven triton module alias by identity. No source rewriting, global compiler bypass or kernel retry.",
        upstream="sglang/srt/utils/common.py helper and setattr(triton, next_power_of_2) identical in official v0.5.5/v0.5.6.post2/v0.5.7; local dff165e and Triton 3.2.0 runtime verified. Narrow gates retain the tested vendor stack.",
        remove_when="Remove when the installed SGLang helper accepts constexpr or stops overwriting Triton's helper; verify host edge cases, independent JIT, FLA KDA forward/backward and alias ownership on uninstall without this patch.",
    ),
)
