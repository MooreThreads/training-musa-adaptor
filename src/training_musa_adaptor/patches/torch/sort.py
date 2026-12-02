"""Sorting with boolean keys, which the MUDNN radix sort has no kernel for.

``muDNN NOT_SUPPORTED in Sort::Run: radix sort kernel launch fail`` ->
``RuntimeError: SortCall MUDNN failed in: Sort run kernel failed``.  The
measured failure matrix on torch_musa 2.7.1 and 2.9.0 is exactly one dtype:
``torch.bool`` fails for every combination of ``stable``, ``descending``, rank
and length, while uint8, int8, int32, int64, float16, bfloat16 and float32 all
pass.  From core_v0.17.0 Megatron's MoE token permutation sorts its boolean
routing map (``moe_utils.permute`` default branch:
``routing_map.bool().T.contiguous().reshape(-1).argsort(descending=True,
stable=True)``), so every MoE layer that reaches the reference permutation
dies; core_v0.16.1 only argsorts an ``int8`` copy (drop-and-pad branch).

``False < True`` maps onto ``0 < 1``, so sorting a ``uint8`` view is the same
comparison: the returned permutation -- including ties under ``stable=True``
-- is identical, and ``sort`` only has to cast its values back.  No ordering,
stability or gradient contract changes; nothing is moved off the device.

torch is already imported when any framework boundary is reached, so the four
overrides (``torch.argsort``, ``Tensor.argsort``, ``torch.sort``,
``Tensor.sort``) are owned by a hook, not an AttrPatch.  Like the device layer
in ``platform.py`` it is declared on both Megatron boundaries (the dominant
torch-first order and the megatron-first late boundary); whichever fires first
owns the undo, the other declines.
"""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import HookPatch
from ...backends import musa_available

# 2.7.1 and 2.9.0.post1 targets/callers audited; no torch_musa 2.8 line.
# The gate's upper bound is explained at the megatron.core hook below.
# Evidence: IMAGE_VERSION_GATE_AUDIT_2026-10-19.md (callers) and the
# torch.sort.bool-keys row of docs/PATCH_LEDGER.md (2.9.0 dtype matrix).


__all__ = ["PATCHES"]


def _on_musa(tensor: Any) -> bool:
    """Whether this tensor lives on the device whose sort kernel is missing."""
    return tensor.device.type == "musa"


def _bool_keys_on_musa(tensor: Any) -> bool:
    """True when this input is the one MUDNN's sort cannot serve."""
    import torch

    return (
        type(tensor) is torch.Tensor and tensor.dtype is torch.bool and _on_musa(tensor)
    )


def _argsort_via_uint8(original: Any, *, method: bool = False) -> Any:
    """Sort a uint8 view for boolean keys; every other input is untouched."""

    @functools.wraps(original)
    def argsort(input, *args, **kwargs):
        if _bool_keys_on_musa(input):
            import torch

            out = kwargs.get("out")
            if isinstance(out, torch.Tensor) and type(out) is not torch.Tensor:
                return original(input, *args, **kwargs)
            return original(input.to(torch.uint8), *args, **kwargs)
        return original(input, *args, **kwargs)

    if method:

        @functools.wraps(original)
        def argsort_method(self, /, *args, **kwargs):
            return argsort(self, *args, **kwargs)

        return argsort_method
    return argsort


def _sort_via_uint8(original: Any, *, method: bool = False) -> Any:
    """Same adaptation for ``sort``, casting the returned values back to bool."""

    @functools.wraps(original)
    def sort(input, *args, **kwargs):
        if not _bool_keys_on_musa(input):
            return original(input, *args, **kwargs)
        import torch

        out = kwargs.get("out")
        if out is not None:
            # Tensor.sort has no out overload. For the function, retain the
            # caller-owned bool values and int64 indices, using byte scratch
            # only for the missing kernel. Invalid output contracts stay native.
            if (
                method
                or not isinstance(out, (tuple, list))
                or len(out) != 2
                or not all(type(t) is torch.Tensor for t in out)
                or out[0].dtype != torch.bool
                or out[1].dtype != torch.int64
                or out[0].device != input.device
                or out[1].device != input.device
            ):
                return original(input, *args, **kwargs)
            values_out, indices_out = out
            byte_values = torch.empty_like(values_out, dtype=torch.uint8)
            result = original(
                input.to(torch.uint8),
                *args,
                **dict(kwargs, out=(byte_values, indices_out)),
            )
            values_out.resize_(result[0].shape).copy_(result[0])
            return type(result)((values_out, result[1]))
        values, indices = original(input.to(torch.uint8), *args, **kwargs)
        return torch.return_types.sort((values.to(torch.bool), indices))

    if method:

        @functools.wraps(original)
        def sort_method(self, /, *args, **kwargs):
            return sort(self, *args, **kwargs)

        return sort_method
    return sort


#: (owner, attribute) -> original, for the overrides this module owns.
_owned: dict[tuple[Any, str], Any] = {}

_SPELLINGS = (
    ("argsort", _argsort_via_uint8),
    ("sort", _sort_via_uint8),
)


def _install_bool_sort() -> bool | None:
    """Adapt both spellings of both ops, or decline (already owned / no MUSA)."""
    import sys

    torch = sys.modules.get("torch")
    if _owned or torch is None or not musa_available():
        return False
    try:
        for name, factory in _SPELLINGS:
            for owner in (torch, torch.Tensor):
                original = getattr(owner, name, None)
                if original is None:
                    continue
                setattr(owner, name, factory(original, method=owner is torch.Tensor))
                _owned[(owner, name)] = original
    except BaseException:
        _uninstall_bool_sort()
        raise
    return None if _owned else False


def _uninstall_bool_sort() -> None:
    """Restore each original while this module still owns the binding."""
    for (owner, name), original in list(_owned.items()):
        current = getattr(owner, name, None)
        if getattr(current, "__wrapped__", None) is original:
            setattr(owner, name, original)
        _owned.pop((owner, name), None)


_RATIONALE = (
    "The MUDNN radix sort has no boolean kernel: every torch.bool input fails "
    "with 'SortCall MUDNN failed in: Sort run kernel failed' (muDNN "
    "'NOT_SUPPORTED in Sort::Run'), independent of stable, descending, rank and "
    "length, while uint8/int8/int32/int64/fp16/bf16/fp32 all pass (measured dtype "
    "matrix on torch_musa 2.7.1 and 2.9.0). From core_v0.17.0 Megatron's MoE token "
    "permutation argsorts its flattened boolean routing map "
    "(megatron/core/transformer/moe/moe_utils.py:permute default branch; "
    "core_v0.16.1 sorts an int8 copy), so every MoE case reaching the reference "
    "permutation dies."
)

_STRATEGY = (
    "For boolean MUSA inputs only, run the vendor's own sort on a uint8 view: "
    "False<True maps onto 0<1, so the comparison, the permutation and tie "
    "handling under stable=True are identical, and sort casts its values back to "
    "bool. Covers all four spellings the callers use (torch.argsort, "
    "Tensor.argsort, torch.sort, Tensor.sort) because one capability is missing, "
    "and owns them as one reversible unit. Every other dtype and device reaches "
    "the original untouched; nothing is moved off the device. Declines when no "
    "MUSA runtime is live or the sibling boundary already installed it."
)

_REMOVE_WHEN = (
    "MUDNN's sort serves torch.bool: re-run the dtype matrix (bool argsort/sort "
    "with stable/descending on device) and the MoE permutation tests with both "
    "torch.sort.bool-keys ids disabled."
)

_UPSTREAM = (
    "pytorch torch.sort/torch.argsort (torch_musa MUDNN sort); NVIDIA/Megatron-LM "
    "megatron/core/transformer/moe/moe_utils.py:permute"
)

PATCHES = (
    HookPatch(
        id="torch.sort.bool-keys",
        trigger="megatron.core",
        # The Megatron consumer (boolean argsort in moe_utils.permute) exists
        # from core_v0.17.0 through core_v0.20.1 (moe_utils routing_map.argsort
        # at :468; core_v0.16.1 sorts int8). torch_musa Sort.cpp hands every
        # dtype to the muDNN-backed SortCall unchanged on release/2.7.1 and
        # release/2.9.0 (identical file), release/2.9.1 (setup refactor only)
        # and 2.13.0.post1 (no dtype guard in ops/Sort.cpp); the bool gap is
        # muDNN's. The dtype matrix was measured on 2.7.1, 2.9.0 and
        # 2.13.0.post1 (all four bool cases still fail natively);
        # <2.14 is a conservative check boundary (no 2.14 tag at audit time).
        version_gates=(
            "megatron-core >=0.17.0rc0,<0.21",
            "torch-musa >=2.7,<2.14",
        ),
        run=_install_bool_sort,
        undo=_uninstall_bool_sort,
        rationale=_RATIONALE,
        strategy=_STRATEGY
        + " Boundary: earliest legal megatron boundary in the dominant "
        "'import torch, then megatron' order.",
        upstream=_UPSTREAM,
        remove_when=_REMOVE_WHEN,
    ),
    HookPatch(
        id="torch.sort.bool-keys.megatron-late-boundary",
        trigger="megatron.core.parallel_state",
        version_gates=(
            "megatron-core >=0.17.0rc0,<0.21",
            "torch-musa >=2.7,<2.14",
        ),
        run=_install_bool_sort,
        undo=_uninstall_bool_sort,
        rationale=_RATIONALE,
        strategy=_STRATEGY + " Boundary: first megatron boundary still reachable when "
        "'import megatron.core' itself triggers the first torch import.",
        upstream=_UPSTREAM,
        remove_when=_REMOVE_WHEN,
    ),
)
