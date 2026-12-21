"""Opt-in MATE grouped GEMM patches for NeMo AutoModel BF16 MoE.

Not registered in the default ``automodel`` suite. Mount both patches together
via ``automodel.install(external_patches=grouped_gemm_mate.PATCHES, ...)`` and
verify activation via ``require_mate_patches()`` after importing the recipe
module (before model construction).
"""

from __future__ import annotations

from typing import Any

from ..._engine import AttrPatch
from ...backends import automodel_support as _support
from ...ops.grouped_gemm import (
    MARKER,
    make_mate_grouped_mm,
    mate_mubin_gemm_ready,
    mate_mubin_gemm_unavailable_reason,
    selective_ac_fwd_op,
)

__all__ = [
    "GROUPED_MM_ID",
    "GROUPED_MM_TARGET",
    "PATCHES",
    "PATCH_IDS",
    "SELECTIVE_AC_ID",
    "SELECTIVE_AC_TARGET",
    "VERSION_GATES",
    "replace_grouped_mm",
    "replace_selective_ac_ops",
    "require_mate_patches",
]

GROUPED_MM_TARGET = "torch:_grouped_mm"
SELECTIVE_AC_TARGET = (
    "nemo_automodel.components.distributed.activation_checkpointing:"
    "_SELECTIVE_AC_MATMUL_OPS"
)
GROUPED_MM_ID = "automodel.moe.grouped-mm.mate"
SELECTIVE_AC_ID = "automodel.moe.grouped-mm.mate.selective-ac"
PATCH_IDS = (GROUPED_MM_ID, SELECTIVE_AC_ID)
_MATE_REQUIREMENT = "mate >=0.2.8,<0.2.9"
VERSION_GATES = (*_support.VERSION_GATES, _MATE_REQUIREMENT)


def _skip_when_mate_unavailable(_module: Any) -> str | None:
    reason = mate_mubin_gemm_unavailable_reason()
    if reason is None:
        return None
    return (
        f"{reason}\n  Use '{_MATE_REQUIREMENT}' with either "
        "a matching 'mate-mubin' wheel or a complete local cache."
    )


def replace_grouped_mm(original: Any) -> Any:
    if not callable(original) or getattr(original, MARKER, False):
        return None
    if not mate_mubin_gemm_ready():
        return None
    return make_mate_grouped_mm(original)


def replace_selective_ac_ops(original: Any) -> Any:
    if not isinstance(original, frozenset):
        return None
    if not mate_mubin_gemm_ready():
        return None
    import torch

    native_op = getattr(getattr(torch.ops.aten, "_grouped_mm", None), "default", None)
    if native_op is None or native_op not in original:
        return None
    mate_op = selective_ac_fwd_op()
    if mate_op in original:
        return None
    return original | frozenset((mate_op,))


def require_mate_patches() -> None:
    """Apply and verify both MATE grouped GEMM and Selective AC patches.

    Invoke after importing the target recipe module and before constructing the
    model so lazy-imported targets such as ``activation_checkpointing`` resolve
    before checking ``is_applied``.
    """
    from ...activation import apply, is_applied, report

    apply(PATCH_IDS)
    missing = [patch_id for patch_id in PATCH_IDS if not is_applied(patch_id)]
    if missing:
        rows = {row["id"]: row for row in report()["patches"]}
        by_reason: dict[str, list[str]] = {}
        for patch_id in missing:
            row = rows.get(patch_id, {})
            status = row.get("status", "not registered")
            reason = row.get("detail") or status
            by_reason.setdefault(reason, []).append(f"{patch_id} ({status})")
        details = "\n".join(
            f"{reason}\n  Inactive patches: {', '.join(patches)}"
            for reason, patches in by_reason.items()
        )
        raise ValueError(
            f"Cannot enable MATE grouped GEMM: {details}\n"
            "To use native torch._grouped_mm, disable MATE grouped GEMM "
            "(omit --mate-grouped-mm)."
        )


_UPSTREAM = (
    "torch._grouped_mm and NeMo AutoModel activation_checkpointing._SELECTIVE_AC_MATMUL_OPS "
    "with offline MATE MUBIN 0.2.8.post2"
)
_REMOVE_WHEN = (
    "Remove when native torch_musa grouped GEMM eliminates forward/dgrad D2H "
    "synchronizations and empty-expert fallback without external MATE dispatch."
)

PATCHES = (
    AttrPatch(
        id=GROUPED_MM_ID,
        target=GROUPED_MM_TARGET,
        replace=replace_grouped_mm,
        version_gates=VERSION_GATES,
        skip_when=_skip_when_mate_unavailable,
        rationale=(
            "Native torch_musa grouped GEMM performs D2H synchronization on offs "
            "and falls back to per-expert GEMMs on empty intermediate experts."
        ),
        strategy=(
            "Dispatch audited MP31+ 16-byte-aligned BF16 2D x 3D forward and dgrad calls "
            "through a custom op backed by offline MATE MUBIN while keeping native wgrad."
        ),
        upstream=_UPSTREAM,
        remove_when=_REMOVE_WHEN,
    ),
    AttrPatch(
        id=SELECTIVE_AC_ID,
        target=SELECTIVE_AC_TARGET,
        replace=replace_selective_ac_ops,
        version_gates=VERSION_GATES,
        skip_when=_skip_when_mate_unavailable,
        rationale=(
            "Selective activation checkpointing matches aten._grouped_mm.default; "
            "an unregistered custom op would bypass alternating matmul save accounting."
        ),
        strategy=(
            "Add tma_automodel::grouped_mm_mate_fwd.default to _SELECTIVE_AC_MATMUL_OPS "
            "so selective checkpointing preserves native save/recompute parity."
        ),
        upstream=_UPSTREAM,
        remove_when=_REMOVE_WHEN,
    ),
)
