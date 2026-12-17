"""Core multimodal heterogeneous parallelism runtime library (WinPlan + ViT-in-PP-Bubble + Offload).

All scheduling, WinPlan, P2P transport, async encoder offload, and gradient
finalization implementations live under
``training_musa_adaptor.integrations.multi_modal_hetero.*`` with zero
monkey-patching of upstream code; declarative patch bindings live separately in
``training_musa_adaptor.patches.multi_modal_hetero``.
"""

from __future__ import annotations

from typing import Any

from ._mimo_ops import is_colocated_config, is_colocated_infra

_COLOCATED_BUBBLE_ENGINE: Any = None


def enable(*, config_path: str | None = None) -> None:
    """Ensure ``training-musa-adaptor`` (and its ``multi_modal_hetero`` suite) is installed."""
    from ... import activation

    if not activation.ENGINE.is_installed:
        activation.install(config_path=config_path)


def is_enabled() -> bool:
    """Return True if ``multi_modal_hetero`` patches are registered and not disabled."""
    from ... import activation

    rep = activation.report()
    patches = rep.get("patches", [])
    records = [
        rec
        for rec in patches
        if isinstance(rec, dict)
        and str(rec.get("id", "")).startswith("multi_modal_hetero.")
    ]
    if not records:
        return False
    return any(
        not (
            rec.get("status") == "skipped"
            and "disabled" in str(rec.get("detail") or "")
        )
        for rec in records
    )


def set_colocated_bubble_engine(engine: Any) -> None:
    """Register an optional ``BubbleScheduleEngine`` for colocated PP>1 steps."""
    global _COLOCATED_BUBBLE_ENGINE
    _COLOCATED_BUBBLE_ENGINE = engine


def get_colocated_bubble_engine() -> Any:
    """Return the currently registered colocated ``BubbleScheduleEngine``, if any."""
    return _COLOCATED_BUBBLE_ENGINE


__all__ = [
    "is_enabled",
    "enable",
    "is_colocated_config",
    "is_colocated_infra",
    "set_colocated_bubble_engine",
    "get_colocated_bubble_engine",
]
