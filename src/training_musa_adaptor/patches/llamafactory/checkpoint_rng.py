"""Keep LF v1 checkpoint RNG state complete on native MUSA."""

from __future__ import annotations

from ..._engine import AttrPatch, compat

_GATES = ("llamafactory >=0.9.5,<0.9.6", "torch-musa >=2.13,<2.14")


def _has_rng_pair() -> bool:
    # Refuse partial support: saving a state with no matching restore is unsafe.
    if not compat.distribution_version(
        "llamafactory"
    ) or not compat.distribution_version("torch-musa"):
        return False
    import torch

    musa = getattr(torch, "musa", None)
    return callable(getattr(musa, "get_rng_state_all", None)) and callable(
        getattr(musa, "set_rng_state_all", None)
    )


def replace_get_accelerator_rng_state(original):
    """Add the native MUSA branch while preserving every upstream branch."""
    if not _has_rng_pair():
        return None
    from functools import wraps

    from llamafactory.v1.accelerator.helper import get_current_accelerator

    @wraps(original)
    def _get_accelerator_rng_state():
        if get_current_accelerator().type == "musa":
            import torch

            return torch.musa.get_rng_state_all()
        return original()

    return _get_accelerator_rng_state


def replace_set_accelerator_rng_state(original):
    """Restore native MUSA RNG state and preserve non-MUSA behavior."""
    if not _has_rng_pair():
        return None
    from functools import wraps

    from llamafactory.v1.accelerator.helper import get_current_accelerator

    @wraps(original)
    def _set_accelerator_rng_state(state):
        if state is None:
            return
        if get_current_accelerator().type == "musa":
            import torch

            torch.musa.set_rng_state_all(state)
            return
        return original(state)

    return _set_accelerator_rng_state


PATCHES = (
    AttrPatch(
        id="llamafactory.v1.checkpoint-rng.musa-get",
        target="llamafactory.v1.core.utils.checkpoint:_get_accelerator_rng_state",
        replace=replace_get_accelerator_rng_state,
        version_gates=_GATES,
        rationale="LF v1 omits native MUSA from accelerator RNG checkpoint capture, writing accelerator=None.",
        strategy="Use torch.musa.get_rng_state_all only for the reviewed MUSA accelerator; delegate all other devices unchanged.",
        upstream="LF v0.9.5 (7af9095) v1/core/utils/checkpoint.py:_get_accelerator_rng_state.",
        remove_when="LF captures and restores MUSA accelerator RNG state natively.",
    ),
    AttrPatch(
        id="llamafactory.v1.checkpoint-rng.musa-set",
        target="llamafactory.v1.core.utils.checkpoint:_set_accelerator_rng_state",
        replace=replace_set_accelerator_rng_state,
        version_gates=_GATES,
        requires=("llamafactory.v1.checkpoint-rng.musa-get",),
        rationale="LF v1 ignores native MUSA RNG state during checkpoint restore; restore is enabled only with its paired capture patch.",
        strategy="Use torch.musa.set_rng_state_all only for the reviewed MUSA accelerator; delegate all other devices unchanged.",
        upstream="LF v0.9.5 (7af9095) v1/core/utils/checkpoint.py:_set_accelerator_rng_state.",
        remove_when="LF captures and restores MUSA accelerator RNG state natively.",
    ),
)
