"""Bind NeMo's existing seed and RNG-state operations to the native accelerator."""

from __future__ import annotations

from ..._engine import AttrPatch
from ...backends import automodel_support as _support


def _factory(target):
    def replace(original):
        if not _support.require_target(original, target):
            return None
        torch = original.__globals__["torch"]
        musa = _support.musa_module(torch)
        if musa is None:
            return None
        return _support.bind_function_globals(
            original, torch=_support.ScopedAttributes(torch, cuda=musa)
        )

    return replace


PATCHES = tuple(
    AttrPatch(
        id=patch_id,
        target=f"nemo_automodel.shared.rng:{target}",
        replace=_factory(f"nemo_automodel.shared.rng:{target}"),
        version_gates=_support.VERSION_GATES,
        rationale="Ranked initialization and saved RNG states must use the same native accelerator.",
        strategy="Reuse NeMo's complete seed and state schema, binding its accelerator namespace to torch.musa.",
        upstream="NeMo 8f2b3517 shared.rng",
        remove_when="NeMo uses its active accelerator for these operations.",
    )
    for patch_id, target in (
        ("automodel.rng.seed.musa", "init_all_rng"),
        ("automodel.rng.get-state.musa", "_get_rng_state"),
        ("automodel.rng.restore-state.musa", "_restore_rng_state"),
    )
)
