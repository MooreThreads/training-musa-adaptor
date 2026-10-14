"""Small compatibility shims for eager ``torch.export`` API drift."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch

_GATES = ("torch >=2.7.1,<2.7.2", "torch_musa >=2.7.1,<2.7.2")


def replace_dynamic_dim_hint(original: Any) -> Any:
    """Expose the bounded ``Dim.DYNAMIC(...)`` spelling added after torch 2.7.

    Torch 2.7 exports ``Dim.DYNAMIC`` as an enum sentinel, while current
    Transformers uses it as a bounded dynamic-dimension factory.  Internal
    torch.export code compares its private ``_DimHint`` values, so replacing
    only the public attribute preserves the sentinel implementation while
    allowing the newer caller spelling.
    """
    import torch

    dynamic = getattr(torch.export, "Dim", None)
    if dynamic is None or getattr(dynamic, "DYNAMIC", None) is not original:
        return None

    @functools.wraps(dynamic)
    def make_dynamic(*, min=None, max=None):
        return dynamic("_tma_dynamic", min=min, max=max)

    return make_dynamic


PATCHES = (
    AttrPatch(
        id="torch.export.dynamic-dim-hint",
        target="torch.export.dynamic_shapes:Dim.DYNAMIC",
        replace=replace_dynamic_dim_hint,
        version_gates=_GATES,
        rationale=(
            "torch 2.7 exposes Dim.DYNAMIC only as an enum sentinel, while "
            "Transformers' DynamicCache export test uses the bounded factory "
            "spelling Dim.DYNAMIC(max=512)."
        ),
        strategy=(
            "Replace only the public Dim.DYNAMIC attribute with a keyword-only "
            "factory that delegates to the captured torch.export.Dim constructor. "
            "Keep torch.export internals' private _DimHint sentinel, preserve "
            "all other Dim attributes and reject positional arguments natively."
        ),
        upstream="torch.export.dynamic_shapes.Dim in torch 2.7.1 and Transformers 5.16.1 DynamicCache export callers",
        remove_when=(
            "Remove when the supported torch_musa stack provides the bounded "
            "Dim.DYNAMIC factory or Transformers stops using that API."
        ),
    ),
)
