"""Route the public graph iteration marker to the native MUSA graph tree."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch, compat


def replace_marker(original: Any) -> Any:
    import torch

    if (
        not hasattr(torch, "musa")
        or torch.version.cuda is not None
        or getattr(torch.version, "hip", None) is not None
        or getattr(original, "__module__", None) != "torch.compiler"
        or not compat.has_positional_signature(original, ())
    ):
        return None
    if (
        compat.module_source_contains(
            "torch_musa._inductor.musagraph_trees",
            "mark_step_begin",
        )
        is not True
    ):
        return None
    native = None

    @functools.wraps(original)
    def cudagraph_mark_step_begin():
        nonlocal native
        if native is None:
            from torch_musa._inductor import musagraph_trees

            candidate = getattr(musagraph_trees, "mark_step_begin", None)
            if (
                not callable(candidate)
                or getattr(candidate, "__module__", None) != musagraph_trees.__name__
                or not compat.has_positional_signature(candidate, ())
            ):
                raise RuntimeError(
                    "MUSA graph step marker has an incompatible provider or signature"
                )
            native = candidate
        return native()

    return cudagraph_mark_step_begin


PATCHES = (
    AttrPatch(
        id="torch.compiler.musa-step-marker",
        target="torch.compiler:cudagraph_mark_step_begin",
        replace=replace_marker,
        version_gates=("torch_musa >=2.9.0,<2.10.0",),
        rationale="The public CUDA-named marker updates a different MarkStepBox than native MUSA graph trees, so consecutive compiled sampler calls can invalidate live outputs within one logical iteration.",
        strategy="On the audited MUSA-only build, lazily validate and call the native MUSA iteration marker. Preserve the zero-argument signature and native exceptions; do not clone graph outputs or reset graph state. Check the marker provider and its zero-argument call contract; leave CUDA builds unchanged.",
        upstream="Torch v2.9.0/v2.9.1 and vendor 0fabc3ba compiler markers have identical ASTs; v2.7.1 inspected separately. MUSA v2.7.1/v2.9.0/v2.9.1 and 08d66e7 share the native counter contract. Hardware validation is restricted to 2.9.0.post1; future builds are not inferred compatible.",
        remove_when="Remove when the public compiler marker advances the actual MUSA graph iteration counter and stateful multi-call graph replay remains valid without adaptation.",
    ),
)
