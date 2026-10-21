"""Route the public graph iteration marker to the native MUSA graph tree."""

from __future__ import annotations

import ast
import functools
import hashlib
import inspect
import textwrap
from types import FunctionType
from typing import Any

from ..._engine import AttrPatch, compat

_TORCH_SHA = "8573351939f9deaff6dd369d04a5ea2f4b8dd9dd7b6437e41bdef2274b0ae866"
_MUSA_SHA = "3c8e72c04a843f05e6e4b780c4ef45078ff544a8cb3726fdde3f489cde899461"


def known_function(function: Any, digest: str) -> bool:
    if type(function) is not FunctionType or function.__closure__:
        return False
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    except (OSError, TypeError):
        return False
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return False
    definition = tree.body[0]
    if hashlib.sha256(ast.dump(definition).encode()).hexdigest() != digest:
        return False
    namespace: dict[str, Any] = {}
    exec(
        compile(tree, function.__code__.co_filename, "exec", dont_inherit=True),
        function.__globals__,
        namespace,
    )
    reference = namespace[definition.name]
    return (
        function.__defaults__ == reference.__defaults__
        and function.__kwdefaults__ == reference.__kwdefaults__
        and all(
            getattr(function.__code__, key) == getattr(reference.__code__, key)
            for key in ("co_code", "co_consts", "co_names", "co_varnames")
        )
    )


def replace_marker(original: Any) -> Any:
    import torch

    if (
        not hasattr(torch, "musa")
        or torch.version.cuda is not None
        or getattr(torch.version, "hip", None) is not None
        or getattr(original, "__module__", None) != "torch.compiler"
        or not known_function(original, _TORCH_SHA)
    ):
        return None
    if (
        compat.module_source_contains(
            "torch_musa._inductor.musagraph_trees",
            "def mark_step_begin() -> None:",
            "MarkStepBox.mark_step_counter -= 1",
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

            candidate = musagraph_trees.mark_step_begin
            if getattr(
                candidate, "__module__", None
            ) != musagraph_trees.__name__ or not known_function(candidate, _MUSA_SHA):
                raise RuntimeError(
                    "MUSA graph step marker differs from the audited native implementation"
                )
            native = candidate
        return native()

    return cudagraph_mark_step_begin


PATCHES = (
    AttrPatch(
        id="torch.compiler.musa-step-marker",
        target="torch.compiler:cudagraph_mark_step_begin",
        replace=replace_marker,
        version_gates=("torch >=2.9.0,<2.9.1", "torch_musa >=2.9.0,<2.9.1"),
        rationale="The public CUDA-named marker updates a different MarkStepBox than native MUSA graph trees, so consecutive compiled sampler calls can invalidate live outputs within one logical iteration.",
        strategy="On the audited MUSA-only build, lazily validate and call the native MUSA iteration marker. Preserve the zero-argument signature and native exceptions; do not clone graph outputs or reset graph state. Reject foreign public functions and unknown source; leave CUDA builds unchanged.",
        upstream="Torch v2.9.0/v2.9.1 and vendor 0fabc3ba compiler markers have identical ASTs; v2.7.1 inspected separately. MUSA v2.7.1/v2.9.0/v2.9.1 and 08d66e7 share the native counter contract. Hardware validation is restricted to 2.9.0.post1; future builds are not inferred compatible.",
        remove_when="Remove when the public compiler marker advances the actual MUSA graph iteration counter and stateful multi-call graph replay remains valid without adaptation.",
    ),
)
