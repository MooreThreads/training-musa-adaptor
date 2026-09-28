"""Interpreter backports the CPython 3.10 MUSA stack needs for newer consumers.

The supported MUSA wheels (torch / torch_musa 2.7.1) are CPython 3.10 builds.
Two pure-typing constructs newer than 3.10 are evaluated at module scope by
code that Megatron imports, so the import dies before any MUSA code runs:

- ``typing.override`` (PEP 698, CPython 3.12): ``from typing import override``
  in emerging_optimizers (0.1.0: psgd, soap, orthogonalized_optimizer; 0.2.0
  also scalar_optimizers/lion.py), which megatron-core imports without a
  try/except from core_v0.17.0 once the installed version is high enough, and
  in Megatron's own ``megatron/training/models`` (hybrid.py from
  core_v0.18.0, gpt.py from core_v0.19.0).
- ``typing.Concatenate[X, ...]`` (trailing Ellipsis accepted from CPython
  3.11): ``emerging_optimizers/registry.py:88`` in 0.2.0 (not used in 0.1.0).

Both constructs have no runtime behaviour beyond annotations and a marker
attribute, so publishing a backport restores the import without changing
semantics.  Hooks sit on the modules that consume the names -- the
``emerging_optimizers`` package and ``megatron.training`` (a real package;
``megatron`` itself is a namespace root and not a hook boundary).  The two
``override`` hooks share one installer: whichever fires first owns the undo,
the later one declines because the name then already exists.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .._engine import HookPatch

__all__ = ["PATCHES"]

#: Objects this module published, so undo only removes what it owns.
_owned: dict[str, Any] = {}


def _fallback_override(method: Callable) -> Callable:
    """PEP 698 ``override`` without typing_extensions: set the marker, return as-is."""
    try:
        method.__override__ = True  # type: ignore[attr-defined]
    except (AttributeError, TypeError):
        # Slots, builtins and descriptors reject the attribute; the decorator is
        # still required to return the method unchanged.
        pass
    return method


def _install_typing_override() -> bool | None:
    """Publish ``typing.override`` on interpreters older than 3.12."""
    import typing

    if hasattr(typing, "override"):
        # CPython >= 3.12, the sibling hook, or another caller provided it.
        return False
    override: Any
    try:
        from typing_extensions import override as extension_override
    except ImportError:
        override = _fallback_override
    else:
        override = extension_override
    typing.override = override  # type: ignore[attr-defined]
    _owned["override"] = override
    return None


def _uninstall_typing_override() -> None:
    """Remove ``typing.override`` only while this module still owns it."""
    import typing

    owned = _owned.pop("override", None)
    if owned is not None and typing.__dict__.get("override") is owned:
        del typing.override  # type: ignore[attr-defined]


class _ConcatenateCompat:
    """``typing.Concatenate`` that accepts 3.11+'s trailing ``Ellipsis``.

    Only subscription differs: a trailing ``Ellipsis`` (meaning "then arbitrary
    parameters") is expressed with a sentinel ``ParamSpec``, which is what 3.10's
    special form accepts, and every other subscription is delegated untouched.
    The object produced is the stdlib's own, so ``get_origin``/``get_args`` and
    annotation evaluation keep working; attribute access falls through to the
    original special form.
    """

    def __init__(self, original: Any, arbitrary_params: Any) -> None:
        self._original = original
        self._arbitrary_params = arbitrary_params

    def __getitem__(self, parameters: Any) -> Any:
        if isinstance(parameters, tuple) and parameters and parameters[-1] is Ellipsis:
            parameters = parameters[:-1] + (self._arbitrary_params,)
        return self._original[parameters]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._original, name)

    def __repr__(self) -> str:
        return repr(self._original)


def _install_typing_concatenate() -> bool | None:
    """Accept ``Concatenate[X, ...]`` on interpreters older than 3.11."""
    import typing

    original = getattr(typing, "Concatenate", None)
    if original is None:
        return False  # too old to carry PEP 612 at all: not this patch's business
    try:
        original[int, ...]
    except TypeError:
        pass
    else:
        return False  # CPython >= 3.11, or someone already relaxed it
    compat = _ConcatenateCompat(
        original, typing.ParamSpec("_TrainingMusaAdaptorParams")
    )
    typing.Concatenate = compat  # type: ignore[assignment]
    _owned["Concatenate"] = compat
    return None


def _uninstall_typing_concatenate() -> None:
    """Restore the stdlib special form while this module still owns the name."""
    import typing

    owned = _owned.pop("Concatenate", None)
    if not isinstance(owned, _ConcatenateCompat):
        return
    original = owned._original
    if typing.__dict__.get("Concatenate") is owned:
        typing.Concatenate = original


_OVERRIDE_STRATEGY = (
    "Before the trigger module executes, publish typing_extensions.override as "
    "typing.override, falling back to a local decorator that only sets "
    "__override__ when typing_extensions is absent. PEP 698 override has no "
    "runtime effect beyond that marker, so no upstream file is rewritten and "
    "type-checking semantics are unchanged. Declines when the name already "
    "exists (CPython >= 3.12 or the sibling override hook fired first); undo "
    "removes only the binding this module published."
)

_OVERRIDE_REMOVE_WHEN = (
    "The MUSA stack runs on CPython >= 3.12; verify by importing megatron.core "
    "with emerging-optimizers installed and megatron.training.models with both "
    "override hook ids disabled."
)

PATCHES = (
    HookPatch(
        id="python.typing.override.backport",
        trigger="emerging_optimizers",
        # emerging-optimizers 0.1.0 (psgd.py, soap.py,
        # orthogonalized_optimizer.py) and 0.2.0 (also utils/modules.py,
        # utils/precondition_schedules.py, scalar_optimizers/lion.py) import
        # typing.override at module scope. Only 0.1.0 and 0.2.0 source was
        # checked; 0.3.0 declares requires-python >= 3.12 on PyPI.
        version_gates=("emerging-optimizers >=0.1,<0.3",),
        run=_install_typing_override,
        undo=_uninstall_typing_override,
        rationale=(
            "emerging_optimizers imports typing.override at module scope, which "
            "CPython 3.10 does not have. From core_v0.17.0 megatron/core/optimizer "
            "imports emerging_optimizers unguarded once its installed version is "
            "high enough (0.17: >= 0.1 in muon.py, >= 0.2 for Lion; 0.18/0.19: "
            ">= 0.2 in optimizer/__init__.py), so 'import megatron.core' raises "
            "ImportError on the CPython 3.10 MUSA stack; core_v0.16.1 wraps the "
            "import in try/except, where the error silently disables muon."
        ),
        strategy=_OVERRIDE_STRATEGY
        + " Boundary: the emerging_optimizers package itself, so every importer "
        "(any Megatron module, in any import order after torch) is covered.",
        upstream=(
            "NVIDIA-NeMo/Emerging-Optimizers v0.1.0/v0.2.0; "
            "NVIDIA/Megatron-LM megatron/core/optimizer/__init__.py (core_v0.19.0)"
        ),
        remove_when=_OVERRIDE_REMOVE_WHEN,
    ),
    HookPatch(
        id="python.typing.override.backport.megatron-training",
        trigger="megatron.training",
        # megatron/training/models/hybrid.py imports typing.override from
        # core_v0.18.0, gpt.py as well from core_v0.19.0; absent in
        # core_v0.16.1 and core_v0.17.0. core_v0.19.0 is the newest release
        # line in the checkout.
        version_gates=("megatron-core >=0.18,<0.20",),
        run=_install_typing_override,
        undo=_uninstall_typing_override,
        rationale=(
            "megatron/training/models/hybrid.py (core_v0.18.0+) and gpt.py "
            "(core_v0.19.0) import typing.override at module scope; on the "
            "CPython 3.10 MUSA stack every importer of megatron.training.models "
            "raises ImportError before any patch or MUSA code runs, also when "
            "emerging-optimizers is not installed."
        ),
        strategy=_OVERRIDE_STRATEGY
        + " Boundary: the megatron.training package, which executes before any "
        "of its model submodules.",
        upstream=(
            "NVIDIA/Megatron-LM megatron/training/models/{hybrid,gpt}.py "
            "(core_v0.18.0, core_v0.19.0)"
        ),
        remove_when=_OVERRIDE_REMOVE_WHEN,
    ),
    HookPatch(
        id="python.typing.concatenate.ellipsis",
        trigger="emerging_optimizers",
        # Concatenate[ParamsT, ...] appears in emerging-optimizers 0.2.0
        # (registry.py:88) and not in 0.1.0. Only these two releases were
        # checked.
        version_gates=("emerging-optimizers >=0.2,<0.3",),
        run=_install_typing_concatenate,
        undo=_uninstall_typing_concatenate,
        rationale=(
            "CPython 3.11 started accepting a trailing Ellipsis in "
            "typing.Concatenate (PEP 612); 3.10 raises TypeError while evaluating "
            "the annotation. emerging_optimizers 0.2.0 annotates "
            "get_configured_optimizer_cls with Callable[Concatenate[ParamsT, ...], "
            "...] at module scope (registry.py:88), so once typing.override is "
            "available the megatron.core import on 0.19 dies inside that "
            "annotation instead."
        ),
        strategy=(
            "Before emerging_optimizers executes, replace typing.Concatenate with "
            "a thin subscription adapter that expresses a trailing Ellipsis as a "
            "sentinel ParamSpec -- the form 3.10 accepts -- and delegates every "
            "other subscription, attribute access and repr to the stdlib special "
            "form. The objects handed back are the stdlib's own, so "
            "get_origin/get_args and annotation evaluation are unchanged. "
            "Declines when the installed form already accepts Ellipsis; undo "
            "restores the original only while this module owns the name."
        ),
        upstream=(
            "NVIDIA-NeMo/Emerging-Optimizers emerging_optimizers/registry.py "
            "(v0.2.0); CPython typing.Concatenate (Ellipsis accepted from 3.11)"
        ),
        remove_when=(
            "The MUSA stack runs on CPython >= 3.11; verify by importing "
            "megatron.core with emerging-optimizers 0.2 installed and this patch "
            "disabled."
        ),
    ),
)
