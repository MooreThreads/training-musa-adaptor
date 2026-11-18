"""Patch declarations and diagnostic records; no bindings or framework imports."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import Any

from .compat import split_target, validate_version_gates

__all__ = ["AttrPatch", "HookPatch", "AppliedPatch", "Patch"]


@dataclass(frozen=True)
class AttrPatch:
    """Replace a ``module:attribute`` (including ``module:Class.method``).

    ``replace(current)`` returns a replacement, or None to decline.  The
    factory only builds the object; the engine resolves, writes, makes it
    idempotent and undoable.  Declining, being disabled by configuration,
    and failing a version gate are reported with distinct reasons -- None
    must never swallow an exception.

    ``requires`` names companion AttrPatches on *other attributes of the
    same module*; companions run first regardless of registration order.
    Missing, disabled or declined companions leave the consumer skipped
    with a reason; filtering never implicitly enables another patch.
    Cycles, same-target and cross-module requires are rejected.

    ``skip_when(module)`` can return a reason to skip based on an optional
    provider's availability on the loaded module, before resolving the target.
    Return None to keep the usual missing-target checks.
    """

    id: str
    target: str
    replace: Callable[[Any], Any]
    rationale: str = ""
    upstream: str = ""
    remove_when: str = ""
    strategy: str = ""
    rebind_prefixes: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    # Declarative applicability gates, e.g. ("transformer_engine >=2.0,<2.1",).
    # Evaluated lazily (packaging, prereleases explicitly included) at the
    # patch boundary; a blocked gate skips the patch with the reason.
    version_gates: tuple[str, ...] = ()
    skip_when: Callable[[ModuleType], str | None] | None = None

    @property
    def module_name(self) -> str:
        return split_target(self.target)[0]

    @property
    def attr_name(self) -> str:
        return split_target(self.target)[1]

    @property
    def attr_leaf(self) -> str:
        return self.attr_name.rpartition(".")[2]

    def __post_init__(self) -> None:
        split_target(self.target)
        if not callable(self.replace):
            raise TypeError("AttrPatch.replace must be callable")
        if self.skip_when is not None and not callable(self.skip_when):
            raise TypeError("AttrPatch.skip_when must be callable")
        if not isinstance(self.rebind_prefixes, tuple) or any(
            not prefix or not isinstance(prefix, str) for prefix in self.rebind_prefixes
        ):
            raise ValueError(
                "rebind_prefixes must be a tuple of nonempty module prefixes"
            )
        if not isinstance(self.requires, tuple) or any(
            not isinstance(item, str) or not item or item == self.id
            for item in self.requires
        ):
            raise ValueError(
                "requires must contain nonempty companion patch ids, not self"
            )
        validate_version_gates(self.version_gates, syntax_only=True)


@dataclass(frozen=True)
class HookPatch:
    """Run before ``trigger``'s real exec_module; return False to decline.

    ``trigger`` must name a module with a real execution body that runs
    before the behavior the hook prepares (namespace roots are not hook
    points).  ``undo`` cleans up owned changes.  A hook without undo is
    one-shot even across uninstall/reinstall and stays reported applied:
    irreversible external effects must not be described as restored.  A
    failing hook cleans up its own partial mutations before the exception
    propagates.
    """

    id: str
    trigger: str
    run: Callable[[], Any]
    rationale: str = ""
    upstream: str = ""
    remove_when: str = ""
    strategy: str = ""
    undo: Callable[[], None] | None = None
    version_gates: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.trigger or not all(
            part.isidentifier() for part in self.trigger.split(".")
        ):
            raise ValueError("HookPatch.trigger must name a module")
        if not callable(self.run):
            raise TypeError("HookPatch.run must be callable")
        if self.undo is not None and not callable(self.undo):
            raise TypeError("HookPatch.undo must be callable")
        validate_version_gates(self.version_gates, syntax_only=True)


Patch = AttrPatch | HookPatch


@dataclass
class AppliedPatch:
    """Public diagnostic record; runtime bindings are kept separately."""

    patch: Patch
    status: str = "pending"  # pending | applied | skipped | failed | reverted
    detail: str = ""

    def as_dict(self) -> dict:
        patch = self.patch
        return {
            "id": patch.id,
            "kind": "attr" if isinstance(patch, AttrPatch) else "hook",
            "target": (
                patch.target
                if isinstance(patch, AttrPatch)
                else f"{patch.trigger} (hook)"
            ),
            "version_gates": list(patch.version_gates),
            "status": self.status,
            "detail": self.detail,
            "rationale": patch.rationale,
            "strategy": patch.strategy,
            "upstream": patch.upstream,
            "remove_when": patch.remove_when,
            "requires": list(patch.requires) if isinstance(patch, AttrPatch) else [],
        }
