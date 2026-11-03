"""Detect allowlisted training frameworks at real import execution boundaries."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

__all__ = [
    "FRAMEWORK_MARKERS",
    "DETECTOR_MARKER",
    "FrameworkDetector",
    "framework_already_importing",
]

# Keep this list intentionally small.  Presence in sys.modules means that the
# framework is actually part of this process's import graph; installed package
# metadata alone is not evidence that the framework is being used.
FRAMEWORK_MARKERS: tuple[tuple[str, str], ...] = (
    ("megatron.bridge", "megatron_bridge"),
    ("swift", "ms_swift"),
)

DETECTOR_MARKER = "__training_musa_adaptor_framework_detector__"


def _framework_for(fullname: str) -> str | None:
    for marker, framework in FRAMEWORK_MARKERS:
        if fullname == marker or fullname.startswith(marker + "."):
            return framework
    return None


def framework_already_importing() -> str | None:
    """Return the first allowlisted framework already present in sys.modules.

    A module can be present while its ``__spec__._initializing`` flag is true;
    that is exactly the framework-first/torch-inside-framework case we need to
    catch.  We intentionally treat both partially and fully initialized
    modules as a positive signal.
    """
    for marker, framework in FRAMEWORK_MARKERS:
        if marker in sys.modules:
            return framework
        prefix = marker + "."
        if any(name.startswith(prefix) for name in sys.modules):
            return framework
    return None


def _find_spec_without_detector(fullname: str, path: Any, target: Any, detector: Any):
    """Delegate spec lookup without recursively calling this detector."""
    for finder in tuple(sys.meta_path):
        if finder is detector or getattr(finder, DETECTOR_MARKER, False):
            continue
        find_spec = getattr(finder, "find_spec", None)
        if find_spec is None:
            continue
        spec = find_spec(fullname, path, target)
        if spec is not None:
            return spec
    return None


class _DetectingLoader:
    """Delegate a real loader, activating immediately before module execution."""

    def __init__(self, wrapped: Any, framework: str, activate: Callable[[str], None]):
        self._wrapped = wrapped
        self._framework = framework
        self._activate = activate

    def create_module(self, spec):
        create = getattr(self._wrapped, "create_module", None)
        return create(spec) if create is not None else None

    def exec_module(self, module):
        # This is the real execution boundary.  Activating before the upstream
        # body runs lets adaptor hooks prepare dependencies imported by it.
        self._activate(self._framework)
        self._wrapped.exec_module(module)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


class FrameworkDetector:
    """One-shot meta-path detector for the small framework allowlist."""

    def __init__(self, activate: Callable[[str], None]) -> None:
        self._activate = activate
        self._installed = False
        setattr(self, DETECTOR_MARKER, True)

    def install(self) -> None:
        if self._installed:
            return
        sys.meta_path.insert(0, self)
        self._installed = True

    def uninstall(self) -> None:
        if not self._installed:
            return
        self._installed = False
        while self in sys.meta_path:
            sys.meta_path.remove(self)

    def find_spec(self, fullname, path=None, target=None):
        framework = _framework_for(fullname)
        if framework is None:
            return None
        spec = _find_spec_without_detector(fullname, path, target, self)
        if spec is None or spec.loader is None:
            # Namespace packages have no execution body.  A concrete child
            # module or an already-present parent will provide the boundary.
            return spec
        spec.loader = _DetectingLoader(spec.loader, framework, self._activate)
        return spec
