"""Observe completion of already-running, standard importlib loads.

The torch entry point can install a watcher from inside another module's exec.
That loader cannot be wrapped retroactively. Only specs found on the current
_load_unlocked stack are observed; no modules are imported or globally scanned.
The innermost load can be observed in guarded mode: the module it publishes
stays importable no matter what the completion callback raises, and the
failure is recorded on the engine to surface at the next boundary.
"""

from __future__ import annotations

import importlib._bootstrap as bootstrap
import sys
from importlib.machinery import ModuleSpec
from types import CodeType, FrameType
from typing import Any, Literal

_KEY = "_training_musa_adaptor_import_completion"
_MISSING = object()
_finishing: set[int] = set()

_Innermost = Literal["skip", "complete", "guard"]


class _CompletingSpec(ModuleSpec):
    __slots__ = ()

    def __setattr__(self, name: str, value: Any) -> None:
        state = vars(self).get(_KEY)
        if (
            name == "_initializing"
            and value is False
            and isinstance(state, _Completion)
            and sys._getframe(1).f_code is state.code
        ) and state.finish():
            return
        object.__setattr__(self, name, value)


class _Completion:
    def __init__(self, spec: Any, code: CodeType, guarded: bool) -> None:
        self.spec: Any = spec
        self.namespace: dict[str, Any] = vars(spec)
        self.name = spec.name
        self.code = code
        self.guarded = guarded
        self.watchers: list[Any] = []

    def add(self, watcher: Any) -> None:
        if watcher not in self.watchers:
            self.watchers.append(watcher)
            watcher._inflight.add(self)

    def detach(self) -> None:
        spec = self.spec
        if spec is None:
            return
        if type(spec) is _CompletingSpec:
            object.__setattr__(spec, "__class__", ModuleSpec)
        if self.namespace.get(_KEY) is self:
            self.namespace.pop(_KEY)
        for watcher in self.watchers:
            watcher._inflight.discard(self)
        self.watchers.clear()
        self.spec = None
        self.namespace = {}

    def cancel(self, watcher: Any) -> None:
        if watcher in self.watchers:
            self.watchers.remove(watcher)
        watcher._inflight.discard(self)
        if not self.watchers:
            self.detach()

    def finish(self) -> bool:
        spec = self.spec
        if spec is None:
            return False
        watchers = tuple(self.watchers)
        module = sys.modules.get(self.name, _MISSING)
        failure = sys.exc_info()[1]
        _finishing.add(id(spec))
        self.detach()
        try:
            if module is _MISSING or spec.name != self.name:
                if failure is None:
                    failure = ImportError(
                        f"in-flight import {self.name!r} did not publish its module"
                    )
                for watcher in watchers:
                    if watcher._engine._installed:
                        watcher._engine._mark_import_failed(self.name, failure)
                return True
            if self.guarded:
                try:
                    for watcher in watchers:
                        if watcher._engine._installed:
                            watcher._engine._complete_inflight(self.name, module)
                except Exception as exc:
                    for watcher in watchers:
                        if watcher._engine._installed:
                            watcher._engine._record_completion_failure(exc)
            else:
                try:
                    for watcher in watchers:
                        if watcher._engine._installed:
                            watcher._engine._complete_inflight(self.name, module)
                except BaseException:
                    # A completion callback is in importlib's finally block, past
                    # its normal loader-error cleanup. Match that cleanup for the
                    # still-owned module; never remove a foreign replacement.
                    if sys.modules.get(self.name, _MISSING) is module:
                        del sys.modules[self.name]
                    raise
        finally:
            # Keep import locking semantics: other threads must not observe
            # _initializing=False before the attribute patches are committed.
            try:
                object.__setattr__(spec, "_initializing", False)
            finally:
                _finishing.discard(id(spec))
        return True


def _walk(watcher: Any, module_names: set[str], innermost: _Innermost) -> None:
    frame: FrameType | None = sys._getframe(1)
    first = True
    try:
        while frame is not None:
            if (
                frame.f_globals is vars(bootstrap)
                and frame.f_code.co_name == "_load_unlocked"
            ):
                spec = frame.f_locals.get("spec")
                if spec is not None:
                    mode = innermost if first else "complete"
                    first = False
                    if (
                        mode != "skip"
                        and spec.name in module_names
                        and getattr(spec, "_initializing", False)
                        and id(spec) not in _finishing
                    ):
                        if type(spec) is _CompletingSpec:
                            state = vars(spec).get(_KEY)
                            if isinstance(state, _Completion):
                                state.add(watcher)
                            else:
                                watcher._engine._note_inflight_unavailable(spec.name)
                        elif type(spec) is ModuleSpec and _KEY not in vars(spec):
                            state = _Completion(
                                spec, frame.f_code, guarded=mode == "guard"
                            )
                            object.__setattr__(spec, _KEY, state)
                            try:
                                object.__setattr__(spec, "__class__", _CompletingSpec)
                            except BaseException:
                                vars(spec).pop(_KEY)
                                raise
                            state.add(watcher)
                        else:
                            watcher._engine._note_inflight_unavailable(spec.name)
            frame = frame.f_back
    finally:
        del frame


def observe(watcher: Any, module_names: set[str]) -> None:
    """Observe every in-flight load, innermost included.

    A completion callback failure propagates through the import (normal
    import error semantics); used by eager install and post-install
    registration, where the config is frozen or freezing right there.
    """
    _walk(watcher, module_names, "complete")


def observe_ancestors(watcher: Any, module_names: set[str]) -> None:
    """Observe in-flight loads, excluding the innermost bootstrap module.

    The lazy installation path: the module whose body triggered the
    install is not ours to finish.
    """
    _walk(watcher, module_names, "skip")


def observe_enclosing(watcher: Any, module_names: set[str]) -> None:
    """Observe every in-flight load; the innermost completes in guarded mode.

    A completion callback failure is recorded on the engine and surfaces
    at the next relevant boundary while that import itself completes
    normally.
    """
    _walk(watcher, module_names, "guard")
