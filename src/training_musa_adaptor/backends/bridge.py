"""Factories for the source-checked Bridge 0.6.2 function ports."""

from __future__ import annotations

import contextlib
import inspect
import types

from .._engine.compat import source_digest_matches


def replacement(implementation, digest, patch_id):
    """Keep real defaults/annotations, including upstream wrapper decorators.

    The ports use ordinary Python functions and lazy imports, so no source files
    are rewritten or evaluated at runtime. A fresh function per application
    avoids leaking defaults between installations or upstream module reloads.
    """

    def replace(current):
        if not source_digest_matches(current, digest, patch_id):
            return None
        original = inspect.unwrap(current)
        body = inspect.unwrap(implementation)
        result = types.FunctionType(
            body.__code__, body.__globals__, original.__name__, original.__defaults__
        )
        result.__kwdefaults__ = dict(body.__kwdefaults__ or {})
        result.__kwdefaults__.update(original.__kwdefaults__ or {})
        result.__annotations__ = dict(original.__annotations__)
        # The two model-building APIs intentionally add the patch's keyword flags.
        for name in inspect.signature(body).parameters:
            if name not in inspect.signature(original).parameters:
                result.__annotations__[name] = bool
        result.__qualname__ = original.__qualname__
        result.__doc__ = body.__doc__
        result.__module__ = original.__module__
        if hasattr(implementation, "__wrapped__"):
            result = contextlib.contextmanager(result)
        return result

    return replace
