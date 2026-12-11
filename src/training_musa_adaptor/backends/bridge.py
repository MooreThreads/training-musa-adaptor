"""Factories for the signature-checked Bridge 0.6.2 function ports."""

from __future__ import annotations

import contextlib
import inspect
import types


def compatible_parameters(
    current, implementation, *, extra_keywords=(), copy_defaults=False
):
    """Compare the native call contract, apart from explicit patch-only keyword options."""
    if not inspect.isfunction(current) or hasattr(current, "__signature__"):
        return False
    if hasattr(implementation, "__wrapped__"):
        # The sole decorated port is a contextmanager. Never discard a third-party wrapper.
        if current.__code__ is not implementation.__code__ or not hasattr(
            current, "__wrapped__"
        ):
            return False
        current, implementation = current.__wrapped__, implementation.__wrapped__
    if hasattr(current, "__wrapped__") or not inspect.isfunction(current):
        return False
    expected = inspect.signature(implementation, follow_wrapped=False).parameters
    native = inspect.signature(current, follow_wrapped=False).parameters
    if tuple(native) != tuple(name for name in expected if name not in extra_keywords):
        return False
    for name, parameter in native.items():
        other = expected[name]
        if parameter.kind != other.kind:
            return False
        if copy_defaults:
            # The builder copies defaults from upstream, including enum/class objects.
            if (parameter.default is inspect.Parameter.empty) != (
                other.default is inspect.Parameter.empty
            ):
                return False
        elif parameter.default != other.default:
            return False
    return True


def replacement(implementation, *, extra_keywords=()):
    """Keep real defaults/annotations, including upstream wrapper decorators.

    The ports use ordinary Python functions and lazy imports, so no source files
    are rewritten or evaluated at runtime. A fresh function per application
    avoids leaking defaults between installations or upstream module reloads.
    """

    def replace(current):
        if not compatible_parameters(
            current, implementation, extra_keywords=extra_keywords, copy_defaults=True
        ):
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
            return contextlib.contextmanager(result)
        return result

    return replace
