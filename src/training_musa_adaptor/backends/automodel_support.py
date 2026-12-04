"""Device probes, scoped bindings and source checks shared by AutoModel patches."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import FunctionType

from .._engine.imports import _PatchedLoader

VERSION_GATES = ("nemo-automodel >=0.8,<0.9", "torch-musa >=2.13,<2.14")
PACKAGE = "nemo_automodel"
ROOT_HOOK = "automodel.import-boundary.device-compat"

_active: Path | None = None
_device_owned = False
_root_module = None


def musa_module(torch):
    """Use the native availability probe without changing CUDA visibility."""
    musa = getattr(torch, "musa", None)
    available = getattr(musa, "is_available", None)
    return musa if callable(available) and available() else None


def visible_musa():
    """Probe the native backend before enforcing the accelerator contract."""
    if (
        getattr(sys.modules.get("torch"), "musa", None) is None
        and importlib.util.find_spec("torch_musa") is None
    ):
        return False
    torch = importlib.import_module("torch")
    if getattr(torch, "musa", None) is None:
        importlib.import_module("torch_musa")
    return bool(torch.musa.is_available())


class ScopedAttributes:
    """Read-through object with a few fixed, function-local attributes."""

    def __init__(self, owner, **attributes):
        self._owner = owner
        self._attributes = attributes

    def __getattr__(self, name):
        if name in self._attributes:
            return self._attributes[name]
        return getattr(self._owner, name)


def bind_function_globals(original, **bindings):
    """Bind reviewed function bytecode to private globals without source exec."""
    body = inspect.unwrap(original)
    namespace = dict(body.__globals__)
    namespace.update(bindings)
    bound = FunctionType(
        body.__code__, namespace, body.__name__, body.__defaults__, body.__closure__
    )
    bound.__kwdefaults__ = (
        None if body.__kwdefaults__ is None else dict(body.__kwdefaults__)
    )
    bound.__annotations__ = dict(body.__annotations__)
    bound.__qualname__ = body.__qualname__
    bound.__module__ = body.__module__
    bound.__doc__ = body.__doc__
    bound.__dict__.update(body.__dict__)
    return bound


def _resolved(path):
    try:
        return Path(path).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(f"cannot resolve AutoModel source origin: {path}") from exc


def _module_path(module, name, source):
    # source is already the physical checkout root. Comparing resolved incoming
    # paths with the canonical module name also rejects redirected submodules.
    base = source.joinpath(*name.split("."))
    origin = getattr(getattr(module, "__spec__", None), "origin", None)
    filename = getattr(module, "__file__", None)
    paths = getattr(module, "__path__", None)
    detail = f"unexpected AutoModel module origin: {name} at {origin or filename}; expected {base}"
    try:
        if paths is not None and tuple(_resolved(p) for p in paths) != (base,):
            raise ValueError(f"package search path {paths}")
        if origin is None and filename is None and paths is not None and base.is_dir():
            return base
        if origin and filename:
            path = _resolved(origin)
            if (
                path in (base.with_suffix(".py"), base / "__init__.py")
                and _resolved(filename) == path
            ):
                return path
    except (ValueError, OSError, RuntimeError) as exc:
        raise RuntimeError(detail) from exc
    raise RuntimeError(detail)


def at_root_boundary():
    module = sys.modules.get(PACKAGE)
    spec = getattr(module, "__spec__", None)
    if (
        spec is None
        or not spec.origin
        or not getattr(spec, "_initializing", False)
        or any(n.startswith(PACKAGE + ".") for n in sys.modules)
    ):
        raise RuntimeError(
            "AutoModel root import boundary missed; start a fresh process"
        )
    loader = spec.loader
    while isinstance(loader, _PatchedLoader):
        loader = loader._wrapped
    if not isinstance(loader, SourceFileLoader) or _resolved(loader.path) != _resolved(
        spec.origin
    ):
        raise RuntimeError(f"unsupported AutoModel source loader at {spec.origin}")
    origin = _resolved(spec.origin)
    if origin.parts[-2:] != (PACKAGE, "__init__.py"):
        raise RuntimeError(f"unexpected AutoModel package origin: {origin}")
    source = origin.parents[1]
    _module_path(module, PACKAGE, source)
    return source


def activate(source, *, owns_device=False):
    global _active, _device_owned, _root_module
    _active = _resolved(source)
    _device_owned = owns_device
    _root_module = sys.modules[PACKAGE]


def owns_device():
    return _device_owned


def clear():
    global _active, _device_owned, _root_module
    _active = None
    _root_module = None
    _device_owned = False


def _check_loaded_module(module, name, source):
    alias = "nemo_automodel.models"
    if name == alias or name.startswith(alias + "."):
        canonical = "nemo_automodel.components.models" + name[len(alias) :]
        target = sys.modules.get(canonical)
        if module is not target:
            spec = getattr(module, "__spec__", None)
            loader = getattr(spec, "loader", None)
            if not (
                spec is not None
                and getattr(spec, "_initializing", False)
                and spec.name == name
                and spec.origin is None
                and loader is not None
                and type(loader) is vars(_root_module).get("_AliasLoader")
                and getattr(module, "__loader__", None) is loader
                and getattr(loader, "_real_name", None) == canonical
                and getattr(module, "__file__", None) is None
            ):
                raise RuntimeError(f"unexpected AutoModel module origin: {name}")
            if target is None:
                base = source.joinpath(*canonical.split("."))
                if not (base.is_dir() or base.with_suffix(".py").is_file()):
                    raise RuntimeError(f"unexpected AutoModel module origin: {name}")
            else:
                _module_path(target, canonical, source)
            return
        name = canonical
    _module_path(module, name, source)


_CALLS = {
    "destroy_global_state": (),
    "initialize_distributed": ("backend", "timeout_minutes"),
    "_mesh_device_type": (),
    "all_gather_item": ("item", "dtype", "group", "async_op", "local_rank"),
    "CheckpointLifecycle._any_participant_reported": ("self", "reported"),
    "BaseRecipe._dp_allreduce": ("self", "tensor", "op", "include_cp"),
    "_combine_norms": ("norms", "norm_type", "target_device"),
}


def _check_call(original, target):
    qualname = original.__qualname__
    expected = _CALLS.get(qualname)
    params = inspect.signature(original).parameters
    if expected is not None and (
        tuple(params) != expected
        or any(p.kind != p.POSITIONAL_OR_KEYWORD for p in params.values())
    ):
        raise RuntimeError(
            f"unsupported AutoModel call signature: {target} {tuple(params)}"
        )
    if qualname in ("instantiate_infrastructure", "apply_model_infrastructure"):
        device = params.get("device")
        if device is None or device.kind != device.KEYWORD_ONLY:
            raise RuntimeError(f"expected keyword-only device in {target}")


def require_target(original, target):
    if _active is None:
        if not visible_musa():
            return False
        raise RuntimeError(
            f"{target} requires {ROOT_HOOK} before AutoModel import; start a fresh process"
        )
    if sys.modules.get(PACKAGE) is not _root_module:
        raise RuntimeError("AutoModel root module changed after verification")
    module_name, qualname = target.split(":", 1)
    module = sys.modules.get(module_name)
    for name, obj in tuple(sys.modules.items()):
        if obj is not None and (name == PACKAGE or name.startswith(PACKAGE + ".")):
            _check_loaded_module(obj, name, _active)
    body = inspect.unwrap(original)
    module_file = getattr(module, "__file__", None) if module is not None else None
    if (
        not inspect.isfunction(body)
        or module is None
        or body.__globals__ is not vars(module)
        or body.__qualname__ != qualname
        or module_file is None
        or _resolved(body.__code__.co_filename) != _resolved(module_file)
    ):
        raise RuntimeError(f"AutoModel target origin mismatch: {target}")
    if body is not original:
        from torch.utils._contextlib import context_decorator

        if (
            qualname != "_clip_grad_norm_impl"
            or original.__wrapped__ is not body
            or original.__code__ not in context_decorator.__code__.co_consts
        ):
            raise RuntimeError(f"unexpected decorator on AutoModel target: {target}")
    _check_call(body, target)
    return True
