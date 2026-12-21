"""Device probes, scoped bindings and source checks shared by AutoModel patches."""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import inspect
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import FunctionType, ModuleType
from typing import Any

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
    "_mesh_device_type": (),
    "all_gather_item": ("item", "dtype", "group", "async_op", "local_rank"),
    "CheckpointLifecycle._any_participant_reported": ("self", "reported"),
    "BaseRecipe._dp_allreduce": ("self", "tensor", "op", "include_cp"),
    "_combine_norms": ("norms", "norm_type", "target_device"),
    "BackendConfig.__post_init__": ("self",),
    "MoE.__init__": ("self", "config", "backend"),
    "permute": (
        "tokens",
        "routing_map",
        "probs",
        "num_out_tokens",
        "fused",
        "drop_and_pad",
    ),
    "unpermute": (
        "permuted_tokens",
        "sorted_indices",
        "restore_shape",
        "probs",
        "routing_map",
        "fused",
        "drop_and_pad",
    ),
}

_CALL_VARIANTS = {
    "GroupedExperts.forward": (
        ("self", "x", "token_mask", "weights", "indices", "post_expert_output"),
        (
            "self",
            "x",
            "token_mask",
            "weights",
            "indices",
            "post_expert_output",
            "per_expert_output",
        ),
    ),
    "GroupedExperts._forward_grouped_mm": (
        (
            "self",
            "x",
            "token_mask",
            "weights",
            "indices",
            "gate_and_up_projs",
            "down_projs",
            "gate_up_proj_bias",
            "down_proj_bias",
            "n_local_experts",
            "experts_start_idx",
            "post_expert_output",
        ),
        (
            "self",
            "x",
            "token_mask",
            "weights",
            "indices",
            "gate_and_up_projs",
            "down_projs",
            "gate_up_proj_bias",
            "down_proj_bias",
            "n_local_experts",
            "experts_start_idx",
            "post_expert_output",
            "per_expert_output",
        ),
    ),
    "GroupedExpertsDeepEP.init_token_dispatcher": (
        ("self", "ep_mesh"),
        ("self", "ep_mesh", "max_num_local_experts"),
    ),
    "GroupedExpertsDeepEP.forward": (
        ("self", "x", "token_mask", "weights", "indices", "post_expert_output"),
        (
            "self",
            "x",
            "token_mask",
            "weights",
            "indices",
            "post_expert_output",
            "per_expert_output",
        ),
    ),
    "GroupedExpertsLoRA._forward_grouped_mm_lora": (
        (
            "self",
            "x",
            "token_mask",
            "weights",
            "indices",
            "gate_and_up_projs",
            "down_projs",
            "lora_gate_and_up_A",
            "lora_gate_and_up_B",
            "lora_down_A",
            "lora_down_B",
            "n_local_experts",
            "experts_start_idx",
            "post_expert_output",
        ),
        (
            "self",
            "x",
            "token_mask",
            "weights",
            "indices",
            "gate_and_up_projs",
            "down_projs",
            "lora_gate_and_up_A",
            "lora_gate_and_up_B",
            "lora_down_A",
            "lora_down_B",
            "n_local_experts",
            "experts_start_idx",
            "post_expert_output",
            "per_expert_output",
        ),
    ),
    "GroupedExpertsDeepEPLoRA.forward": (
        ("self", "x", "token_mask", "weights", "indices", "post_expert_output"),
        (
            "self",
            "x",
            "token_mask",
            "weights",
            "indices",
            "post_expert_output",
            "per_expert_output",
        ),
    ),
    "MoEFlexTokenDispatcher.__init__": (
        (
            "self",
            "num_local_experts",
            "local_expert_indices",
            "config",
            "ep_group",
            "hidden_dim",
        ),
        (
            "self",
            "num_local_experts",
            "local_expert_indices",
            "config",
            "ep_group",
            "hidden_dim",
            "max_num_local_experts",
        ),
    ),
}

_NATIVE_FACTORY_FIRST_PARAM = {
    "_BaseNeMoAutoModelClass.from_config": "config",
    "_BaseNeMoAutoModelClass.from_pretrained": "pretrained_model_name_or_path",
}
_NATIVE_FACTORY_KWONLY = (
    "distributed_setup",
    "device_mesh",
    "qat_config",
    "peft_config",
    "fp8_config",
)


def _check_call(original, target):
    qualname = original.__qualname__
    expected = _CALLS.get(qualname)
    variants = _CALL_VARIANTS.get(qualname)
    params = inspect.signature(original).parameters
    if expected is not None and (
        tuple(params) != expected
        or any(p.kind != p.POSITIONAL_OR_KEYWORD for p in params.values())
    ):
        raise RuntimeError(
            f"unsupported AutoModel call signature: {target} {tuple(params)}"
        )
    if variants is not None and (
        tuple(params) not in variants
        or any(p.kind != p.POSITIONAL_OR_KEYWORD for p in params.values())
    ):
        raise RuntimeError(
            f"unsupported AutoModel call signature: {target} {tuple(params)}"
        )
    if qualname == "initialize_distributed":
        names = tuple(params)
        valid_legacy = names == ("backend", "timeout_minutes") and all(
            p.kind == p.POSITIONAL_OR_KEYWORD for p in params.values()
        )
        valid_with_legacy_nccl = (
            names == ("backend", "timeout_minutes", "legacy_nccl")
            and params["backend"].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
            and params["timeout_minutes"].kind
            == inspect.Parameter.POSITIONAL_OR_KEYWORD
            and params["legacy_nccl"].kind == inspect.Parameter.KEYWORD_ONLY
            and params["legacy_nccl"].default is not inspect.Parameter.empty
        )
        if not (valid_legacy or valid_with_legacy_nccl):
            raise RuntimeError(
                f"unsupported AutoModel call signature: {target} {names}"
            )
    if qualname in ("instantiate_infrastructure", "apply_model_infrastructure"):
        device = params.get("device")
        if device is None or device.kind != device.KEYWORD_ONLY:
            raise RuntimeError(f"expected keyword-only device in {target}")
    if qualname == "BackendConfig.__init__":
        self_param = params.get("self")
        dispatcher_param = params.get("dispatcher")
        experts_param = params.get("experts")
        kwdefaults = getattr(original, "__kwdefaults__", None)
        if (
            self_param is None
            or self_param.kind != self_param.POSITIONAL_OR_KEYWORD
            or dispatcher_param is None
            or dispatcher_param.kind != dispatcher_param.KEYWORD_ONLY
            or experts_param is None
            or experts_param.kind != experts_param.KEYWORD_ONLY
            or not isinstance(kwdefaults, dict)
            or "dispatcher" not in kwdefaults
            or "experts" not in kwdefaults
        ):
            raise RuntimeError(
                f"unsupported AutoModel call signature: {target} {tuple(params)}"
            )
    first_arg = _NATIVE_FACTORY_FIRST_PARAM.get(qualname)
    if first_arg is not None:
        param_list = list(params.values())
        if (
            len(param_list) < 2
            or param_list[0].name != "cls"
            or param_list[0].kind != inspect.Parameter.POSITIONAL_OR_KEYWORD
            or param_list[1].name != first_arg
            or param_list[1].kind != inspect.Parameter.POSITIONAL_OR_KEYWORD
            or not any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in param_list)
            or not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in param_list)
            or any(
                (p := params.get(name)) is None
                or p.kind != inspect.Parameter.KEYWORD_ONLY
                for name in _NATIVE_FACTORY_KWONLY
            )
        ):
            raise RuntimeError(
                f"unsupported AutoModel call signature: {target} {tuple(params)}"
            )


def _require_active_module(module_name: str, target: str) -> ModuleType | None:
    if _active is None:
        if not visible_musa():
            return None
        raise RuntimeError(
            f"{target} requires {ROOT_HOOK} before AutoModel import; start a fresh process"
        )
    if sys.modules.get(PACKAGE) is not _root_module:
        raise RuntimeError("AutoModel root module changed after verification")
    for name, obj in tuple(sys.modules.items()):
        if obj is not None and (name == PACKAGE or name.startswith(PACKAGE + ".")):
            _check_loaded_module(obj, name, _active)
    module = sys.modules.get(module_name)
    if module is None:
        raise RuntimeError(f"AutoModel target origin mismatch: {target}")
    if module_name != PACKAGE and not module_name.startswith(PACKAGE + "."):
        raise RuntimeError(f"unexpected AutoModel module origin: {module_name}")
    return module


def _resolve_static_attr(root: Any, attr_path: str) -> Any:
    current = root
    for part in attr_path.split("."):
        current = inspect.getattr_static(current, part)
    return current


def _check_class_methods_origin(
    owner: type, module: ModuleType, module_file: str, target: str
) -> None:
    expected_file = _resolved(module_file)
    for attr in vars(owner).values():
        candidate = (
            attr.__func__ if isinstance(attr, (classmethod, staticmethod)) else attr
        )
        if not inspect.isfunction(candidate):
            continue
        unwrapped = inspect.unwrap(candidate)
        if not inspect.isfunction(unwrapped):
            continue
        code = unwrapped.__code__
        if code.co_filename == "<string>":
            continue
        if (
            unwrapped.__globals__ is not vars(module)
            or _resolved(code.co_filename) != expected_file
        ):
            raise RuntimeError(f"AutoModel target origin mismatch: {target}")


def require_module(module_name: str) -> bool:
    """Verify an AutoModel module belongs to the active verified source tree."""
    return _require_active_module(module_name, module_name) is not None


def require_target(original, target):
    module_name, qualname = target.split(":", 1)
    module = _require_active_module(module_name, target)
    if module is None:
        return False
    body = inspect.unwrap(original)
    module_file = getattr(module, "__file__", None)
    if (
        not inspect.isfunction(body)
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


def require_class_or_method_target(
    original: Any,
    target: str,
    *,
    expected_module_prefix: str | None = None,
) -> bool:
    """Validate an AutoModel class, generated dataclass ``__init__``, or method target.

    Supports:
    - ``classmethod`` / ``staticmethod`` descriptors, bound methods, and ordinary
      AutoModel functions/methods (delegating to :func:`require_target`);
    - generated ``dataclasses`` ``__init__`` methods such as
      ``BackendConfig.__init__`` (verifying owning dataclass origin and call
      signature without source hashes);
    - class targets exported on verified AutoModel modules (such as
      ``fused_a2a:Buffer`` with ``expected_module_prefix="deep_ep"``).
    """
    if isinstance(original, (classmethod, staticmethod)) or inspect.ismethod(original):
        return bool(require_target(original.__func__, target))
    module_name, qualname = target.split(":", 1)
    if inspect.isclass(original):
        module = _require_active_module(module_name, target)
        if module is None:
            return False
        try:
            bound = _resolve_static_attr(module, qualname)
        except AttributeError as exc:
            raise RuntimeError(f"AutoModel target origin mismatch: {target}") from exc
        if bound is not original and not (
            inspect.isclass(bound) and issubclass(bound, original)
        ):
            raise RuntimeError(f"AutoModel target origin mismatch: {target}")
        leaf = qualname.rpartition(".")[2]
        if original.__name__ != leaf:
            raise RuntimeError(f"AutoModel target origin mismatch: {target}")
        if expected_module_prefix is not None:
            cls_module = getattr(original, "__module__", "")
            if cls_module != expected_module_prefix and not cls_module.startswith(
                expected_module_prefix + "."
            ):
                raise RuntimeError(f"AutoModel target origin mismatch: {target}")
        else:
            module_file = getattr(module, "__file__", None)
            if (
                original.__module__ != module_name
                or original.__qualname__ != qualname
                or module_file is None
            ):
                raise RuntimeError(f"AutoModel target origin mismatch: {target}")
            _check_class_methods_origin(original, module, module_file, target)
        return True
    body = inspect.unwrap(original)
    if (
        inspect.isfunction(body)
        and body is original
        and body.__code__.co_filename == "<string>"
        and qualname.endswith(".__init__")
    ):
        module = _require_active_module(module_name, target)
        if module is None:
            return False
        owner_path, _, leaf = qualname.rpartition(".")
        if not owner_path or leaf != "__init__":
            raise RuntimeError(f"AutoModel target origin mismatch: {target}")
        try:
            owner = _resolve_static_attr(module, owner_path)
        except AttributeError as exc:
            raise RuntimeError(f"AutoModel target origin mismatch: {target}") from exc
        module_file = getattr(module, "__file__", None)
        if (
            not inspect.isclass(owner)
            or not dataclasses.is_dataclass(owner)
            or owner.__module__ != module_name
            or owner.__qualname__ != owner_path
            or module_file is None
            or body.__module__ != module_name
            or body.__qualname__ != qualname
        ):
            raise RuntimeError(f"AutoModel target origin mismatch: {target}")
        current_init = inspect.getattr_static(owner, "__init__", None)
        if current_init is not body and (
            not inspect.isfunction(current_init)
            or current_init.__code__ is not body.__code__
        ):
            raise RuntimeError(f"AutoModel target origin mismatch: {target}")
        _check_class_methods_origin(owner, module, module_file, target)
        _check_call(body, target)
        return True
    return bool(require_target(original, target))
