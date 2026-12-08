"""Defer ModelOpt imports in the audited Bridge 0.4.2, 0.6.2 and 0.7.1 modules.

Only each target module's builtins mapping is changed. No global import hook,
fake modelopt package, or on-disk upstream source modification is involved.
"""

from __future__ import annotations

import builtins
import functools
import importlib
import importlib.util
import sys
import types
from collections import ChainMap

from ..._engine import HookPatch

_BRIDGE = "megatron.bridge."
_QWEN_STEP = "models.qwen_vl.qwen3_vl_step"
_TARGETS = (
    "models.conversion.auto_bridge",
    "models.distillation_provider",
    "training.checkpointing",
    "training.train",
    "training.eval",
    "training.gpt_step",
    "training.post_training.checkpointing",
)
_MODULES = {
    "modelopt",
    "modelopt.torch",
    "modelopt.torch.distill",
    "modelopt.torch.distill.plugins",
    "modelopt.torch.distill.plugins.megatron",
    "modelopt.torch.opt",
    "modelopt.torch.opt.plugins",
    "modelopt.torch.opt.plugins.mcore_dist_checkpointing",
    "modelopt.torch.quantization",
    "modelopt.torch.quantization.utils",
}
_MESSAGE = (
    "This operation requires optional dependency nvidia-modelopt[torch]. "
    "Install a version compatible with this Bridge/Core stack before "
    "using ModelOpt quantization, distillation, or checkpoint state."
)


def _available():
    # Do not catch broken installations or transitive import failures.
    if "modelopt" in sys.modules:
        return sys.modules["modelopt"] is not None
    return importlib.util.find_spec("modelopt") is not None


def _resolve(module, name):
    if not _available():
        raise ModuleNotFoundError(_MESSAGE, name="modelopt")
    return getattr(importlib.import_module(module), name)


def _has_modelopt_state(models):
    for model in models:
        modules = getattr(model, "modules", None)
        if modules is None:
            continue
        for child in modules():
            if any(
                cls.__module__.startswith("modelopt.") for cls in type(child).__mro__
            ):
                return True
            if any("modelopt" in key.lower() for key in vars(child)):
                return True
    return False


def _optional_call(module, name, args, kwargs):
    if _available():
        return _resolve(module, name)(*args, **kwargs)
    # Only audited normal-training probes are allowed to return neutral values.
    if name == "is_quantized":
        model = args[0] if args else kwargs["module"]
        if not _has_modelopt_state([model]):
            return False
    elif name == "get_tensor_shapes_adjust_fn_for_distillation":
        models = args[0] if args else kwargs["model"]
        if not _has_modelopt_state(models):
            return None
    elif name in (
        "save_modelopt_state",
        "save_sharded_modelopt_state",
        "restore_modelopt_state",
    ):
        models = args[0] if args else kwargs["model"]
        state = args[1] if len(args) > 1 else kwargs.get("state_dict", {})
        has_state = isinstance(state, dict) and any(
            k.startswith("modelopt_state") for k in state
        )
        if not has_state and not _has_modelopt_state(models):
            return None
    raise ModuleNotFoundError(_MESSAGE, name="modelopt")


class _DistillationType(type):
    def __instancecheck__(cls, instance):
        if _available():
            return isinstance(
                instance, _resolve("modelopt.torch.distill", "DistillationModel")
            )
        if _has_modelopt_state([instance]):
            raise ModuleNotFoundError(_MESSAGE, name="modelopt")
        return False

    def __call__(cls, *args, **kwargs):
        return _resolve("modelopt.torch.distill", "DistillationModel")(*args, **kwargs)


class _DistillationModel(metaclass=_DistillationType):
    pass


class _LazyModule:
    def __init__(self, name):
        self._name = name

    def __getattr__(self, name):
        if self._name == "modelopt" and name == "__version__":
            return _resolve(self._name, name)
        if name.startswith("__"):
            raise AttributeError(name)
        full = self._name + "." + name
        if full in _MODULES:
            return _LazyModule(full)
        if full == "modelopt.torch.distill.DistillationModel":
            return _DistillationModel
        if full == "modelopt.torch.opt.ModeloptStateManager":
            return _resolve(self._name, name)
        if name in (
            "get_tensor_shapes_adjust_fn_for_distillation",
            "is_quantized",
            "restore_modelopt_state",
            "save_modelopt_state",
            "save_sharded_modelopt_state",
        ):

            def optional(*args, **kwargs):
                return _optional_call(self._name, name, args, kwargs)

            return optional

        # All other symbols resolve only on use; no absent-package fallback.
        def required(*args, **kwargs):
            return _resolve(self._name, name)(*args, **kwargs)

        return required


def _scoped_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and (name == "modelopt" or name.startswith("modelopt.")):
        return _LazyModule(name if fromlist else name.split(".")[0])
    if (
        level == 0
        and name == _BRIDGE + "training.post_training.distillation"
        and fromlist in (("loss_func_kd",), ("create_kd_loss_function",))
    ):
        (symbol,) = fromlist

        def distillation_loss(*args, **kwargs):
            return _resolve(name, symbol)(*args, **kwargs)

        distillation_loss.__name__ = symbol
        return types.SimpleNamespace(**{symbol: distillation_loss})
    return builtins.__import__(name, globals, locals, fromlist, level)


class _ScopedBuiltins(ChainMap):
    # CPython uses attribute lookup for the importer on non-dict builtins,
    # including while resolving typing.TypeVar inside an imported module.
    __import__ = staticmethod(_scoped_import)

    @property
    def __dict__(self):  # type: ignore[override]
        # TorchDynamo reads non-dict builtins as a module namespace. Give it
        # the currently visible bindings, including the scoped importer.
        return dict(self)


def _install(target):
    module = sys.modules[_BRIDGE + target]
    original = module.__dict__.get("__builtins__", builtins.__dict__)
    namespace = vars(original) if isinstance(original, types.ModuleType) else original
    if namespace.get("__import__") is not _scoped_import:
        # Functions retain this mapping after import. Only override the
        # importer, so later changes to builtins such as open stay visible.
        module.__dict__["__builtins__"] = _ScopedBuiltins(
            {"__import__": _scoped_import}, namespace
        )


PATCHES = tuple(
    HookPatch(
        id="megatron.bridge.modelopt-optional." + target,
        trigger=_BRIDGE + target,
        run=functools.partial(_install, target),
        version_gates=("megatron-bridge >=0.4.2,<0.8",),
        rationale="Ordinary Bridge training eagerly imports optional NVIDIA ModelOpt modules.",
        strategy="Scope lazy import bindings to audited Bridge modules; absent ordinary probes are neutral, ModelOpt state/features fail explicitly.",
        upstream="Megatron-Bridge 0.4.2, 0.6.2 and 0.7.x: " + target,
        remove_when="Bridge lazily imports ModelOpt and guards ordinary-training probes upstream.",
    )
    for target in _TARGETS
) + (
    HookPatch(
        id="megatron.bridge.modelopt-optional." + _QWEN_STEP,
        trigger=_BRIDGE + _QWEN_STEP,
        run=functools.partial(_install, _QWEN_STEP),
        version_gates=("megatron-bridge >=0.7,<0.8",),
        rationale="Bridge 0.7 Qwen3-VL step eagerly imports distillation/ModelOpt helpers at module import time.",
        strategy="Scope lazy import bindings to qwen3_vl_step; ordinary masked-loss training runs without ModelOpt while distillation resolves lazily.",
        upstream="Megatron-Bridge 0.7.x: " + _QWEN_STEP,
        remove_when="Bridge lazily imports distillation helpers in qwen3_vl_step upstream.",
    ),
)


def optionalize_pyproject(text: str) -> tuple[str, str]:
    """Move a Bridge ModelOpt pin into ``project.optional-dependencies``.

    Bridge 0.4.2 and 0.6.2 keep the pin in ``tool.uv.override-dependencies``;
    the parser also accepts a normal ``project.dependencies`` entry.
    """
    import re

    lines = text.splitlines(keepends=True)
    active = None
    modelopt_line = None
    optional_section = None
    in_uv_overrides = False
    for i, line in enumerate(lines):
        header = re.match(r"^\s*\[([^]]+)\]", line)
        if header:
            active = header.group(1)
            if active == "project.optional-dependencies":
                optional_section = i
            in_uv_overrides = False
            continue
        if active == "tool.uv" and re.match(
            r"^\s*override-dependencies\s*=\s*\[", line
        ):
            in_uv_overrides = True
            continue
        if in_uv_overrides and re.match(r"^\s*\]\s*(#.*)?$", line):
            in_uv_overrides = False
            continue
        if (
            active == "project"
            or active == "tool.uv.override-dependencies"
            or in_uv_overrides
        ) and "nvidia-modelopt" in line:
            match = re.search(r'"(nvidia-modelopt[^"\\]*)"', line)
            if not match:
                raise ValueError("cannot parse nvidia-modelopt dependency")
            if modelopt_line is not None:
                raise ValueError("multiple nvidia-modelopt dependencies")
            modelopt_line = match.group(1)
            lines[i] = ""
    if modelopt_line is None:
        raise ValueError("nvidia-modelopt dependency or uv override not found")
    if optional_section is None:
        raise ValueError("[project.optional-dependencies] section not found")
    if any(re.match(r"^\s*modelopt\s*=", line) for line in lines):
        raise ValueError("modelopt extra already exists")
    lines.insert(optional_section + 1, f'modelopt = ["{modelopt_line}"]\n')
    return "".join(lines), modelopt_line
