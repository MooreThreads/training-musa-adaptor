"""Guard the native AutoModel model-build and MoE factory boundaries."""

from __future__ import annotations

import functools
import inspect
import sys
from contextvars import ContextVar
from typing import Any

from ..._engine import AttrPatch
from ...backends import automodel_support as _support
from ...backends.automodel_moe import (
    check_expert_features,
    check_moe_model,
    check_quantization,
    get_field,
    require_deepep_patches,
    resolve_backend_selection,
)

BACKEND_INIT_TARGET = (
    "nemo_automodel.components.models.common.utils:BackendConfig.__init__"
)
BACKEND_POST_INIT_TARGET = (
    "nemo_automodel.components.models.common.utils:BackendConfig.__post_init__"
)
MOE_INIT_TARGET = "nemo_automodel.components.moe.layers:MoE.__init__"
FROM_CONFIG_TARGET = (
    "nemo_automodel._transformers.auto_model:_BaseNeMoAutoModelClass.from_config"
)
FROM_PRETRAINED_TARGET = (
    "nemo_automodel._transformers.auto_model:_BaseNeMoAutoModelClass.from_pretrained"
)

_BUILD: ContextVar[tuple[str, int] | None] = ContextVar(
    "automodel_musa_moe_build", default=None
)
_DEFAULT_ID = "automodel.moe.default-torch"
_POST_ID = "automodel.moe.validate-backend"
_MOE_ID = "automodel.moe.require-ep"
_CFG_ID = "automodel.moe.guard-from-config"
_PRE_ID = "automodel.moe.guard-from-pretrained"


def replace_backend_init(original: Any) -> Any:
    # dataclasses generates __init__ with no inspectable source. Verify the
    # owning dataclass and generated signature, then clone its defaults.
    if not _support.require_class_or_method_target(original, BACKEND_INIT_TARGET):
        return None
    module = sys.modules.get(original.__module__)
    if module is None or _support.musa_module(getattr(module, "torch", None)) is None:
        return None
    init = _support.bind_function_globals(original)
    if (
        not isinstance(init.__kwdefaults__, dict)
        or "dispatcher" not in init.__kwdefaults__
    ):
        return None
    init.__kwdefaults__["dispatcher"] = "torch"
    return init


def replace_post_init(original: Any) -> Any:
    if not _support.require_target(original, BACKEND_POST_INIT_TARGET):
        return None

    @functools.wraps(original)
    def post_init(self: Any) -> Any:
        if _support.musa_module(original.__globals__["torch"]) is not None:
            # NeMo's torch fallback would erase an explicitly requested TE expert.
            resolve_backend_selection(self)
            if self.te_fp8 is False:
                self.te_fp8 = None
            if getattr(self, "te_nvfp4", None) is False:
                self.te_nvfp4 = None
        return original(self)

    return post_init


def replace_moe_init(original: Any) -> Any:
    if not _support.require_target(original, MOE_INIT_TARGET):
        return None
    torch = original.__globals__["torch"]

    @functools.wraps(original)
    def init(self: Any, config: Any, backend: Any) -> Any:
        if _support.musa_module(torch) is None:
            return original(self, config, backend)
        build = _BUILD.get()
        if build is not None and build[0] == "other":
            return original(self, config, backend)
        selection = resolve_backend_selection(backend)
        if selection.effective_dispatcher == "deepep":
            ep = build[1] if build is not None else 1
            if (
                ep <= 1
                or not torch.distributed.is_initialized()
                or torch.distributed.get_world_size() % ep
            ):
                raise ValueError(
                    "dispatcher=deepep requires a resolved ep_size > 1 before expert construction; "
                    "use a native distributed_setup"
                )
            if config.n_routed_experts <= 0 or config.n_routed_experts % ep:
                raise ValueError(
                    f"n_routed_experts={config.n_routed_experts} must be positive and divisible by ep_size={ep}"
                )
        result = original(self, config, backend)
        if build is None:
            check_expert_features(self.experts)
        return result

    return init


def _guard_native_factory(original: Any) -> Any:
    # Both verified classmethods take *model_args and keyword-only infrastructure
    # plus arbitrary model kwargs; forward the caller's exact args unchanged.
    # The first argument differs (config vs pretrained_model_name_or_path).
    torch = original.__globals__["torch"]
    signature = inspect.signature(original)

    @functools.wraps(original)
    def build(cls: Any, *args: Any, **kwargs: Any) -> Any:
        if _support.musa_module(torch) is None:
            return original(cls, *args, **kwargs)
        signature.bind(cls, *args, **kwargs)
        setup = kwargs.get("distributed_setup")
        mesh = get_field(setup, "mesh_context")
        devices = get_field(mesh, "device_mesh", kwargs.get("device_mesh"))
        if devices is not None and devices.device_type not in ("musa", "cuda"):
            token = _BUILD.set(("other", 1))
            try:
                return original(cls, *args, **kwargs)
            finally:
                _BUILD.reset(token)
        raw_ep = get_field(mesh, "ep_size", 1)
        ep = 1 if raw_ep is None else raw_ep
        backend = kwargs.get("backend")
        requested = resolve_backend_selection(backend)
        dist = torch.distributed
        if requested.effective_dispatcher == "deepep" or ep > 1:
            if type(ep) is not int or ep < 1:
                raise ValueError(f"distributed.ep_size={ep!r} must be a positive int")
            if ep <= 1 and requested.effective_dispatcher == "deepep":
                raise ValueError("dispatcher=deepep requires distributed.ep_size > 1")
            if dist.is_initialized() and dist.get_world_size() % ep:
                raise ValueError(
                    f"distributed.ep_size={ep!r} must divide world_size={dist.get_world_size()}"
                )
            recipe_flags = {
                "peft": kwargs.get("peft_config"),
                "fp8": kwargs.get("fp8_config"),
                "qat": {"enabled": kwargs.get("qat_config") is not None},
            }
            model_meta = {
                **kwargs,
                "config": kwargs.get("config", args[0] if args else None),
            }
            check_quantization(recipe_flags, model_meta, backend)
        if requested.effective_dispatcher == "deepep":
            require_deepep_patches()
        token = _BUILD.set(("musa", ep))
        try:
            model = original(cls, *args, **kwargs)
        finally:
            _BUILD.reset(token)
        moe_mesh = get_field(mesh, "moe_mesh")
        group = (
            moe_mesh.get_group("ep")
            if ep > 1
            and moe_mesh is not None
            and "ep" in (getattr(moe_mesh, "mesh_dim_names", None) or ("ep",))
            else None
        )
        check_moe_model(
            model,
            dispatcher=requested.effective_dispatcher,
            ep_size=ep,
            ep_group=group,
            allow_empty_layers=get_field(mesh, "pp_size", 1) > 1,
        )
        return model

    return build


def replace_from_config(original: Any) -> Any:
    if _support.require_target(original, FROM_CONFIG_TARGET):
        return _guard_native_factory(original)
    return None


def replace_from_pretrained(original: Any) -> Any:
    if _support.require_target(original, FROM_PRETRAINED_TARGET):
        return _guard_native_factory(original)
    return None


_UPSTREAM = "NeMo AutoModel 85ba620e BackendConfig, shared native model factories and MoE.__init__"
_REMOVE_WHEN = (
    "Remove when the native MUSA factory validates explicit expert parallelism "
    "and supported dispatcher combinations."
)

PATCHES = (
    AttrPatch(
        id=_DEFAULT_ID,
        target=BACKEND_INIT_TARGET,
        replace=replace_backend_init,
        version_gates=_support.VERSION_GATES,
        rationale="The CUDA availability alias can silently select installed DeepEP.",
        strategy="Change only the omitted dispatcher keyword default on the verified MUSA dataclass constructor.",
        upstream=_UPSTREAM,
        remove_when=_REMOVE_WHEN,
    ),
    AttrPatch(
        id=_POST_ID,
        target=BACKEND_POST_INIT_TARGET,
        replace=replace_post_init,
        version_gates=_support.VERSION_GATES,
        rationale="An unsupported TE expert can be silently rewritten to torch_mm by NeMo.",
        strategy="Validate selected backends before normalization and map disabled TE precision flags (te_fp8/te_nvfp4) to None.",
        upstream=_UPSTREAM,
        remove_when=_REMOVE_WHEN,
    ),
    AttrPatch(
        id=_MOE_ID,
        target=MOE_INIT_TARGET,
        replace=replace_moe_init,
        version_gates=_support.VERSION_GATES,
        rationale="World size alone cannot distinguish expert parallelism from pure FSDP.",
        strategy="Check the enclosing native model's actual EP size before constructing an expert.",
        upstream=_UPSTREAM,
        remove_when=_REMOVE_WHEN,
    ),
    AttrPatch(
        id=_CFG_ID,
        target=FROM_CONFIG_TARGET,
        replace=replace_from_config,
        version_gates=_support.VERSION_GATES,
        rationale="The layer constructor cannot see recipe topology or post-PEFT expert types.",
        strategy="Scope the resolved mesh to native construction and check the resulting routed layers.",
        upstream=_UPSTREAM,
        remove_when=_REMOVE_WHEN,
    ),
    AttrPatch(
        id=_PRE_ID,
        target=FROM_PRETRAINED_TARGET,
        replace=replace_from_pretrained,
        version_gates=_support.VERSION_GATES,
        rationale="Loading a checkpoint can replace the expert with a quantized subclass.",
        strategy="Check the effective topology and the actual experts after checkpoint and PEFT transformation.",
        upstream=_UPSTREAM,
        remove_when=_REMOVE_WHEN,
    ),
)
