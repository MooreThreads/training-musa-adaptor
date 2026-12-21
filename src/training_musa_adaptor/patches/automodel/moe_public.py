"""Guard the native AutoModel model-build and MoE factory boundaries."""

from __future__ import annotations

import functools
import inspect
import json
import sys
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace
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

_BUILD: ContextVar[tuple[str, int, Callable[[], None] | None] | None] = ContextVar(
    "automodel_musa_moe_build", default=None
)
_UNCHECKED = object()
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
        or "experts" not in init.__kwdefaults__
    ):
        return None
    init.__kwdefaults__["dispatcher"] = "torch"
    init.__kwdefaults__["experts"] = "torch_mm"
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
        if build is not None and build[2] is not None:
            # A custom model can declare its routing only inside MoE.__init__.
            build[2]()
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
            check_expert_features(
                self.experts, requested_experts=selection.requested_experts
            )
        return result

    return init


_ROUTING_OVERRIDE_KEYS = (
    "n_routed_experts",
    "num_experts",
    "num_local_experts",
    "num_hidden_layers",
    "mlp_only_layers",
    "first_k_dense_replace",
    "decoder_sparse_step",
    "text_config",
    "architectures",
)


class _ConfigOverlay:
    """Read-only attribute overlay for evaluating routing overrides without mutating config."""

    def __init__(self, base: Any, overrides: Mapping[str, Any]) -> None:
        self._base = base
        self._overrides = overrides

    def __getattr__(self, name: str) -> Any:
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._base, name)


def _merge_mapping_override(existing: Any, override: Any) -> Any:
    if existing is None or not isinstance(override, Mapping):
        return override
    if isinstance(existing, Mapping):
        merged = dict(existing)
        merged.update(override)
        return merged
    return _ConfigOverlay(existing, dict(override))


def _apply_config_overrides(config: Any, kwargs: Mapping[str, Any]) -> Any:
    if config is None:
        return None
    overrides = {key: kwargs[key] for key in _ROUTING_OVERRIDE_KEYS if key in kwargs}
    if not overrides:
        return config
    if "text_config" in overrides:
        overrides["text_config"] = _merge_mapping_override(
            get_field(config, "text_config"), overrides["text_config"]
        )
    if isinstance(config, Mapping):
        merged = dict(config)
        merged.update(overrides)
        return merged
    return _ConfigOverlay(config, overrides)


def _local_config(
    source: Any,
    *,
    subfolder: Any = None,
    revision: Any = None,
) -> Any:
    """Inspect a local checkpoint only. Let NeMo handle remote or invalid sources."""
    if not isinstance(source, (str, Path)) or not source:
        return source
    if revision:
        return None
    try:
        base = Path(source)
        if subfolder:
            if not isinstance(subfolder, (str, Path)):
                return None
            base = base / subfolder
        path = base / "config.json"
        if path.is_file():
            return json.loads(path.read_bytes())
    except (OSError, ValueError):
        pass
    return None


def _declares_routing(config: Any) -> bool:
    """Recognize native expert counts, including multimodal text configs."""
    for section in (config, get_field(config, "text_config")):
        counts = (
            get_field(section, key)
            for key in ("n_routed_experts", "num_experts", "num_local_experts")
        )
        if not any(type(count) is int and count > 0 for count in counts):
            continue
        layers = get_field(section, "num_hidden_layers")
        if type(layers) is int:
            dense = get_field(section, "mlp_only_layers") or ()
            first = get_field(section, "first_k_dense_replace", 0) or 0
            step = get_field(section, "decoder_sparse_step", 1) or 1
            if not any(
                i not in dense and (i + 1) % step == 0 for i in range(first, layers)
            ):
                continue
        if get_field(config, "architectures") is not None or hasattr(
            config, "architectures"
        ):
            from nemo_automodel._transformers.model_init import get_is_hf_model

            native = (
                SimpleNamespace(**config) if isinstance(config, Mapping) else config
            )
            return not get_is_hf_model(native, False)
        return True
    return False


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
            token = _BUILD.set(("other", 1, None))
            try:
                return original(cls, *args, **kwargs)
            finally:
                _BUILD.reset(token)
        raw_ep = get_field(mesh, "ep_size", 1)
        ep = 1 if raw_ep is None else raw_ep
        backend = kwargs.get("backend")
        requested = resolve_backend_selection(backend)
        dist = torch.distributed
        distributed_moe = requested.effective_dispatcher == "deepep" or ep > 1
        explicit_mapping_torch_mm = isinstance(backend, Mapping) and (
            requested.requested_experts in ("torch_mm", "gmm")
        )
        if distributed_moe:
            if type(ep) is not int or ep < 1:
                raise ValueError(f"distributed.ep_size={ep!r} must be a positive int")
            if ep <= 1 and requested.effective_dispatcher == "deepep":
                raise ValueError("dispatcher=deepep requires distributed.ep_size > 1")
            if dist.is_initialized() and dist.get_world_size() % ep:
                raise ValueError(
                    f"distributed.ep_size={ep!r} must divide world_size={dist.get_world_size()}"
                )

        require_routed = distributed_moe or explicit_mapping_torch_mm
        raw_config = kwargs.get("config")
        if raw_config is None:
            raw_config = (
                args[0] if args else kwargs.get("pretrained_model_name_or_path")
            )
        resolved_config = _apply_config_overrides(
            _local_config(
                raw_config,
                subfolder=kwargs.get("subfolder"),
                revision=kwargs.get("revision"),
            ),
            kwargs,
        )
        checked_config: Any = _UNCHECKED

        def preflight() -> None:
            nonlocal checked_config
            if checked_config is resolved_config:
                return
            recipe_flags = {
                "peft": kwargs.get("peft_config"),
                "fp8": kwargs.get("fp8_config"),
                "qat": {"enabled": kwargs.get("qat_config") is not None},
            }
            check_quantization(
                recipe_flags, {**kwargs, "config": resolved_config}, backend
            )
            checked_config = resolved_config

        # BackendConfig() defaults to torch_mm even for dense models. Only an
        # explicit mapping or distributed topology requires routed layers.
        if require_routed or (
            not kwargs.get("force_hf") and _declares_routing(resolved_config)
        ):
            preflight()
        if requested.effective_dispatcher == "deepep":
            require_deepep_patches()
        orig_get_hf_config = original.__globals__.get("get_hf_config")
        target_call = original
        if callable(orig_get_hf_config):

            @functools.wraps(orig_get_hf_config)
            def _observed_get_hf_config(*cfg_args: Any, **cfg_kwargs: Any) -> Any:
                loaded = orig_get_hf_config(*cfg_args, **cfg_kwargs)
                nonlocal resolved_config
                resolved_config = _apply_config_overrides(loaded, kwargs)
                if require_routed or (
                    not kwargs.get("force_hf") and _declares_routing(resolved_config)
                ):
                    preflight()
                return loaded

            target_call = _support.bind_function_globals(
                original, get_hf_config=_observed_get_hf_config
            )
        token = _BUILD.set(("musa", ep, preflight))
        try:
            model = target_call(cls, *args, **kwargs)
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
        count = check_moe_model(
            model,
            dispatcher=requested.effective_dispatcher,
            ep_size=ep,
            ep_group=group,
            allow_empty_layers=get_field(mesh, "pp_size", 1) > 1,
            requested_experts=requested.requested_experts,
            require_routed_layers=require_routed,
        )
        if count:
            preflight()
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
        rationale="The CUDA availability alias can silently select DeepEP, while disabling it drifts experts away from torch_mm.",
        strategy="Set omitted dispatcher='torch' and experts='torch_mm' defaults on the verified MUSA dataclass constructor.",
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
