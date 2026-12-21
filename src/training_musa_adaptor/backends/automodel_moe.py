"""Runtime AutoModel MoE/DeepEP checks and capability probes shared by patches.

This module lives beside ``backends/automodel_support.py``, exports no
``PATCHES``, and does not participate in patch registration. Default AutoModel
MoE patches and downstream consumers import runtime invariants from here
without introducing patch-to-patch imports or example-only single-node limits.
"""

from __future__ import annotations

import ast
import importlib.metadata
import inspect
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .._engine.compat import find_spec_without_watchers

__all__ = [
    "DEEPEP_BUFFER_SHIM_PATCH_ID",
    "DEEPEP_BUFFER_SHIM_SPEC",
    "DEEPEP_CORE_PATCH_IDS",
    "DEEPEP_EVENT_OVERLAP_PATCH_ID",
    "DEEPEP_EVENT_OVERLAP_SPEC",
    "MoESelection",
    "buffer_supports_explicit_teardown",
    "check_expert_features",
    "check_moe_model",
    "check_mp_policy",
    "check_quantization",
    "deep_ep_buffer_needs_teardown_shim",
    "deep_ep_utils_needs_event_overlap_export",
    "deep_ep_version_v1",
    "deep_ep_version_v2",
    "format_dtype",
    "get_field",
    "is_enabled",
    "require_choice",
    "require_deepep_patches",
    "required_deepep_patch_ids",
    "resolve_backend_selection",
]

DEEPEP_EVENT_OVERLAP_PATCH_ID = "automodel.deepep.utils-event-overlap-export"
DEEPEP_EVENT_OVERLAP_SPEC = ">=2.0,<3.0"
DEEPEP_BUFFER_SHIM_PATCH_ID = "automodel.deepep.buffer-musa-signature"
DEEPEP_BUFFER_SHIM_SPEC = ">=1.1,<1.2"
DEEPEP_CORE_PATCH_IDS = (
    "automodel.deepep.empty-route-graph",
    "automodel.deepep.moe-permute-unfused",
    "automodel.deepep.deterministic.permute",
    "automodel.deepep.deterministic.unpermute",
)


def get_field(obj: Any, name: str, default: Any = None) -> Any:
    """Read a field from either a mapping or an attribute-bearing object."""
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def require_choice(field: str, value: Any, allowed: tuple[Any, ...]) -> None:
    """Validate that a field value belongs to the supported set."""
    if value not in allowed:
        raise ValueError(f"{field}={value!r}; allowed values: {allowed}")


def format_dtype(value: Any) -> str:
    """Normalize a torch dtype or string label into a canonical short name."""
    return str(value).removeprefix("torch.")


def is_enabled(value: Any, *, default: bool = True) -> bool:
    """Interpret a boolean flag or mapping/object with an ``enabled`` switch."""
    if value is None or isinstance(value, bool):
        return bool(value)
    return bool(get_field(value, "enabled", default))


@dataclass(frozen=True)
class MoESelection:
    requested_dispatcher: str | None
    effective_dispatcher: str
    requested_experts: str | None
    effective_experts: str


def resolve_backend_selection(backend: Any) -> MoESelection:
    """Validate and resolve the AutoModel MoE dispatcher and expert backend."""
    requested = get_field(backend, "dispatcher")
    dispatcher = "torch" if requested is None else requested
    require_choice("model.backend.dispatcher", dispatcher, ("torch", "deepep"))
    experts = get_field(backend, "experts")
    if dispatcher == "deepep":
        require_choice("model.backend.experts", experts, ("torch_mm", "gmm"))
    elif experts is not None:
        require_choice("model.backend.experts", experts, ("torch", "torch_mm", "gmm"))
    for key, allowed in (
        ("dispatcher_async_dispatch", (False,)),
        ("dispatcher_recompute_cache", ("none",)),
        ("dispatcher_capacity_factor", (None,)),
        ("dispatcher_equal_token_counts", (False,)),
    ):
        require_choice(
            f"model.backend.{key}", get_field(backend, key, allowed[0]), allowed
        )
    effective_experts = "torch_mm" if experts in (None, "gmm") else str(experts)
    return MoESelection(
        requested,
        dispatcher,
        experts,
        effective_experts,
    )


def _deep_ep_version_matches(spec: str) -> bool:
    try:
        version = importlib.metadata.version("deep-ep")
    except importlib.metadata.PackageNotFoundError:
        return False
    from packaging.specifiers import SpecifierSet
    from packaging.version import InvalidVersion

    try:
        return SpecifierSet(spec, prereleases=True).contains(version, prereleases=True)
    except InvalidVersion:
        return False


def deep_ep_version_v1() -> bool:
    """Return whether installed deep-ep matches the 1.1.x line."""
    return _deep_ep_version_matches(DEEPEP_BUFFER_SHIM_SPEC)


def deep_ep_version_v2() -> bool:
    """Return whether installed deep-ep matches the 2.x line."""
    return _deep_ep_version_matches(DEEPEP_EVENT_OVERLAP_SPEC)


def _ast_iter_stmts(nodes: list[ast.stmt]) -> list[ast.stmt]:
    flat: list[ast.stmt] = []
    for node in nodes:
        flat.append(node)
        if isinstance(node, ast.If):
            flat.extend(_ast_iter_stmts(node.body))
            flat.extend(_ast_iter_stmts(node.orelse))
        elif isinstance(node, ast.Try):
            flat.extend(_ast_iter_stmts(node.body))
            flat.extend(_ast_iter_stmts(node.orelse))
            flat.extend(_ast_iter_stmts(node.finalbody))
            for handler in node.handlers:
                flat.extend(_ast_iter_stmts(handler.body))
    return flat


def _ast_exports_symbol(nodes: list[ast.stmt], name: str) -> bool:
    for node in _ast_iter_stmts(nodes):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*" or (alias.asname or alias.name) == name:
                    return True
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == name:
                return True
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return True
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == name:
                return True
    return False


def deep_ep_utils_needs_event_overlap_export() -> bool:
    """Probe deep_ep >=2.0,<3.0 utils/__init__.py without importing deep_ep."""
    if not deep_ep_version_v2():
        return False
    try:
        spec = find_spec_without_watchers("deep_ep")
    except Exception:
        return False
    locations = getattr(spec, "submodule_search_locations", None)
    if not locations:
        return False
    pkg_root = Path(next(iter(locations)))
    utils_init = pkg_root / "utils" / "__init__.py"
    event_file = pkg_root / "utils" / "event.py"
    if not utils_init.is_file() or not event_file.is_file():
        return False
    try:
        utils_tree = ast.parse(utils_init.read_text(encoding="utf-8", errors="replace"))
        event_tree = ast.parse(event_file.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError):
        return False
    if _ast_exports_symbol(utils_tree.body, "EventOverlap"):
        return False
    return any(
        isinstance(node, ast.ClassDef) and node.name == "EventOverlap"
        for node in event_tree.body
    )


def buffer_supports_explicit_teardown(buffer_cls: Any) -> bool | None:
    """Return whether a vendor Buffer class natively supports explicit teardown."""
    if not inspect.isclass(buffer_cls):
        return None
    try:
        vendor_parameters = inspect.signature(buffer_cls.__init__).parameters
    except (TypeError, ValueError):
        return None
    return "explicitly_destroy" in vendor_parameters or hasattr(buffer_cls, "destroy")


def _ast_buffer_supports_explicit_teardown(
    source_path: Path, class_name: str = "Buffer"
) -> bool | None:
    """Inspect a Python module file via AST for a Buffer class teardown API."""
    if not source_path.is_file():
        return None
    try:
        tree = ast.parse(source_path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError):
        return None
    for node in _ast_iter_stmts(tree.body):
        if not isinstance(node, ast.ClassDef) or node.name != class_name:
            continue
        for member in _ast_iter_stmts(node.body):
            if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if member.name == "destroy":
                    return True
                if member.name == "__init__":
                    params = (
                        member.args.posonlyargs
                        + member.args.args
                        + member.args.kwonlyargs
                    )
                    if any(arg.arg == "explicitly_destroy" for arg in params):
                        return True
        return False
    return None


def _resolve_ast_buffer_targets(pkg_root: Path) -> list[tuple[Path, str]]:
    """Locate candidate (module_path, class_name) targets defining deep_ep.Buffer."""
    candidates: list[tuple[Path, str]] = []
    seen: set[tuple[Path, str]] = set()

    def _add(path: Path, symbol: str) -> None:
        key = (path, symbol)
        if key not in seen and path.is_file():
            seen.add(key)
            candidates.append(key)

    queue: list[tuple[Path, str]] = [(pkg_root / "__init__.py", "Buffer")]
    visited: set[tuple[Path, str]] = set()
    for _ in range(4):
        if not queue:
            break
        current, symbol = queue.pop(0)
        if (current, symbol) in visited or not current.is_file():
            continue
        visited.add((current, symbol))
        _add(current, symbol)
        try:
            tree = ast.parse(current.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError):
            continue
        for node in _ast_iter_stmts(tree.body):
            if not isinstance(node, ast.ImportFrom) or not node.level:
                continue
            for alias in node.names:
                if (alias.asname or alias.name) != symbol:
                    continue
                target_symbol = alias.name
                base_dir = current.parent
                for _ in range(node.level - 1):
                    base_dir = base_dir.parent
                rel_parts = node.module.split(".") if node.module else []
                target_base = base_dir.joinpath(*rel_parts)
                for candidate in (
                    target_base.with_suffix(".py"),
                    target_base / "__init__.py",
                ):
                    if candidate.is_file():
                        _add(candidate, target_symbol)
                        queue.append((candidate, target_symbol))
    for fallback in (
        pkg_root / "buffer.py",
        pkg_root / "buffers" / "legacy.py",
        pkg_root / "buffers" / "__init__.py",
        pkg_root / "__init__.py",
    ):
        _add(fallback, "Buffer")
    return candidates


def deep_ep_buffer_needs_teardown_shim() -> bool:
    """Return whether deep_ep >=1.1,<1.2 requires the Buffer teardown shim."""
    if not deep_ep_version_v1():
        return False
    loaded = sys.modules.get("deep_ep")
    if loaded is not None:
        buffer_cls = getattr(loaded, "Buffer", None)
        if getattr(buffer_cls, "_musa_shim", False):
            return True
        return buffer_supports_explicit_teardown(buffer_cls) is False
    try:
        spec = find_spec_without_watchers("deep_ep")
    except Exception:
        return False
    locations = getattr(spec, "submodule_search_locations", None)
    if locations:
        pkg_root = Path(next(iter(locations)))
        for candidate, symbol in _resolve_ast_buffer_targets(pkg_root):
            supported = _ast_buffer_supports_explicit_teardown(candidate, symbol)
            if supported is not None:
                return not supported
        return False
    origin = getattr(spec, "origin", None)
    if origin:
        supported = _ast_buffer_supports_explicit_teardown(Path(origin))
        if supported is not None:
            return not supported
    return False


def required_deepep_patch_ids() -> tuple[str, ...]:
    """Return DeepEP patch IDs required for the installed deep_ep build."""
    result: list[str] = []
    if deep_ep_utils_needs_event_overlap_export():
        result.append(DEEPEP_EVENT_OVERLAP_PATCH_ID)
    result.extend(DEEPEP_CORE_PATCH_IDS[:2])
    if deep_ep_buffer_needs_teardown_shim():
        result.append(DEEPEP_BUFFER_SHIM_PATCH_ID)
    result.extend(DEEPEP_CORE_PATCH_IDS[2:])
    return tuple(result)


def require_deepep_patches() -> None:
    """Resolve the pinned bindings before DeepEP can initialize a communicator."""
    from ..activation import apply, is_applied

    ids = required_deepep_patch_ids()
    apply(ids)
    missing = [key for key in ids if not is_applied(key)]
    if missing:
        raise ValueError(
            f"dispatcher=deepep requires all pinned MUSA patches; missing: {missing}"
        )


def check_quantization(recipe: Any, model: Any, backend: Any) -> None:
    """Reject quantized base models, FP8/NVFP4/QAT flags, and non-BF16 LoRA."""
    for key in ("fp8", "qat"):
        if is_enabled(get_field(recipe, key), default=False):
            raise ValueError(f"{key} must be disabled for BF16 training")
    for key in ("te_fp8", "te_nvfp4", "te_quantization"):
        value = get_field(backend, key)
        if value is not None and value is not False:
            raise ValueError(f"model.backend.{key} must be disabled for BF16 training")
    config = get_field(model, "config")
    for section in (model, config, get_field(config, "text_config")):
        for key in ("torch_dtype", "dtype"):
            require_choice(
                f"model.{key}",
                format_dtype(get_field(section, key)),
                ("None", "auto", "float32", "fp32", "bfloat16", "bf16"),
            )
    require_choice(
        "peft.lora_dtype",
        format_dtype(get_field(get_field(recipe, "peft"), "lora_dtype")),
        ("None", "bfloat16", "bf16"),
    )
    require_choice(
        "peft.expert_weight_format",
        get_field(get_field(recipe, "peft"), "expert_weight_format", "unquantized"),
        ("unquantized",),
    )
    # Native create_bnb_config returns None when both flags are disabled.
    bnb = get_field(recipe, "quantization")
    if bnb is True or get_field(bnb, "load_in_4bit") or get_field(bnb, "load_in_8bit"):
        raise ValueError("quantization.load_in_4bit/load_in_8bit must be disabled")
    for section in (
        recipe,
        model,
        config,
        get_field(config, "text_config"),
        get_field(recipe, "peft"),
    ):
        for key in (
            "quantization_config",
            "load_in_4bit",
            "load_in_8bit",
            "use_qlora",
            "_nvfp4_resident",
        ):
            value = get_field(section, key)
            # NeMo consumes a present bnb/quantization descriptor even when
            # it has no 'enabled' switch (including an empty descriptor).
            if value is not None and value is not False:
                raise ValueError(f"{key} must be disabled for a nonquantized BF16 base")
    modules_fn = getattr(model, "modules", None)
    if callable(modules_fn):
        for module in modules_fn():
            if getattr(module, "_nvfp4_resident", False):
                raise ValueError(
                    "_nvfp4_resident must be disabled for a nonquantized BF16 base"
                )


def check_mp_policy(prefix: str, policy: Any) -> None:
    """Validate an explicit MixedPrecisionPolicy mapping or dataclass."""
    if policy is None:
        return
    require_choice(
        f"{prefix}.param_dtype",
        format_dtype(get_field(policy, "param_dtype")),
        ("bfloat16", "bf16"),
    )
    require_choice(
        f"{prefix}.reduce_dtype",
        format_dtype(get_field(policy, "reduce_dtype")),
        ("float32", "fp32"),
    )
    require_choice(
        f"{prefix}.output_dtype",
        format_dtype(get_field(policy, "output_dtype")),
        ("None", "bfloat16", "bf16"),
    )


def check_expert_features(expert: Any, *, requested_experts: str | None = None) -> None:
    """Inspect the actual expert after PEFT injection, before optimization."""
    from nemo_automodel.components._peft.lora_experts import (
        GroupedExpertsDeepEPLoRA,
        GroupedExpertsLoRA,
    )
    from nemo_automodel.components.moe.experts import (
        GroupedExperts,
        GroupedExpertsDeepEP,
    )
    from torch.distributed.fsdp import FSDPModule

    cls: type[Any] = type(expert)
    if isinstance(expert, FSDPModule):
        # fully_shard creates a direct (FSDPModule, original_cls) subclass.
        cls = next(c for c in cls.__bases__ if not issubclass(c, FSDPModule))
    if getattr(expert, "_nvfp4_resident", False):
        raise ValueError(
            "actual expert uses _nvfp4_resident; nonquantized BF16 experts are required"
        )
    if cls not in (
        GroupedExperts,
        GroupedExpertsDeepEP,
        GroupedExpertsLoRA,
        GroupedExpertsDeepEPLoRA,
    ):
        raise ValueError(
            f"actual expert class {cls.__name__} is outside the nonquantized public GroupedExperts profile"
        )
    bias = any(
        getattr(getattr(expert, k, None), "requires_grad", False)
        for k in ("gate_up_proj_bias", "down_proj_bias")
    )
    if getattr(expert, "use_mxfp8", False):
        raise ValueError("actual expert uses torch_mm_mxfp8; BF16 torch_mm is required")
    lora = cls in (GroupedExpertsLoRA, GroupedExpertsDeepEPLoRA)
    if lora and bias:
        raise ValueError(
            "expert LoRA + trainable routed expert_bias is unsupported; expert bias must be frozen"
        )
    uses_grouped_mm = cls in (
        GroupedExpertsDeepEP,
        GroupedExpertsDeepEPLoRA,
    ) or bool(getattr(expert, "use_torch_mm", False))
    if requested_experts is not None:
        expected_grouped = requested_experts in ("torch_mm", "gmm")
        if (
            cls in (GroupedExperts, GroupedExpertsLoRA)
            and uses_grouped_mm != expected_grouped
        ):
            raise ValueError(
                f"{cls.__name__}.use_torch_mm={uses_grouped_mm} does not match "
                f"requested experts={requested_experts!r}"
            )
    for name in ("gate_and_up_projs", "down_projs"):
        param = getattr(expert, name)
        if format_dtype(param.dtype) not in ("float32", "bfloat16"):
            raise ValueError(
                f"{cls.__name__}.{name} dtype must be BF16 or FP32 master storage"
            )
        shape = getattr(param, "shape", None)
        if uses_grouped_mm and shape is not None and len(shape) == 3:
            k_dim, n_dim = int(shape[-2]), int(shape[-1])
            if k_dim % 8 != 0 or n_dim % 8 != 0:
                raise ValueError(
                    f"{cls.__name__}.{name} shape {tuple(shape)} has matrix dims "
                    f"({k_dim}, {n_dim}) not divisible by 8 (16-byte BF16 alignment "
                    "required for torch._grouped_mm; configure "
                    "model.backend.experts='torch' for unaligned dimensions)"
                )
    if not (bias or lora):
        return

    from ..activation import is_applied

    deepep = cls in (GroupedExpertsDeepEP, GroupedExpertsDeepEPLoRA)
    if deepep:
        require_choice(
            "expert.dispatcher_backend", expert.dispatcher_backend, ("deepep",)
        )
    elif not expert.use_torch_mm:
        raise ValueError(
            "trainable expert_bias and expert LoRA require experts=torch_mm or gmm"
        )

    if lora:
        for name in (
            "lora_gate_and_up_A",
            "lora_gate_and_up_B",
            "lora_down_A",
            "lora_down_B",
        ):
            require_choice(
                f"{name}.dtype",
                format_dtype(getattr(expert, name).dtype),
                ("bfloat16",),
            )
        required: tuple[str, ...] = (
            ("automodel.moe.lora-empty-receive",)
            if deepep
            else ("automodel.moe.lora-empty-matmul",)
        )
    else:
        for name in ("gate_up_proj_bias", "down_proj_bias"):
            param = getattr(expert, name, None)
            if param is not None:
                require_choice(
                    f"{name}.dtype", format_dtype(param.dtype), ("float32", "bfloat16")
                )
        # Native Torch-MUSA 2.13 segment_reduce covers bias gradient reductions;
        # only the empty-route autograd edge patch remains required.
        required = (
            ("automodel.deepep.empty-route-graph",)
            if deepep
            else ("automodel.moe.public-torch-bias-edges",)
        )
    missing = [patch_id for patch_id in required if not is_applied(patch_id)]
    if missing:
        raise ValueError(
            f"{cls.__name__} requires applied MUSA patches before training: {missing}"
        )


def check_moe_model(
    model: Any,
    *,
    dispatcher: str,
    ep_size: int,
    ep_group: Any = None,
    allow_empty_layers: bool = False,
    requested_experts: str | None = None,
    require_routed_layers: bool | None = None,
) -> int:
    """Check every routed layer after PEFT/FSDP and before the first update."""
    import torch.distributed as dist
    from nemo_automodel.components.moe.experts import (
        GroupedExperts,
        GroupedExpertsDeepEP,
    )
    from nemo_automodel.components.moe.layers import MoE

    parts = (
        list(model.parts)
        if not callable(getattr(model, "named_modules", None))
        and isinstance(getattr(model, "parts", None), (list, tuple))
        else [model]
    )
    expected = GroupedExpertsDeepEP if dispatcher == "deepep" else GroupedExperts
    count = 0
    for part in parts:
        for name, module in part.named_modules():
            if not isinstance(module, MoE):
                continue
            expert = module.experts
            check_expert_features(expert, requested_experts=requested_experts)
            if not isinstance(expert, expected):
                raise ValueError(
                    f"{name}: dispatcher={dispatcher} requires {expected.__name__}, got {type(expert).__name__}"
                )
            if ep_size > 1:
                mesh = getattr(expert.gate_and_up_projs, "device_mesh", None)
                if mesh is None or "ep" not in (mesh.mesh_dim_names or ()):
                    raise ValueError(
                        f"{name}: expected a named ep mesh for ep_size={ep_size}"
                    )
                axis = mesh.mesh_dim_names.index("ep")
                group = mesh.get_group("ep")
                members = dist.get_process_group_ranks(group)
                if (
                    len(members) != ep_size
                    or getattr(expert.down_projs, "device_mesh", None) != mesh
                    or not expert.down_projs.placements[axis].is_shard(0)
                    or not expert.gate_and_up_projs.placements[axis].is_shard(0)
                    or expert.n_routed_experts % ep_size
                    or (
                        ep_group is not None
                        and members != dist.get_process_group_ranks(ep_group)
                    )
                ):
                    raise ValueError(
                        f"{name}: expert ownership/ep_size mismatch on ranks {members}"
                    )
                if dispatcher == "deepep" and (
                    expert.ep_size != ep_size
                    or expert.dispatcher_backend != "deepep"
                    or expert.token_dispatcher is None
                    or dist.get_process_group_ranks(expert.token_dispatcher.group)
                    != members
                ):
                    raise ValueError(
                        f"{name}: expected a DeepEP token dispatcher on EP ranks {members}"
                    )
            count += 1
    must_have_routed = (
        ep_size > 1
        or dispatcher == "deepep"
        or requested_experts in ("torch_mm", "gmm")
        if require_routed_layers is None
        else require_routed_layers
    )
    # Check the entire PP model for routed builds, not unrelated dense builds.
    if count or must_have_routed:
        if len(parts) != 1 or parts[0] is not model:
            check_quantization({}, model, getattr(model, "backend", None))
        for part in parts:
            check_quantization(
                {}, part, getattr(part, "backend", getattr(model, "backend", None))
            )
    if not count and not allow_empty_layers and must_have_routed:
        raise ValueError(
            f"dispatcher={dispatcher}, experts={requested_experts}, ep_size={ep_size} "
            "requires at least one public routed MoE layer"
        )
    return count
