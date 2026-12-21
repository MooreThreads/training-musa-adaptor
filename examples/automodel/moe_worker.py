"""Install TMA AutoModel/MoE/DeepEP patches before running a native LLM or VLM recipe."""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import sys
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any

import training_musa_adaptor as tma
from training_musa_adaptor.patches import automodel
from training_musa_adaptor.patches.automodel import (
    deepep,
    grouped_gemm_mate,
    public_torch_bias,
)


def _load_moe_recipe_validator() -> Any:
    """Load sibling _moe_recipe.py without relying on sys.path[0] under PYTHONSAFEPATH=1."""
    module_name = "_tma_example_moe_recipe"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing.validate_moe_recipe
    recipe_path = Path(__file__).with_name("_moe_recipe.py")
    spec = importlib.util.spec_from_file_location(module_name, recipe_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load MoE recipe validator from {recipe_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.validate_moe_recipe


RECIPES = {
    "TrainFinetuneRecipeForNextTokenPrediction": "nemo_automodel.recipes.llm.train_ft",
    "FinetuneRecipeForVLM": "nemo_automodel.recipes.vlm.finetune",
}
_TE_DISALLOWED = frozenset({"te", "transformer_engine"})
_SPECIAL_CLI_VALUES: dict[str, Any] = {
    "none": None,
    "None": None,
    "true": True,
    "True": True,
    "false": False,
    "False": False,
}


def _translate_cli_value(raw_value: str) -> Any:
    """Match nemo_automodel.components.config.loader.translate_value semantics."""
    if raw_value in _SPECIAL_CLI_VALUES:
        return _SPECIAL_CLI_VALUES[raw_value]
    if len(raw_value) > 1000:
        return raw_value
    try:
        return ast.literal_eval(raw_value)
    except Exception:
        return raw_value


def _parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        prog="moe_worker.py",
        description=__doc__,
        allow_abbrev=False,
    )
    parser.add_argument(
        "-c", "--config", type=Path, required=True, help="Native AutoModel YAML recipe"
    )
    parser.add_argument(
        "--dispatcher",
        choices=("torch", "deepep"),
        help="Optional explicit MoE dispatcher override (must not conflict with YAML)",
    )
    parser.add_argument(
        "--experts-backend",
        choices=("torch", "torch_mm"),
        help="Optional explicit MoE expert GEMM backend override (must not conflict with YAML)",
    )
    parser.add_argument(
        "--mate-grouped-mm",
        action="store_true",
        help=(
            "Opt into offline MATE grouped GEMM (MUBIN) for BF16 forward and input gradient "
            "(requires experts='torch_mm' and locally complete mate-mubin gemm artifacts)"
        ),
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Validate the recipe and install pending TMA patches without launching training",
    )
    parser.add_argument("--world-size", type=int)
    parser.add_argument("--local-world-size", type=int)
    return parser.parse_known_args(argv)


def _apply_dotted_overrides(
    document: Mapping[str, Any], overrides: list[str]
) -> dict[str, Any]:
    resolved = deepcopy(dict(document))
    index = 0
    while index < len(overrides):
        token = overrides[index]
        if not token.startswith("--"):
            index += 1
            continue
        key_expr = token[2:]
        if "=" in key_expr:
            dotted, raw_value = key_expr.split("=", 1)
            index += 1
        elif index + 1 < len(overrides) and not overrides[index + 1].startswith("--"):
            dotted, raw_value = key_expr, overrides[index + 1]
            index += 2
        else:
            dotted, raw_value = key_expr, "true"
            index += 1
        if not dotted:
            continue
        parsed_value = _translate_cli_value(raw_value)
        cursor: dict[str, Any] = resolved
        parts = dotted.split(".")
        for part in parts[:-1]:
            existing = cursor.get(part)
            if not isinstance(existing, dict):
                existing = {}
                cursor[part] = existing
            cursor = existing
        cursor[parts[-1]] = parsed_value
    return resolved


def _resolve_recipe_module(document: Mapping[str, Any]) -> tuple[str, str]:
    recipe = document.get("recipe")
    if isinstance(recipe, str):
        target = recipe.strip()
    elif isinstance(recipe, Mapping):
        raw_target = recipe.get("_target_")
        target = raw_target.strip() if isinstance(raw_target, str) else ""
    else:
        target = ""
    if not target:
        raise ValueError(
            "recipe (or recipe._target_) must name a supported native AutoModel recipe"
        )
    leaf = target.rsplit(".", 1)[-1]
    module_name = RECIPES.get(leaf)
    if module_name is None or ("." in target and target != f"{module_name}.{leaf}"):
        raise ValueError(f"unsupported recipe={target!r}; supported: {tuple(RECIPES)}")
    return leaf, module_name


def _validate_and_resolve(
    document: Mapping[str, Any],
    overrides: list[str],
    *,
    dispatcher: str | None,
    experts_backend: str | None = None,
    world_size: int,
    local_world_size: int,
) -> tuple[dict[str, Any], str, str, Any]:
    resolved = _apply_dotted_overrides(document, overrides)
    recipe_name, recipe_module = _resolve_recipe_module(resolved)

    model = resolved.get("model")
    if model is not None and not isinstance(model, Mapping):
        raise ValueError("recipe.model must be a mapping")
    backend = model.get("backend") if isinstance(model, Mapping) else None
    if backend is not None and not isinstance(backend, Mapping):
        raise ValueError("recipe.model.backend must be a mapping")
    backend_map = dict(backend or {})

    configured = backend_map.get("dispatcher")
    if dispatcher is not None and configured is not None and configured != dispatcher:
        raise ValueError(
            f"dispatcher conflict: recipe requests {configured!r}, CLI requests {dispatcher!r}"
        )
    if dispatcher is not None:
        resolved.setdefault("model", {}).setdefault("backend", {})[
            "dispatcher"
        ] = dispatcher
        backend_map["dispatcher"] = dispatcher

    configured_experts = backend_map.get("experts")
    normalized_experts = (
        "torch_mm" if configured_experts == "gmm" else configured_experts
    )
    if (
        experts_backend is not None
        and normalized_experts is not None
        and normalized_experts != experts_backend
    ):
        raise ValueError(
            f"experts conflict: recipe requests {configured_experts!r}, "
            f"CLI requests {experts_backend!r}"
        )
    if experts_backend is not None:
        resolved.setdefault("model", {}).setdefault("backend", {})[
            "experts"
        ] = experts_backend
        backend_map["experts"] = experts_backend

    for key in ("attn", "rms_norm", "linear", "grad_norm_backend"):
        value = backend_map.get(key)
        if value in _TE_DISALLOWED:
            raise ValueError(
                f"model.backend.{key}={value!r} requires Transformer Engine"
            )
    for key in ("rope_fusion", "te_grouped_tensor"):
        value = backend_map.get(key)
        if value:
            raise ValueError(
                f"model.backend.{key}={value!r} requires Transformer Engine"
            )
    clip_cfg = resolved.get("clip_grad_norm")
    if isinstance(clip_cfg, Mapping) and clip_cfg.get("backend") in _TE_DISALLOWED:
        raise ValueError(
            f"clip_grad_norm.backend={clip_cfg['backend']!r} requires Transformer Engine"
        )

    validate_moe_recipe = _load_moe_recipe_validator()
    selection = validate_moe_recipe(
        resolved,
        world_size=world_size,
        local_world_size=local_world_size,
    )
    return resolved, recipe_name, recipe_module, selection


# Model-specific Kimi-K3 TileLang/muDNN operator patches require optional
# external packages and a Kimi-K3 specific model profile; exclude them from
# the generic public MoE launcher so importing recipe infrastructure stays
# decoupled from Kimi-K3 operator bindings.
_MODEL_SPECIFIC_KIMI_K3_PATCH_IDS: frozenset[str] = frozenset(
    {
        "automodel.kimi-k3.kda-gate-stash.tilelang",
        "automodel.kimi-k3.kda-chunk.tilelang",
        "automodel.kimi-k3.dsa-indexer.tilelang",
    }
)


@contextmanager
def _install_config_path(external_patches: tuple[Any, ...]) -> Iterator[str]:
    """Select the generic AutoModel suite (plus requested opt-in external patches)."""
    from training_musa_adaptor.patches import PATCH_SUITES

    selected = [
        patch_id
        for patch_id, suite in PATCH_SUITES.items()
        if suite == "automodel" and patch_id not in _MODEL_SPECIFIC_KIMI_K3_PATCH_IDS
    ]
    selected.extend(patch.id for patch in external_patches)
    with tempfile.TemporaryDirectory(prefix="tma_moe_cfg_") as tmpdir:
        cfg = Path(tmpdir) / "automodel.toml"
        cfg.write_text(
            f"[patches]\nonly = {json.dumps(selected)}\n",
            encoding="utf-8",
        )
        yield str(cfg)


def _configure_readonly_home_caches(*, mate_grouped_mm: bool) -> None:
    """Provide writable local cache defaults when $HOME is not writable."""
    if mate_grouped_mm:
        os.environ["MATE_MUBIN_NO_DOWNLOAD"] = "1"
    try:
        home_writable = os.access(Path.home(), os.W_OK)
    except (OSError, RuntimeError):
        home_writable = False
    if home_writable:
        return
    base = Path(tempfile.gettempdir()) / f"tma_automodel_cache_{os.getuid()}"
    defaults = [
        ("TRITON_CACHE_DIR", str(base / "triton")),
        ("TORCHINDUCTOR_CACHE_DIR", str(base / "inductor")),
        ("TILELANG_CACHE_DIR", str(base / "tilelang")),
        ("TILELANG_TMP_DIR", str(base / "tilelang" / "tmp")),
    ]
    if mate_grouped_mm:
        defaults.append(("MATE_WORKSPACE_BASE", str(base / "mate_ws")))
    for key, value in defaults:
        if not os.environ.get(key):
            os.environ[key] = value


def install_patches(
    effective_dispatcher: str, *, mate_grouped_mm: bool = False
) -> bool:
    """Install the built-in AutoModel suite plus opt-in bias/MATE patches when requested."""
    external: list[Any] = []
    bias_enabled = effective_dispatcher == "torch"
    if bias_enabled:
        external.extend(public_torch_bias.PATCHES)
    if mate_grouped_mm:
        external.extend(grouped_gemm_mate.PATCHES)
    external_tuple = tuple(external)
    with _install_config_path(external_tuple) as config_path:
        if external_tuple:
            suites = {patch.id: "automodel" for patch in external_tuple}
            automodel.install(
                config_path=config_path,
                external_patches=external_tuple,
                patch_suites=suites,
            )
            return bias_enabled
        automodel.install(config_path=config_path)
        return False


def main(argv: list[str] | None = None) -> int:
    import importlib

    import yaml

    args, forwarded = _parse_args(list(sys.argv[1:] if argv is None else argv))
    config_path = args.config.resolve(strict=True)
    document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(document, Mapping):
        raise ValueError(f"expected a YAML mapping in {config_path}")

    env_world_size = os.environ.get("WORLD_SIZE")
    if env_world_size is not None:
        parsed_env_world = int(env_world_size)
        if args.world_size is not None and args.world_size != parsed_env_world:
            raise ValueError(
                f"world_size conflict: launcher sets WORLD_SIZE={parsed_env_world}, "
                f"CLI requests --world-size={args.world_size}"
            )
        world_size = parsed_env_world
    else:
        world_size = args.world_size if args.world_size is not None else 1

    env_local_world_size = os.environ.get("LOCAL_WORLD_SIZE")
    if env_local_world_size is not None:
        parsed_env_local = int(env_local_world_size)
        if (
            args.local_world_size is not None
            and args.local_world_size != parsed_env_local
        ):
            raise ValueError(
                "local_world_size conflict: launcher sets "
                f"LOCAL_WORLD_SIZE={parsed_env_local}, "
                f"CLI requests --local-world-size={args.local_world_size}"
            )
        local_world_size = parsed_env_local
    else:
        local_world_size = (
            args.local_world_size if args.local_world_size is not None else world_size
        )

    _, recipe_name, recipe_module, selection = _validate_and_resolve(
        document,
        forwarded,
        dispatcher=args.dispatcher,
        experts_backend=args.experts_backend,
        world_size=world_size,
        local_world_size=local_world_size,
    )
    if args.mate_grouped_mm and selection.effective_experts != "torch_mm":
        raise ValueError(
            f"--mate-grouped-mm requires experts='torch_mm', got {selection.effective_experts!r}"
        )
    _configure_readonly_home_caches(mate_grouped_mm=args.mate_grouped_mm)
    bias_patch_enabled = install_patches(
        selection.effective_dispatcher, mate_grouped_mm=args.mate_grouped_mm
    )

    if args.preflight:
        payload = {
            "status": "PREFLIGHT_OK",
            "config": str(config_path),
            "recipe": recipe_name,
            "recipe_module": recipe_module,
            "dispatcher": selection.effective_dispatcher,
            "experts": selection.effective_experts,
            "world_size": world_size,
            "local_world_size": local_world_size,
            "public_torch_bias_enabled": bias_patch_enabled,
            "mate_grouped_mm_enabled": bool(args.mate_grouped_mm),
            "required_mate_patches": (
                list(grouped_gemm_mate.PATCH_IDS) if args.mate_grouped_mm else []
            ),
            "required_deepep_patches": (
                list(deepep.required_patch_ids())
                if selection.effective_dispatcher == "deepep"
                else []
            ),
        }
        print(json.dumps(payload, indent=2))
        return 0

    recipe_mod = importlib.import_module(recipe_module)
    if not tma.is_applied("automodel.import-boundary.device-compat"):
        raise RuntimeError("AutoModel MUSA root hook did not apply")
    if selection.effective_dispatcher == "deepep":
        deepep.require_deepep_patches()
    if args.mate_grouped_mm:
        grouped_gemm_mate.require_mate_patches()

    recipe_argv = [sys.argv[0], "--config", str(config_path), *forwarded]
    if args.dispatcher is not None:
        recipe_argv.extend(["--model.backend.dispatcher", args.dispatcher])
    if args.experts_backend is not None:
        recipe_argv.extend(["--model.backend.experts", args.experts_backend])
    elif args.mate_grouped_mm and selection.requested_experts is None:
        recipe_argv.extend(["--model.backend.experts", "torch_mm"])
    sys.argv = recipe_argv
    recipe_mod.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
