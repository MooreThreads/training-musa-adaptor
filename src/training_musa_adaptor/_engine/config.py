"""Configuration: packaged default TOML, user TOML, env switches, freeze.

Sources, lowest to highest priority::

    built-in defaults
      < packaged default ``config.toml`` (inside the package)
      < user TOML file (``install(config_path=...)`` or
        ``TRAINING_MUSA_ADAPTOR_CONFIG``)
      < environment variables

Within one source, patch-specific options win over operator-generic ones.
Lists replace lower layers whole; fields merge per key.
The built-in source default for ``[activation] autoload`` is ``force``;
the packaged ``config.toml`` sets ``on-framework`` with a framework
whitelist -- importing any one allowlisted framework activates as if
``AUTOLOAD=1``.  ``TRAINING_MUSA_ADAPTOR_AUTOLOAD`` takes the same modes
as the field plus the ``0``/``1`` aliases for off/force and overrides the
file value: ``1`` forces the channel at ``import torch``; ``0`` disables
it including that detection.  ``[activation] megatron_patches`` selects
the Megatron patch provider: ``adaptor`` (default) applies this package's
own ``megatron`` suite; ``megatron-musa-titan`` delegates that suite to
the external provider (its patches stay skipped) and arms the provider's
own startup switch, which requires the provider on ``PYTHONPATH`` at
process start; the field has no environment override.  The explicit API
has no master switch.  Unknown fields,
patch IDs, implementation names, enums or types raise
:class:`ConfigError` -- nothing silently falls back to auto.

Bootstrap (``import torch``) reads only the ``[activation]`` section from
both TOML layers (packaged default, then the user file; fields merge per
key) with stdlib ``tomllib``; everything else is parsed at the first
relevant import boundary and frozen there.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, NamedTuple

from ..framework_detection import KNOWN_FRAMEWORKS
from .errors import ConfigError

__all__ = [
    "ENV_PREFIX",
    "Config",
    "ConfigManager",
    "prepare_external_megatron_patches",
]

ENV_PREFIX = "TRAINING_MUSA_ADAPTOR"

ATTENTION_PATCH_ID = "megatron.te.attention.capability-dispatch"
ATTENTION_IMPLEMENTATIONS = frozenset(
    {"mudnn", "mate", "flash_attn", "te_unfused", "torch_sdpa_math"}
)
PATCH_OPTION_FIELDS = {
    ATTENTION_PATCH_ID: frozenset({"policy", "implementations", "fallback"})
}

#: Known environment variable suffixes.
_KNOWN_ENV = {
    "AUTOLOAD",
    "CONFIG",
    "DISABLE",
}

_POLICIES = ("auto", "prefer", "force", "upstream")
_FALLBACKS = ("reference", "upstream", "error")
_AUTOLOAD_MODES = ("force", "off", "on-framework")
#: Megatron patch providers: this package's own suite or the external one.
_MEGATRON_PATCH_PROVIDERS = ("adaptor", "megatron-musa-titan")
#: adaptor suites the external provider takes over when it is selected.
_DELEGATED_SUITES = ("megatron",)
#: top-level sections any configuration TOML may declare.
_FILE_SECTIONS = frozenset({"activation", "patches", "attention", "patch_options"})


def _packaged_config_path() -> str:
    """The packaged default ``config.toml`` shipped next to the package."""
    return str(Path(__file__).resolve().parent.parent / "config.toml")


def _parse_autoload_env(raw: str) -> str:
    """The AUTOLOAD switch takes the same vocabulary as the
    ``[activation] autoload`` field plus the 0/1 aliases: ``1`` forces
    and ``0`` disables the automatic channel including framework
    detection."""
    lowered = raw.strip().lower()
    if lowered == "force" or lowered == "1":
        return "force"
    if lowered == "off" or lowered == "0":
        return "off"
    if lowered == "on-framework":
        return "on-framework"
    raise ConfigError(
        f"{ENV_PREFIX}_AUTOLOAD={raw!r} is not a mode; "
        "use force/off/on-framework or 0/1"
    )


def prepare_external_megatron_patches() -> None:
    """Arm the external Megatron patch provider (``megatron-musa-titan``).

    The provider must be importable from ``PYTHONPATH`` at process start
    (a non-empty entry containing ``titan``, matched case-insensitively):
    the automatic channel may arm it at ``import torch``, before any
    framework import could still extend the path.  The provider's own
    startup switch ``PRETRAIN_MUSA_PATCH_AT_STARTUP`` is then set with
    ``setdefault`` so a pre-existing value is never overwritten.  The
    call is idempotent; raises :class:`ConfigError` when the provider is
    missing from the path.
    """
    path = os.environ.get("PYTHONPATH", "")
    if not any("titan" in entry.lower() for entry in path.split(os.pathsep) if entry):
        raise ConfigError(
            "activation.megatron_patches=megatron-musa-titan requires the "
            "external provider on PYTHONPATH at process start "
            f"(no entry contains 'titan': PYTHONPATH={path!r})"
        )
    os.environ.setdefault("PRETRAIN_MUSA_PATCH_AT_STARTUP", "1")


def _parse_id_list(raw: str, name: str) -> tuple[str, ...]:
    """Comma-separated list: whitespace trimmed; empty string means an
    empty list; duplicates, empty middle items and commas inside an ID or
    implementation name are errors."""
    if raw.strip() == "":
        return ()
    parts = [part.strip() for part in raw.split(",")]
    if any(not part for part in parts):
        raise ConfigError(f"{ENV_PREFIX}_{name}={raw!r} contains an empty item")
    if len(set(parts)) != len(parts):
        raise ConfigError(f"{ENV_PREFIX}_{name}={raw!r} contains duplicates")
    return tuple(parts)


def _parse_activation(data: Mapping[str, Any], path: str) -> dict[str, Any]:
    """Validate ``[activation]``; return only the fields the file provides."""
    section = data.get("activation", {})
    if not isinstance(section, dict):
        raise ConfigError(f"{path}: activation must be a TOML table")
    unknown = set(section) - {"autoload", "frameworks", "megatron_patches"}
    if unknown:
        raise ConfigError(f"{path}: [activation] unknown field(s): {sorted(unknown)}")
    parsed: dict[str, Any] = {}
    if "autoload" in section:
        value = section["autoload"]
        if not isinstance(value, str) or value not in _AUTOLOAD_MODES:
            raise ConfigError(
                f"{path}: activation.autoload {value!r} must be one of {_AUTOLOAD_MODES}"
            )
        parsed["autoload"] = value
    if "frameworks" in section:
        raw = section["frameworks"]
        if not isinstance(raw, (list, tuple)) or any(
            not isinstance(item, str) or not item or "," in item for item in raw
        ):
            raise ConfigError(
                f"{path}: activation.frameworks must be a list of framework names"
            )
        if len(set(raw)) != len(raw):
            raise ConfigError(f"{path}: activation.frameworks must not repeat")
        unknown_names = [item for item in raw if item not in KNOWN_FRAMEWORKS]
        if unknown_names:
            raise ConfigError(
                f"{path}: activation.frameworks has unknown name(s) {unknown_names}; "
                f"known frameworks: {list(KNOWN_FRAMEWORKS)}"
            )
        parsed["frameworks"] = tuple(raw)
    if "megatron_patches" in section:
        value = section["megatron_patches"]
        if not isinstance(value, str) or value not in _MEGATRON_PATCH_PROVIDERS:
            raise ConfigError(
                f"{path}: activation.megatron_patches {value!r} must be one of "
                f"{_MEGATRON_PATCH_PROVIDERS}"
            )
        parsed["megatron_patches"] = value
    return parsed


@dataclass(frozen=True)
class Selection:
    """policy/implementations/fallback for one multi-implementation call site."""

    policy: str = "auto"
    implementations: tuple[str, ...] = ()
    fallback: str = "reference"

    def as_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "implementations": list(self.implementations),
            "fallback": self.fallback,
        }


@dataclass(frozen=True)
class Config:
    """Frozen effective configuration."""

    #: resolved automatic-channel mode ("force" | "off" | "on-framework")
    autoload: str
    #: framework names the on-framework channel waits for
    frameworks: tuple[str, ...]
    #: Megatron patch provider ("adaptor" | "megatron-musa-titan")
    megatron_patches: str
    only: tuple[str, ...]
    disable: tuple[str, ...]
    #: suite names as configured (before expansion into only/disable)
    only_suites: tuple[str, ...]
    disable_suites: tuple[str, ...]
    #: suite names delegated to the external provider (skipped here)
    delegated_suites: tuple[str, ...]
    #: operator key ("attention") -> Selection
    operators: Mapping[str, Selection]
    #: patch id -> Selection (patch_options, only for declaring patches)
    patch_options: Mapping[str, Selection]
    #: user file actually used, if any (explicit install path or env pointer)
    config_path: str | None
    #: packaged default file the configuration started from
    default_config_path: str
    #: field path -> source ("defaults" | "packaged" | "file" | "env" | "normalized")
    sources: Mapping[str, str]
    #: human-readable notes (priority decisions, normalizations)
    notes: tuple[str, ...]

    def patch_enabled(self, patch_id: str, registered: set[str]) -> bool:
        """only/disable selection rules:

        - only non-empty: whitelist; disable is ignored entirely.
        - only empty: the default set minus disable.
        """
        if self.only:
            return patch_id in self.only
        return patch_id not in self.disable

    def attention(self) -> Selection:
        return self.operators["attention"]

    def options_for(self, patch_id: str) -> Selection | None:
        return self.patch_options.get(patch_id)

    def as_dict(self) -> dict[str, Any]:
        return {
            "autoload": self.autoload,
            "frameworks": list(self.frameworks),
            "megatron_patches": self.megatron_patches,
            "patches": {
                "only": list(self.only),
                "disable": list(self.disable),
                "only_suites": list(self.only_suites),
                "disable_suites": list(self.disable_suites),
                "delegated_suites": list(self.delegated_suites),
            },
            "operators": {
                key: value.as_dict() for key, value in self.operators.items()
            },
            "patch_options": {
                key: value.as_dict() for key, value in self.patch_options.items()
            },
            "config_path": self.config_path,
            "default_config_path": self.default_config_path,
            "sources": dict(sorted(self.sources.items())),
            "notes": list(self.notes),
        }


#: Operator keys with a declared configuration section.
_OPERATOR_KEYS = ("attention",)


def _load_toml(path: str) -> dict[str, Any]:
    import sys

    if sys.version_info >= (3, 11):
        import tomllib
    else:  # pragma: no cover - py3.10 path
        import tomli as tomllib

    try:
        with open(path, "rb") as handle:
            return tomllib.load(handle)
    except FileNotFoundError:
        raise ConfigError(f"config file {path!r} does not exist") from None
    except Exception as exc:  # noqa: BLE001 - TOML syntax errors are config errors
        raise ConfigError(f"invalid TOML in {path!r}: {exc}") from exc


def _selection_from(
    section: Mapping[str, Any],
    *,
    base: Selection,
    context: str,
    available_impls: frozenset[str],
    sources: dict[str, str],
    source: str,
) -> Selection:
    if not isinstance(section, dict):
        raise ConfigError(f"{context} must be a TOML table")
    unknown = set(section) - {"policy", "implementations", "fallback"}
    if unknown:
        raise ConfigError(f"{context} has unknown field(s): {sorted(unknown)}")
    policy = base.policy
    implementations = base.implementations
    fallback = base.fallback
    if "policy" in section:
        policy = section["policy"]
        if not isinstance(policy, str) or policy not in _POLICIES:
            raise ConfigError(f"{context}.policy {policy!r} must be one of {_POLICIES}")
        sources[f"{context}.policy"] = source
    if "implementations" in section:
        raw = section["implementations"]
        if not isinstance(raw, (list, tuple)) or any(
            not isinstance(item, str) or not item or "," in item for item in raw
        ):
            raise ConfigError(f"{context}.implementations must be a list of names")
        implementations = tuple(raw)
        if len(set(implementations)) != len(implementations):
            raise ConfigError(f"{context}.implementations must not repeat")
        for item in implementations:
            if item not in available_impls:
                raise ConfigError(
                    f"{context}: unknown implementation {item!r} "
                    f"(available: {sorted(available_impls)})"
                )
        sources[f"{context}.implementations"] = source
    if "fallback" in section:
        fallback = section["fallback"]
        if not isinstance(fallback, str) or fallback not in _FALLBACKS:
            raise ConfigError(
                f"{context}.fallback {fallback!r} must be one of {_FALLBACKS}"
            )
        sources[f"{context}.fallback"] = source
    return Selection(policy, implementations, fallback)


def _validate_selection(selection: Selection, context: str) -> None:
    if selection.policy in ("auto", "upstream") and selection.implementations:
        raise ConfigError(
            f"{context}: policy {selection.policy!r} requires an empty implementations list"
        )
    if selection.policy == "force" and len(selection.implementations) != 1:
        raise ConfigError(
            f"{context}: policy 'force' requires exactly one implementation"
        )
    if selection.policy == "prefer" and not selection.implementations:
        raise ConfigError(
            f"{context}: policy 'prefer' requires a non-empty implementations list"
        )


def _normalize_fallback(
    selection: Selection, context: str, notes: list[str], sources: dict[str, str]
) -> Selection:
    """force/upstream always pair with fallback=error: other sources'
    fallback is ignored and the normalization is reported."""
    if selection.policy in ("force", "upstream") and selection.fallback != "error":
        notes.append(
            f"{context}: policy {selection.policy!r} normalizes fallback "
            f"{selection.fallback!r} to 'error'"
        )
        sources[f"{context}.fallback"] = "normalized"
        return Selection(selection.policy, selection.implementations, "error")
    return selection


class _ActivationSpec(NamedTuple):
    """Layered ``[activation]`` fields as the bootstrap resolves them.

    ``autoload`` is the three-value mode (``force`` / ``off`` /
    ``on-framework``; the built-in source default is ``force``):
    ``on-framework`` consults ``frameworks``, the other two ignore it.
    An empty whitelist under ``on-framework`` resolves to ``off``.
    ``megatron_patches`` selects the Megatron patch provider
    (``adaptor`` / ``megatron-musa-titan``; file-only, no env override).
    """

    autoload: str
    frameworks: tuple[str, ...]
    megatron_patches: str = "adaptor"


class ConfigManager:
    """Deferred-parse, freeze-once configuration holder."""

    def __init__(self) -> None:
        self._config_path_override: str | None = None
        self._frozen = False
        self._config: Config | None = None
        self._activation: _ActivationSpec | None = None

    # -- early bootstrap switches (stdlib only) -------------------------------

    def _user_config_path(self) -> str | None:
        return self._config_path_override or os.environ.get(f"{ENV_PREFIX}_CONFIG")

    def _bootstrap_activation(self) -> _ActivationSpec:
        """Read only ``[activation]`` (stdlib tomllib) with the same
        layering as the full build: packaged default first, then the user
        file; fields merge per key.  Cached per process; cleared by
        :meth:`set_config_path` and :meth:`reset_for_tests`."""
        if self._activation is None:
            merged: dict[str, Any] = {
                "autoload": "force",
                "megatron_patches": "adaptor",
            }
            seen: set[str] = set()
            for path in (_packaged_config_path(), self._user_config_path()):
                if path is None or path in seen:
                    continue
                seen.add(path)
                merged.update(_parse_activation(_load_toml(path), path))
            spec = _ActivationSpec(
                autoload=merged["autoload"],
                frameworks=merged.get("frameworks", ()),
                megatron_patches=merged["megatron_patches"],
            )
            if spec.autoload == "on-framework" and not spec.frameworks:
                # Vacuous on-framework (empty whitelist) can never activate;
                # resolve to "off" so the bootstrap answers "off" directly.
                spec = spec._replace(autoload="off")
            self._activation = spec
        return self._activation

    def bootstrap_autoload(self) -> str:
        """Resolved automatic-channel mode: ``force`` / ``off`` /
        ``on-framework`` (the frozen value once the configuration is
        frozen).

        ``on-framework`` consults the framework whitelist: importing any
        one allowlisted framework activates as if ``AUTOLOAD=1``.  The
        AUTOLOAD environment variable takes the same three values plus
        the 0/1 aliases and overrides the file mode: ``1`` forces, ``0``
        disables the automatic channel including detection.
        """
        if self._config is not None:
            return self._config.autoload
        raw = os.environ.get(f"{ENV_PREFIX}_AUTOLOAD")
        if raw is None:
            return self._bootstrap_activation().autoload
        mode = _parse_autoload_env(raw)
        if mode == "on-framework" and not self._bootstrap_activation().frameworks:
            # An env-declared on-framework consults the file whitelist; a
            # vacuous (empty) one resolves to "off", as on the file path.
            return "off"
        return mode

    def autoload_enabled(self) -> bool:
        return self.bootstrap_autoload() != "off"

    def bootstrap_frameworks(self) -> tuple[str, ...]:
        """Framework whitelist the automatic channel waits for (the frozen
        value once the configuration is frozen)."""
        if self._config is not None:
            return self._config.frameworks
        return self._bootstrap_activation().frameworks

    def bootstrap_megatron_patches(self) -> str:
        """Megatron patch provider (the frozen value once the configuration
        is frozen): ``adaptor`` or ``megatron-musa-titan``.  File-only --
        there is no environment override."""
        if self._config is not None:
            return self._config.megatron_patches
        return self._bootstrap_activation().megatron_patches

    # -- explicit file selection -------------------------------------------------

    def set_config_path(self, path: str) -> None:
        """``install(config_path=...)``; must happen before the freeze."""
        if self._frozen:
            raise ConfigError("configuration already frozen; start a new process")
        self._config_path_override = path
        self._activation = None

    # -- freeze ------------------------------------------------------------------

    @property
    def frozen(self) -> bool:
        return self._frozen

    @property
    def config(self) -> Config:
        if self._config is None:
            self.freeze()
        assert self._config is not None
        return self._config

    def freeze(
        self,
        *,
        registered_patch_ids: Iterable[str] = (),
        patch_option_declarations: Mapping[str, frozenset[str]] | None = None,
        available_impls: Mapping[str, frozenset[str]] | None = None,
        patch_suites: Mapping[str, str] | None = None,
    ) -> Config:
        """Parse all sources once and freeze.

        ``patch_option_declarations`` maps patch id -> the option fields the
        patch declares (``policy``/``implementations``/``fallback``);
        ``available_impls`` maps operator key -> declared implementation
        names.  Both come from the patch set at the first boundary.
        ``patch_suites`` maps patch id -> suite name; only/disable entries
        naming a suite expand to every patch id of that suite.
        """
        if self._config is not None:
            return self._config
        config = self._build(
            set(registered_patch_ids),
            (
                PATCH_OPTION_FIELDS
                if patch_option_declarations is None
                else patch_option_declarations
            ),
            (
                {"attention": ATTENTION_IMPLEMENTATIONS}
                if available_impls is None
                else available_impls
            ),
            patch_suites,
        )
        self._config = config
        self._frozen = True
        return config

    def _build(
        self,
        registered_patch_ids: set[str],
        patch_option_declarations: Mapping[str, frozenset[str]],
        available_impls: Mapping[str, frozenset[str]],
        patch_suites: Mapping[str, str] | None,
    ) -> Config:
        notes: list[str] = []
        sources: dict[str, str] = {}
        # built-in source defaults: automatic channel forced on, no
        # framework whitelist (the packaged config.toml sets on-framework
        # plus its whitelist), Megatron patches from this package
        autoload: str = "force"
        frameworks: tuple[str, ...] = ()
        megatron_patches: str = "adaptor"
        only: tuple[str, ...] = ()
        disable: tuple[str, ...] = ()
        operators: dict[str, Selection] = {key: Selection() for key in _OPERATOR_KEYS}
        patch_options: dict[str, Selection] = {}

        attn_impls = available_impls.get("attention", frozenset())
        default_config_path = _packaged_config_path()
        user_path = self._user_config_path()

        # ---- TOML layers: packaged default, then the user file ----------------
        seen: set[str] = set()
        for path, source in (
            (default_config_path, "packaged"),
            (user_path, "file"),
        ):
            if path is None or path in seen:
                continue
            seen.add(path)
            data = _load_toml(path)
            unknown = set(data) - _FILE_SECTIONS
            if unknown:
                raise ConfigError(
                    f"{path}: unknown top-level section(s): {sorted(unknown)}"
                )
            parsed_activation = _parse_activation(data, path)
            if "autoload" in parsed_activation:
                autoload = parsed_activation["autoload"]
                sources["activation.autoload"] = source
            if "frameworks" in parsed_activation:
                frameworks = parsed_activation["frameworks"]
                sources["activation.frameworks"] = source
            if "megatron_patches" in parsed_activation:
                megatron_patches = parsed_activation["megatron_patches"]
                sources["activation.megatron_patches"] = source
            patches_section = data.get("patches", {})
            if not isinstance(patches_section, dict):
                raise ConfigError(f"{path}: patches must be a TOML table")
            unknown = set(patches_section) - {"only", "disable"}
            if unknown:
                raise ConfigError(
                    f"{path}: [patches] unknown field(s): {sorted(unknown)}"
                )
            for key in ("only", "disable"):
                if key in patches_section:
                    value = patches_section[key]
                    if not isinstance(value, list) or any(
                        not isinstance(item, str) or not item or "," in item
                        for item in value
                    ):
                        raise ConfigError(
                            f"{path}: patches.{key} must be a list of patch ids"
                        )
                    if len(set(value)) != len(value):
                        raise ConfigError(f"{path}: patches.{key} contains duplicates")
                    if key == "only":
                        only = tuple(value)
                    else:
                        disable = tuple(value)
                    sources[f"patches.{key}"] = source
            if "attention" in data:
                operators["attention"] = _selection_from(
                    data["attention"],
                    base=operators["attention"],
                    context="attention",
                    available_impls=attn_impls,
                    sources=sources,
                    source=source,
                )
            options = data.get("patch_options", {})
            if not isinstance(options, dict):
                raise ConfigError(f"{path}: patch_options must be a TOML table")
            for patch_id, section in options.items():
                if patch_id not in registered_patch_ids:
                    raise ConfigError(
                        f"{path}: patch_options for unknown patch id {patch_id!r}"
                    )
                if not isinstance(section, dict):
                    raise ConfigError(
                        f"patch_options.{patch_id!r} must be a TOML table"
                    )
                declared = patch_option_declarations.get(patch_id, frozenset())
                unknown = set(section) - declared
                if unknown:
                    raise ConfigError(
                        f"{path}: patch_options.{patch_id!r} fields "
                        f"{sorted(unknown)} are not declared by the patch "
                        f"(declared: {sorted(declared)})"
                    )
                context = f'patch_options."{patch_id}"'
                for field in ("policy", "implementations", "fallback"):
                    sources[f"{context}.{field}"] = sources.get(
                        f"attention.{field}", "defaults"
                    )
                patch_options[patch_id] = _selection_from(
                    section,
                    base=operators["attention"],
                    context=context,
                    available_impls=attn_impls,
                    sources=sources,
                    source=source,
                )

        # ---- environment ----------------------------------------------------
        for name in list(os.environ):
            if not name.startswith(ENV_PREFIX + "_"):
                continue
            suffix = name[len(ENV_PREFIX) + 1 :]
            if suffix not in _KNOWN_ENV:
                raise ConfigError(
                    f"unknown environment variable {name!r}; see README.md (Configuration / 配置)"
                )
        env_autoload = os.environ.get(f"{ENV_PREFIX}_AUTOLOAD")
        if env_autoload is not None:
            # Same vocabulary as the file field (0/1 are off/force
            # aliases); absolute in both directions, overriding the mode.
            autoload = _parse_autoload_env(env_autoload)
            sources["activation.autoload"] = "env"
        if autoload == "on-framework" and not frameworks:
            # Vacuous on-framework (empty whitelist, from files or env)
            # can never activate; resolve to "off" rather than erroring,
            # with a visible note.
            notes.append(
                "activation.autoload 'on-framework' has an empty "
                "activation.frameworks whitelist; treating it as 'off'"
            )
            autoload = "off"
        delegated_suites: tuple[str, ...] = ()
        if megatron_patches == "megatron-musa-titan":
            # Delegating arms the external provider now (its startup switch
            # must be set before any framework import may trigger it) and
            # removes the delegated suites from this package's schedule.
            prepare_external_megatron_patches()
            delegated_suites = _DELEGATED_SUITES
            notes.append(
                "megatron_patches=megatron-musa-titan: suite(s) "
                f"{list(_DELEGATED_SUITES)} are delegated to the external "
                "provider and will not apply"
            )
        if (raw := os.environ.get(f"{ENV_PREFIX}_DISABLE")) is not None:
            disable = _parse_id_list(raw, "DISABLE")
            sources["patches.disable"] = "env"

        # ---- suite expansion ------------------------------------------------
        # only/disable entries may name a registered suite; such an entry
        # expands to every patch id of that suite (registry order, deduped).
        # Expansion happens after all sources are collected: a higher layer
        # replaces lower lists entirely, so the last source wins whole.
        only_suites: tuple[str, ...] = ()
        disable_suites: tuple[str, ...] = ()
        if patch_suites:
            suite_names = set(patch_suites.values())

            def _expand(
                entries: tuple[str, ...],
            ) -> tuple[tuple[str, ...], tuple[str, ...]]:
                ids: list[str] = []
                suites: list[str] = []
                for entry in entries:
                    if entry in suite_names:
                        suites.append(entry)
                        ids.extend(
                            pid for pid, suite in patch_suites.items() if suite == entry
                        )
                    else:
                        ids.append(entry)
                return tuple(dict.fromkeys(ids)), tuple(suites)

            only, only_suites = _expand(only)
            disable, disable_suites = _expand(disable)
            for suites, list_name in (
                (only_suites, "only"),
                (disable_suites, "disable"),
            ):
                if suites:
                    sources[f"patches.{list_name}_suites"] = sources.get(
                        f"patches.{list_name}", "defaults"
                    )
                    count = sum(1 for suite in patch_suites.values() if suite in suites)
                    notes.append(
                        f"suite(s) {sorted(suites)} expand to {count} patch id(s) "
                        f"in {list_name}"
                    )

        # only takes precedence over disable; both lists are validated.
        unknown_ids = (set(only) | set(disable)) - registered_patch_ids
        if unknown_ids:
            raise ConfigError(
                f"unknown patch id(s) in only/disable: {sorted(unknown_ids)}; "
                "run `training-musa-adaptor list` for registered ids"
            )
        if only and disable:
            notes.append("only is non-empty: whitelist mode, disable is ignored")

        # ---- validation + normalization ------------------------------------
        _validate_selection(operators["attention"], "attention")
        operators["attention"] = _normalize_fallback(
            operators["attention"], "attention", notes, sources
        )
        for patch_id, selection in patch_options.items():
            _validate_selection(selection, f'patch_options."{patch_id}"')
            patch_options[patch_id] = _normalize_fallback(
                selection, f'patch_options."{patch_id}"', notes, sources
            )

        sources.setdefault("activation.autoload", "defaults")
        sources.setdefault("activation.frameworks", "defaults")
        sources.setdefault("activation.megatron_patches", "defaults")
        for key in ("only", "disable", "only_suites", "disable_suites"):
            sources.setdefault(f"patches.{key}", "defaults")
        for field in ("policy", "implementations", "fallback"):
            sources.setdefault(f"attention.{field}", "defaults")

        return Config(
            autoload=autoload,
            frameworks=frameworks,
            megatron_patches=megatron_patches,
            only=only,
            disable=disable,
            only_suites=only_suites,
            disable_suites=disable_suites,
            delegated_suites=delegated_suites,
            operators=MappingProxyType(operators),
            patch_options=MappingProxyType(patch_options),
            config_path=user_path,
            default_config_path=default_config_path,
            sources=MappingProxyType(sources),
            notes=tuple(notes),
        )

    def reset_for_tests(self) -> None:
        """Test-only: unfreeze (never available on the hot path)."""
        self._frozen = False
        self._config = None
        self._config_path_override = None
        self._activation = None
