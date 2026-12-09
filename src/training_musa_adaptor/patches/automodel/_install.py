"""Explicit installation for an AutoModel worker, before the framework import."""

from __future__ import annotations

import sys
from threading import RLock

from ..._engine import Engine
from ..._engine.compat import validate_version_gates
from ..._engine.errors import ConfigError
from ...backends.automodel_support import ROOT_HOOK

_lock = RLock()


def _require_fresh(activation):
    engine = activation.ENGINE
    if engine.is_installed or engine.config.frozen or activation.bootstrap_errors:
        raise RuntimeError("AutoModel installation requires a fresh process")
    if "nemo_automodel" in sys.modules:
        raise RuntimeError("AutoModel already imported; start a fresh process")


def install(config_path=None, *, external_patches=(), patch_suites=None):
    """Preflight declarations and the effective TOML before arming the worker."""
    from ... import activation
    from .. import PATCH_SUITES, PATCHES

    with _lock:
        engine = activation.ENGINE
        _require_fresh(activation)

        external = tuple(external_patches)
        external_suites = dict(patch_suites or {})
        # A detached engine validates the complete batch without installing a
        # watcher or exposing partially registered IDs to the worker.
        preview = Engine()
        preview.register(PATCHES, patch_suites=PATCH_SUITES)
        preview.register(external, patch_suites=external_suites)
        if external_suites.keys() - {p.id for p in external}:
            raise ConfigError("patch_suites must map external patch IDs to suites")
        for record in preview:
            validate_version_gates(record.patch.version_gates)
        suites = {**PATCH_SUITES, **external_suites}
        ids = {record.patch.id for record in preview}
        if config_path is not None:
            preview.config.set_config_path(config_path)
        config = preview.config.freeze(registered_patch_ids=ids, patch_suites=suites)
        if not config.patch_enabled(ROOT_HOOK, ids):
            raise ConfigError(
                f"AutoModel requires {ROOT_HOOK} in the effective selection"
            )
        for record in preview:
            patch = record.patch
            if config.patch_enabled(patch.id, ids):
                for required in getattr(patch, "requires", ()):
                    if required not in ids or not config.patch_enabled(required, ids):
                        raise ConfigError(f"{patch.id} requires {required}")

        # Iterating third-party declarations may itself import a framework.
        _require_fresh(activation)
        activation._register()
        engine.register(external, patch_suites=external_suites)
        # Use the exact validated configuration, including the environment and
        # selected suites, without a second TOML read between validation and use.
        engine.config = preview.config
        try:
            activation.install()
        except Exception as exc:
            activation.uninstall()
            raise RuntimeError(
                "AutoModel activation failed; start a fresh process"
            ) from exc
