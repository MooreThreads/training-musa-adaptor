"""Activation channels.

Exactly two ways this package comes alive, both ending in the same
idempotent :meth:`~training_musa_adaptor._engine.registry.Engine.install`:

1. **Automatic** -- the ``torch.backends`` entry point declared in
   ``pyproject.toml``.  PyTorch imports every entry point in that group at
   the very end of ``import torch``.  Kill switches:
   ``TORCH_DEVICE_BACKEND_AUTOLOAD=0`` (torch's own) and
   ``TRAINING_MUSA_ADAPTOR_AUTOLOAD=0`` (ours; ``auto`` is the default).
   Miles startup markers or an already-importing Miles module exclude this
   automatic channel, including force mode; explicit installation stays usable.
2. **Explicit** -- :func:`training_musa_adaptor.install` (optionally with a
   config path), used by diagnostics, custom integration and tests.

``import training_musa_adaptor`` itself never installs anything.
"""

from __future__ import annotations

import logging
import os
import sys

from ._engine import Engine
from ._engine.framework_detection import FrameworkDetector, framework_already_importing

__all__ = [
    "install",
    "apply",
    "uninstall",
    "is_applied",
    "report",
    "torch_backend_autoload",
    "bootstrap_errors",
    "ENGINE",
    "detected_framework",
]

logger = logging.getLogger("training_musa_adaptor")

ENGINE = Engine()

#: Initialization failures recorded by the automatic channel (never raised
#: there); surfaced by the next relevant boundary and by diagnostics.
bootstrap_errors: list[dict[str, str]] = []

_registered = False
_detector: FrameworkDetector | None = None
detected_framework: str | None = None


def _skip_miles_autoload() -> bool:
    """Exclude a running Miles process without importing or probing its package."""
    startup = os.environ.get("MILES_MUSA_PATCH_AT_STARTUP", "").strip().lower()
    if startup not in {"1", "true", "yes", "miles"} and not any(
        name == "miles" or name.startswith("miles.") for name in sys.modules
    ):
        return False
    # Torch may have installed a detector before Miles began importing.
    # Retire that detector, but never undo an already-installed engine.
    if _detector is not None:
        _detector.uninstall()
    logger.debug("Miles context -- adaptor automatic activation excluded")
    return True


def _register() -> None:
    global _registered
    if _registered:
        return
    from .patches import PATCH_SUITES, PATCHES

    ENGINE.register(PATCHES, patch_suites=PATCH_SUITES)
    _registered = True


def _activate_detected(framework: str) -> None:
    """Activate once after an allowlisted framework enters real import."""
    global _detector, detected_framework
    if _skip_miles_autoload():
        return
    if detected_framework is not None or ENGINE._installed:
        if _detector is not None:
            _detector.uninstall()
        return
    _register()
    ENGINE.install(eager=False)
    detected_framework = framework
    if _detector is not None:
        _detector.uninstall()


def _install_framework_detector() -> None:
    global _detector
    if _detector is None:
        _detector = FrameworkDetector(_activate_detected)
    _detector.install()


def install(config_path: str | None = None) -> None:
    """Register the patch set and start watching for target imports.

    This explicit path parses and freezes configuration immediately.
    Already-imported attr targets
    are patched (late, with the documented caveats) and hooks whose
    boundary was missed are reported phase_missed.
    """
    if not ENGINE.config.enabled():
        return
    if _detector is not None:
        _detector.uninstall()
    _register()
    ENGINE.install(config_path=config_path, eager=True)


def apply(patch_ids=()) -> None:
    """Import the named targets; apply enabled patches at their normal boundaries."""
    if not ENGINE.config.enabled():
        return
    _register()
    ENGINE.apply(patch_ids)


def uninstall() -> None:
    """Restore the original objects and stop watching imports."""
    global detected_framework
    if _detector is not None:
        _detector.uninstall()
    ENGINE.uninstall()
    detected_framework = None


def is_applied(patch_id: str | None = None) -> bool:
    return ENGINE.is_applied(patch_id)


def report() -> dict:
    """Read-only description of every registered patch and the config."""
    import sys

    data = ENGINE.report()
    ops = sys.modules.get("training_musa_adaptor.ops.attention")
    if ops is not None:
        data["last_attention_dispatch"] = ops.dispatch_report()
    if bootstrap_errors:
        data["bootstrap_errors"] = list(bootstrap_errors)
    data["autoload_mode"] = ENGINE.config.autoload_mode()
    data["detected_framework"] = detected_framework
    return data


def torch_backend_autoload() -> None:
    """Entry point for the ``torch.backends`` group -- must never raise.

    Runs inside ``import torch``; an exception here would break every
    process in the environment.  Only the two early switches are read and
    the lightweight watcher is installed; config parsing is deferred to
    the first relevant import boundary, where a saved initialization error
    is then raised.
    """
    try:
        # Explicit install may precede import torch. Its backend entry point
        # must not add a detector beside the already-active import watcher:
        # their delegated spec lookups would recursively call each other.
        if ENGINE._installed:
            return
        mode = ENGINE.config.autoload_mode()
        if mode == "off":
            logger.debug("TRAINING_MUSA_ADAPTOR_AUTOLOAD=0 -- automatic channel off")
            return
        if _skip_miles_autoload():
            return
        if mode == "force":
            _register()
            ENGINE.install(eager=False)
            return
        framework = framework_already_importing()
        if framework is not None:
            _activate_detected(framework)
        else:
            _install_framework_detector()
            logger.debug("automatic channel waiting for an allowlisted framework")
    except Exception as exc:  # noqa: BLE001 - never break `import torch`
        bootstrap_errors.append({"type": type(exc).__name__, "message": str(exc)})
        import sys

        ENGINE._saved_error = exc
        if ENGINE._watcher in sys.meta_path:
            detail = "the error will be raised at the first relevant import boundary"
        else:
            detail = "no watcher is available; automatic adaptation is unavailable"
        logger.exception("training-musa-adaptor failed to initialize; %s", detail)
