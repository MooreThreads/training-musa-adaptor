"""Activation channels.

Exactly two ways this package comes alive, both ending in the same
idempotent :meth:`~training_musa_adaptor._engine.registry.Engine.install`:

1. **Automatic** -- the ``torch.backends`` entry point declared in
   ``pyproject.toml``.  PyTorch imports every entry point in that group at
   the very end of ``import torch``.  ``TRAINING_MUSA_ADAPTOR_AUTOLOAD`` is
   the single activation switch: ``auto`` (the default, from the packaged
   ``config.toml`` unless a user file overrides it) installs the
   lightweight watcher and activates when an allowlisted framework
   (ms-swift / Megatron-Bridge) enters real import; ``1`` force-installs
   at ``import torch``; ``0`` disables this automatic channel.  Kill
   switch on torch's side: ``TORCH_DEVICE_BACKEND_AUTOLOAD=0``.
   With ``[activation] miles = "exclude"`` (the default) a detected Miles
   process (loaded ``miles`` / ``miles.*`` modules) still excludes the
   automatic channel, force mode included; explicit installation stays
   usable.
2. **Explicit** -- :func:`training_musa_adaptor.install` (optionally with a
   config path), used by diagnostics, custom integration and tests.  It
   has no master switch.

``import training_musa_adaptor`` itself never installs anything.
"""

from __future__ import annotations

import logging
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
    """Exclude a detected Miles process without importing or probing its package."""
    if not any(name == "miles" or name.startswith("miles.") for name in sys.modules):
        return False
    if ENGINE.config.miles_mode() == "allow":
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


def _record_activation_failure(exc: Exception, *, detector_armed: bool) -> None:
    """Record an automatic-channel initialization failure without raising.

    Used on the detector path, where no ``import torch``-style guard wraps
    the callback; the saved error surfaces at the next relevant boundary.
    """
    bootstrap_errors.append({"type": type(exc).__name__, "message": str(exc)})
    ENGINE._saved_error = exc
    if _detector is not None:
        _detector.uninstall()
    if detector_armed and ENGINE._watcher in sys.meta_path:
        detail = "the error will be raised at the first relevant import boundary"
    else:
        detail = "no watcher is available; automatic adaptation is unavailable"
    logger.exception("training-musa-adaptor failed to initialize; %s", detail)


def _activate_detected(framework: str) -> None:
    """Activate once after an allowlisted framework enters real import."""
    global _detector, detected_framework
    try:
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
    except Exception as exc:  # noqa: BLE001 - never break a framework import
        _record_activation_failure(exc, detector_armed=True)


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
    if _detector is not None:
        _detector.uninstall()
    _register()
    ENGINE.install(config_path=config_path, eager=True)


def apply(patch_ids=()) -> None:
    """Import the named targets; apply enabled patches at their normal boundaries."""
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
    data["activation_miles"] = ENGINE.config.miles_mode()
    data["detected_framework"] = detected_framework
    return data


def torch_backend_autoload() -> None:
    """Entry point for the ``torch.backends`` group -- must never raise.

    Runs inside ``import torch``; an exception here would break every
    process in the environment.  Only ``[activation]`` and the AUTOLOAD
    switch are read (stdlib tomllib, no packaging or framework imports)
    and the lightweight watcher is installed; full config parsing is
    deferred to the first relevant import boundary, where a saved
    initialization error is then raised.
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
        _record_activation_failure(
            exc, detector_armed=_detector is not None or ENGINE._watcher is not None
        )
