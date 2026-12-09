"""Activation channels.

Exactly two ways this package comes alive, both ending in the same
idempotent :meth:`~training_musa_adaptor._engine.registry.Engine.install`:

1. **Automatic** -- the ``torch.backends`` entry point declared in
   ``pyproject.toml``.  PyTorch imports every entry point in that group at
   the very end of ``import torch``.  The entry reads the layered
   ``[activation]`` section (packaged default, then the user file): the
   built-in source default is ``autoload = "force"``; the packaged
   ``config.toml`` sets ``on-framework`` with a framework whitelist, so
   importing any ONE allowlisted framework (ms-swift / Megatron-Bridge)
   activates as if ``AUTOLOAD=1``.  ``TRAINING_MUSA_ADAPTOR_AUTOLOAD``
   takes the same three modes plus the 0/1 aliases and overrides the file
   mode: ``1`` forces installation at ``import torch``; ``0`` disables
   the automatic channel including that detection.  Kill switch on
   torch's side: ``TORCH_DEVICE_BACKEND_AUTOLOAD=0``.  After installing,
   the channel observes the enclosing load's completion in guarded mode:
   attr targets already fully loaded when that import finishes are
   patched without waiting for a later framework import, and a failure
   of that completion callback is saved and raised at the next relevant
   boundary while the import itself completes normally.
2. **Explicit** -- :func:`training_musa_adaptor.install` (optionally with a
   config path), used by diagnostics, custom integration and tests.  It
   has no master switch.

``[activation] megatron_patches`` is orthogonal to both channels:
selecting the external ``megatron-musa-titan`` provider delegates this
package's ``megatron`` suite to it (those patches stay skipped) and arms
the provider's own startup switch at ``import torch`` -- the provider
must be on ``PYTHONPATH`` from process start, and the selection holds
even when a channel is off.

``import training_musa_adaptor`` itself never installs anything.
"""

from __future__ import annotations

import logging
import sys

from ._engine import Engine
from ._engine.config import prepare_external_megatron_patches
from .framework_detection import FrameworkDetector, framework_already_importing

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
    ENGINE.record_bootstrap_failure(exc)
    if _detector is not None:
        _detector.uninstall()
    if detector_armed and ENGINE.watcher_active:
        detail = "the error will be raised at the first relevant import boundary"
    else:
        detail = "no watcher is available; automatic adaptation is unavailable"
    logger.exception("training-musa-adaptor failed to initialize; %s", detail)


def _activate_detected(framework: str) -> None:
    """Activate once after an allowlisted framework enters real import."""
    global _detector, detected_framework
    try:
        if detected_framework is not None or ENGINE.is_installed:
            if _detector is not None:
                _detector.uninstall()
            return
        _register()
        ENGINE.install(eager=False)
        ENGINE.observe_enclosing_import()
        detected_framework = framework
        if _detector is not None:
            _detector.uninstall()
    except Exception as exc:  # noqa: BLE001 - never break a framework import
        _record_activation_failure(exc, detector_armed=True)


def _install_framework_detector(frameworks: tuple[str, ...]) -> None:
    global _detector
    if _detector is None:
        _detector = FrameworkDetector(_activate_detected, frameworks)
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
    data = ENGINE.report()
    ops = sys.modules.get("training_musa_adaptor.ops.attention")
    if ops is not None:
        data["last_attention_dispatch"] = ops.dispatch_report()
    if bootstrap_errors:
        data["bootstrap_errors"] = list(bootstrap_errors)
    elif ENGINE.saved_error is not None:
        data["bootstrap_errors"] = [
            {
                "type": type(ENGINE.saved_error).__name__,
                "message": str(ENGINE.saved_error),
            }
        ]
    data["autoload"] = ENGINE.config.bootstrap_autoload()
    data["megatron_patches"] = ENGINE.config.bootstrap_megatron_patches()
    data["detected_framework"] = detected_framework
    return data


def _prepare_megatron_provider_early() -> bool:
    """Arm the external Megatron patch provider at ``import torch``.

    Orthogonal to the autoload mode: a selected provider is armed even
    when the automatic channel is off, because the provider has its own
    activation switch.  A failure is recorded, not raised here; the
    caller then aborts mode handling, and the saved error surfaces at
    the next relevant boundary (the explicit channel raises from it).
    """
    try:
        if ENGINE.config.bootstrap_megatron_patches() == "megatron-musa-titan":
            prepare_external_megatron_patches()
        return True
    except Exception as exc:  # noqa: BLE001 - never break `import torch`
        _record_activation_failure(exc, detector_armed=False)
        return False


def torch_backend_autoload() -> None:
    """Entry point for the ``torch.backends`` group -- must never raise.

    Runs inside ``import torch``; an exception here would break every
    process in the environment.  Only the layered ``[activation]`` section
    and the AUTOLOAD switch are read (stdlib tomllib, no packaging or
    framework imports), a selected external Megatron provider is armed,
    and the lightweight watcher is installed.  The channel then observes
    the enclosing load's completion in guarded mode, so attr targets
    already fully loaded when that import finishes (torch's own, in
    force mode) are patched without waiting for a later framework
    import; a failure of that completion callback is saved and raised
    at the first relevant boundary instead of breaking the import.
    """
    try:
        # Explicit install may precede import torch. Its backend entry point
        # must not add a detector beside the already-active import watcher:
        # their delegated spec lookups would recursively call each other.
        if ENGINE.is_installed:
            return
        if not _prepare_megatron_provider_early():
            return
        mode = ENGINE.config.bootstrap_autoload()
        if mode == "off":
            logger.debug("automatic channel off -- no detector, no install")
            return
        if mode == "force":
            _register()
            ENGINE.install(eager=False)
            ENGINE.observe_enclosing_import()
            return
        # mode == "on-framework": wait for any one allowlisted framework.
        frameworks = ENGINE.config.bootstrap_frameworks()
        framework = framework_already_importing(frameworks)
        if framework is not None:
            _activate_detected(framework)
        else:
            _install_framework_detector(frameworks)
            logger.debug("automatic channel waiting for %s", ", ".join(frameworks))
    except Exception as exc:  # noqa: BLE001 - never break `import torch`
        _record_activation_failure(
            exc, detector_armed=_detector is not None or ENGINE.watcher_active
        )
