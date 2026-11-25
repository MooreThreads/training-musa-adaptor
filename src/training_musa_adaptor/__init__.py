"""training-musa-adaptor -- adapt upstream training frameworks to MUSA GPUs.

Quick start: install the package -- automatic activation is on by default
(the packaged default ``config.toml`` resolves ``autoload = "on-framework"``,
which waits for any ONE allowlisted framework)::

    pip install --no-deps .
    torchrun --nproc_per_node=8 pretrain_gpt.py ...   # on-framework detection
    TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 torchrun ...     # force mode

The ``torch.backends`` entry point makes PyTorch call
:func:`training_musa_adaptor.activation.torch_backend_autoload` at the end
of ``import torch``.  ``import training_musa_adaptor`` itself is
**lightweight and never patches anything**; the explicit
API is for diagnostics, custom integration and tests::

    import training_musa_adaptor as tma
    tma.install()
    records = tma.report()
    tma.apply(patch_ids=("transformers.qwen3-vl.text-rms-norm.fused-torch",))
    tma.uninstall()

``[activation] megatron_patches`` optionally delegates this package's
``megatron`` suite to the external ``megatron-musa-titan`` provider: those
patches stay skipped, the provider's own startup switch is armed at
``import torch``, and the provider must be on ``PYTHONPATH`` from process
start.  The selection is orthogonal to the activation mode and file-only.

Switches -- environment beats both TOML layers; the packaged default
``config.toml`` is the base, a user file selected by
``TRAINING_MUSA_ADAPTOR_CONFIG`` overrides it::

    TRAINING_MUSA_ADAPTOR_AUTOLOAD=on-framework  wait for allowlisted frameworks
    TRAINING_MUSA_ADAPTOR_AUTOLOAD=1     force automatic activation
    TRAINING_MUSA_ADAPTOR_AUTOLOAD=0     disable the automatic channel only
    TRAINING_MUSA_ADAPTOR_CONFIG=path    user TOML ([activation]/[patches]/[attention])
    TRAINING_MUSA_ADAPTOR_DISABLE=a,b    patch ID denylist
"""

from __future__ import annotations

from ._engine import AppliedPatch, AttrPatch, HookPatch
from ._engine.errors import (
    ConfigError,
    MusaUnavailable,
    PatchConflict,
    PatchTargetMissing,
    TrainingMusaAdaptorError,
    WatcherInstallError,
)
from .activation import (
    apply,
    bootstrap_errors,
    install,
    is_applied,
    report,
    torch_backend_autoload,
    uninstall,
)


def _distribution_version() -> str:
    """Read our own version from the installed metadata (pyproject is the
    single source of truth); falls back to a marker for bare checkouts."""
    import importlib.metadata as md

    try:
        return md.version("training-musa-adaptor")
    except md.PackageNotFoundError:  # pragma: no cover - uninstalled checkout
        return "0.0.0+unknown"


__version__ = _distribution_version()

__all__ = [
    "__version__",
    # activation
    "install",
    "apply",
    "uninstall",
    "is_applied",
    "report",
    "torch_backend_autoload",
    "bootstrap_errors",
    # patch author interface
    "AttrPatch",
    "HookPatch",
    "AppliedPatch",
    # errors
    "TrainingMusaAdaptorError",
    "PatchTargetMissing",
    "PatchConflict",
    "ConfigError",
    "WatcherInstallError",
    "MusaUnavailable",
]
