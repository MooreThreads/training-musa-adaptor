"""Interpreter-startup environment bootstrap (the ``.pth`` stage).

The wheel installs a ``training_musa_adaptor.pth`` line into
``site-packages``; ``site.addsitedir`` executes it at interpreter startup,
strictly before user code.  That is the only point where CUDA-style
environment settings can still be translated for the MUSA stack:

* ``torch_musa``'s C extension loads during ``import torch`` (the
  ``torch.backends`` autoload) and the MUSA runtime snapshots
  ``MUSA_VISIBLE_DEVICES`` while that extension initializes -- any
  translation at the :mod:`training_musa_adaptor.activation` boundary is
  too late.
* torchada reads ``TORCHADA_FORCE_CUDA_AVAILABLE`` once, at its import.

The module body has no side effects; the ``.pth`` line calls
:func:`bootstrap` explicitly, so importing this module from tests or tools
stays inert.  Importing the package pulls in ``activation`` (deferred
machinery; no torch, no packaging), which keeps this stage stdlib-only.

Translation rules -- each a setdefault (an explicit value always wins) and
a verbatim value copy (the MUSA-side consumer parses values exactly like
the CUDA-side one):

* ``CUDA_VISIBLE_DEVICES`` -> ``MUSA_VISIBLE_DEVICES``: device selection
  written for CUDA stacks takes effect on MUSA.
* ``CUDA_LAUNCH_BLOCKING`` -> ``MUSA_LAUNCH_BLOCKING``: torch_musa's
  launch-blocking probe is the twin of torch's CUDA_LAUNCH_BLOCKING read
  (MUSAMiscFunctions.cpp vs c10 CUDAMiscFunctions.cpp).
* ``PYTORCH_CUDA_ALLOC_CONF`` -> ``PYTORCH_MUSA_ALLOC_CONF``: torch_musa's
  caching-allocator configuration, twin of torch's CUDA allocator config.
* ``NCCL_ALGO`` / ``NCCL_PROTO`` / ``NCCL_BUFFSIZE`` /
  ``NCCL_CHECK_POINTERS`` -> the same knob with the ``MCCL_`` prefix:
  MCCL 2.30.4 is a fork of NCCL 2.30.4 reading these exact names.  The
  knob names are singular -- MCCL has no ``MCCL_ALGOS``/``MCCL_PROTOS``
  consumer, so those spellings are not translated.

Value-completion rules:

* ``MUSA_HOME`` is filled with the canonical toolchain prefix when unset
  and that prefix exists on this machine (a value completion, not a
  translation of ``CUDA_HOME``).
* ``TORCHADA_FORCE_CUDA_AVAILABLE=1`` so ``torch.cuda.is_available()``
  reports MUSA visibility for CUDA-only availability gates.

Nothing is set when the automatic channel is off
(``TRAINING_MUSA_ADAPTOR_AUTOLOAD=0`` or ``autoload = "off"``): a disabled
adaptor leaves the process environment completely stock.  ``torch_musa``
presence is deliberately not probed: the enabled automatic channel is the
single gate, and the MUSA-specific names written here are inert on a stack
that does not read them.  Only pairs with a verified consumer on both
sides are translated (audit 2026-12-07: torch_musa MUSAMiscFunctions.cpp:10
and MUSAAllocatorConfig.h:124, libmccl.so.2.30.4 env string table, NCCL
v2.30.4-1 src/init.cc / src/enqueue.cc).  ``MUSA_EXECUTION_TIMEOUT`` and
the ``MUSA_BLOCK_*`` scheduler knobs stay untranslated: no CUDA
counterpart exists and no consumer was found in this stack (torch_musa
sources, libmusart/libmudnn/libmublas string tables).
"""

from __future__ import annotations

import os
from collections.abc import MutableMapping

__all__ = ["apply_env_bootstrap", "bootstrap"]

#: Canonical MUSA toolchain prefix, used only to complete ``MUSA_HOME``
#: when the variable is unset and the prefix actually exists.
_DEFAULT_MUSA_HOME = "/usr/local/musa"

#: CUDA-style names translated into their MUSA-stack equivalents.  Both
#: sides of every pair are verified consumers (see the module docstring).
#: The device mask follows the same setdefault rule as the knobs, so it
#: lives in the same table.
_ENV_TRANSLATIONS = (
    ("CUDA_VISIBLE_DEVICES", "MUSA_VISIBLE_DEVICES"),
    ("CUDA_LAUNCH_BLOCKING", "MUSA_LAUNCH_BLOCKING"),
    ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_MUSA_ALLOC_CONF"),
    ("NCCL_ALGO", "MCCL_ALGO"),
    ("NCCL_PROTO", "MCCL_PROTO"),
    ("NCCL_BUFFSIZE", "MCCL_BUFFSIZE"),
    ("NCCL_CHECK_POINTERS", "MCCL_CHECK_POINTERS"),
)


def apply_env_bootstrap(
    environ: MutableMapping[str, str],
    *,
    autoload_enabled: bool,
    musa_home_exists: bool = False,
) -> None:
    """Translate CUDA-style environment knobs into ``environ``.

    Pure and idempotent: every rule only fills an unset variable, so
    explicit values (including ``TORCHADA_FORCE_CUDA_AVAILABLE=0``) always
    win and repeated calls are no-ops.  ``environ`` is modified in place
    (``os.environ`` for the real process, a plain dict in tests).
    """
    if not autoload_enabled:
        return
    for source, target in _ENV_TRANSLATIONS:
        if source in environ and target not in environ:
            # An explicitly empty source value (CUDA_VISIBLE_DEVICES=
            # meaning "no devices") is a real value and is copied as-is;
            # each consumer parses its own value syntax.
            environ[target] = environ[source]
    if "MUSA_HOME" not in environ and musa_home_exists:
        environ["MUSA_HOME"] = _DEFAULT_MUSA_HOME
    if "TORCHADA_FORCE_CUDA_AVAILABLE" not in environ:
        environ["TORCHADA_FORCE_CUDA_AVAILABLE"] = "1"


def bootstrap() -> None:
    """Apply the environment defaults to ``os.environ`` of this process.

    Runs once per process from the ``.pth`` line, before ``import torch``;
    manual calls are safe and idempotent.  A configuration error keeps the
    environment stock here -- the automatic channel surfaces the real
    error at the ``import torch`` boundary, which is the proper place to
    report it.
    """
    from ._engine.config import ConfigError
    from .activation import ENGINE

    had_cached_activation = ENGINE.config._activation is not None
    try:
        autoload_enabled = ENGINE.config.autoload_enabled()
    except ConfigError:
        return
    finally:
        # Leave ENGINE.config uncached before import torch so code that sets
        # TRAINING_MUSA_ADAPTOR_CONFIG (or overrides packaged config in tests)
        # after interpreter startup still takes effect at the import boundary.
        if not had_cached_activation and not ENGINE.config.frozen:
            ENGINE.config._activation = None
    apply_env_bootstrap(
        os.environ,
        autoload_enabled=autoload_enabled,
        musa_home_exists=os.path.isdir(_DEFAULT_MUSA_HOME),
    )
