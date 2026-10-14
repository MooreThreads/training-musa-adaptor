"""Capability-checked FA2 availability for transformers' flash-attention
integration on MUSA.

transformers 5.x's flash-attention integration imports ``flash_attn_func`` /
``flash_attn_varlen_func`` / ``flash_attn_with_kvcache`` plus ``pad_input`` /
``unpad_input`` (``flash_attn.bert_padding``) -- see
``modeling_flash_attention_utils._lazy_imports``. On the audited stack, ``flash-attn`` 2.6.3 and
``mate-flash-attention`` 0.1.2 share the ``flash_attn`` namespace. The latter
root export omits the dense function, so the original version-only probe
enters a package branch that cannot satisfy its import contract. A separate
local MATE bridge now serves bounded ordinary FA2 calls; this probe continues
to report the installed package API truthfully for all remaining paths.

The patch rebinds the FA2 probe on the integration module with a
capability check matching the loader's real contract:

- the original probe runs first (version/metadata semantics preserved);
- capability = the three callables exist AND ``flash_attn.bert_padding``
  provides ``pad_input``/``unpad_input``;
- a genuinely absent package (ModuleNotFoundError) reports unavailable --
  that is the case transformers' hub-kernel fallback is designed for;
- any other import failure (ABI mismatch, broken dependency, init error)
  propagates with its original cause instead of being repackaged as
  "unavailable" and masked by a network error from the fallback.

FA3 is deliberately NOT rebound: the MUSA ``flash_attn_interface`` build
exposes the full API (verified on this stack), so explicit
``flash_attention_3`` requests keep working through the untouched probe and
loader branch.

Version gates: the capability check targets the transformers 5.x loader
shape. Gate ``transformers >=5.16,<5.20``: the 5.16-5.19 import graphs all bind
this probe by value in ``modeling_flash_attention_utils`` and consult it from
``_lazy_imports``; 5.18.0 additionally routes MUSA through the version-only
branch (``is_torch_musa_available()``), which is exactly what the capability
check has to correct.
"""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch

__all__ = ["PATCHES"]

# The symbols _lazy_imports' FA2 branch needs (modeling_flash_attention_utils).
_FA2_API = ("flash_attn_func", "flash_attn_varlen_func", "flash_attn_with_kvcache")
_FA2_PADDING_API = ("pad_input", "unpad_input")


def _has_all(module: Any, names: tuple[str, ...]) -> bool:
    """True when every name exists AND is callable (the loader calls them)."""
    return all(callable(getattr(module, name, None)) for name in names)


def _fa2_api_present() -> bool:
    import importlib

    try:
        module = importlib.import_module("flash_attn")
    except ModuleNotFoundError as exc:
        if exc.name != "flash_attn":
            raise
        # Package genuinely absent: exactly the case the hub-kernel
        # fallback is designed to serve.
        return False
    if not _has_all(module, _FA2_API):
        return False
    try:
        padding = importlib.import_module("flash_attn.bert_padding")
    except ModuleNotFoundError as exc:
        if exc.name != "flash_attn.bert_padding":
            raise
        return False
    return _has_all(padding, _FA2_PADDING_API)
    # Any other exception (ABI mismatch, broken dependency, init error)
    # propagates: a broken install must surface as itself, not as
    # "unavailable" that silently reroutes to the hub fallback.


def replace_fa2_probe(original: Any) -> Any:
    @functools.wraps(original)
    def is_flash_attn_2_available(kernels_fallback_ok=False):
        if not original(kernels_fallback_ok=kernels_fallback_ok):
            return False
        return _fa2_api_present()

    # Keep the compile-constant contract: dynamo inlines the probe's result,
    # so it must never trace into the capability check.
    is_flash_attn_2_available.__dict__["_dynamo_marked_constant"] = True
    return is_flash_attn_2_available


PATCHES = (
    AttrPatch(
        id="transformers.flash-attn-2.probe.rebind-integration",
        target="transformers.modeling_flash_attention_utils:is_flash_attn_2_available",
        replace=replace_fa2_probe,
        version_gates=("transformers >=5.16,<5.20",),
        rationale=(
            "modeling_flash_attention_utils binds the FA2 probe by value "
            "(``from .utils.import_utils import is_flash_attn_2_available``) "
            "and ``_lazy_imports`` consults it to choose between the "
            "flash_attn package import and transformers' own hub-kernel "
            "fallback. With the broken MUSA package reporting available, "
            "_lazy_imports takes the package import and dies with "
            "ImportError instead of reaching the fallback. Rebinding the "
            "capability-checked probe on the integration module routes FA2 "
            "to the kernels fallback, which is transformers' own designed "
            "path for a missing/broken package API."
        ),
        strategy=(
            "Capability check matching the loader's real contract: delegate "
            "to the original probe first, then require the three FA2 "
            "callables and flash_attn.bert_padding's pad/unpad to exist and "
            "be callable. Only a missing target package/module reports "
            "unavailable (the "
            "fallback's designed case); every other import failure "
            "propagates with its original cause so broken installs surface "
            "as themselves. This rebinding is scoped to the integration "
            "module's by-value binding -- import_utils' own probe and "
            "already-evaluated test decorators are deliberately untouched "
            "(upstream meta-tests exercise the probe's version logic with "
            "mocked distributions)."
        ),
        upstream=(
            "huggingface/transformers src/transformers/"
            "modeling_flash_attention_utils.py:_lazy_imports and "
            "utils/import_utils.py:is_flash_attn_2_available, audited v5.16.0-v5.19.0; "
            "5.18.0 adds is_torch_musa_available() to the version-only branch and "
            "5.19.0 keeps the by-value import"
        ),
        remove_when=(
            "Remove once the MUSA flash-attn build exposes the 5.x "
            "flash_attn_func/bert_padding API surface (or transformers "
            "gates the probe on the API itself); re-run the FA2-gated tests "
            "with this patch disabled."
        ),
    ),
)
