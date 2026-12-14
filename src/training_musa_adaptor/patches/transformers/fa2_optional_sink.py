"""Repair the absent optional attention sink on the reviewed 5.6.0 FA2 wrapper."""

from __future__ import annotations

import sys
from functools import wraps
from typing import Any

from ..._engine import AttrPatch, compat


class _AbsentSink:
    """For the one audited upstream cast, the result of casting no sink is None.

    Never passed to an attention kernel; do not supply a zero tensor (that would
    add a softmax sink and silently change attention probabilities).
    """

    @staticmethod
    def to(dtype: Any) -> None:
        return None


_ABSENT_SINK = _AbsentSink()


def replace_flash_forward(original: Any) -> Any:
    from packaging.version import Version

    installed = compat.distribution_version("transformers")
    if (
        not installed
        or Version(installed).public != "5.6.0"
        or not compat.module_source_contains(
            "transformers.integrations.flash_attention", "s_aux=s_aux.to(query.dtype),"
        )
    ):
        return None

    @wraps(original)
    def flash_attention_forward(
        module: Any,
        query: Any,
        key: Any,
        value: Any,
        attention_mask: Any,
        dropout: float = 0.0,
        scaling: float | None = None,
        sliding_window: int | None = None,
        softcap: float | None = None,
        is_causal: bool | None = None,
        s_aux: Any = None,
        **kwargs: Any,
    ) -> Any:
        sink = _ABSENT_SINK if s_aux is None and query.device.type == "musa" else s_aux
        return original(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout,
            scaling,
            sliding_window,
            softcap,
            is_causal,
            sink,
            **kwargs,
        )

    return flash_attention_forward


def replace_attention_lookup(original: Any) -> Any:
    """Intercept the audited FA2 lookup, never write into HF's shared tables.

    TF 5.6.0 copies the same function into three slots at import time. Patching
    the provider misses existing tables and strands wrappers on uninstall.
    GeneralInterface.__getitem__ already resolves local before global entries;
    keep that policy and only adapt the original FA2 function, not overrides.
    """
    module = sys.modules["transformers.modeling_utils"]
    provider = sys.modules.get("transformers.integrations.flash_attention")
    forward = vars(module).get("flash_attention_forward")
    if (
        provider is None
        or forward is None
        or forward is not vars(provider).get("flash_attention_forward")
        or getattr(forward, "__globals__", None) is not vars(provider)
    ):
        return None
    repaired = replace_flash_forward(forward)
    if repaired is None:
        return None

    @wraps(original)
    def __getitem__(self, key):
        value = original(self, key)
        if value is forward and key == "flash_attention_2":
            return repaired
        return value

    return __getitem__


PATCHES = (
    AttrPatch(
        id="transformers.fa2.optional-sink-musa",
        target="transformers.modeling_utils:AttentionInterface.__getitem__",
        replace=replace_attention_lookup,
        version_gates=("transformers >=5.6,<5.7",),
        rationale="Transformers 5.6.0 unconditionally calls .to on an optional sink, failing ordinary unsplit Qwen3 and LF Ulysses on MUSA before FA2 is invoked.",
        strategy="Adapt only HF's original flash_attention_2 lookup and translate an absent sink at the MUSA cast. Leave provider, local overrides and shared mappings intact, including on late install and uninstall.",
        upstream="Transformers 5.6.0 modeling_utils.AttentionInterface inherits GeneralInterface.__getitem__; integrations/flash_attention.py casts s_aux unconditionally unlike 5.16.1.",
        remove_when="Disable on a new process and compare forward/backward on no-sink Qwen3 once HF guards absent sinks.",
    ),
)
