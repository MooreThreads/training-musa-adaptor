"""Fall back from Swift's default 'flash' attention backend on MUSA.

Swift defaults ``MegatronArguments.attention_backend`` to 'flash' and, for
the plain value, ``_init_attention_backend`` converts it to the megatron-core
``AttnBackend.flash`` enum without any availability check (only the explicit
'flash_N' force path probes Transformer Engine metadata and raises).
megatron-core then maps the enum to hard environment choices at model build
(``NVTE_FLASH_ATTN=1, NVTE_FUSED_ATTN=0, NVTE_UNFUSED_ATTN=0``), and
Transformer Engine's capability filter — fed by the same
``torch.cuda.get_device_properties`` probe this patch mirrors — rejects
every flash variant plus fused attention on a MUSA device reporting
``(3, 1)``.  With unfused also env-disabled, every backend is rejected and
``DotProductAttention.forward`` raises ``ValueError: No dot product
attention backend is available``.  The wrapper re-degrades plain flash to
the enum's unfused member with Swift's own warning style, the same place
Swift would downgrade a missing dependency itself.
"""

from __future__ import annotations

import functools
import warnings
from typing import Any

from ..._engine import AttrPatch

__all__ = ["PATCHES"]

_MODULE = "swift.megatron.arguments.megatron_args"
_CAP_UNSET = object()
#: Cached (major, minor) of the current device; probed lazily, read everywhere.
_cached_capability: Any = _CAP_UNSET


def _probe_capability():
    """(major, minor) TE's capability filter would see, or None.

    Mirrors ``transformer_engine.pytorch.utils.get_device_compute_capability``
    (``torch.cuda.get_device_properties(torch.cuda.current_device())``).
    Non-MUSA builds and contexts with no visible accelerator keep the
    original value: a probe that cannot answer never authorises a downgrade.
    """
    import torch

    if getattr(torch.version, "musa", None) is None:
        return None
    try:
        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    except RuntimeError:  # no visible device (CPU-only argument contexts)
        return None
    return (properties.major, properties.minor)


def _device_capability() -> Any:
    """Resolve once per process; argument parsing is hot for many instances."""
    global _cached_capability
    if _cached_capability is _CAP_UNSET:
        _cached_capability = _probe_capability()
    return _cached_capability


def _flash_unavailable() -> bool:
    """TE would reject every flash variant on this device.

    TE 2.20 keeps FlashAttention-2 behind compute capability >= (8, 0);
    the FA3/FA4 gates are stricter still, so this one comparison decides
    whether any flash variant remains offerable.
    """
    capability = _device_capability()
    return capability is not None and capability < (8, 0)


def replace_init_attention_backend(original: Any) -> Any:
    """Wrap ``MegatronArguments._init_attention_backend`` with the fallback."""

    @functools.wraps(original)
    def init_attention_backend(self):
        original(self)
        if not _flash_unavailable():
            return
        if getattr(getattr(self, "attention_backend", None), "name", None) != "flash":
            return
        backend_enum = original.__globals__.get("AttnBackend")
        unfused = getattr(backend_enum, "unfused", None)
        if unfused is None:  # drifted enum: keep the requested backend untouched
            return
        message = (
            "attention backend flash is not available on this device "
            f"(compute capability {_device_capability()} < (8, 0); "
            "Transformer Engine rejects every flash variant), "
            "so the attention backend falls back to unfused."
        )
        # Reuse the exact logger instance Swift's own guards warn through,
        # so the downgrade is indistinguishable in user logs.
        logger = original.__globals__.get("logger")
        if logger is not None:
            logger.warning(message)
        else:
            warnings.warn(message, stacklevel=2)
        self.attention_backend = unfused

    return init_attention_backend


_GATES = ("ms-swift >=4.3.0,<4.7.0",)
_UPSTREAM = (
    "swift/megatron/arguments/megatron_args.py: MegatronArguments declares "
    "attention_backend: str = 'flash' (dataclass default) in every audited "
    "release: v4.0.0 (5e853413, field 363), v4.1.0 (5b40cf2b, 376), "
    "v4.2.0 (73b97df1, 387), v4.3.0 (2d3694fb, 445), v4.4.0 (0bf4560c, 499), "
    "v4.5.0 (074cacc1, 499), v4.5.3 (faed594c, 499), v4.6.0 (ad818a2c, 515) "
    "from release sdists, and the v4.6.1 checkout at tag v4.6.1 (58808cc, "
    "field 532). The dedicated _init_attention_backend method first appears "
    "in v4.3.0 (call 802, def 812); v4.0.0-v4.2.0 convert "
    "AttnBackend[self.attention_backend] inline in __post_init__ "
    "(659/702/725) with no flash probe at all, which is why the lower bound "
    "is 4.3.0 (contract first exists). The method body is byte-identical "
    "across v4.3.0-v4.6.1 (md5 8670961ec97c on the extracted method): "
    "'flash_N' values probe transformer_engine FlashAttentionUtils metadata "
    "and raise when that major version is not installed (the force path, "
    "kept intact by the wrapper), while plain 'flash' converts to "
    "AttnBackend['flash'] with no availability check, so the default "
    "requests a backend Transformer Engine then rejects. megatron-core "
    "0.20.1 set_attention_backend (megatron/core/transformer/utils.py) maps "
    "'flash' to NVTE_FLASH_ATTN=1/NVTE_FUSED_ATTN=0/NVTE_UNFUSED_ATTN=0 at "
    "model build (LanguageModule/VisionModule.__init__), hard-disabling the "
    "unfused path. TE 2.20.2+14b44a12 get_attention_backend "
    "(pytorch/attention/dot_product_attention/utils.py) disables "
    "FlashAttention-2 and fused below compute capability (8, 0), FA3 unless "
    "exactly (9, 0) and FA4 below (9, 0) — capability comes from "
    "torch.cuda.get_device_properties, which reports (3, 1) on MUSA S5000 — "
    "so with unfused also env-disabled every backend is rejected and "
    "dot_product_attention.py:2899 raises 'No dot product attention "
    "backend is available'. Verified on cards 5-6 (2026-12-03): capability "
    "(3, 1), and under the 'unfused' env combination TE DotProductAttention "
    "runs bf16 forward+backward (/tmp/tma-upstream-1202/swift/"
    "probe-te-unfused.log). v4.6.1 is the tail tag of the 4.6 line (upstream "
    "ls-remote); <4.7.0 is an unaudited conservative boundary. "
    "torch/torch_musa/transformer-engine clauses are not declared: the probe "
    "mirrors TE 2.20's capability filter via torch device properties and "
    "stays inert wherever a device reports >= (8, 0) or no device is "
    "visible; vendor TE stacks with a working MUSA flash shim are covered "
    "by the retired megatron.te.attention.capability-dispatch family, not "
    "this gate."
)

PATCHES = (
    AttrPatch(
        id="ms-swift.megatron-args.attn-backend-fallback",
        target=f"{_MODULE}:MegatronArguments._init_attention_backend",
        replace=replace_init_attention_backend,
        version_gates=_GATES,
        rationale=(
            "Swift's plain attention_backend='flash' default is converted to "
            "AttnBackend['flash'] with no availability check; on MUSA the "
            "device reports compute capability (3, 1), so Transformer Engine "
            "rejects every flash variant while megatron-core's environment "
            "mapping for the flash backend hard-disables the unfused path, "
            "and DotProductAttention raises 'No dot product attention "
            "backend is available' on the first model forward."
        ),
        strategy=(
            "Wrap MegatronArguments._init_attention_backend: run Swift's "
            "full original conversion first (the 'flash_N' force path keeps "
            "its own metadata probe and error), then, when the resolved "
            "backend is plain flash and the current device reports "
            "capability below (8, 0) — the exact condition under which TE "
            "rejects every flash variant, taken from torch device "
            "properties with no kernel execution — re-degrade to the enum's "
            "unfused member with a Swift-style warning through the module's "
            "logger. Unfused has no TE capability gate and megatron-core "
            "keeps its own padding-free compatibility guard active for it. "
            "Explicit unfused/fused/local/auto and stacks reporting >= (8, 0) "
            "are untouched; non-MUSA builds and device-less contexts keep "
            "the requested backend. The dataclass-generated __init__ and "
            "__post_init__ chain resolve self._init_attention_backend "
            "dynamically, so replacing the class attribute suffices without "
            "rebinding importers."
        ),
        upstream=_UPSTREAM,
        remove_when=(
            "Remove when Transformer Engine's capability filter accepts "
            "MUSA devices (a MUSA flash path exists) or Swift's plain "
            "'flash' conversion gains its own availability probe; retire "
            "after MUSA megatron tests pass with the patch disabled while "
            "an sm80+ stack keeps flash enabled. The v4.0.0-v4.2.0 inline "
            "conversion in __post_init__ is not covered; only extend there "
            "if that line becomes the audited target."
        ),
    ),
)
