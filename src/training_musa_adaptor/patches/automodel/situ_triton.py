"""Route Kimi K3.1's SiTU / attention-residual Triton kernels onto MUSA.

NeMo arms two families of hand-written Triton kernels from ``situ.py``:
``situ_triton`` (dense and row-aligned weighted SiTU; fp32 math identical
to the eager cores) and ``attn_res_triton`` (attention-residual mixing
without the ``torch.cat`` / fp32 stack copy).  Both are gated CUDA-only
upstream:

* ``_enable_situ_triton`` / ``_enable_attn_res_triton`` early-return
  unless ``torch.cuda.is_available()`` -- the ``KimiK3TextConfig.situ_backend``
  / ``attn_res_triton`` switches stay no-ops on MUSA;
* ``_situ_triton_applies`` / ``_attn_res_triton_applies`` require ``.is_cuda``
  tensors, so every call keeps the eager path even if a flag were set.

The kernels themselves are portable Triton: ``situ_triton`` prefers the
portable ``triton.language.extra.libdevice`` (falling back to
``extra.cuda`` only on ImportError) and triton-musa provides that path,
while ``attn_res_triton`` is pure ``tl`` ops.  The only non-portable piece
is the ``fast_math`` SFU variant (``tanh.approx.f32`` / ``rcp.approx.f32``
NVIDIA PTX inline asm in ``situ_triton._tanh_fast`` / ``_rcp_fast``),
reachable only via ``situ_backend="triton_fast_math"``.

This patch drops the CUDA-only availability/device gates while holding
NeMo's routing contract:

* the two ``_enable_*`` functions arm the same process flags gated only
  on ``_HAVE_SITU_TRITON`` -- the per-call predicates stay the real device
  gate, so arming on a deviceless process stays inert.  ``fast_math=True``
  is refused with a once-per-reason warning and the portable libdevice
  kernels are armed instead: the PTX SFU kernels cannot compile on MUSA,
  and silently arming them would crash the first SiTU call.  Upstream's
  already-enabled branch merges ``fast_math`` into ``_SITU_FAST_MATH``;
  once the refusal has forced ``fast_math`` off that merge is a no-op, so
  the replacement keeps the plain early return;
* the two ``_*_applies`` predicates accept MUSA tensors (``device.type``
  in ``("cuda", "musa")``) in place of ``.is_cuda``; every rank / shape /
  entry-bound condition is unchanged, and CUDA tensors behave exactly as
  upstream;
* all flags and bounds (``_SITU_TRITON_ENABLED``, ``_SITU_FAST_MATH``,
  ``_ATTN_RES_TRITON_ENABLED``, ``_ATTN_RES_MAX_ENTRIES``,
  ``_ATTN_RES_MAX_HIDDEN``, ``_HAVE_SITU_TRITON``) are read through the
  live ``situ`` module namespace captured from the original function's
  globals, so the replacements observe the module state NeMo's own code
  reads and writes.

Each patch targets one function and declines independently; partial
application stays inert (the applies predicates without the enable gates
never see an armed flag, and armed flags without the applies gates never
route a MUSA call).  Replacements never swallow kernel errors: if a Triton
kernel fails to compile or launch on MUSA the call raises, it does not
silently fall back.
"""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

from ..._engine import AttrPatch
from ...backends import automodel_support as _support

logger = logging.getLogger(__name__)

MODULE = "nemo_automodel.components.models.kimi_k3.situ"

SITU_ENABLE_ID = "automodel.kimi-k3.situ-triton.situ-enable"
SITU_APPLIES_ID = "automodel.kimi-k3.situ-triton.situ-applies"
ATTN_RES_ENABLE_ID = "automodel.kimi-k3.situ-triton.attn-res-enable"
ATTN_RES_APPLIES_ID = "automodel.kimi-k3.situ-triton.attn-res-applies"

APPLIED_MARKER = "_tma_situ_triton"

#: The kernels lower on both device types; CUDA keeps its exact upstream
#: routing and MUSA is the added target.
_TRITON_DEVICES = ("cuda", "musa")

_WARNED: set[str] = set()

_UPSTREAM = (
    "https://github.com/NVIDIA/NeMo-AutoModel "
    "nemo_automodel.components.models.kimi_k3.situ (2309accf)"
)


def replace_enable_situ_triton(original):
    """Arm the SiTU Triton flags on MUSA; refuse the PTX fast-math variant."""
    if not _support.require_target(original, MODULE + ":_enable_situ_triton"):
        return None
    namespace = original.__globals__

    @functools.wraps(original)
    def _enable_situ_triton(fast_math: bool = False) -> None:
        if fast_math:
            key = SITU_ENABLE_ID + ": fast_math refused"
            if key not in _WARNED:
                _WARNED.add(key)
                logger.warning(
                    "%s: situ_backend=triton_fast_math selects kernels that "
                    "inline NVIDIA PTX (tanh.approx.f32 / rcp.approx.f32) "
                    "and cannot compile on MUSA; arming the portable "
                    "libdevice kernels instead",
                    SITU_ENABLE_ID,
                )
            fast_math = False
        if namespace["_SITU_TRITON_ENABLED"]:
            return
        if not namespace["_HAVE_SITU_TRITON"]:
            return
        namespace["_SITU_TRITON_ENABLED"] = True
        namespace["_SITU_FAST_MATH"] = bool(fast_math)

    setattr(_enable_situ_triton, APPLIED_MARKER, True)
    return _enable_situ_triton


def replace_situ_applies(original):
    """Route SiTU Triton for MUSA tensors with upstream's other gates intact."""
    if not _support.require_target(original, MODULE + ":_situ_triton_applies"):
        return None
    namespace = original.__globals__

    @functools.wraps(original)
    def _situ_triton_applies(
        gate_up2: torch.Tensor, routing_weights2: torch.Tensor | None
    ) -> bool:
        if (
            not namespace["_SITU_TRITON_ENABLED"]
            or gate_up2.device.type not in _TRITON_DEVICES
            or gate_up2.shape[0] == 0
        ):
            return False
        if gate_up2.shape[-1] < 2 or gate_up2.shape[-1] % 2:
            return False
        if routing_weights2 is not None and (
            routing_weights2.dim() != 2 or routing_weights2.shape[-1] != 1
        ):
            return False
        return True

    setattr(_situ_triton_applies, APPLIED_MARKER, True)
    return _situ_triton_applies


def replace_enable_attn_res_triton(original):
    """Arm the attention-residual Triton flag on MUSA."""
    if not _support.require_target(original, MODULE + ":_enable_attn_res_triton"):
        return None
    namespace = original.__globals__

    @functools.wraps(original)
    def _enable_attn_res_triton() -> None:
        if namespace["_ATTN_RES_TRITON_ENABLED"]:
            return
        if not namespace["_HAVE_SITU_TRITON"]:
            return
        namespace["_ATTN_RES_TRITON_ENABLED"] = True

    setattr(_enable_attn_res_triton, APPLIED_MARKER, True)
    return _enable_attn_res_triton


def replace_attn_res_applies(original):
    """Route attention-residual Triton for MUSA tensors with upstream's other gates intact."""
    if not _support.require_target(original, MODULE + ":_attn_res_triton_applies"):
        return None
    namespace = original.__globals__

    @functools.wraps(original)
    def _attn_res_triton_applies(
        prefix_sum: torch.Tensor, block_residual: torch.Tensor
    ) -> bool:
        if (
            not namespace["_ATTN_RES_TRITON_ENABLED"]
            or prefix_sum.device.type not in _TRITON_DEVICES
            or block_residual.device.type not in _TRITON_DEVICES
        ):
            return False
        if (
            prefix_sum.dim() != 2
            or block_residual.dim() != 3
            or prefix_sum.shape[0] == 0
        ):
            return False
        if (
            block_residual.shape[0] != prefix_sum.shape[0]
            or block_residual.shape[2] != prefix_sum.shape[1]
        ):
            return False
        if (
            block_residual.shape[1] > namespace["_ATTN_RES_MAX_ENTRIES"]
            or prefix_sum.shape[1] > namespace["_ATTN_RES_MAX_HIDDEN"]
        ):
            return False
        return True

    setattr(_attn_res_triton_applies, APPLIED_MARKER, True)
    return _attn_res_triton_applies


_REMOVE_WHEN = (
    "NeMo AutoModel drops the CUDA-only availability/device gates on the "
    "SiTU / attention-residual Triton kernels (or triton-musa leaves the "
    "audited kernel contract)."
)

PATCHES = (
    AttrPatch(
        id=SITU_ENABLE_ID,
        target=MODULE + ":_enable_situ_triton",
        replace=replace_enable_situ_triton,
        rationale=(
            "_enable_situ_triton early-returns without "
            "torch.cuda.is_available(), so KimiK3TextConfig.situ_backend="
            "'triton' is a silent no-op on MUSA and every dense-MLP / "
            "shared-expert SiTU call stays on the eager fp32 chunk loop."
        ),
        strategy=(
            "Arm the same process flags gated only on _HAVE_SITU_TRITON (the "
            "per-call predicates are the real device gate); refuse "
            "fast_math=True with a once-per-reason warning because the SFU "
            "kernels inline NVIDIA PTX, and arm the portable libdevice "
            "kernels instead."
        ),
        version_gates=_support.VERSION_GATES,
        upstream=_UPSTREAM,
        remove_when=_REMOVE_WHEN,
    ),
    AttrPatch(
        id=SITU_APPLIES_ID,
        target=MODULE + ":_situ_triton_applies",
        replace=replace_situ_applies,
        rationale=(
            "_situ_triton_applies requires .is_cuda tensors, so even an armed "
            "flag would keep dense_situ and _WeightedSiTUFunction on the "
            "eager path for MUSA inputs."
        ),
        strategy=(
            "Accept device.type in ('cuda', 'musa') in place of .is_cuda; "
            "keep every rank/shape/row-aligned-weight condition and the "
            "module-global flag reads unchanged (through the live situ "
            "namespace)."
        ),
        version_gates=_support.VERSION_GATES,
        upstream=_UPSTREAM,
        remove_when=_REMOVE_WHEN,
    ),
    AttrPatch(
        id=ATTN_RES_ENABLE_ID,
        target=MODULE + ":_enable_attn_res_triton",
        replace=replace_enable_attn_res_triton,
        rationale=(
            "_enable_attn_res_triton early-returns without "
            "torch.cuda.is_available(), so KimiK3TextConfig.attn_res_triton "
            "is a silent no-op on MUSA and every attention-residual mix pays "
            "the torch.cat plus fp32 stack copy of the eager core."
        ),
        strategy=(
            "Arm the same process flag gated only on _HAVE_SITU_TRITON; the "
            "per-call predicate stays the real device and shape gate."
        ),
        version_gates=_support.VERSION_GATES,
        upstream=_UPSTREAM,
        remove_when=_REMOVE_WHEN,
    ),
    AttrPatch(
        id=ATTN_RES_APPLIES_ID,
        target=MODULE + ":_attn_res_triton_applies",
        replace=replace_attn_res_applies,
        rationale=(
            "_attn_res_triton_applies requires .is_cuda tensors, so MUSA "
            "calls would keep the eager attention-residual core even with "
            "the flag armed."
        ),
        strategy=(
            "Accept device.type in ('cuda', 'musa') in place of .is_cuda; "
            "keep the rank/shape conditions and the MAX_ENTRIES/MAX_HIDDEN "
            "bound reads unchanged (through the live situ namespace)."
        ),
        version_gates=_support.VERSION_GATES,
        upstream=_UPSTREAM,
        remove_when=_REMOVE_WHEN,
    ),
)
