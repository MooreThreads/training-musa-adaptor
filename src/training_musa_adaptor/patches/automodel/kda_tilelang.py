"""Route Kimi K3.1's chunked KDA core to the TileLang operator.

The audited operator lives in the ``torch_musa_op_extension`` package
(branch ``kda_tilelang``), which the deployment environment puts on the
interpreter path; :func:`load_tmoe_kda` imports it directly, the same front
door convention ``ops/gated_delta_rule.py`` uses for the GDN operator. The
operator computes the fp32 gate in-kernel from the raw ``g`` projection plus
``A_log``/``dt_bias`` -- exactly NeMo's ``_torch_kda_gate`` -- so the chunk
patch stashes those raw inputs on ``KimiKDAFp32Params.forward`` and re-derives
the gate inside the kernel instead of consuming NeMo's precomputed one. Every
call that does not match the audited profile (device, shapes, fla flags,
32-bit addressing guard) falls back to ``kda_basic.chunk_kda`` with a logged
reason; numerics never silently change.
"""

from __future__ import annotations

import contextvars
import functools
import importlib
import logging
from dataclasses import dataclass
from typing import Any

from ..._engine import AttrPatch
from ...backends import automodel_support as _support

logger = logging.getLogger(__name__)

MODULE = "nemo_automodel.components.models.kimi_k3.model"

GATE_STASH_ID = "automodel.kimi-k3.kda-gate-stash.tilelang"
CHUNK_ID = "automodel.kimi-k3.kda-chunk.tilelang"
STASH_MARKER = "_tma_kda_tilelang"

_UPSTREAM = (
    "NeMo AutoModel 2309accf components/models/kimi_k3/model.py:"
    "KimiKDAFp32Params.forward + :chunk_kda (fla.ops.kda re-export); "
    "torch_musa_op_extension kda_tilelang@6b3bc90 attention/kimi_delta_attention"
)


@dataclass(slots=True)
class _StashedGate:
    """Raw gate inputs captured at ``KimiKDAFp32Params.forward`` time.

    ``A_log``/``dt_bias`` are cloned so the stash stays differentiable and
    owns storage that survives an FSDP2 reshard of the fp32 unit between
    here and the kernel.
    """

    g_raw: Any
    a_log: Any
    dt_bias: Any
    lower_bound: Any


_STASH: contextvars.ContextVar[_StashedGate | None] = contextvars.ContextVar(
    "tma_kda_tilelang_stash", default=None
)

_WARNED: set[str] = set()

_KDA_MODULE: Any = None


def load_tmoe_kda():
    """Import the operator package and resolve its tilelang backend.

    The deployment environment puts ``torch_musa_op_extension`` on the
    interpreter path; a missing or broken package raises ``ImportError``
    uncaught, and the import boundary fails loudly with the original error
    preserved as its cause rather than silently degrading.
    """
    global _KDA_MODULE
    if _KDA_MODULE is not None:
        return _KDA_MODULE
    ops = importlib.import_module(
        "torch_musa_op_extension.attention.kimi_delta_attention"
    )
    if not ops.is_backend_available("tilelang"):
        raise RuntimeError("torch_musa_op_extension has no tilelang KDA backend")
    ops._REGISTRY.resolve("tilelang")
    _KDA_MODULE = ops
    return ops


def replace_gate_stash(original: Any) -> Any:
    """Stash the raw gate inputs, then run NeMo's fp32 gate unchanged."""
    if not _support.require_target(original, MODULE + ":KimiKDAFp32Params.forward"):
        return None

    @functools.wraps(original)
    def forward(self, g, head_dim, lower_bound, use_fused_gate=True):
        _STASH.set(
            _StashedGate(
                g_raw=g,
                a_log=self.A_log.clone(),
                dt_bias=self.dt_bias.clone(),
                lower_bound=lower_bound,
            )
        )
        return original(self, g, head_dim, lower_bound, use_fused_gate)

    setattr(forward, STASH_MARKER, True)
    return forward


def _sequence_lengths(cu_seqlens, q):
    import torch

    if cu_seqlens is None:
        return [q.shape[1]] * q.shape[0]
    offsets = cu_seqlens.detach().to(torch.int64).tolist()
    return [b - a for a, b in zip(offsets, offsets[1:], strict=False)]


def _unsupported(
    stash,
    q,
    k,
    v,
    beta,
    *,
    cu_seqlens,
    use_qk_l2norm_in_kernel,
    safe_gate,
    initial_state,
    output_final_state,
    cp_context,
    extra,
) -> str | None:
    """Why this call cannot go to the TileLang operator, or None if it can."""
    import torch

    if stash is None:
        return "no stashed gate: KimiKDAFp32Params.forward wrapper did not run"
    if q.device.type != "musa":
        return f"not a musa device: {q.device}"
    if q.ndim != 4 or q.shape[3] != 128:
        return f"needs rank-4 q with head_dim 128, got {tuple(q.shape)}"
    if k.shape != q.shape:
        return f"k shape {tuple(k.shape)} != q {tuple(q.shape)}"
    if v.shape != q.shape:
        return f"v shape {tuple(v.shape)} != q {tuple(q.shape)}"
    if beta.shape != q.shape[:3]:
        return f"beta shape {tuple(beta.shape)} != {tuple(q.shape[:3])}"
    if stash.g_raw.numel() != q.numel() or stash.g_raw.shape[:2] != q.shape[:2]:
        return (
            f"stashed gate {tuple(stash.g_raw.shape)} does not match q "
            f"{tuple(q.shape)}"
        )
    if q.dtype not in (torch.bfloat16, torch.float32) or stash.g_raw.dtype not in (
        torch.bfloat16,
        torch.float32,
    ):
        return f"needs bf16/fp32 operands, got q {q.dtype}, gate {stash.g_raw.dtype}"
    if not all(t.is_contiguous() for t in (q, k, v, beta, stash.g_raw)):
        return "needs contiguous q/k/v/beta/gate"
    if not use_qk_l2norm_in_kernel:
        return "needs in-kernel qk L2 norm"
    if not safe_gate or stash.lower_bound is None:
        return "implements the safe gate only"
    if not -5.0 <= float(stash.lower_bound) < 0.0:
        return f"lower_bound {stash.lower_bound} outside [-5.0, 0.0)"
    if initial_state is not None or output_final_state or cp_context is not None:
        return "carries no recurrent state and no cp_context"
    if cu_seqlens is not None and q.shape[0] != 1:
        return "cu_seqlens packing requires batch == 1"
    if extra:
        return f"unexpected kernel kwargs {sorted(extra)}"
    heads = q.shape[2]
    seqs = _sequence_lengths(cu_seqlens, q)
    chunks = sum(-(-length // 32) for length in seqs)
    if chunks * heads > 65535:
        return (
            f"{chunks} chunks x {heads} heads exceeds the 32-bit addressing "
            "guard 65535 (kda_supported)"
        )
    return None


def replace_chunk_kda(original: Any) -> Any:
    """Dispatch the chunk core to the TileLang operator with an audited fallback."""
    ops = load_tmoe_kda()
    from training_musa_adaptor.ops.kda_basic import chunk_kda as basic_chunk

    def chunk_kda(
        q,
        k,
        v,
        g,
        beta,
        scale=None,
        initial_state=None,
        output_final_state=False,
        cu_seqlens=None,
        use_qk_l2norm_in_kernel=False,
        safe_gate=False,
        transpose_state_layout=True,
        disable_recompute=False,
        cp_context=None,
        **kwargs,
    ):
        stash = _STASH.get()
        _STASH.set(None)
        reason = _unsupported(
            stash,
            q,
            k,
            v,
            beta,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            safe_gate=safe_gate,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cp_context=cp_context,
            extra=kwargs,
        )
        if reason is None:
            assert stash is not None  # _unsupported rejects a missing gate.
            try:
                out, _ = ops.kimi_delta_attention(
                    q,
                    k,
                    v,
                    stash.g_raw.reshape(q.shape),
                    beta,
                    A_log=stash.a_log.float(),
                    dt_bias=stash.dt_bias.float(),
                    scale=scale,
                    lower_bound=float(stash.lower_bound),
                    cu_seqlens=cu_seqlens,
                )
                return out, None
            except ValueError as error:
                reason = f"operator refused the call: {error}"
        if reason not in _WARNED:
            _WARNED.add(reason)
            logger.warning(
                "tilelang KDA declined (%s); running kda_basic.chunk_kda instead",
                reason,
            )
        return basic_chunk(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            safe_gate=safe_gate,
            transpose_state_layout=transpose_state_layout,
            disable_recompute=disable_recompute,
            cp_context=cp_context,
            **kwargs,
        )

    setattr(chunk_kda, STASH_MARKER, True)
    return chunk_kda


PATCHES = (
    AttrPatch(
        id=GATE_STASH_ID,
        target=MODULE + ":KimiKDAFp32Params.forward",
        replace=replace_gate_stash,
        version_gates=_support.VERSION_GATES,
        rationale=(
            "The TileLang KDA operator computes the fp32 gate in-kernel from the "
            "raw projection, so the chunk dispatcher needs those raw inputs."
        ),
        strategy=(
            "Wrap KimiKDAFp32Params.forward to stash (g, A_log.clone(), "
            "dt_bias.clone(), lower_bound) in a ContextVar, then run NeMo's fp32 "
            "gate unchanged; clones stay differentiable and survive an FSDP2 "
            "reshard of the fp32 unit."
        ),
        upstream=_UPSTREAM,
        remove_when=(
            "NeMo's KDA call carries the raw gate inputs itself, or the "
            "torch_musa_op_extension operator accepts a precomputed fp32 gate."
        ),
    ),
    AttrPatch(
        id=CHUNK_ID,
        target=MODULE + ":chunk_kda",
        replace=replace_chunk_kda,
        requires=(GATE_STASH_ID,),
        version_gates=_support.VERSION_GATES,
        rationale=(
            "The audited TileLang KDA operator (torch_musa_op_extension "
            "kda_tilelang branch) serves Kimi K3.1's exact chunk profile about "
            "2x faster than the kda_basic Torch provider on MTT S5000."
        ),
        strategy=(
            "Dispatch chunk_kda to the TileLang operator with its in-kernel fp32 "
            "gate when the audited profile and the 32-bit shape guard hold; "
            "otherwise fall back to kda_basic.chunk_kda with a logged reason. "
            "The wrapper mirrors the fla.ops.kda.chunk_kda call "
            "signature; kwargs outside that contract are rejected by the "
            "profile check, never forwarded blindly."
        ),
        upstream=_UPSTREAM,
        remove_when=(
            "A maintained MUSA KDA provider lands in NeMo AutoModel or the "
            "torch_musa_op_extension operator leaves the audited fla-profile "
            "contract."
        ),
    ),
)
