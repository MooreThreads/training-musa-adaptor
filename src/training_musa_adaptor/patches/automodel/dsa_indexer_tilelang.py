"""Route Kimi K3.1's DSA indexer top-k selection to the muDNN MP31 operator.

``KimiDSAIndexer.select`` scores every query against the shared index keys
(per-head fp32 ``relu(q_h . k)`` weighted by ``weights_proj`` and summed over
heads), masks by the allowed (causal, same-document) relation and keeps the
top ``index_topk`` keys -- a per-head chunked bmm loop in NeMo AutoModel. The
audited muDNN MP31 operator (mudnn-frontend ``indexer_forward.api_mp31``,
S5000 TileLang kernel, bf16 inputs / fp32 scores) computes the same score in
one fused kernel and already marks everything outside its causal window with
``-inf``. This patch keeps NeMo's projections, then replaces only the scoring
loop: fp32 ``scores = sum_h relu(q_h . k) * w_h`` with ``ratio=1`` (strict
``key <= query`` causality, exactly the training profile), the document mask
applied on top with ``masked_fill_(~allowed)``, and NeMo's exact top-k /
``scatter_(isfinite)`` tail: rows with fewer visible keys than
``index_topk`` also pick masked ``-inf`` keys, and the ``isfinite`` scatter
drops them, so the selection stays a subset of ``allowed``. Selection is
forward-only (the indexer is frozen and ``select`` runs under ``no_grad``),
so no backward path is changed.

Calls that do not match the audited profile (device, mp_31 capability, head
layout, 8 GiB score-buffer guard -- beyond that fp32 footprint the fallback
keeps the chunked loop and batch-1 64K sequences still fit) or that the
operator refuses fall back to the original ``select`` with a logged reason;
numerics never silently change.

Migrated from the kimi31 audit repo and rewritten, not copied: the legacy
sha256 source digests are dropped in favour of the shared ``require_target``
origin check, and the legacy ``==`` style version gate is expressed through
``automodel_support`` interval gates. The muDNN operator package is imported
directly at factory time (the way ``ops/gated_delta_rule.py`` fronts the GDN
operator), with no root-directory probes or environment variables.
"""

from __future__ import annotations

import logging
from typing import Any

from ..._engine import AttrPatch
from ...backends import automodel_support as _support

logger = logging.getLogger(__name__)

MODULE = "nemo_automodel.components.models.kimi_k3.model"
SELECT_ID = "automodel.kimi-k3.dsa-indexer.tilelang"

_UPSTREAM = (
    "NeMo AutoModel 2309accf components/models/kimi_k3/model.py:"
    "KimiDSAIndexer.select; mudnn-frontend 8b61013 python/mudnn/"
    "deepseek_sparse_attention/indexer_forward/api_mp31 (mp_31 TileLang "
    "indexer forward)"
)

_SCORE_LIMIT_BYTES = 1 << 33

_WARNED: set[str] = set()

_WRAPPER: Any = None


def load_mudnn_indexer():
    """Resolve the muDNN MP31 indexer wrapper, importing the operator package.

    Raises loudly (never returns ``None``) so a missing or broken operator
    fails the run instead of silently degrading it.  ``api_mp31`` imports
    only torch-side helpers; the TileLang kernels load on first call.
    """
    global _WRAPPER
    if _WRAPPER is None:
        from mudnn.deepseek_sparse_attention.indexer_forward.api_mp31 import (
            indexer_forward_wrapper,
        )

        _WRAPPER = indexer_forward_wrapper
    return _WRAPPER


def _unsupported(indexer, query_input, index_keys, allowed) -> str | None:
    """Why this call cannot go to the MP31 operator, or None if it can."""
    import torch

    if query_input.device.type != "musa":
        return f"not a musa device: {query_input.device}"
    capability = tuple(torch.musa.get_device_capability(query_input.device))
    if capability != (3, 1):
        return f"the MP31 kernel is S5000-specific, got capability {capability}"
    if indexer.head_dim != 128 or index_keys.shape[-1] != indexer.head_dim:
        return (
            f"kernel is head_dim 128 only, got {indexer.head_dim} "
            f"(index_keys {tuple(index_keys.shape)})"
        )
    if indexer.num_heads not in (32, 64):
        return (
            "kernel packs 32/64 query heads per shared key head, got "
            f"{indexer.num_heads}"
        )
    if index_keys.ndim != 3:
        return (
            f"index_keys must be [batch, keys, head_dim], got {tuple(index_keys.shape)}"
        )
    if allowed.dtype is not torch.bool:
        return f"allowed must be bool, got {allowed.dtype}"
    if index_keys.device != query_input.device or allowed.device != query_input.device:
        return "operands are not on one device"
    batch, query_length = query_input.shape[:2]
    if tuple(allowed.shape) != (batch, query_length, index_keys.shape[1]):
        return (
            f"allowed shape {tuple(allowed.shape)} does not match "
            f"[{batch}, {query_length}, {index_keys.shape[1]}]"
        )
    if batch * query_length * index_keys.shape[1] * 4 > _SCORE_LIMIT_BYTES:
        return "fp32 score buffer would exceed the 8 GiB guard"
    return None


def _mp31_select(indexer, hidden_states, query_input, index_keys, allowed, wrapper):
    """Fused score + NeMo's exact mask/top-k tail."""
    import torch

    batch_size, query_length = query_input.shape[:2]
    queries = indexer.wq_b(query_input).view(
        batch_size, query_length, indexer.num_heads, indexer.head_dim
    )
    weights = indexer.weights_proj(hidden_states).float() * indexer.score_scale
    with torch.autocast(device_type=queries.device.type, enabled=False):
        scores = wrapper(
            queries.to(torch.bfloat16),
            index_keys.to(torch.bfloat16).unsqueeze(2),
            weights,
            ratio=1,
            qhead_per_kv_head=indexer.num_heads,
            m_block_size=128,
            n_block_size=256,
            q_stage=2,
            kv_stage=4,
            sm_scale=1.0,
        )["scores"]
        scores.masked_fill_(~allowed, float("-inf"))
        topk = scores.topk(indexer.index_topk, dim=-1)
        selected = torch.zeros_like(allowed)
        selected.scatter_(-1, topk.indices, topk.values.isfinite())
    return selected


def replace_select(original: Any) -> Any:
    """Dispatch the indexer selection to the MP31 operator, audited fallback."""
    import torch

    if not _support.require_target(original, MODULE + ":KimiDSAIndexer.select"):
        return None

    wrapper = load_mudnn_indexer()

    @torch.no_grad()
    def select(
        self,
        hidden_states: torch.Tensor,
        query_input: torch.Tensor,
        index_keys: torch.Tensor,
        allowed: torch.Tensor,
    ) -> torch.Tensor:
        """Pick the top-k visible keys of every query (MP31 operator path)."""
        key_length = index_keys.shape[1]
        if key_length <= self.index_topk:
            return allowed
        reason = _unsupported(self, query_input, index_keys, allowed)
        if reason is None:
            try:
                return _mp31_select(
                    self, hidden_states, query_input, index_keys, allowed, wrapper
                )
            except ValueError as error:
                reason = f"operator refused the call: {error}"
        if reason not in _WARNED:
            _WARNED.add(reason)
            logger.warning(
                "MP31 DSA indexer declined (%s); running KimiDSAIndexer.select instead",
                reason,
            )
        return original(self, hidden_states, query_input, index_keys, allowed)

    return select


PATCHES = (
    AttrPatch(
        id=SELECT_ID,
        target=MODULE + ":KimiDSAIndexer.select",
        replace=replace_select,
        version_gates=_support.VERSION_GATES,
        rationale=(
            "The muDNN MP31 indexer-forward operator (mudnn-frontend, S5000 "
            "TileLang) computes the DSA indexer score -- fp32 sum over heads of "
            "relu(q_h . k) * w_h, causal-masked -- in one fused bf16-input "
            "kernel, ~5.5x faster than NeMo's per-head chunked bmm loop in the "
            "standalone microbenchmark."
        ),
        strategy=(
            "Dispatch KimiDSAIndexer.select to indexer_forward_wrapper with "
            "ratio=1 (strict causality, the training profile) when the audited "
            "conditions hold -- musa mp_31, head_dim 128, 32/64 index heads, "
            "8 GiB score-buffer guard -- keep NeMo's projections, document "
            "mask and top-k tail verbatim, and fall back to the original "
            "select with a logged reason otherwise."
        ),
        upstream=_UPSTREAM,
        remove_when=(
            "A maintained MUSA DSA indexer lands in NeMo AutoModel, or the "
            "mudnn-frontend operator leaves the audited indexer contract."
        ),
    ),
)
