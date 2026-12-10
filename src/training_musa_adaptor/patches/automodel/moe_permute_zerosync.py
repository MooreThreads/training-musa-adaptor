"""Zero-sync MoE dispatch permutation for Kimi K3 ``GroupedExperts``.

``GroupedExperts._forward_grouped_mm`` consumes
``_permute_tokens_for_grouped_mm``, which filters the flat ``[token, top-k]``
assignment down to the local expert range with bool-mask indexing before its
stable argsort: every bool-mask index fires ``aten::nonzero`` and a
device-to-host sync (three in the permute, one more in ``local_mask.nonzero``
when the caller asks for slot ids -- production always does), and
``torch.bincount`` derives its output size from a device max (another sync).
The Kimi K3.1 trace attributes 3.47 s/step inclusive (72 nonzero syncs: 3
permute sites x 12 MoE layers x 2 microbatches, doubled again by
activation-checkpoint recompute) and 69% of the step's ``musaMemcpyAsync``
time to exactly this cluster.  This patch inlines a sync-free permutation
into the dispatch while holding the reference's numbers bit-exact:

* one stable argsort on the composite key ``bucket * T_flat + flat_pos``
  (``bucket`` = local expert id; ``bucket == n_local`` marks masked or
  out-of-range slots) reproduces the original filter-then-stable-sort
  ordering: the valid prefix of the sorted outputs is element-wise identical
  to the original tensors, and the invalid tail rides at the end with
  routing weights exactly 0.0;
* per-expert counts and offsets come from ``searchsorted`` boundaries over
  the already-sorted bucket ids -- a plain binary-search kernel -- instead
  of ``bincount``, whose output size needs a device max (a host sync);
* the invalid tail is absorbed into the LAST local expert for both grouped
  GEMMs: ``torch._grouped_mm`` leaves output rows past ``offs[-1]``
  uninitialized (up to 3e37 garbage on MUSA, input grads garbage/NaN in
  backward), so every row must be covered.  The first GEMM's rows past the
  valid prefix are multiplied by a device-side 0/1 mask BEFORE the
  activation: a zero row leaves the activation as an exact zero (silu(0)*0
  stays zero) and the down GEMM keeps it zero, so every tail row reaches
  the router-weight epilogue as an exact zero on both the value and the
  gradient side (grad_probs = grad_y * output2_raw = 0 dies at the source).
  The non-after-down branch additionally sends tail rows to a sliced-off
  dummy row of ``y`` because its probs multiply sits inside the activation;
* the dispatch helpers (``select_grouped_mm(False)`` and
  ``_apply_router_weight_fp32``) are resolved through the original
  function's ``__globals__`` -- the live module namespace, the same objects
  the original body would call.

The module-level ``_permute_tokens_for_grouped_mm`` is deliberately not
rewritten: it has exactly one in-module caller (this dispatch), and the
from-import callers (quantized / lora expert variants) hold the original
function object by construction.  One dispatch patch is readable and
retireable in one piece.  Bias / MXFP8 grouped-GEMM variants, per-expert
output callbacks, empty EP slices, empty microbatches and missing
dispatch helpers are declined per call with a once-per-reason warning and
run the original body unchanged; numerics never silently change.

The wrapper carries a trailing ``per_expert_output=None`` so both verified
0.8 signatures call it unchanged: 2309accf (11 parameters, the kimi31
reference tree) and 85ba620e (12, ``per_expert_output`` mandatory).
Non-None callbacks decline to the original dispatch, and declined calls
relay the argument only when the captured original accepts it.
"""

from __future__ import annotations

import functools
import inspect
import logging
from typing import Any

from ..._engine import AttrPatch
from ...backends import automodel_support as _support

logger = logging.getLogger(__name__)

MODULE = "nemo_automodel.components.moe.experts"

MOE_ID = "automodel.kimi-k3.moe-permute-zerosync.dispatch"
APPLIED_MARKER = "_tma_moe_permute_zerosync"

_WARNED: set[str] = set()

_UPSTREAM = (
    "https://github.com/NVIDIA/NeMo-AutoModel "
    "nemo_automodel.components.moe.experts (2309accf 11-param; 85ba620e "
    "12-param per_expert_output, covered by the wrapper's defaulted "
    "trailing parameter) GroupedExperts._forward_grouped_mm + "
    "_permute_tokens_for_grouped_mm; torch._grouped_mm MUSA contract "
    "probe (kimi31 run/probe_grouped_mm_contract.log)"
)


def replace_forward_gmm(original: Any) -> Any:
    """Inline the zero-sync permutation into the grouped-mm dispatch."""
    if not _support.require_target(
        original, MODULE + ":GroupedExperts._forward_grouped_mm"
    ):
        return None

    import torch

    g = original.__globals__
    accepts_per_expert = (
        "per_expert_output"
        in inspect.signature(original, follow_wrapped=False).parameters
    )

    def _reason(
        self,
        gate_up_proj_bias,
        down_proj_bias,
        per_expert_output,
        n_local_experts,
        num_tokens,
    ):
        if self.expert_bias:
            return "expert_bias is enabled"
        if gate_up_proj_bias is not None or down_proj_bias is not None:
            return "projection biases are set"
        if per_expert_output is not None:
            return "per-expert output callbacks are not covered"
        if self.use_mxfp8:
            return "mxfp8 grouped GEMMs are not covered"
        if n_local_experts <= 0:
            return f"empty local expert window ({n_local_experts} local experts)"
        if num_tokens == 0:
            return "empty microbatch"
        if (
            g.get("select_grouped_mm") is None
            or g.get("_apply_router_weight_fp32") is None
        ):
            return "dispatch helpers missing from the experts module"
        return None

    @functools.wraps(original)
    def _forward_grouped_mm(
        self,
        x,
        token_mask,
        weights,
        indices,
        gate_and_up_projs,
        down_projs,
        gate_up_proj_bias,
        down_proj_bias,
        n_local_experts,
        experts_start_idx,
        post_expert_output,
        per_expert_output=None,
    ):
        why = _reason(
            self,
            gate_up_proj_bias,
            down_proj_bias,
            per_expert_output,
            n_local_experts,
            x.shape[0],
        )
        if why is not None:
            key = f"{MOE_ID}: {why}"
            if key not in _WARNED:
                _WARNED.add(key)
                logger.warning("%s: running the original dispatch: %s", MOE_ID, why)
            extra = (per_expert_output,) if accepts_per_expert else ()
            return original(
                self,
                x,
                token_mask,
                weights,
                indices,
                gate_and_up_projs,
                down_projs,
                gate_up_proj_bias,
                down_proj_bias,
                n_local_experts,
                experts_start_idx,
                post_expert_output,
                *extra,
            )

        after_down = self.config.apply_router_weight_after_down
        num_tokens, topk = indices.shape
        t_flat = num_tokens * topk
        device = x.device

        flat_indices = (
            indices.masked_fill(~token_mask.unsqueeze(-1), -1).view(-1).to(torch.long)
        )
        flat_weights = weights.float().view(-1)
        flat_pos = torch.arange(t_flat, device=device)
        in_range = (flat_indices >= experts_start_idx) & (
            flat_indices < experts_start_idx + n_local_experts
        )
        bucket = torch.where(
            in_range,
            flat_indices - experts_start_idx,
            torch.full_like(flat_indices, n_local_experts),
        )
        key = bucket * t_flat + flat_pos
        if (n_local_experts + 1) * t_flat < 2**31:
            key = key.to(torch.int32)
        order = key.argsort(stable=True)
        sorted_slot_ids = flat_pos[order]
        bucket_sorted = bucket[order]
        sorted_token_ids = sorted_slot_ids // topk
        sorted_weights = torch.where(
            bucket_sorted < n_local_experts,
            flat_weights[order],
            flat_weights.new_zeros(()),
        )
        offs_ext = torch.searchsorted(
            bucket_sorted,
            torch.arange(n_local_experts + 1, device=device, dtype=bucket_sorted.dtype),
        )
        tokens_per_expert = offs_ext[1:] - offs_ext[:-1]
        counts_abs = tokens_per_expert.clone()
        counts_abs[-1] += t_flat - tokens_per_expert.sum()
        offs_abs = counts_abs.cumsum(dim=0).to(torch.int32)
        permuted_probs = sorted_weights.unsqueeze(-1)
        activation_probs = (
            torch.ones_like(permuted_probs) if after_down else permuted_probs
        )

        grouped_mm = g["select_grouped_mm"](False)
        output1 = grouped_mm(x[sorted_token_ids], gate_and_up_projs, offs_abs)
        valid_rows = torch.arange(t_flat, device=device) < tokens_per_expert.sum()
        output1 = output1 * valid_rows.to(output1.dtype).unsqueeze(-1)
        output1 = self.expert_activation_grouped(output1, activation_probs)
        output2 = grouped_mm(output1, down_projs, offs_abs)
        if post_expert_output is not None:
            output2 = post_expert_output(output2)

        if after_down:
            output2 = g["_apply_router_weight_fp32"](
                output2, permuted_probs, torch.float32
            )
            y = torch.zeros(
                (x.shape[0], weights.shape[1], x.size(1)),
                dtype=torch.float32,
                device=device,
            )
            scatter_ids = sorted_slot_ids.unsqueeze(1).expand_as(output2)
            y.view(-1, x.size(1)).scatter_add_(0, scatter_ids, output2.float())
        else:
            y_ext = torch.zeros(
                (num_tokens + 1, x.size(1)), dtype=torch.float32, device=device
            )
            scatter_ids = (
                torch.where(
                    valid_rows,
                    sorted_token_ids,
                    torch.full_like(sorted_token_ids, num_tokens),
                )
                .unsqueeze(1)
                .expand_as(output2)
            )
            y_ext.scatter_add_(0, scatter_ids, output2.float())
            y = y_ext[:num_tokens]
        return y

    setattr(_forward_grouped_mm, APPLIED_MARKER, True)
    return _forward_grouped_mm


PATCHES = (
    AttrPatch(
        id=MOE_ID,
        target=MODULE + ":GroupedExperts._forward_grouped_mm",
        replace=replace_forward_gmm,
        version_gates=_support.VERSION_GATES,
        rationale=(
            "Trace: 72 aten::nonzero host syncs per step (3.47 s inclusive) "
            "from _permute_tokens_for_grouped_mm bool-mask indexing in the "
            "grouped-mm dispatch, doubled again by activation-checkpoint "
            "recompute; 69% of the step's musaMemcpyAsync time sits on this "
            "cluster."
        ),
        strategy=(
            "Inline a fixed-shape permutation into _forward_grouped_mm: "
            "composite-key stable argsort (expert bucket * T_flat + flat "
            "position, int32 when statically safe) reproduces the original "
            "filter-then-sort bit-exactly with the invalid tail carrying "
            "exact-zero routing weights; searchsorted counts and offsets "
            "over the sorted bucket ids instead of bincount; the tail is "
            "absorbed into the last local expert so both grouped GEMMs "
            "cover every row (torch._grouped_mm leaves rows past offs[-1] "
            "uninitialized), with a device-side 0/1 mask zeroing the first "
            "GEMM's rows past the valid prefix before the activation.  "
            "Calls outside the audited profile fall back to the original "
            "dispatch with a logged reason.  The trailing "
            "per_expert_output=None parameter covers both verified 0.8 "
            "signatures (2309accf 11-param, 85ba620e 12-param); non-None "
            "callbacks decline, and declined calls relay the argument only "
            "when the captured original accepts it."
        ),
        upstream=_UPSTREAM,
        remove_when=(
            "NeMo AutoModel ships a sync-free grouped-mm dispatch (or "
            "GroupedExperts leaves the audited dispatch contract)."
        ),
    ),
)
