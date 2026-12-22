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
  backward), so every row must be covered.  Before the first GEMM, invalid
  tail rows are replaced with exact zero via ``torch.where`` on the permuted
  input (never ``x * 0`` or post-GEMM masking): extreme, ``inf``, or ``NaN``
  values on masked or remote-routed slots cannot overflow the first GEMM or
  poison backward via ``inf * 0 = NaN``.  A zero input row stays exact zero
  through both GEMMs and activation, and both ``after_down`` branches route
  tail rows to a sliced-off dummy row of ``y`` so upstream gradients on
  invalid slots never reach the tail in backward;
* the dispatch helpers (``select_grouped_mm(False)`` and
  ``_apply_router_weight_fp32``) are resolved through the original
  function's ``__globals__`` -- the live module namespace, the same objects
  the original body would call.

The module-level ``_permute_tokens_for_grouped_mm`` is deliberately not
rewritten: it has exactly one in-module caller (this dispatch), and the
from-import callers (quantized / lora expert variants) hold the original
function object by construction. One AttrPatch owns the upstream method.
Physical zero-row MUSA inputs use the upstream dummy computation on a masked
private row. Nonempty MUSA inputs with biases, MXFP8 or output callbacks use
the upstream layout. Other devices always call the captured original. The
bound method keeps the actual upstream signature, including the required
per_expert_output argument on newer checkouts.
"""

from __future__ import annotations

import functools
import inspect
import logging
from typing import Any

from ..._engine import AttrPatch
from ...backends import automodel_support as _support
from ...ops.moe_routes import empty_route_row_matmul, run_empty_gather

logger = logging.getLogger(__name__)

MODULE = "nemo_automodel.components.moe.experts"

TARGET = MODULE + ":GroupedExperts._forward_grouped_mm"
MOE_ID = "automodel.moe.torch-empty-gather"

_WARNED: set[str] = set()

_UPSTREAM = (
    "https://github.com/NVIDIA/NeMo-AutoModel "
    "nemo_automodel.components.moe.experts (2309accf and 85ba620e 11-param; "
    "9686da02 required per_expert_output) GroupedExperts._forward_grouped_mm + "
    "_permute_tokens_for_grouped_mm; torch._grouped_mm MUSA contract "
    "probe (kimi31 run/probe_grouped_mm_contract.log)"
)


def _is_musa(x):
    return x.device.type == "musa"


def replace_torch_grouped(original: Any) -> Any:
    if not _support.require_target(original, TARGET):
        return None
    g = original.__globals__
    accepts_per_expert = "per_expert_output" in inspect.signature(original).parameters
    apply_per_expert = g.get("_apply_per_expert_output")
    if accepts_per_expert and not callable(apply_per_expert):
        raise RuntimeError(
            "_apply_per_expert_output is unavailable; unsupported AutoModel snapshot"
        )
    torch_mod = g.get("torch")
    compute = (
        _support.bind_function_globals(
            original,
            torch=_support.ScopedAttributes(torch_mod, matmul=empty_route_row_matmul),
        )
        if torch_mod is not None
        else original
    )

    def _reason(
        self,
        gate_up_proj_bias,
        down_proj_bias,
        post_expert_output,
        per_expert_output,
        n_local_experts,
    ):
        if self.expert_bias:
            return "expert_bias is enabled"
        if gate_up_proj_bias is not None or down_proj_bias is not None:
            return "projection biases are set"
        if post_expert_output is not None:
            return "post-expert output callbacks require compacted rows"
        if per_expert_output is not None:
            return "per-expert output callbacks are not covered"
        if self.use_mxfp8:
            return "mxfp8 grouped GEMMs are not covered"
        if n_local_experts <= 0:
            return "empty local expert window"
        if (
            g.get("select_grouped_mm") is None
            or g.get("_apply_router_weight_fp32") is None
        ):
            return "dispatch helpers missing from the experts module"
        return None

    def _run_grouped(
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
        per_expert_output,
    ):
        on_musa = _is_musa(x)
        if on_musa and x.shape[0] == 0:
            padded_extra = (None,) if accepts_per_expert else ()
            return run_empty_gather(
                x,
                token_mask,
                weights,
                indices,
                post_expert_output,
                lambda px, pm, pw, pi: compute(
                    self,
                    px,
                    pm,
                    pw,
                    pi,
                    gate_and_up_projs,
                    down_projs,
                    gate_up_proj_bias,
                    down_proj_bias,
                    n_local_experts,
                    experts_start_idx,
                    None,
                    *padded_extra,
                ),
                per_expert_output=per_expert_output,
                n_local_experts=n_local_experts,
                apply_per_expert=apply_per_expert,
            )
        if on_musa:
            why = _reason(
                self,
                gate_up_proj_bias,
                down_proj_bias,
                post_expert_output,
                per_expert_output,
                n_local_experts,
            )
            if why is None:
                return _zerosync_dispatch(
                    g,
                    self,
                    x,
                    token_mask,
                    weights,
                    indices,
                    gate_and_up_projs,
                    down_projs,
                    n_local_experts,
                    experts_start_idx,
                )
            key = f"{MOE_ID}: {why}"
            if key not in _WARNED:
                _WARNED.add(key)
                logger.warning("%s: running the original dispatch: %s", MOE_ID, why)
        extra = (per_expert_output,) if accepts_per_expert else ()
        fallback = compute if on_musa else original
        return fallback(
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

    def _grouped_mm_legacy(
        self: Any,
        x: Any,
        token_mask: Any,
        weights: Any,
        indices: Any,
        gate_and_up_projs: Any,
        down_projs: Any,
        gate_up_proj_bias: Any,
        down_proj_bias: Any,
        n_local_experts: Any,
        experts_start_idx: Any,
        post_expert_output: Any,
    ) -> Any:
        return _run_grouped(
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
            None,
        )

    method = _run_grouped if accepts_per_expert else _grouped_mm_legacy
    return functools.update_wrapper(method, original)


def _zerosync_dispatch(
    g,
    self,
    x,
    token_mask,
    weights,
    indices,
    gate_and_up_projs,
    down_projs,
    n_local_experts,
    experts_start_idx,
):
    import torch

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
    valid_rows = bucket_sorted < n_local_experts
    sorted_weights = torch.where(
        valid_rows,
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
    activation_probs = torch.ones_like(permuted_probs) if after_down else permuted_probs

    grouped_mm = g["select_grouped_mm"](False)
    permuted_x = torch.where(
        valid_rows.unsqueeze(-1), x[sorted_token_ids], x.new_zeros(())
    )
    output1 = grouped_mm(permuted_x, gate_and_up_projs, offs_abs)
    output1 = self.expert_activation_grouped(output1, activation_probs)
    output2 = grouped_mm(output1, down_projs, offs_abs)

    if after_down:
        output2 = g["_apply_router_weight_fp32"](output2, permuted_probs, torch.float32)
        y_ext = torch.zeros(
            (t_flat + 1, x.size(1)),
            dtype=torch.float32,
            device=device,
        )
        scatter_ids = (
            torch.where(
                valid_rows,
                sorted_slot_ids,
                torch.full_like(sorted_slot_ids, t_flat),
            )
            .unsqueeze(1)
            .expand_as(output2)
        )
        y_ext.scatter_add_(0, scatter_ids, output2.float())
        y = y_ext[:t_flat].view(num_tokens, topk, x.size(1))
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


PATCHES = (
    AttrPatch(
        id=MOE_ID,
        target=TARGET,
        replace=replace_torch_grouped,
        version_gates=_support.VERSION_GATES,
        rationale=(
            "An empty EP gather indexes x[0] in the upstream dummy branch and runs a "
            "1D dummy matmul that bypasses 2D Triton activations and mutates selective AC caches. "
            "Nonempty Kimi dispatches spend time synchronizing the host for "
            "boolean indexing and bincount during expert permutation."
        ),
        strategy=(
            "Keep dummy computation 2D via unsqueeze/mm on MUSA empty/fallback local routes "
            "and run the empty computation on a masked private row to retain backward edges. "
            "Eligible nonempty MUSA batches use a fixed-shape stable sort, searchsorted and masked tail rows."
        ),
        upstream=_UPSTREAM,
        remove_when=(
            "Upstream grouped experts preserve checkpoint and gradient semantics "
            "on zero-row inputs and provide a sync-free dispatch for nonempty batches."
        ),
    ),
)
