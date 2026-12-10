"""Route Kimi K3.1's grouped MoE experts to torchada's fused Triton kernels.

``GroupedExperts._forward_loop`` runs one local expert at a time over the
gathered dispatch: per-expert ``where``/gather/GEMM/SiTU/scatter chains plus
a ``tokens_per_expert.tolist()`` host sync per layer per microbatch.  On the
Kimi K3.1 profile that loop is the largest module hotspot of the training
step (kimi31 stack measurement: 16.3 ms fwd / 75.5 ms bwd per MoE layer at
the production dispatch).  This patch replaces the loop with torchada's
audited ``fused_moe`` Triton kernels (grouped GEMM1 -> SiTU -> grouped
GEMM2) behind a custom autograd Function while holding NeMo's numerics
contract:

* routing weights stay fp32 and multiply AFTER the down projection
  (``apply_router_weight_after_down``): the Function returns the bf16 expert
  outputs [T, topk, H] and the fp32 ``.float() * weights`` epilogue outside
  the Function keeps the reference's exact rounding points and router
  gradient;
* SiTU runs the reference fp32 chain (``situ._situ_fwd_core`` /
  ``_situ_bwd_core`` math verbatim, routing weight 1) on bf16 gate/up rows
  in bounded row chunks with a single bf16 rounding, like
  ``_weighted_situ``;
* non-local and masked pairs carry the sentinel id ``n_local``, which the
  align (torchada passes ``num_experts + 1`` to sgl) treats as its reserved
  padding id and drops from the compute blocks -- the grouped kernels touch
  local pairs only, exactly the reference's "only local experts contribute"
  semantics; the final ``out`` is zero-initialized, so the never-computed
  rows are exact zeros like the reference's never-scattered rows (the
  ``expert_ids -> -1`` remap keeps the kernel's ``filter_expert``
  zero-write path correct even if a future align ever emitted sentinel
  blocks);
* gradients use the same grouped kernels (d_act and d_x GEMMs read
  pair-major A with top_k=1) plus per-local-expert bf16 ``mm`` weight
  gradients grouped with ONE ``bincount().tolist()`` host sync -- the loop
  path already pays one ``tokens_per_expert.tolist()`` sync per call.

Anything outside the audited profile (non-MUSA device, non-bf16 dtypes,
expert bias, non-partial SiTU activation, ``post_expert_output``, exotic
shapes/strides) is declined with a once-per-reason warning and falls back
to the original loop; numerics never silently change.
"""

from __future__ import annotations

import functools
import logging
from typing import Any

from ..._engine import AttrPatch
from ...backends import automodel_support as _support

logger = logging.getLogger(__name__)

MODULE = "nemo_automodel.components.moe.experts"

MOE_ID = "automodel.kimi-k3.moe-fused.triton"
APPLIED_MARKER = "_tma_moe_fused"

_WARNED: set[str] = set()

_UPSTREAM = (
    "https://github.com/NVIDIA/NeMo-AutoModel "
    "nemo_automodel.components.moe.experts (2309accf) + torchada "
    "triton.kernels.moe / triton.runtime.fused_moe"
)


def replace_forward_loop(original: Any) -> Any:
    """Dispatch GroupedExperts._forward_loop to torchada fused MoE kernels."""
    if not _support.require_target(original, MODULE + ":GroupedExperts._forward_loop"):
        return None

    import torch
    import triton.language as tl
    from torchada.triton.kernels.moe.kernel import invoke_fused_moe_kernel
    from torchada.triton.runtime.fused_moe.config import (
        get_config_dtype_str,
        try_get_optimal_moe_config,
    )
    from torchada.triton.runtime.fused_moe.fused_moe import moe_align_block_size

    compute_type = tl.bfloat16
    situ_chunk_rows = 16384

    def _gemm(
        a,
        b,
        c,
        weights,
        topk_ids,
        top_k,
        sorted_token_ids,
        expert_ids,
        num_post_pad,
        config,
    ):
        invoke_fused_moe_kernel(
            a,
            b,
            None,
            c,
            None,
            None,
            None,
            weights,
            topk_ids,
            sorted_token_ids,
            expert_ids,
            num_post_pad,
            False,
            top_k,
            config,
            compute_type=compute_type,
            use_fp8_w8a8=False,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
            block_shape=None,
            filter_expert=True,
        )

    def _reason(
        self, x, weights, indices, token_mask, w1, w2, b1, b2, n_local, start, end, post
    ):
        if not self.config.apply_router_weight_after_down:
            return "implements apply_router_weight_after_down=True only"
        if not self.is_gated:
            return "implements gated experts only"
        if x.device.type != "musa":
            return f"not a MUSA device ({x.device})"
        if (
            x.dim() != 2
            or weights.dim() != 2
            or indices.dim() != 2
            or token_mask.dim() != 1
        ):
            return "unexpected input ranks"
        if (
            x.dtype is not torch.bfloat16
            or w1.dtype is not torch.bfloat16
            or w2.dtype is not torch.bfloat16
        ):
            return f"needs bf16 activations and projections (got {x.dtype}/{w1.dtype}/{w2.dtype})"
        if weights.dtype is not torch.float32:
            return f"needs fp32 routing weights (got {weights.dtype})"
        if indices.dtype is not torch.int64:
            return f"needs int64 expert indices (got {indices.dtype})"
        if token_mask.dtype is not torch.bool:
            return f"needs a bool token mask (got {token_mask.dtype})"
        if b1 is not None or b2 is not None:
            return "implements bias-free experts only"
        if post is not None:
            return "implements post_expert_output=None only"
        if n_local <= 0 or end - start != n_local:
            return (
                f"bad local expert window [{start}, {end}) for {n_local} local experts"
            )
        n_tokens, top_k = weights.shape
        if indices.shape != weights.shape or tuple(token_mask.shape) != (n_tokens,):
            return (
                "weights/indices/mask shapes disagree "
                f"({tuple(weights.shape)}/{tuple(indices.shape)}/{tuple(token_mask.shape)})"
            )
        if w1.shape[0] != n_local or w2.shape[0] != n_local:
            return f"projections hold {w1.shape[0]}/{w2.shape[0]} experts, expected {n_local}"
        if (
            x.shape[1] != w1.shape[1]
            or x.shape[1] != w2.shape[2]
            or w1.shape[2] != 2 * w2.shape[1]
        ):
            return f"shape mismatch: x {tuple(x.shape)}, gate_and_up {tuple(w1.shape)}, down {tuple(w2.shape)}"
        if not (
            weights.is_contiguous()
            and indices.is_contiguous()
            and token_mask.is_contiguous()
            and w1.is_contiguous()
            and w2.is_contiguous()
        ):
            return "needs contiguous routing tensors and expert projections"
        keywords = getattr(self.expert_activation_grouped, "keywords", None)
        if not isinstance(keywords, dict) or "beta" not in keywords:
            return "expert_activation_grouped is not the SiTU partial"
        beta, linear_beta = keywords.get("beta"), keywords.get("linear_beta")
        if isinstance(beta, bool) or not isinstance(beta, (int, float)):
            return f"needs a numeric SiTU beta (got {beta!r})"
        if linear_beta is not None and (
            isinstance(linear_beta, bool) or not isinstance(linear_beta, (int, float))
        ):
            return f"needs numeric-or-None SiTU linear_beta (got {linear_beta!r})"
        return None

    class _FusedExperts(torch.autograd.Function):
        """Fused expert GEMMs with SiTU activation, per-pair bf16 outputs.

        cache1 = x @ W1[e] (per pair), SiTU(cache1) -> cache2, out[p] =
        cache2[p] @ W2[e_p].  ``nonzero()`` already synchronizes, so the
        local-pair count is host-side for free; it bounds the SiTU chunks
        below and the weight-grad grouping in backward without another sync.
        An empty local dispatch returns zero outputs and zero weight grads
        in backward: the reference keeps a dummy compute so unused params
        stay in the graph, and zero grads give the same optimizer-visible
        result without launching grouped kernels on a zero-block grid.  One
        config drives all four GEMMs: BLOCK_SIZE_M must match the alignment
        (GEMM2 and backward reuse sorted_token_ids), N/K tile sizes only
        trade occupancy.  The align drops the sentinel id (its reserved
        padding id) from the blocks, so computed blocks cover exactly the
        local pairs; the ``expert_ids -> -1`` remap only keeps the kernel's
        filter_expert zero-write path correct if a future align ever
        emitted sentinel blocks.  The kernels write and read C/A at
        local-pair rows only, so every full-pair intermediate may stay
        uninitialized -- except ``out``: its never-computed rows ARE the
        result and must start zero, like the reference's never-scattered
        rows.  ``weights`` passed to _gemm only satisfies invoke's
        contiguous-stride assert; the kernels never dereference it with
        mul_routed_weight=False (the fp32 routing multiply happens in the
        caller's epilogue), so its gradient flows only through that
        epilogue.
        """

        @staticmethod
        def forward(ctx, x, w1, w2, weights, topk_ids, beta, linear_beta):
            n_tokens, top_k = topk_ids.shape
            hidden = x.shape[1]
            inter = w2.shape[1]
            n_local = w1.shape[0]
            n_pairs = n_tokens * top_k
            dtype, device = x.dtype, x.device

            local_pairs = (
                (topk_ids != n_local).view(-1).nonzero(as_tuple=False).squeeze(1)
            )
            lid_loc = topk_ids.view(-1).index_select(0, local_pairs)
            n_loc = local_pairs.numel()

            if n_loc == 0:
                out = torch.zeros((n_tokens, top_k, hidden), dtype=dtype, device=device)
                ctx.save_for_backward(x, w1, w2)
                ctx.empty_dispatch = True
                ctx.dims = (n_tokens, top_k, hidden, inter)
                return out
            ctx.empty_dispatch = False

            config, _down = try_get_optimal_moe_config(
                (n_local, 2 * inter, hidden),
                (n_local, hidden, inter),
                top_k,
                get_config_dtype_str(dtype=dtype),
                n_tokens,
                block_shape=None,
                per_channel_quant=False,
                return_down_config=True,
            )
            sorted_token_ids, expert_ids, num_post_pad = moe_align_block_size(
                topk_ids, config["BLOCK_SIZE_M"], n_local
            )
            expert_ids = torch.where(expert_ids >= n_local, -1, expert_ids)

            gate_up = torch.empty((n_pairs, 2 * inter), dtype=dtype, device=device)
            _gemm(
                x,
                w1.transpose(1, 2),
                gate_up,
                weights,
                topk_ids,
                top_k,
                sorted_token_ids,
                expert_ids,
                num_post_pad,
                config,
            )

            gate_up_loc = gate_up.index_select(0, local_pairs)
            act_loc = torch.empty((n_loc, inter), dtype=dtype, device=device)
            for s in range(0, n_loc, situ_chunk_rows):
                e = min(s + situ_chunk_rows, n_loc)
                chunk = gate_up_loc[s:e]
                g = chunk[:, :inter].float()
                u0 = chunk[:, inter:].float()
                tg = torch.tanh(g / beta)
                a = beta * tg * torch.sigmoid(g)
                u = (
                    u0
                    if linear_beta is None
                    else linear_beta * torch.tanh(u0 / linear_beta)
                )
                act_loc[s:e] = a * u
            activated = torch.empty((n_pairs, inter), dtype=dtype, device=device)
            activated.index_copy_(0, local_pairs, act_loc)

            out = torch.zeros((n_tokens, top_k, hidden), dtype=dtype, device=device)
            _gemm(
                activated,
                w2.transpose(1, 2),
                out,
                weights,
                topk_ids,
                1,
                sorted_token_ids,
                expert_ids,
                num_post_pad,
                config,
            )

            ctx.save_for_backward(
                x,
                w1,
                w2,
                weights,
                topk_ids,
                local_pairs,
                lid_loc,
                sorted_token_ids,
                expert_ids,
                num_post_pad,
                gate_up_loc,
                act_loc,
            )
            ctx.dims = (n_tokens, top_k, hidden, inter)
            ctx.config = config
            ctx.situ = (beta, linear_beta)
            return out

        @staticmethod
        def backward(ctx, grad_out):
            if ctx.empty_dispatch:
                x, w1, w2 = ctx.saved_tensors
                return (
                    torch.zeros_like(x),
                    torch.zeros_like(w1),
                    torch.zeros_like(w2),
                    None,
                    None,
                    None,
                    None,
                )
            (
                x,
                w1,
                w2,
                weights,
                topk_ids,
                local_pairs,
                lid_loc,
                sorted_token_ids,
                expert_ids,
                num_post_pad,
                gate_up_loc,
                act_loc,
            ) = ctx.saved_tensors
            beta, linear_beta = ctx.situ
            config = ctx.config
            n_tokens, top_k, hidden, inter = ctx.dims
            n_pairs = n_tokens * top_k

            d_out = grad_out.reshape(n_pairs, hidden)

            d_act = torch.empty((n_pairs, inter), dtype=x.dtype, device=x.device)
            _gemm(
                d_out,
                w2,
                d_act,
                weights,
                topk_ids,
                1,
                sorted_token_ids,
                expert_ids,
                num_post_pad,
                config,
            )

            go = d_act.index_select(0, local_pairs).float()
            g = gate_up_loc[:, :inter].float()
            u0 = gate_up_loc[:, inter:].float()
            tg = torch.tanh(g / beta)
            sg = torch.sigmoid(g)
            a = beta * tg * sg
            da_dg = (1.0 - tg * tg) * sg + beta * tg * sg * (1.0 - sg)
            if linear_beta is None:
                u = u0
                d_u = go * a
            else:
                tu = torch.tanh(u0 / linear_beta)
                u = linear_beta * tu
                d_u = go * a * (1.0 - tu * tu)
            d_gu_loc = torch.cat((go * u * da_dg, d_u), dim=1).to(x.dtype)

            d_gu = torch.empty((n_pairs, 2 * inter), dtype=x.dtype, device=x.device)
            d_gu.index_copy_(0, local_pairs, d_gu_loc)
            d_x_pairs = torch.empty((n_pairs, hidden), dtype=x.dtype, device=x.device)
            _gemm(
                d_gu,
                w1,
                d_x_pairs,
                weights,
                topk_ids,
                1,
                sorted_token_ids,
                expert_ids,
                num_post_pad,
                config,
            )
            d_x = torch.zeros((n_tokens, hidden), dtype=x.dtype, device=x.device)
            d_x.index_add_(
                0, local_pairs // top_k, d_x_pairs.index_select(0, local_pairs)
            )

            d_w1 = torch.zeros_like(w1)
            d_w2 = torch.zeros_like(w2)
            if local_pairs.numel() > 0:
                counts = torch.bincount(lid_loc, minlength=w1.shape[0]).tolist()
                order = torch.argsort(lid_loc, stable=True)
                rows = local_pairs.index_select(0, order)
                x_loc = x.index_select(0, rows // top_k)
                dgu_s = d_gu_loc.index_select(0, order)
                act_s = act_loc.index_select(0, order)
                dout_s = d_out.index_select(0, rows)
                lo = 0
                for e, cnt in enumerate(counts):
                    if cnt == 0:
                        continue
                    hi = lo + cnt
                    d_w1[e] = x_loc[lo:hi].T @ dgu_s[lo:hi]
                    d_w2[e] = act_s[lo:hi].T @ dout_s[lo:hi]
                    lo = hi

            return d_x, d_w1, d_w2, None, None, None, None

    def _fused(self, x, weights, indices, token_mask, w1, w2, n_local, start):
        beta = self.expert_activation_grouped.keywords["beta"]
        linear_beta = self.expert_activation_grouped.keywords.get("linear_beta")
        if not x.is_contiguous():
            x = x.contiguous()
        pair_valid = (
            (indices >= start) & (indices < start + n_local) & token_mask.unsqueeze(-1)
        )
        topk_ids = torch.where(pair_valid, indices - start, n_local).to(torch.int32)
        out = _FusedExperts.apply(
            x,
            w1,
            w2,
            weights,
            topk_ids,
            float(beta),
            None if linear_beta is None else float(linear_beta),
        )
        return out.float().mul_(weights.unsqueeze(-1))

    @functools.wraps(original)
    def _forward_loop(
        self,
        x,
        weights,
        indices,
        token_mask,
        gate_and_up_projs,
        down_projs,
        gate_up_proj_bias,
        down_proj_bias,
        n_local_experts,
        experts_start_idx,
        experts_end_idx,
        post_expert_output,
    ):
        args = (
            x,
            weights,
            indices,
            token_mask,
            gate_and_up_projs,
            down_projs,
            gate_up_proj_bias,
            down_proj_bias,
            n_local_experts,
            experts_start_idx,
            experts_end_idx,
            post_expert_output,
        )
        why = _reason(self, *args)
        if why is None:
            try:
                return _fused(
                    self,
                    x,
                    weights,
                    indices,
                    token_mask,
                    gate_and_up_projs,
                    down_projs,
                    n_local_experts,
                    experts_start_idx,
                )
            except ValueError as error:
                why = f"fused kernels refused the call ({error})"
        key = f"{MOE_ID}: {why}"
        if key not in _WARNED:
            _WARNED.add(key)
            logger.warning("%s: falling back to the reference loop: %s", MOE_ID, why)
        return original(self, *args)

    setattr(_forward_loop, APPLIED_MARKER, True)
    return _forward_loop


PATCHES = (
    AttrPatch(
        id=MOE_ID,
        target=MODULE + ":GroupedExperts._forward_loop",
        replace=replace_forward_loop,
        version_gates=_support.VERSION_GATES,
        rationale=(
            "The per-expert python loop (where/gather/GEMM/SiTU/scatter per "
            "local expert plus a tokens_per_expert host sync) is the largest "
            "module hotspot in the Kimi K3.1 training step; torchada's audited "
            "fused MoE Triton kernels run both projections as grouped GEMMs "
            "on MUSA."
        ),
        strategy=(
            "Replace GroupedExperts._forward_loop with grouped-GEMM1 -> SiTU "
            "-> grouped-GEMM2 behind a custom autograd Function: fp32 SiTU "
            "chain in bounded row chunks, non-local pairs carry the align's "
            "sentinel padding id and never reach the kernels (zero-init "
            "outputs give their exact zero rows), fp32 routing-weight "
            "multiply outside the Function (reference rounding and router "
            "gradient), grouped-kernel d_act/d_x with per-expert bf16 mm "
            "weight grads grouped by one bincount sync. Calls outside the "
            "audited profile fall back to the original loop with a logged "
            "reason."
        ),
        upstream=_UPSTREAM,
        remove_when=(
            "NeMo AutoModel ships a maintained fused MoE expert path for MUSA "
            "(or GroupedExperts leaves the audited loop contract)."
        ),
    ),
)
