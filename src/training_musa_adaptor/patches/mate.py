"""MATE attention contracts that are missing in the verified vendor release."""

from __future__ import annotations

import functools
from typing import Any

from .._engine import AttrPatch

# 2.7.1 and 2.9.0.post1 targets/callers audited; no torch_musa 2.8 line.
# <2.9.1 is an unaudited-release boundary, not a known incompatibility.
# Evidence: docs/archive/IMAGE_VERSION_GATE_AUDIT_2026-10-19.md.


def replace_sink_gradient(original: Any) -> Any:
    """Attach the missing sink derivative while retaining native Q/K/V backward."""
    import torch

    class SinkGradient(torch.autograd.Function):
        @staticmethod
        def forward(ctx, output, sink, lse):
            ctx.save_for_backward(output, sink, lse)
            return output

        @staticmethod
        def backward(ctx, grad_output):
            output, sink, lse = ctx.saved_tensors
            # Both dot-product and per-head sample reductions use contiguous
            # last axes (the vendor non-last-axis FP32 sum can lose positivity).
            dot = (grad_output.float() * output.float()).sum(dim=-1)
            if output.ndim == 4:
                probability = torch.exp(sink.float().view(1, -1, 1) - lse)
                terms = dot.transpose(1, 2) * probability
                terms = terms.permute(1, 0, 2).contiguous().flatten(1)
            else:
                probability = torch.exp(sink.float().view(-1, 1) - lse)
                terms = (dot.transpose(0, 1) * probability).contiguous()
            sink_grad = -terms.sum(dim=-1).to(sink.dtype)
            return grad_output.contiguous(), sink_grad, None

    @functools.wraps(original)
    def flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        max_seqlen_q=None,
        max_seqlen_k=None,
        seqused_q=None,
        seqused_k=None,
        page_table=None,
        softmax_scale=None,
        causal=False,
        qv=None,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        window_size=(-1, -1),
        learnable_sink=None,
        attention_chunk=0,
        softcap=0.0,
        scheduler_metadata=None,
        num_splits=0,
        pack_gqa=None,
        deterministic=False,
        sm_margin=0,
        return_softmax_lse=False,
        backend="auto",
        cp_world_size=1,
        cp_rank=0,
        cp_tot_seqused_k=None,
        out=None,
    ):
        options = dict(
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            page_table=page_table,
            softmax_scale=softmax_scale,
            causal=causal,
            qv=qv,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            window_size=window_size,
            learnable_sink=learnable_sink,
            attention_chunk=attention_chunk,
            softcap=softcap,
            scheduler_metadata=scheduler_metadata,
            num_splits=num_splits,
            pack_gqa=pack_gqa,
            deterministic=deterministic,
            sm_margin=sm_margin,
            return_softmax_lse=return_softmax_lse,
            backend=backend,
            cp_world_size=cp_world_size,
            cp_rank=cp_rank,
            cp_tot_seqused_k=cp_tot_seqused_k,
            out=out,
        )
        sink = learnable_sink
        if not (
            torch.is_grad_enabled()
            and all(
                type(t) in (torch.Tensor, torch.nn.Parameter) for t in (q, k, v, sink)
            )
            and q.device.type == "musa"
            and all(
                t.device == q.device and t.dtype == torch.bfloat16
                for t in (q, k, v, sink)
            )
            and q.ndim in (3, 4)
            and q.ndim == k.ndim == v.ndim
            and sink.ndim == 1
            and sink.numel() == q.shape[-2]
            and sink.requires_grad
            and return_softmax_lse is False
            and out is None
            and cp_world_size == 1
            and cp_rank == 0
            and cp_tot_seqused_k is None
            and page_table is None
            and qv is None
            and q_descale is None
            and k_descale is None
            and v_descale is None
            and seqused_q is None
            and seqused_k is None
            and attention_chunk in (None, 0)
            and softcap == 0.0
            and backend in ("auto", "mutlass")
        ):
            return original(q, k, v, **options)
        options["return_softmax_lse"] = True
        output, lse = original(q, k, v, **options)
        if not any(t.requires_grad for t in (q, k, v)):
            # MATE only saves backward context if a Q/K/V tensor needs grad.
            # Its sink-only grad_fn has no saved tensors and cannot be invoked.
            output = output.detach()
        return SinkGradient.apply(output, sink, lse.detach())

    return flash_attn_varlen_func


PATCHES = (
    AttrPatch(
        id="mate.attention.learnable-sink-gradient",
        target="mate.mha_interface:flash_attn_varlen_func",
        replace=replace_sink_gradient,
        version_gates=(
            "mate >=0.2.3,<0.3",
            "torch >=2.7.1,<2.9.1,!=2.8.*",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="MATE accepts a learnable sink in forward but its autograd backward returns None for that argument; sink-only training also lacks saved Q/K/V context. The installed 0.2.3 build reproduces both: FlashAttnVarlenFunc.backward returns only dq/dk/dv and saves tensors only when Q/K/V require grad.",
        strategy="For single-rank BF16 MUSA dense/packed attention with a trainable per-head sink and the default tensor-only return, request native LSE and attach ds=-sum(dO*O)*exp(s-LSE), using FP32 last-axis reductions. Keep the native forward and Q/K/V backward, avoid its empty-context path for sink-only training, and preserve other calls and errors without retry.",
        upstream="MATE v0.2.3/v0.2.5/v0.2.6 public flash_attn_varlen_func and FlashAttnVarlenFunc forward/backward audited; the 0.2.3 install keeps learnable_sink/return_softmax_lse in the signature and the dq/dk/dv-only backward, so the same repair applies from 0.2.3 on (wheel 0.2.6 = 74025081d24b240515ed3fa2d3dc06bcd6055afb was the device-verified build). See MATE_SINK_GRADIENT_2026-10-10.md.",
        remove_when="Remove when native MATE returns correct sink gradients for dense/packed and sink-only training; verify independent CPU double values and all Q/K/V/sink gradients with this patch disabled.",
    ),
)
