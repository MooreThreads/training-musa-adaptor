"""Zero-copy MATE 16-bit MoE grouped GEMM for the Qwen3-30B-A3B example.

Preserves Megatron ``weight0..weight{E-1}`` parameter names, DDP bucket order,
and bidirectional ``dp_reshardable`` distributed checkpoint compatibility by
viewing contiguous DDP weight slices as 3D tensors via ``torch.as_strided`` and
folding DDP reverse-expert order into ``MoEAlltoAllTokenDispatcher``'s existing
``sort_chunks_by_idxs``.
"""

from __future__ import annotations

import contextvars
import os
import sys
import weakref
from dataclasses import dataclass
from typing import Any

import torch

_MATE_ALIGN = 8
_MATE_PTR_ALIGN = 16


@dataclass(frozen=True)
class _MateMlpCtx:
    counts_key: tuple[int, ...] | None
    counts_dev: torch.Tensor
    pre_reversed: bool
    probed: dict[int, tuple[list[torch.nn.Parameter], int]]
    splits_carrier: Any = None


class _DeviceSplitsCarrier:
    """Carry GPU-resident expert splits past TEGroupedMLP without host .tolist()."""

    __slots__ = ("_tensor", "_cached")

    def __init__(self, tensor: torch.Tensor) -> None:
        self._tensor = tensor
        self._cached: list[int] | None = None

    def _materialize(self) -> list[int]:
        if self._cached is None:
            self._cached = [int(v) for v in self._tensor.tolist()]
        return self._cached

    def __len__(self) -> int:
        return int(self._tensor.numel())

    def __iter__(self):
        return iter(self._materialize())

    def __getitem__(self, index: Any) -> Any:
        return self._materialize()[index]


_MATE_MLP_CTX: contextvars.ContextVar[_MateMlpCtx | None] = contextvars.ContextVar(
    "qwen3_30b_a3b_mate_mlp_ctx", default=None
)
_MP31_CAP_CACHE: dict[int | None, bool] = {}


def _is_mp31_device(device: torch.device) -> bool:
    if device.type != "musa":
        return False
    get_cap = getattr(getattr(torch, "musa", None), "get_device_capability", None)
    if get_cap is None:
        return False
    cached = _MP31_CAP_CACHE.get(device.index)
    if cached is None:
        cached = tuple(get_cap(device)) == (3, 1)
        if device.index is not None:
            _MP31_CAP_CACHE[device.index] = cached
    return cached


def _is_capturing(device: torch.device) -> bool:
    backend = getattr(torch, device.type, None) if device.type in ("musa", "cuda") else None
    check = getattr(backend, "is_current_stream_capturing", None)
    return bool(check()) if check is not None else False


def _same_storage_order(
    tensors: list[Any], dtype: torch.dtype, device: torch.device, ptr_align: int = 1
) -> int:
    """Return +1 (forward-contiguous), -1 (DDP reverse-contiguous), or 0."""
    n = len(tensors)
    if n == 0:
        return 0
    first = tensors[0]
    if (
        not isinstance(first, torch.Tensor)
        or first.device != device
        or first.dtype != dtype
        or first.ndim != 2
        or not first.is_contiguous()
    ):
        return 0
    shape = first.shape
    if n == 1:
        return 0 if (ptr_align > 1 and first.numel() > 0 and first.data_ptr() % ptr_align) else 1
    nbytes = first.numel() * first.element_size()
    if nbytes == 0:
        return 0
    storage_ptr = first.untyped_storage().data_ptr()
    prev_ptr = first.data_ptr()
    step: int | None = None
    for t in tensors[1:]:
        if (
            not isinstance(t, torch.Tensor)
            or t.device != device
            or t.dtype != dtype
            or t.shape != shape
            or not t.is_contiguous()
            or t.untyped_storage().data_ptr() != storage_ptr
        ):
            return 0
        cur_ptr = t.data_ptr()
        diff = cur_ptr - prev_ptr
        if step is None:
            if diff not in (nbytes, -nbytes):
                return 0
            step = diff
        elif diff != step:
            return 0
        prev_ptr = cur_ptr
    order = 1 if step == nbytes else -1
    base = tensors[0] if order == 1 else tensors[-1]
    if ptr_align > 1 and base.data_ptr() % ptr_align != 0:
        return 0
    return order


def _view_3d(tensors: list[Any], order: int) -> torch.Tensor:
    base = tensors[0] if order == 1 else tensors[-1]
    out_dim, in_dim = base.shape
    return torch.as_strided(
        base,
        (len(tensors), out_dim, in_dim),
        (out_dim * in_dim, in_dim, 1),
        storage_offset=base.storage_offset(),
    )


def _aligned_contig(t: torch.Tensor) -> torch.Tensor:
    out = t if t.is_contiguous() else t.contiguous()
    return out.clone() if out.numel() > 0 and out.data_ptr() % _MATE_PTR_ALIGN != 0 else out


def _dummy_wgrad(param: torch.nn.Parameter) -> torch.Tensor:
    zero = bool(getattr(param, "zero_out_wgrad", False))
    base_mod = sys.modules.get("transformer_engine.pytorch.module.base")
    get_dummy = getattr(base_mod, "get_dummy_wgrad", None)
    if callable(get_dummy) and param.device.type in ("musa", "cuda"):
        return get_dummy(list(param.shape), param.dtype, zero=zero)
    fn = torch.zeros if zero else torch.empty
    return fn(param.shape, dtype=param.dtype, device=param.device)


def _try_contiguous_main_grad(
    params: list[Any], order: int, device: torch.device
) -> tuple[torch.Tensor, bool] | None:
    mgs, overwrites = [], []
    for p in params:
        if (
            p is None
            or getattr(p, "__fsdp_param__", False)
            or not (hasattr(p, "main_grad") and hasattr(p, "grad_added_to_main_grad"))
        ):
            return None
        mg = p.main_grad
        if mg is None or mg.shape != p.shape:
            return None
        mgs.append(mg)
        overwrites.append(bool(getattr(p, "overwrite_main_grad", False)))
    if any(f != overwrites[0] for f in overwrites[1:]):
        return None
    mg_order = _same_storage_order(mgs, torch.float32, device)
    if len(mgs) == 1:
        return (_view_3d(mgs, 1), overwrites[0]) if mg_order != 0 else None
    return (_view_3d(mgs, order), overwrites[0]) if mg_order == order else None


class _ReverseExpertSegments(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, tensor: torch.Tensor, counts: tuple[int, ...]) -> torch.Tensor:
        ctx.counts_rev = counts[::-1]
        if tensor.shape[0] == 0 or len(counts) <= 1:
            return tensor
        return torch.cat(torch.split(tensor, counts, dim=0)[::-1], dim=0)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None]:
        if grad_out.shape[0] == 0 or len(ctx.counts_rev) <= 1:
            return grad_out, None
        return torch.cat(torch.split(grad_out, ctx.counts_rev, dim=0)[::-1], dim=0), None


def _te_fp8_or_offload_active() -> bool:
    for mod_name in ("transformer_engine.pytorch.quantization", "transformer_engine.pytorch.fp8"):
        mgr = getattr(sys.modules.get(mod_name), "FP8GlobalStateManager", None)
        if mgr is not None and (
            (callable(fn := getattr(mgr, "is_fp8_enabled", None)) and fn())
            or (callable(fn := getattr(mgr, "is_fp8_calibration", None)) and fn())
        ):
            return True
    offload = sys.modules.get("transformer_engine.pytorch.cpu_offload")
    fn = getattr(offload, "is_cpu_offload_enabled", None)
    return bool(fn()) if callable(fn) else False


def _probe_te_grouped_linear(
    linear: Any, x: Any
) -> tuple[list[torch.nn.Parameter], int] | None:
    if (
        type(x) is not torch.Tensor
        or not _is_mp31_device(x.device)
        or x.dtype not in (torch.bfloat16, torch.float16)
        or x.ndim != 2
        or torch.are_deterministic_algorithms_enabled()
        or (
            torch.is_autocast_enabled(x.device.type)
            and torch.get_autocast_dtype(x.device.type) != x.dtype
        )
    ):
        return None
    if (
        getattr(getattr(linear, "config", None), "deterministic_mode", False)
        or getattr(linear, "use_bias", False)
        or getattr(linear, "te_return_bias", False)
        or getattr(linear, "fp8", False)
        or getattr(linear, "fp8_calibration", False)
        or getattr(linear, "te_quant_params", None) is not None
        or getattr(linear, "single_grouped_weight", False)
        or getattr(linear, "use_grouped_tensor", False)
        or getattr(linear, "delay_wgrad_compute", False)
        or getattr(linear, "sequence_parallel", False)
        or _te_fp8_or_offload_active()
    ):
        return None
    is_dbg = getattr(linear, "is_debug_iter", None)
    if callable(is_dbg) and is_dbg():
        return None
    num_gemms = getattr(linear, "num_gemms", 0)
    in_f, out_f = getattr(linear, "in_features", 0), getattr(linear, "out_features", 0)
    if (
        num_gemms <= 0
        or in_f <= 0
        or out_f <= 0
        or x.shape[1] != in_f
        or in_f % _MATE_ALIGN != 0
        or out_f % _MATE_ALIGN != 0
    ):
        return None
    weights: list[torch.nn.Parameter] = []
    for i in range(num_gemms):
        w = getattr(linear, f"weight{i}", None)
        if type(w) is not torch.nn.Parameter or getattr(w, "__fsdp_param__", False):
            return None
        weights.append(w)
    if any(w.requires_grad != weights[0].requires_grad for w in weights[1:]):
        return None
    if weights[0].shape != (out_f, in_f):
        return None
    order = _same_storage_order(weights, x.dtype, x.device, ptr_align=_MATE_PTR_ALIGN)
    return (weights, order) if order != 0 else None


def install_mate_grouped_gemm() -> None:
    """Enable zero-copy MATE 16-bit grouped GEMM on Megatron TEGroupedLinear/MoELayer."""
    from mate.gemm import ragged_k_moe_gemm_16bit, ragged_m_moe_gemm_16bit
    from megatron.core.extensions.transformer_engine import TEGroupedLinear
    from megatron.core.transformer.moe import moe_layer as moe_layer_mod
    from megatron.core.transformer.moe.experts import TEGroupedMLP

    MoELayer = moe_layer_mod.MoELayer
    apply_module = getattr(moe_layer_mod, "apply_module", lambda module: module)

    def _ragged_m(x: torch.Tensor, w_3d: torch.Tensor, counts: torch.Tensor, trans: bool):
        xc = _aligned_contig(x)
        out_dim = w_3d.shape[2] if trans else w_3d.shape[1]
        y = torch.empty((xc.shape[0], out_dim), device=xc.device, dtype=xc.dtype)
        ragged_m_moe_gemm_16bit(
            xc,
            w_3d,
            counts,
            y,
            gemm_mode="per_expert",
            major_b_mode="N" if trans else "K",
            backend="mubin",
        )
        return y

    class _MateGroupedGemm(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            x: torch.Tensor,
            counts_dev: torch.Tensor,
            order: int,
            fuse_wgrad: bool,
            *weights: torch.nn.Parameter,
        ) -> torch.Tensor:
            ctx.save_for_backward(x, counts_dev, *weights)
            ctx.order = order
            ctx.fuse_wgrad = fuse_wgrad
            ctx.wrefs = [weakref.ref(w) for w in weights]
            if x.shape[0] == 0:
                return x.new_empty((0, weights[0].shape[0]))
            return _ragged_m(x, _view_3d(list(weights), order), counts_dev, trans=False)

        @staticmethod
        def backward(ctx: Any, dy: torch.Tensor) -> tuple[Any, ...]:
            x, counts_dev, *weights = ctx.saved_tensors
            order, fuse_wgrad = ctx.order, ctx.fuse_wgrad
            params = [ref() for ref in ctx.wrefs]
            n_exp = len(weights)
            needs_dx, needs_dw = ctx.needs_input_grad[0], any(ctx.needs_input_grad[4:])
            if x.shape[0] == 0:
                dx = torch.zeros_like(x) if needs_dx else None
                if not needs_dw:
                    return (dx, None, None, None, *([None] * n_exp))
                mg_res = _try_contiguous_main_grad(params, order, x.device) if fuse_wgrad else None
                if mg_res is not None:
                    mg_3d, overwrite = mg_res
                    if overwrite:
                        mg_3d.zero_()
                    for p in params:
                        p.grad_added_to_main_grad = True
                    return (dx, None, None, None, *[_dummy_wgrad(p) for p in params])
                return (dx, None, None, None, *[torch.zeros_like(w) for w in weights])

            w_3d = _view_3d(weights, order)
            dx = _ragged_m(dy, w_3d, counts_dev, trans=True) if needs_dx else None
            if not needs_dw:
                return (dx, None, None, None, *([None] * n_exp))
            dyc, xc = _aligned_contig(dy), _aligned_contig(x)
            mg_res = _try_contiguous_main_grad(params, order, x.device) if fuse_wgrad else None
            if mg_res is not None:
                mg_3d, overwrite = mg_res
                if overwrite:
                    mg_3d.zero_()
                ragged_k_moe_gemm_16bit(dyc, xc, counts_dev, mg_3d)
                for p in params:
                    p.grad_added_to_main_grad = True
                dws = [_dummy_wgrad(p) for p in params]
            else:
                dw_3d = torch.zeros(w_3d.shape, device=xc.device, dtype=torch.float32)
                ragged_k_moe_gemm_16bit(dyc, xc, counts_dev, dw_3d)
                dws = [
                    dw_3d[i if order == 1 else n_exp - 1 - i].to(weights[i].dtype)
                    for i in range(n_exp)
                ]
            return (dx, None, None, None, *dws)

    orig_lin_fwd = TEGroupedLinear.forward
    orig_mlp_fwd = TEGroupedMLP.forward
    orig_routed = MoELayer.routed_experts_compute

    def _delegate_upstream(linear: Any, x: Any, m_splits: Any, ctx: _MateMlpCtx | None):
        if ctx is None or not ctx.pre_reversed:
            return orig_lin_fwd(linear, x, m_splits)
        counts_rev = (
            ctx.counts_key
            if ctx.counts_key is not None
            else tuple(
                int(v)
                for v in (m_splits.tolist() if isinstance(m_splits, torch.Tensor) else m_splits)
            )
        )
        counts_fwd = counts_rev[::-1]
        if (
            isinstance(x, torch.Tensor)
            and x.ndim >= 1
            and len(counts_rev) > 1
            and all(v >= 0 for v in counts_rev)
            and sum(counts_rev) == x.shape[0]
        ):
            x_fwd = _ReverseExpertSegments.apply(x, counts_rev)
            out_fwd, out_bias = orig_lin_fwd(linear, x_fwd, list(counts_fwd))
            return _ReverseExpertSegments.apply(out_fwd, counts_fwd), out_bias
        return orig_lin_fwd(linear, x, list(counts_fwd))

    def _resolve_splits(
        m_splits: Any, n_exp: int, device: torch.device, ctx: _MateMlpCtx | None
    ) -> tuple[tuple[int, ...] | None, torch.Tensor]:
        if ctx is not None:
            if ctx.splits_carrier is not None and m_splits is ctx.splits_carrier:
                return None, ctx.counts_dev
            if ctx.counts_key is None and isinstance(m_splits, torch.Tensor):
                if m_splits.ndim != 1 or m_splits.shape[0] != n_exp:
                    raise ValueError(
                        f"Shape of splits tensor ({tuple(m_splits.size())}) != ({n_exp},)."
                    )
                return None, ctx.counts_dev
            if ctx.counts_key is not None:
                vals = tuple(
                    int(v)
                    for v in (m_splits.tolist() if isinstance(m_splits, torch.Tensor) else m_splits)
                )
                if vals == ctx.counts_key:
                    return vals, ctx.counts_dev
        if isinstance(m_splits, torch.Tensor):
            if m_splits.ndim != 1 or m_splits.shape[0] != n_exp:
                raise ValueError(
                    f"Shape of splits tensor ({tuple(m_splits.size())}) != ({n_exp},)."
                )
            if m_splits.device == device:
                return None, m_splits.to(dtype=torch.int32).contiguous()
            vals = tuple(int(v) for v in m_splits.tolist())
        else:
            vals = tuple(int(v) for v in m_splits)
            if len(vals) != n_exp:
                raise ValueError(f"Length of splits ({len(vals)}) != ({n_exp}).")
        return vals, torch.tensor(vals, dtype=torch.int32, device=device)

    def _mate_lin_fwd(self, x, m_splits):
        ctx = _MATE_MLP_CTX.get()
        probed = ctx.probed.get(id(self)) if ctx is not None else None
        if probed is not None:
            w0 = probed[0][0]
            if (
                type(x) is not torch.Tensor
                or x.device != w0.device
                or x.dtype != w0.dtype
                or x.ndim != 2
                or x.shape[1] != w0.shape[1]
                or (
                    torch.is_autocast_enabled(x.device.type)
                    and torch.get_autocast_dtype(x.device.type) != x.dtype
                )
            ):
                probed = None
        else:
            probed = _probe_te_grouped_linear(self, x)
        if probed is None:
            return _delegate_upstream(self, x, m_splits, ctx)

        weights, order = probed
        pre_rev = ctx is not None and ctx.pre_reversed
        if _is_capturing(x.device):
            if order == -1 and not pre_rev:
                return _delegate_upstream(self, x, m_splits, ctx)
            if not (
                (ctx is not None and m_splits is ctx.splits_carrier)
                or (isinstance(m_splits, torch.Tensor) and m_splits.device == x.device)
            ):
                return _delegate_upstream(self, x, m_splits, ctx)

        counts_tuple, counts_dev = _resolve_splits(m_splits, len(weights), x.device, ctx)
        fuse_wgrad = bool(getattr(self, "fuse_wgrad_accumulation", False))
        if order == -1 and not pre_rev:
            if counts_tuple is None:
                counts_tuple = tuple(int(v) for v in counts_dev.tolist())
            if any(v < 0 for v in counts_tuple) or sum(counts_tuple) != x.shape[0]:
                return _delegate_upstream(self, x, m_splits, ctx)
            x_rev = _ReverseExpertSegments.apply(x, counts_tuple)
            out_rev = _MateGroupedGemm.apply(
                x_rev, torch.flip(counts_dev, (0,)).contiguous(), order, fuse_wgrad, *weights
            )
            out = _ReverseExpertSegments.apply(out_rev, counts_tuple[::-1])
        else:
            if counts_tuple is not None and (
                any(v < 0 for v in counts_tuple) or sum(counts_tuple) != x.shape[0]
            ):
                return _delegate_upstream(self, x, m_splits, ctx)
            out = _MateGroupedGemm.apply(x, counts_dev, order, fuse_wgrad, *weights)
        self.is_first_microbatch = False
        return out, None

    def _mate_mlp_fwd(
        self,
        permuted_local_hidden_states,
        tokens_per_expert,
        permuted_probs,
        output_buffer=None,
        grad_input_buffer=None,
    ):
        def _orig():
            return orig_mlp_fwd(
                self,
                permuted_local_hidden_states,
                tokens_per_expert,
                permuted_probs,
                output_buffer,
                grad_input_buffer,
            )

        existing = _MATE_MLP_CTX.get()
        if existing is not None and existing.pre_reversed:
            return _orig()
        fc1, fc2 = getattr(self, "linear_fc1", None), getattr(self, "linear_fc2", None)
        if (
            fc1 is None
            or fc2 is None
            or "forward" in getattr(fc1, "__dict__", {})
            or "forward" in getattr(fc2, "__dict__", {})
            or getattr(self, "_with_fused_impl", False)
            or getattr(self, "_use_grouped_tensor", False)
            or output_buffer is not None
            or grad_input_buffer is not None
        ):
            return _orig()
        p1 = _probe_te_grouped_linear(fc1, permuted_local_hidden_states)
        if p1 is None:
            return _orig()
        p2 = _probe_te_grouped_linear(
            fc2,
            permuted_local_hidden_states.new_empty(
                (0, getattr(fc2, "in_features", 0)), dtype=permuted_local_hidden_states.dtype
            ),
        )
        if p2 is None or len(p1[0]) != len(p2[0]) or p1[1] != p2[1]:
            return _orig()

        order, n_exp = p1[1], len(p1[0])
        device = permuted_local_hidden_states.device
        probed = {id(fc1): p1, id(fc2): p2}
        capturing = _is_capturing(device)
        if order == -1:
            if capturing:
                return _orig()
            if isinstance(tokens_per_expert, torch.Tensor):
                if tokens_per_expert.ndim != 1 or tokens_per_expert.shape[0] != n_exp:
                    return _orig()
                counts_t = tuple(int(v) for v in tokens_per_expert.tolist())
            else:
                counts_t = tuple(int(v) for v in tokens_per_expert)
            if (
                len(counts_t) != n_exp
                or any(v < 0 for v in counts_t)
                or sum(counts_t) != permuted_local_hidden_states.shape[0]
            ):
                return _orig()
            counts_rev = counts_t[::-1]
            h_rev = _ReverseExpertSegments.apply(permuted_local_hidden_states, counts_t)
            p_rev = (
                _ReverseExpertSegments.apply(permuted_probs, counts_t)
                if isinstance(permuted_probs, torch.Tensor)
                else permuted_probs
            )
            tok = _MATE_MLP_CTX.set(
                _MateMlpCtx(
                    counts_rev,
                    torch.tensor(counts_rev, dtype=torch.int32, device=device),
                    True,
                    probed,
                )
            )
            try:
                out_rev, out_bias = orig_mlp_fwd(
                    self, h_rev, list(counts_rev), p_rev, output_buffer, grad_input_buffer
                )
            finally:
                _MATE_MLP_CTX.reset(tok)
            return _ReverseExpertSegments.apply(out_rev, counts_rev), out_bias

        if isinstance(tokens_per_expert, torch.Tensor) and tokens_per_expert.device == device:
            if tokens_per_expert.ndim != 1 or tokens_per_expert.shape[0] != n_exp:
                return _orig()
            carrier = _DeviceSplitsCarrier(tokens_per_expert)
            ctx_obj = _MateMlpCtx(
                None, tokens_per_expert.to(dtype=torch.int32).contiguous(), False, probed, carrier
            )
            pass_counts: Any = carrier
        else:
            if capturing:
                return _orig()
            if isinstance(tokens_per_expert, torch.Tensor):
                if tokens_per_expert.ndim != 1 or tokens_per_expert.shape[0] != n_exp:
                    return _orig()
                counts_t = tuple(int(v) for v in tokens_per_expert.tolist())
            else:
                counts_t = tuple(int(v) for v in tokens_per_expert)
            if (
                len(counts_t) != n_exp
                or any(v < 0 for v in counts_t)
                or sum(counts_t) != permuted_local_hidden_states.shape[0]
            ):
                return _orig()
            ctx_obj = _MateMlpCtx(
                counts_t, torch.tensor(counts_t, dtype=torch.int32, device=device), False, probed
            )
            pass_counts = list(counts_t)
        tok = _MATE_MLP_CTX.set(ctx_obj)
        try:
            return orig_mlp_fwd(
                self,
                permuted_local_hidden_states,
                pass_counts,
                permuted_probs,
                output_buffer,
                grad_input_buffer,
            )
        finally:
            _MATE_MLP_CTX.reset(tok)

    def _mate_routed_compute(self, hidden_states, probs):
        cfg = getattr(self, "config", None)
        experts = getattr(self, "experts", None)
        disp = getattr(self, "token_dispatcher", None)
        fc1, fc2 = getattr(experts, "linear_fc1", None), getattr(experts, "linear_fc2", None)
        orig_ngt = getattr(disp, "num_global_tokens_per_local_expert", None)
        sort_in = getattr(disp, "sort_input_by_local_experts", None)
        restore_out = getattr(disp, "restore_output_by_local_experts", None)
        if hasattr(self, "_inference_token_dispatcher"):
            inf_mode = getattr(
                sys.modules.get("megatron.core.inference.contexts"), "InferenceMode", None
            )
            if callable(fn := getattr(inf_mode, "is_active", None)) and fn():
                return orig_routed(self, hidden_states, probs)
        if (
            getattr(cfg, "overlap_dispatch_backward_with_experts_wgrad", False)
            or experts is None
            or disp is None
            or fc1 is None
            or fc2 is None
            or "forward" in getattr(experts, "__dict__", {})
            or "forward" in getattr(fc1, "__dict__", {})
            or "forward" in getattr(fc2, "__dict__", {})
            or getattr(experts, "_with_fused_impl", False)
            or getattr(experts, "_use_grouped_tensor", False)
            or getattr(disp, "drop_and_pad", False)
            or type(hidden_states) is not torch.Tensor
            or _is_capturing(hidden_states.device)
            or not isinstance(orig_ngt, torch.Tensor)
            or orig_ngt.ndim != 2
            or sort_in is None
            or restore_out is None
        ):
            return orig_routed(self, hidden_states, probs)

        get_zc = getattr(disp, "get_expert_zero_copy_buffers", None)
        if callable(get_zc) and any(buf is not None for buf in get_zc()):
            return orig_routed(self, hidden_states, probs)

        p1 = _probe_te_grouped_linear(
            fc1, hidden_states.new_empty((0, getattr(fc1, "in_features", 0)), dtype=hidden_states.dtype)
        )
        p2 = _probe_te_grouped_linear(
            fc2, hidden_states.new_empty((0, getattr(fc2, "in_features", 0)), dtype=hidden_states.dtype)
        )
        if p1 is None or p2 is None or p1[1] != -1 or p2[1] != -1 or len(p1[0]) != len(p2[0]):
            return orig_routed(self, hidden_states, probs)
        n_exp = len(p1[0])
        total = int(sort_in.numel())
        if (
            n_exp <= 1
            or int(getattr(disp, "num_local_experts", 0)) != n_exp
            or orig_ngt.shape[1] != n_exp
            or total == 0
            or total % n_exp != 0
            or int(restore_out.numel()) != total
        ):
            return orig_routed(self, hidden_states, probs)

        cached = getattr(disp, "_mate_rev_idx", None)
        if cached is not None and cached[0] is sort_in and cached[1] is restore_out and cached[2] == n_exp:
            sort_rev, restore_rev = cached[3], cached[4]
        else:
            n_peers = total // n_exp
            sort_rev = sort_in.reshape(n_exp, n_peers).flip(0).ravel().contiguous()
            restore_rev = restore_out.reshape(n_peers, n_exp).flip(1).ravel().contiguous()
            disp._mate_rev_idx = (sort_in, restore_out, n_exp, sort_rev, restore_rev)

        device = hidden_states.device
        probed = {id(fc1): p1, id(fc2): p2}
        try:
            disp.sort_input_by_local_experts = sort_rev
            dispatched, tpe, permuted_probs = disp.dispatch_postprocess(hidden_states, probs)
            disp.sort_input_by_local_experts = sort_in

            if isinstance(tpe, torch.Tensor) and tpe.device == device:
                if tpe.ndim != 1 or tpe.shape[0] != n_exp:
                    raise ValueError(
                        f"Shape of splits tensor ({tuple(tpe.size())}) != ({n_exp},)."
                    )
                counts_rev_dev = torch.flip(tpe, (0,)).to(dtype=torch.int32).contiguous()
                carrier = _DeviceSplitsCarrier(counts_rev_dev)
                ctx_obj = _MateMlpCtx(None, counts_rev_dev, True, probed, carrier)
                pass_counts: Any = carrier
            else:
                counts_rev = tuple(
                    int(v) for v in (tpe.tolist() if isinstance(tpe, torch.Tensor) else tpe)
                )[::-1]
                ctx_obj = _MateMlpCtx(
                    counts_rev,
                    torch.tensor(counts_rev, dtype=torch.int32, device=device),
                    True,
                    probed,
                )
                pass_counts = list(counts_rev)

            tok = _MATE_MLP_CTX.set(ctx_obj)
            try:
                expert_out, mlp_bias = apply_module(experts)(dispatched, pass_counts, permuted_probs)
            finally:
                _MATE_MLP_CTX.reset(tok)
            assert mlp_bias is None, f"mlp_bias is not supported for {type(disp)}"

            disp.restore_output_by_local_experts = restore_rev
            disp.num_global_tokens_per_local_expert = orig_ngt.flip(1).contiguous()
            return disp.combine_preprocess(expert_out), mlp_bias
        finally:
            disp.sort_input_by_local_experts = sort_in
            disp.restore_output_by_local_experts = restore_out
            disp.num_global_tokens_per_local_expert = orig_ngt

    TEGroupedLinear.forward = _mate_lin_fwd
    TEGroupedMLP.forward = _mate_mlp_fwd
    MoELayer.routed_experts_compute = _mate_routed_compute
    if int(os.environ.get("RANK", "0")) == 0:
        print(
            "[qwen3_30b_a3b] installed zero-copy MATE MoE grouped GEMM (dp_reshardable safe)",
            flush=True,
        )
