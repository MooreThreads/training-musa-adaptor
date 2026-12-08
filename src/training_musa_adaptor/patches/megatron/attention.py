"""Megatron attention patch: TEDotProductAttention capability dispatch.

Normalizes TE's causal-window encoding, covers mate mixed head-dim and
handles the packed-THD/empty-sequence cases.

The patch owns the *framework contract* (signature, masks, layouts, packed
THD slicing, return shape); implementation selection lives in
``ops/attention.py``.  The dispatch exists because MT-TE hard-codes
``use_flash_attention = True`` in
``transformer_engine/musa/pytorch/attention.py``: the flash kernel asserts
fp16/bf16, serves head dims 64..192 in the forward, traps on dropout,
drops cu_seqlens (padded THD -> NaN), and its backward is narrower than
its forward.  Measured on muDNN v3107 / MT-TE 2.0.0 / torch_musa 2.7.1
with Megatron core_v0.16.1.
"""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch
from ..._engine.compat import module_source_contains
from ..._engine.config import ATTENTION_PATCH_ID
from ...backends import musa_available as _musa_live
from ...ops import attention as _ops

__all__ = ["PATCHES"]

_TARGET = "megatron.core.extensions.transformer_engine:TEDotProductAttention.forward"
_PATCH_ID = ATTENTION_PATCH_ID

_ALLOWED_MASKS = {
    "no_mask",
    "causal",
    "padding",
    "padding_causal",
    "causal_bottom_right",
    "padding_causal_bottom_right",
    "arbitrary",
}

#: Candidates resolved once per process at first use (config is frozen by
#: then); hot path never re-reads config or environment.
_RESOLVED: dict[str, Any] = {}


def _mask_type_name(attn_mask_type) -> str:
    return (getattr(attn_mask_type, "name", None) or str(attn_mask_type)).replace(
        ",", "_"
    )


def _attn_mask_type_value(name):
    """Rebuild the caller's enum-like ``attn_mask_type`` for upstream calls."""
    try:
        from megatron.core.transformer.enums import AttnMaskType

        return getattr(AttnMaskType, name)
    except Exception:  # noqa: BLE001 - stub/test contexts lack the enum module
        from types import SimpleNamespace

        return SimpleNamespace(name=name)


def _frozen_selection():
    """Frozen policy for this call site (patch_options override the
    operator-generic attention section)."""
    selection = _ops.configured_attention_selection()
    if _RESOLVED.get("selection") != selection:
        candidates, pre_rejections = _ops.resolve_candidates(
            selection.policy, selection.implementations, selection.fallback
        )
        _RESOLVED["selection"] = selection
        _RESOLVED["candidates"] = candidates
        _RESOLVED["pre_rejections"] = pre_rejections
    return selection, _RESOLVED["candidates"], _RESOLVED["pre_rejections"]


# ---------------------------------------------------------------------------
# Call context (passed to ops implementations)
# ---------------------------------------------------------------------------


class _AttentionCall:
    __slots__ = (
        "module",
        "query",
        "key",
        "value",
        "attention_mask",
        "attn_mask_type",
        "attention_bias",
        "original",
        "meta",
    )

    def __init__(
        self,
        module,
        query,
        key,
        value,
        attention_mask,
        attn_mask_type,
        attention_bias,
        original,
        meta,
    ):
        self.module = module
        self.query = query
        self.key = key
        self.value = value
        self.attention_mask = attention_mask
        self.attn_mask_type = attn_mask_type
        self.attention_bias = attention_bias
        self.original = original
        self.meta = meta


def _effective_dropout(self) -> float:
    """Dropout the flash kernel would have to apply on this call."""
    training = bool(getattr(self, "training", False))
    return float(getattr(self, "attention_dropout", 0.0) or 0.0) if training else 0.0


def _may_require_backward(self, tensors) -> bool:
    """A training-mode module may be recomputed in backward (mcore
    checkpoint re-runs the forward under no_grad); grad-enabled calls with
    grad-requiring inputs count regardless of the flag."""
    import torch

    if bool(getattr(self, "training", False)):
        return True
    return torch.is_grad_enabled() and any(
        getattr(t, "requires_grad", False) for t in tensors
    )


def _eligible(
    self,
    query,
    key,
    value,
    packed,
    num_splits,
    mask_name,
    attention_mask,
    *,
    max_cp_size=1,
) -> bool:
    """Do not bypass upstream validation/parallel or quantization protocols."""
    import torch

    if any(type(t) is not torch.Tensor for t in (query, key, value)):
        return False
    if any(t.device != query.device for t in (key, value)):
        return False
    if any(
        t.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        for t in (query, key, value)
    ):
        return False
    config = getattr(self, "config", None)
    if any(
        getattr(config, name, False)
        for name in (
            "fp8_dot_product_attention",
            "fp8_multi_head_attention",
            "qk_clip",
            "log_max_attention_logit",
            "apply_query_key_layer_scaling",
        )
    ):
        return False
    if getattr(config, "softmax_type", "vanilla") != "vanilla":
        return False
    if num_splits is not None or getattr(self, "num_splits", None) is not None:
        return False
    window = getattr(self, "window_size", None)
    if window is not None and tuple(window) not in ((-1, -1), (-1, 0)):
        return False
    group = getattr(self, "cp_group", None)
    if packed is not None:
        dynamic_group = getattr(packed, "cp_group", None)
        local_size = getattr(packed, "local_cp_size", None)
        if dynamic_group is not None:
            group = dynamic_group
        elif local_size == 1:
            group = None
        elif local_size is not None:
            return False
    if group is not None and (
        isinstance(group, (list, tuple)) or group.size() > max_cp_size
    ):
        return False
    if group is None and getattr(config, "context_parallel_size", 1) > 1:
        if packed is None or getattr(packed, "local_cp_size", None) != 1:
            return False
    if mask_name not in _ALLOWED_MASKS:
        return False
    if (
        packed is None
        and attention_mask is None
        and ("padding" in mask_name or mask_name == "arbitrary")
    ):
        # Dense calls cannot express a padding/arbitrary mask without the
        # tensor; packed THD spans carry only valid tokens, so the padding
        # qualifier is dropped per span instead (old-code guard restored).
        return False
    if window is not None and tuple(window) == (-1, 0) and "causal" not in mask_name:
        return False
    return True


def _build_meta(
    self, query, key, value, attention_mask, attention_bias, packed, mask_name, layout
) -> _ops.AttentionMeta:
    """Static metadata for the implementations (TE window encoding
    normalized here -- the first-round fix)."""
    import torch

    if layout == "bshd":
        batch, seq_q, seq_k = query.shape[0], query.shape[1], key.shape[1]
    elif layout == "thd":
        batch, seq_q, seq_k = 0, query.shape[0], key.shape[0]
    else:  # sbhd
        batch, seq_q, seq_k = query.shape[1], query.shape[0], key.shape[0]
    dtypes = {str(t.dtype) for t in (query, key, value)}
    window = getattr(self, "window_size", None)
    # TE's check_set_window_size normalizes causal-initialized modules to
    # (-1, 0) and plain modules to (-1, -1) -- even when (-1, -1) was given
    # explicitly.  Inside this patch's domain both encodings mean "no
    # windowing beyond the mask kind" (contradictory combos were already
    # rejected by _eligible), so they are normalized away here.
    if window is not None and tuple(window) in ((-1, -1), (-1, 0)):
        window = None
    group = getattr(self, "cp_group", None)
    if packed is not None and getattr(packed, "cp_group", None) is not None:
        group = packed.cp_group
    cp_size = 1
    if group is not None and not isinstance(group, (list, tuple)):
        cp_size = group.size()
    return _ops.AttentionMeta(
        dtype=str(query.dtype),
        dtype_mixed=len(dtypes) > 1,
        device_type=query.device.type,
        plain_tensors=all(type(t) is torch.Tensor for t in (query, key, value)),
        heads_q=query.shape[-2],
        heads_kv=key.shape[-2],
        head_dim_qk=query.shape[-1],
        head_dim_v=value.shape[-1],
        layout=layout,
        batch=batch,
        seq_q=seq_q,
        seq_k=seq_k,
        packed=packed is not None,
        mask_kind=mask_name,
        has_attention_mask=attention_mask is not None,
        has_attention_bias=attention_bias is not None,
        sliding_window=None if window is None else tuple(window),
        softmax_scale=getattr(self, "softmax_scale", None),
        has_alibi=False,
        training=bool(getattr(self, "training", False)),
        dropout_p=_effective_dropout(self),
        may_require_backward=_may_require_backward(self, (query, key, value)),
        deterministic=bool(getattr(self, "deterministic", False)),
        cp_size=cp_size,
        fp8=bool(
            getattr(getattr(self, "config", None), "fp8_dot_product_attention", False)
        ),
        extra_outputs=False,
    )


# ---------------------------------------------------------------------------
# Packed THD (per-sequence slicing, empty-sequence gradient edges)
# ---------------------------------------------------------------------------


def _packed_spans(cumulative, padded, total):
    """Read only O(batch) metadata; keep activations and gradients on device."""
    lengths = cumulative.detach().cpu().tolist()
    offsets = lengths if padded is None else padded.detach().cpu().tolist()
    if (
        len(lengths) < 2
        or len(offsets) != len(lengths)
        or lengths[0] != 0
        or offsets[0] != 0
        or offsets[-1] != total
    ):
        raise ValueError("Invalid packed cumulative lengths/physical offsets")
    spans = []
    for i in range(len(lengths) - 1):
        count, capacity = lengths[i + 1] - lengths[i], offsets[i + 1] - offsets[i]
        if count < 0 or capacity < count:
            raise ValueError("Packed lengths must be monotonic and fit padded storage")
        spans.append((offsets[i], count, capacity))
    return spans


def _original_supports(self, call) -> tuple[bool, str]:
    """fallback=upstream: only when the original (hard-coded flash) path is
    confirmed applicable for THIS input."""
    meta = call.meta
    if meta is None:
        return False, "call outside the patch domain"
    return _ops.IMPLEMENTATIONS["mudnn"].supports(meta)


def _dense_dispatch(
    self,
    query,
    key,
    value,
    attention_mask,
    attn_mask_type,
    attention_bias,
    layout,
    original,
    *,
    patch_id=_PATCH_ID,
):
    """Run the resolved candidate order for one dense sbhd/bshd call."""
    mask_name = _mask_type_name(attn_mask_type)
    meta = _build_meta(
        self, query, key, value, attention_mask, attention_bias, None, mask_name, layout
    )
    selection, candidates, pre_rejections = _frozen_selection()
    if selection.policy == "upstream":
        return original(
            self,
            query,
            key,
            value,
            attention_mask,
            attn_mask_type,
            attention_bias=attention_bias,
            packed_seq_params=None,
            num_splits=None,
        )
    call = _AttentionCall(
        self,
        query,
        key,
        value,
        attention_mask,
        attn_mask_type,
        attention_bias,
        original,
        meta,
    )
    return _ops.select_and_run(
        patch_id,
        candidates,
        pre_rejections,
        meta,
        call,
        original_supports=lambda c: _original_supports(self, c),
        call_original=lambda c: original(
            c.module,
            c.query,
            c.key,
            c.value,
            c.attention_mask,
            c.attn_mask_type,
            attention_bias=c.attention_bias,
            packed_seq_params=None,
            num_splits=None,
        ),
    )


def _validated_packed_spans(query, key, value, packed, max_seqlen):
    q_spans = _packed_spans(
        packed.cu_seqlens_q,
        getattr(packed, "cu_seqlens_q_padded", None),
        query.shape[0],
    )
    k_spans = _packed_spans(
        packed.cu_seqlens_kv,
        getattr(packed, "cu_seqlens_kv_padded", None),
        key.shape[0],
    )
    if len(q_spans) != len(k_spans) or key.shape[0] != value.shape[0]:
        raise ValueError("Packed query/key/value sequences must match")
    if max_seqlen is not None and any(length > max_seqlen for _, length, _ in q_spans):
        raise ValueError("Packed sequence exceeds the declared max_seqlen")
    return q_spans, k_spans


@functools.lru_cache(maxsize=1)
def _verified_packed_te_stack():
    return _musa_live() and _te213_musa_flash_shim()


def _packed_self_padding_mask(module, query, key, value, mask, mask_name, packed):
    """TE's THD self-attention derives padding from cu_seqlens on this stack."""
    import torch

    # Core maps causal/no_mask to the corresponding padding variant for THD.
    # A Boolean [1, 1, T, T] mask is accepted by the vendor but does not define any
    # additional exclusions in this layout. Arbitrary masks use another contract.
    if (
        mask_name not in ("causal", "padding_causal", "no_mask", "padding")
        or type(mask) is not torch.Tensor
        or mask.dtype != torch.bool
        or mask.device != query.device
        or getattr(getattr(module, "config", None), "context_parallel_size", 1) != 1
        or _effective_dropout(module) != 0
        or getattr(packed, "qkv_format", None) != "thd"
        or getattr(packed, "cu_seqlens_q_padded", None) is not None
        or getattr(packed, "cu_seqlens_kv_padded", None) is not None
        or query.ndim != 3
        or query.shape != key.shape
        or query.shape != value.shape
        or query.size(-1) != 16
        or query.size(1) not in (4, 8)
        or any(
            t.dtype != torch.bfloat16 or t.layout != torch.strided
            for t in (query, key, value)
        )
        or mask.shape != (1, 1, query.size(0), key.size(0))
    ):
        return False
    lengths: Any = getattr(packed, "cu_seqlens_q", None)
    kv_lengths: Any = getattr(packed, "cu_seqlens_kv", None)
    if (
        lengths is None
        or type(lengths) is not torch.Tensor
        or kv_lengths is not lengths
    ):
        return False
    return (
        lengths.device == query.device
        and lengths.dtype == torch.int32
        and lengths.ndim == 1
        and lengths.is_contiguous()
        and lengths.numel() >= 2
        and _verified_packed_te_stack()
        and torch.musa.get_device_capability(query.device) == (3, 1)
        and not torch.musa.is_current_stream_capturing()
        and not torch.compiler.is_compiling()
    )


def _packed_forward(
    self,
    query,
    key,
    value,
    mask_name,
    packed,
    original,
    *,
    patch_id=_PATCH_ID,
    max_seqlen=None,
):
    """Segmented THD via per-sequence vendor calls (ported fix).

    The MUSA flash wrapper drops cu_seqlens and yields NaN once physical
    offsets are padded, so each sequence is dispatched separately in sbhd
    layout through the same dense dispatch.  Empty sequences keep
    zero-valued outputs with gradient edges.
    """
    import torch

    q_spans, k_spans = _validated_packed_spans(query, key, value, packed, max_seqlen)
    # Spans hold only valid tokens; the padding qualifier is meaningless per
    # span, causal alignment (incl. rectangular bottom-right) is kept.
    span_mask = mask_name.removeprefix("padding_")
    if span_mask == "padding":
        span_mask = "no_mask"
    outputs = []
    for (qs, nq, capacity), (ks, nk, _) in zip(q_spans, k_spans, strict=True):
        # clone() detaches the span from packed storage: TE's layout probe
        # rejects non-zero storage offsets, and .contiguous() would be a no-op.
        q, k, v = (
            query[qs : qs + nq].clone(),
            key[ks : ks + nk].clone(),
            value[ks : ks + nk].clone(),
        )
        if nq and nk:
            out = _dense_dispatch(
                self,
                q[:, None],
                k[:, None],
                v[:, None],
                None,
                _attn_mask_type_value(span_mask),
                None,
                "sbhd",
                original,
                patch_id=patch_id,
            )
            out = out.reshape(nq, q.shape[-2], v.shape[-1])
        else:
            # Retain zero gradient edges for empty sequences too.
            out = q.sum(-1, keepdim=True).expand(nq, q.shape[-2], v.shape[-1]) * 0
            out = out + (k.sum() + v.sum()) * 0
        if capacity > nq:
            out = torch.cat(
                (out, out.new_zeros(capacity - nq, out.shape[1], out.shape[2]))
            )
        outputs.append(out)
    # TE's THD contract flattens heads: [total, h * d].
    return torch.cat(outputs, dim=0).reshape(
        query.shape[0], query.shape[-2] * value.shape[-1]
    )


# ---------------------------------------------------------------------------
# The patch factory
# ---------------------------------------------------------------------------


#: q head-dim window the audited FA2/MUSA shim accepts (its _MIN/_MAX_MUSA_DIM).
_FA2_MUSA_MIN_DIM, _FA2_MUSA_MAX_DIM = 64, 192


def _te213_musa_flash_shim() -> bool:
    return _ops.te213_musa_flash_shim(module_source_contains)


def _rc5_flash_gap(self, query, key, value) -> bool:
    """Calls the audited RC5 FA2/MUSA shim is measured not to serve.

    The RC5 selector sends FP32 to FA2, whose forward rejects it; the D=192
    dense backward fails in muDNN and D=256 is outside its window.  TE 2.13
    reaches the shim through flash_attn_varlen_func, also for dense inputs,
    and the shim refuses dropout_p != 0 (_check_common) and a q head dim
    outside [64, 192] (_check_varlen_tensors) before any kernel runs.
    Every other call keeps the native selection.
    """
    import torch

    tensors = (query, key, value)
    if any(type(t) is not torch.Tensor for t in tensors):
        return False
    # TE's FlashAttention.forward asserts fp16/bf16 before reaching the shim, for
    # packed THD ([t, h, d]) exactly as for dense inputs (Qwen3-VL's FP32 vision
    # encoder on Megatron-Bridge 0.6.2 hits it with thd_thd_thd).
    fp32 = all(t.dtype == torch.float32 for t in tensors)
    dense_gap = all(t.ndim == 4 for t in tensors) and (
        all(t.shape[-1] == 192 for t in tensors)
        or all(t.shape[-1] == 256 for t in tensors)
    )
    # Mixed qk/v head dims (MLA: 192/128) run forward natively but the MuDNN
    # flash backward fails (MuDNNFlashBwd); they are a gap only when a
    # backward may run.
    mixed_backward = query.shape[-1] != value.shape[-1] and _may_require_backward(
        self, tensors
    )
    return (
        fp32
        or dense_gap
        or mixed_backward
        or _effective_dropout(self) != 0.0
        or not _FA2_MUSA_MIN_DIM <= query.shape[-1] <= _FA2_MUSA_MAX_DIM
    )


def _tedpa_forward(original: Any) -> Any:
    """Wrap TEDotProductAttention.forward, or decline when not applicable.

    The dispatch exists because MT-TE hard-codes use_flash_attention; when
    that source fingerprint is gone, only the separately audited TE 2.13
    MUSA FA2 shim is recognized. Other native selectors stay upstream.
    """
    hardcoded_flash = module_source_contains(
        "transformer_engine.musa.pytorch.attention", "use_flash_attention = True"
    )
    rc5_shim = hardcoded_flash is False
    if rc5_shim and not _te213_musa_flash_shim():
        return None

    @functools.wraps(original)
    def forward(
        self,
        query,
        key,
        value,
        attention_mask,
        attn_mask_type,
        attention_bias=None,
        packed_seq_params=None,
        num_splits=None,
    ):
        packed = packed_seq_params
        musa_call = getattr(getattr(query, "device", None), "type", None) == "musa"
        selection = _frozen_selection()[0] if musa_call else None
        rc5_passthrough = False
        if (
            rc5_shim
            and musa_call
            and selection is not None
            and selection.policy == "auto"
        ):
            padded_thd = (
                getattr(packed, "qkv_format", None) == "thd"
                and getattr(packed, "cu_seqlens_q_padded", None) is not None
                and getattr(packed, "cu_seqlens_kv_padded", None) is not None
            )
            rc5_passthrough = not (
                _rc5_flash_gap(self, query, key, value) or padded_thd
            )
        if (
            not musa_call
            or rc5_passthrough
            or (selection is not None and selection.policy == "upstream")
        ):
            return original(
                self,
                query,
                key,
                value,
                attention_mask,
                attn_mask_type,
                attention_bias=attention_bias,
                packed_seq_params=packed,
                num_splits=num_splits,
            )
        layout = getattr(packed, "qkv_format", None) or getattr(
            self, "qkv_format", "sbhd"
        )
        mask_name = _mask_type_name(attn_mask_type)
        eligible = _eligible(
            self, query, key, value, packed, num_splits, mask_name, attention_mask
        )
        if eligible and _musa_live() and query.device.type == "musa":
            if (
                layout == "thd"
                and packed is not None
                and mask_name != "arbitrary"
                and attention_bias is None
                and (
                    attention_mask is None
                    or (
                        selection is not None
                        and selection.policy == "auto"
                        and _packed_self_padding_mask(
                            self, query, key, value, attention_mask, mask_name, packed
                        )
                    )
                )
            ):
                return _packed_forward(
                    self, query, key, value, mask_name, packed, original
                )
            if packed is None and layout in ("sbhd", "bshd"):
                return _dense_dispatch(
                    self,
                    query,
                    key,
                    value,
                    attention_mask,
                    attn_mask_type,
                    attention_bias,
                    layout,
                    original,
                )
        if selection is not None and selection.policy == "force":
            raise _ops.NoCompatibleImplementation(
                _PATCH_ID,
                f"layout={layout}, mask={mask_name}",
                [
                    (
                        selection.implementations[0],
                        "call is outside the supported adaptation contract",
                    )
                ],
            )
        return original(
            self,
            query,
            key,
            value,
            attention_mask,
            attn_mask_type,
            attention_bias=attention_bias,
            packed_seq_params=packed,
            num_splits=num_splits,
        )

    return forward


def _tedpa_forward_core20(original):
    import torch

    dispatch = _tedpa_forward(original)
    if dispatch is None:
        return None

    retain_offsets = True

    @functools.wraps(original)
    def forward(
        self,
        query,
        key,
        value,
        attention_mask,
        attn_mask_type,
        attention_bias=None,
        packed_seq_params=None,
        num_splits=None,
        bf16_backward=None,
    ):
        if bf16_backward is not None:
            # TE owns explicit backward precision. No alternate backend in
            # this selector currently advertises that call contract.
            if getattr(getattr(query, "device", None), "type", None) == "musa":
                selection = _frozen_selection()[0]
                if selection.policy == "force":
                    raise _ops.NoCompatibleImplementation(
                        _PATCH_ID + ".core20",
                        f"bf16_backward={bf16_backward}",
                        [
                            (
                                selection.implementations[0],
                                "explicit TE backward precision",
                            )
                        ],
                    )
            return original(
                self,
                query,
                key,
                value,
                attention_mask,
                attn_mask_type,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
                num_splits=num_splits,
                bf16_backward=bf16_backward,
            )
        token = None
        if packed_seq_params is not None:
            # The public forward has already bound this microbatch's group.
            # _forward strips the Core-only fields before handing kwargs to TE.
            self.kept_packed_seq_params.discard("cp_group")
            self.kept_packed_seq_params.discard("local_cp_size")
            if (
                retain_offsets
                and not torch.compiler.is_compiling()
                and getattr(getattr(query, "device", None), "type", None) == "musa"
                and getattr(packed_seq_params, "qkv_format", None) == "thd"
                and getattr(packed_seq_params, "cu_seqlens_q_padded", None) is not None
                and getattr(packed_seq_params, "cu_seqlens_kv_padded", None) is not None
            ):
                # The FA2 interface drops the separate physical offsets during backend
                # selection. The ring reads them only for this exact packed call.
                token = _ops.core_packed_cp_offsets.set(
                    (
                        packed_seq_params.cu_seqlens_q,
                        packed_seq_params.cu_seqlens_kv,
                        packed_seq_params.cu_seqlens_q_padded,
                        packed_seq_params.cu_seqlens_kv_padded,
                    )
                )
        try:
            return dispatch(
                self,
                query,
                key,
                value,
                attention_mask,
                attn_mask_type,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
                num_splits=num_splits,
            )
        finally:
            if token is not None:
                _ops.core_packed_cp_offsets.reset(token)

    return forward


# ---------------------------------------------------------------------------
# TransformerEngine's own DotProductAttention (direct te.pytorch models)
# ---------------------------------------------------------------------------

_NATIVE_TARGET = "transformer_engine.pytorch.attention:DotProductAttention.forward"
_MEGATRON_WRAPPER_MODULE = "megatron.core.extensions.transformer_engine"
#: Native keywords the dispatch reads; any other argument must keep its
#: default or the call goes to TE unchanged.
_NATIVE_HANDLED = frozenset(
    {
        "self",
        "query_layer",
        "key_layer",
        "value_layer",
        "attention_mask",
        "qkv_format",
        "cu_seqlens_q",
        "cu_seqlens_kv",
        "max_seqlen_q",
        "max_seqlen_kv",
        "attn_mask_type",
        "window_size",
        "checkpoint_core_attention",
        "core_attention_bias_type",
        "core_attention_bias",
        "alibi_slopes",
        "fast_zero_fill",
    }
)


def _is_megatron_wrapper(module) -> bool:
    """Megatron's TEDotProductAttention subclasses TE's class and reaches this
    forward through super(); its own patch already dispatched the call."""
    return any(
        getattr(cls, "__module__", "") == _MEGATRON_WRAPPER_MODULE
        for cls in type(module).__mro__
    )


def _native_packed_fp32(original, module, args, query, key, value, mask_name, patch_id):
    """Run direct TE self-attention per unpadded sequence on the verified Core 0.20.1 stack."""
    from types import SimpleNamespace

    import torch

    lengths = args.get("cu_seqlens_q")
    limit = args.get("max_seqlen_q")
    if (
        mask_name not in ("padding", "padding_causal")
        or args.get("attention_mask") is not None
        or args.get("core_attention_bias") is not None
        or args.get("window_size") is not None
        or type(limit) is not int
        or limit != args.get("max_seqlen_kv")
        or type(lengths) is not torch.Tensor
        or lengths is not args.get("cu_seqlens_kv")
        or lengths.dtype != torch.int32
        or lengths.ndim != 1
        or lengths.device != query.device
        or not lengths.is_contiguous()
        or any(
            type(t) is not torch.Tensor or t.dtype != torch.float32 or t.ndim != 3
            for t in (query, key, value)
        )
        or query.shape != key.shape
        or key.shape != value.shape
        or getattr(module, "attention_type", "self") != "self"
        or getattr(module, "softmax_type", "vanilla") != "vanilla"
        or getattr(module, "return_max_logit", False)
        or getattr(module, "fp8", False)
        or torch.compiler.is_compiling()
        or torch.musa.get_device_capability(query.device) != (3, 1)
    ):
        return NotImplemented
    packed = SimpleNamespace(cu_seqlens_q=lengths, cu_seqlens_kv=lengths)
    if not _eligible(module, query, key, value, packed, None, mask_name, None):
        return NotImplemented
    if _frozen_selection()[0].policy == "upstream":
        return NotImplemented

    def dense_original(
        layer,
        q,
        k,
        v,
        attention_mask,
        attn_mask_type,
        attention_bias=None,
        packed_seq_params=None,
        num_splits=None,
    ):
        return original(
            layer,
            q,
            k,
            v,
            attention_mask=attention_mask,
            qkv_format="sbhd",
            attn_mask_type=_mask_type_name(attn_mask_type),
        )

    with torch.musa.device(query.device):
        if torch.musa.is_current_stream_capturing():
            return NotImplemented
        return _packed_forward(
            module,
            query,
            key,
            value,
            mask_name,
            packed,
            dense_original,
            patch_id=patch_id,
            max_seqlen=limit,
        )


def _native_dispatch(
    original,
    signature,
    self,
    args,
    kwargs,
    *,
    patch_id,
    rc5_gaps_only,
    packed_fp32=False,
):
    """Dispatch one bound DotProductAttention.forward call (both TE variants).

    ``rc5_gaps_only`` keeps TE 2.13 auto-policy calls native unless the
    audited FA2/MUSA shim is measured not to serve them.
    """
    if _is_megatron_wrapper(self):
        return original(self, *args, **kwargs)
    bound = signature.bind(self, *args, **kwargs)
    arguments = dict(bound.arguments)
    handled = _NATIVE_HANDLED
    diagonal = arguments.get("bottom_right_diagonal")
    if diagonal is not None:
        # TE 2.13's MultiheadAttention passes the alignment it derived from
        # the mask type; the mask name already expresses a consistent value.
        mask = arguments.get("attn_mask_type") or getattr(self, "attn_mask_type", "")
        if bool(diagonal) != ("bottom_right" in str(mask)):
            return original(self, *args, **kwargs)
        handled = handled | {"bottom_right_diagonal"}
    for name, parameter in signature.parameters.items():
        if (
            name not in handled
            and name in arguments
            and arguments[name] is not parameter.default
        ):
            return original(self, *args, **kwargs)
    query = arguments["query_layer"]
    key = arguments["key_layer"]
    value = arguments["value_layer"]
    attention_mask = arguments.get("attention_mask")
    layout = arguments.get("qkv_format") or getattr(self, "qkv_format", "sbhd")
    mask_type = arguments.get("attn_mask_type") or getattr(self, "attn_mask_type", None)
    window = arguments.get("window_size")
    bias_type = arguments.get("core_attention_bias_type", "no_bias")
    bias = arguments.get("core_attention_bias")
    if (
        getattr(getattr(query, "device", None), "type", None) != "musa"
        or mask_type is None
        or arguments.get("checkpoint_core_attention", False)
        or arguments.get("alibi_slopes") is not None
        or (window is not None and tuple(window) not in ((-1, -1), (-1, 0)))
        or bias_type not in ("no_bias", "post_scale_bias")
        or (bias_type == "no_bias") != (bias is None)
    ):
        return original(self, *args, **kwargs)
    mask_name = _mask_type_name(mask_type)
    if packed_fp32 and layout == "thd":
        result = _native_packed_fp32(
            original, self, arguments, query, key, value, mask_name, patch_id
        )
        if result is not NotImplemented:
            return result
    if (
        layout not in ("sbhd", "bshd")
        or arguments.get("cu_seqlens_q") is not None
        or arguments.get("cu_seqlens_kv") is not None
    ):
        return original(self, *args, **kwargs)
    if not _eligible(self, query, key, value, None, None, mask_name, attention_mask):
        return original(self, *args, **kwargs)
    selection, candidates, pre_rejections = _frozen_selection()
    if selection.policy == "upstream":
        return original(self, *args, **kwargs)
    if (
        rc5_gaps_only
        and selection.policy == "auto"
        and not _rc5_flash_gap(self, query, key, value)
    ):
        return original(self, *args, **kwargs)

    def call_original(*_unused, **_unused_kw):
        # The native path is TE's forward with the bound upstream arguments.
        return original(self, *args, **kwargs)

    meta = _build_meta(
        self, query, key, value, attention_mask, bias, None, mask_name, layout
    )
    call = _AttentionCall(
        self,
        query,
        key,
        value,
        attention_mask,
        mask_type,
        bias,
        call_original,
        meta,
    )
    return _ops.select_and_run(
        patch_id,
        candidates,
        pre_rejections,
        meta,
        call,
        original_supports=lambda c: _original_supports(self, c),
        call_original=lambda c: call_original(),
    )


def _native_dpa_dispatch(original: Any) -> Any:
    """Wrap TE's DotProductAttention.forward for direct TE models.

    ``te.pytorch.TransformerLayer`` (the megatron-FSDP suite's direct-TE
    models) runs attention through TE's own class, where MT-TE pins the flash
    backend; Megatron-scope patches never reach it.  Dense calls are
    dispatched with the same eligibility, metadata and implementation
    selection as the Megatron wrapper; everything else, and every call from
    Megatron's own subclass, runs TE unchanged.  Declines without a live
    MUSA runtime or when the hard-coded flash fingerprint is gone.
    """
    import inspect

    if not _musa_live():
        return None
    hardcoded_flash = module_source_contains(
        "transformer_engine.musa.pytorch.attention", "use_flash_attention = True"
    )
    if hardcoded_flash is False:
        return None
    signature = inspect.signature(original)

    @functools.wraps(original)
    def forward(
        self,
        query_layer,
        key_layer,
        value_layer,
        attention_mask=None,
        qkv_format=None,
        cu_seqlens_q=None,
        cu_seqlens_kv=None,
        cu_seqlens_q_padded=None,
        cu_seqlens_kv_padded=None,
        max_seqlen_q=None,
        max_seqlen_kv=None,
        attn_mask_type=None,
        window_size=None,
        checkpoint_core_attention=False,
        core_attention_bias_type="no_bias",
        core_attention_bias=None,
        alibi_slopes=None,
        fast_zero_fill=True,
        inference_params=None,
    ):
        args = (query_layer, key_layer, value_layer)
        kwargs = dict(
            attention_mask=attention_mask,
            qkv_format=qkv_format,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_kv=cu_seqlens_kv,
            cu_seqlens_q_padded=cu_seqlens_q_padded,
            cu_seqlens_kv_padded=cu_seqlens_kv_padded,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_kv=max_seqlen_kv,
            attn_mask_type=attn_mask_type,
            window_size=window_size,
            checkpoint_core_attention=checkpoint_core_attention,
            core_attention_bias_type=core_attention_bias_type,
            core_attention_bias=core_attention_bias,
            alibi_slopes=alibi_slopes,
            fast_zero_fill=fast_zero_fill,
            inference_params=inference_params,
        )
        return _native_dispatch(
            original,
            signature,
            self,
            args,
            kwargs,
            patch_id=_NATIVE_PATCH_ID,
            rc5_gaps_only=False,
        )

    return forward


_NATIVE_TE213_TARGET = (
    "transformer_engine.pytorch.attention.dot_product_attention.dot_product_attention:"
    "DotProductAttention.forward"
)
_TE213_HARDCODED_FLASH = (
    "use_flash_attention = True #TODO:huang.huang set fa manually now!"
)


def _te_selected_local_sink(original):
    import inspect
    import textwrap

    if not callable(original):
        return None
    raw = inspect.unwrap(original)
    try:
        lines, first = inspect.getsourcelines(raw)
    except (OSError, TypeError):
        return None
    source = textwrap.dedent("".join(lines))
    if source.count(_TE213_HARDCODED_FLASH) != 1 or raw.__code__.co_freevars:
        return None
    # All input checks, cache updates, RNG and softmax-offset handling stay in
    # TE. Its locally forced flash survives unless TE selected only unfused.
    source = source.replace(
        _TE213_HARDCODED_FLASH,
        "use_flash_attention = use_flash_attention or use_fused_attention or not use_unfused_attention",
    )
    namespace: dict[str, Any] = {}
    exec(
        compile("\n" * (first - 1) + source, raw.__code__.co_filename, "exec"),
        raw.__globals__,
        namespace,
    )
    return namespace[raw.__name__]


def _uses_bridge_local_sink(module, query, key, value, qkv_format):
    import sys

    import torch

    owner = sys.modules.get(
        "megatron.bridge.models.mimo_v2_flash.modeling_mimo_v2_flash"
    )
    cls = getattr(owner, "MiMoV2FlashTEDotProductAttention", None)
    return (
        cls is not None
        and isinstance(module, cls)
        and module.softmax_type == "learnable"
        and module.config.context_parallel_size == 1
        and (qkv_format or module.qkv_format) == "sbhd"
        and all(type(t) is torch.Tensor and t.ndim == 4 for t in (query, key, value))
        and query.device.type == "musa"
        and query.device == key.device == value.device
        and query.dtype == key.dtype == value.dtype == torch.bfloat16
        and _frozen_selection()[0].policy == "auto"
    )


def _native_dpa_dispatch_te213(original: Any) -> Any:
    """TE 2.13 variant: the vendor build overrides its own backend selector.

    ``DotProductAttention.forward`` computes ``get_attention_backend`` and then
    forces ``use_flash_attention = True``, so FP32, dropout and out-of-window
    head dims reach the FA2/MUSA shim, which rejects them.  Only those
    measured gaps are dispatched; every call the shim serves stays native.
    """
    import inspect

    if not _musa_live():
        return None
    if (
        module_source_contains(
            _NATIVE_TE213_TARGET.partition(":")[0], _TE213_HARDCODED_FLASH
        )
        is not True
    ):
        return None
    if not _te213_musa_flash_shim():
        return None
    signature = inspect.signature(original)
    packed_fp32 = _musa_live()

    local_sink = _te_selected_local_sink(original) if packed_fp32 else None

    @functools.wraps(original)
    def forward(
        self,
        query_layer,
        key_layer,
        value_layer,
        attention_mask=None,
        qkv_format=None,
        cu_seqlens_q=None,
        cu_seqlens_kv=None,
        cu_seqlens_q_padded=None,
        cu_seqlens_kv_padded=None,
        max_seqlen_q=None,
        max_seqlen_kv=None,
        attn_mask_type=None,
        window_size=None,
        bottom_right_diagonal=None,
        checkpoint_core_attention=False,
        core_attention_bias_type="no_bias",
        core_attention_bias=None,
        alibi_slopes=None,
        fast_zero_fill=True,
        inference_params=None,
        pad_between_seqs=None,
        fp8_output=False,
        num_splits=1,
    ):
        args = (query_layer, key_layer, value_layer)
        kwargs = dict(
            attention_mask=attention_mask,
            qkv_format=qkv_format,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_kv=cu_seqlens_kv,
            cu_seqlens_q_padded=cu_seqlens_q_padded,
            cu_seqlens_kv_padded=cu_seqlens_kv_padded,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_kv=max_seqlen_kv,
            attn_mask_type=attn_mask_type,
            window_size=window_size,
            bottom_right_diagonal=bottom_right_diagonal,
            checkpoint_core_attention=checkpoint_core_attention,
            core_attention_bias_type=core_attention_bias_type,
            core_attention_bias=core_attention_bias,
            alibi_slopes=alibi_slopes,
            fast_zero_fill=fast_zero_fill,
            inference_params=inference_params,
            pad_between_seqs=pad_between_seqs,
            fp8_output=fp8_output,
            num_splits=num_splits,
        )
        selected_forward = original
        if local_sink is not None and _uses_bridge_local_sink(
            self, query_layer, key_layer, value_layer, qkv_format
        ):
            selected_forward = local_sink
        return _native_dispatch(
            selected_forward,
            signature,
            self,
            args,
            kwargs,
            patch_id=_NATIVE_TE213_PATCH_ID,
            rc5_gaps_only=True,
            packed_fp32=packed_fp32,
        )

    return forward


_NATIVE_PATCH_ID = "transformer_engine.dot-product-attention.capability-dispatch"
_NATIVE_TE213_PATCH_ID = _NATIVE_PATCH_ID + ".te213"


def _skip_when_core_te_unavailable(module):
    # Core exposes a placeholder TE class when its optional import fails.
    # The real forward is inherited from TE and absent on that placeholder.
    if vars(module).get("HAVE_TE") is False:
        return "Megatron-Core reports HAVE_TE=False"
    return None


PATCHES: tuple[AttrPatch, ...] = (
    AttrPatch(
        id=_PATCH_ID,
        target=_TARGET,
        # Wrapper contract (TEDotProductAttention.forward with the num_splits
        # keyword) exists from core_v0.16.0; older cores TypeError on the
        # keyword call. The signature is unchanged through core_v0.19.0, the
        # newest release line in the reference checkout.
        version_gates=("megatron-core >=0.16,<0.20",),
        skip_when=_skip_when_core_te_unavailable,
        replace=_tedpa_forward,
        rationale=(
            "MT-TE's DotProductAttention hard-codes use_flash_attention, so "
            "every call reaches the MUSA flash SDPA kernel regardless of "
            "capability: fp16/bf16 assert, head dims 64..192 forward window, "
            "dropout trap, cu_seqlens dropped (padded THD -> NaN), backward "
            "narrower than forward (equal dims {64,80,96,112,128,160} only; "
            "144 and 168..192 and every mixed qk/v pair fail, surfacing as "
            "'MuDNNFlashSDPABwd MUDNN failed'). Measured on muDNN v3107 / "
            "MT-TE 2.0.0 / torch_musa 2.7.1 / flash-attn 2.6.3 with Megatron "
            "core_v0.16.1. The RC5 TE 2.13 FA2/muDNN shim also produces "
            "NaN dK in real Qwen3.5 D=256 training; its exact source fingerprint "
            "is recognized separately from the legacy hard-coded selector."
        ),
        strategy=(
            "The patch owns the framework contract (eligibility, masks, "
            "layouts, packed THD slicing, return shape); ops/attention.py "
            "selects the implementation by measured capability windows: "
            "native MuDNN flash inside its forward+backward window, mate's "
            "TileLang flash for the MuDNN-backward-broken shapes, TE's own "
            "unfused backend as the reference.  TE's (-1,0)/(-1,-1) window "
            "encoding is normalized before the implementations see it.  "
            "Packed THD is sliced into per-sequence sbhd calls of the same "
            "dispatch, keeping padded offsets and zero-gradient edges for "
            "empty sequences.  CP, FP8 DPA, special softmax, windowed "
            "attention and max-logit stay upstream.  Policy comes from "
            "[attention] / "
            'patch_options."megatron.te.attention.capability-dispatch".'
        ),
        upstream=(
            "NVIDIA/Megatron-LM megatron/core/extensions/transformer_engine.py:"
            "TEDotProductAttention.forward; TransformerEngine pytorch/attention.py"
        ),
        remove_when=(
            "Remove when the MUSA TransformerEngine selects backends by input "
            "capability, its flash kernels accept the full head-dim range and "
            "dropout, and THD honors cu_seqlens: disable this patch id and "
            "re-run transformer/test_attention.py, "
            "test_multi_latent_attention.py and resharding/test_model_swap.py; "
            "delete only if the native path passes."
        ),
    ),
    AttrPatch(
        id=_PATCH_ID + ".core20",
        target="megatron.core.extensions.transformer_engine:TEDotProductAttention._forward",
        version_gates=("megatron-core >=0.20,<0.21",),
        skip_when=_skip_when_core_te_unavailable,
        replace=_tedpa_forward_core20,
        rationale="On the audited MUSA FA2 stack, Core packed attention with dropout reaches a kernel that rejects nonzero dropout.",
        strategy="Dispatch inside Core's runtime CP binding, reuse the measured attention capabilities, and preserve explicit TE backward precision. During local graph capture, keep bounded padded THD sequence lengths and offsets on the device, isolating the storage of each sequence.",
        upstream="Megatron-Core 0.20.0 and 0.20.1 TEDotProductAttention.forward and _forward in megatron/core/extensions/transformer_engine.py.",
        remove_when="Disable this variant and verify packed/padded THD with dropout and dynamic CP binding, restoration and backward on the vendor stack.",
    ),
    AttrPatch(
        id=_NATIVE_PATCH_ID,
        target=_NATIVE_TARGET,
        # TE-side target; the megatron envelope is the line where its direct
        # consumers (megatron-FSDP's te.pytorch.TransformerLayer models) are
        # exercised and the shared dispatch above exists (core_v0.16.0+),
        # through core_v0.19.0, the newest release line in the checkout.
        # MT-TE 2.0 is the fork that pins the flash backend.
        version_gates=(
            "megatron-core >=0.16,<0.20",
            "transformer_engine >=2.0,<2.1",
        ),
        replace=_native_dpa_dispatch,
        rationale=(
            "Direct TransformerEngine models (te.pytorch.TransformerLayer in the "
            "megatron-FSDP suite) run attention through TE's own "
            "DotProductAttention, which MT-TE pins to the flash backend "
            "(transformer_engine/pytorch/attention.py hard-codes "
            "use_flash_attention = True). FP32-activation models die on "
            "'FlashAttention only supports FP16 and BF16 data types, or "
            "Float8Tensors' where NVIDIA's selector would pick the unfused "
            "backend, and the same flash forward/backward windows apply as on "
            "the Megatron wrapper. Megatron-scope patches never reach this class: "
            "distributed/mfsdp_v1/test_mfsdp_fully_shard.py fails 69 cases "
            "without it and 37 with the megatron-musa-patch equivalent (core "
            "0.19.1, same container)."
        ),
        strategy=(
            "Replace DotProductAttention.forward in place (constructor, MT-TE's "
            "own __init__ replacement and every other binding stay TE's) and "
            "dispatch only dense sbhd/bshd calls without cu_seqlens, checkpointed "
            "core attention, alibi or non-default extra arguments, through the "
            "same eligibility, metadata and ops/attention.py selection as the "
            "Megatron wrapper: MuDNN flash (TE's forward with the bound upstream "
            "arguments) inside its windows, mate for the backward-broken shapes, "
            "TE's own unfused backend as the reference. Instances of Megatron's "
            "TEDotProductAttention subclass pass straight through (their own "
            "patch dispatches), so no call is selected twice. Declines when the "
            "hard-coded flash fingerprint is gone or no MUSA runtime is live."
        ),
        upstream="TransformerEngine pytorch/attention.py:DotProductAttention.forward",
        remove_when=(
            "Remove together with megatron.te.attention.capability-dispatch when "
            "the MUSA TransformerEngine selects backends by input capability; "
            "re-run distributed/mfsdp_v1/test_mfsdp_fully_shard.py with this patch "
            "disabled before deleting."
        ),
    ),
    AttrPatch(
        id=_NATIVE_TE213_PATCH_ID,
        target=_NATIVE_TE213_TARGET,
        # Vendor TE 2.13 (213a232e, develop-v2.13 773c4c1a, develop-v2.13-musa520
        # 0dc5c761) shares this forward signature and forces flash after the
        # selector; the 2.0 line keeps the hard-code in musa/pytorch/attention.py
        # (previous variant). Core 0.20's fully-sharded tests also construct
        # native TE layers and call this same versioned TE target.
        version_gates=(
            "megatron-core >=0.16,<0.21",
            "transformer_engine >=2.13,<2.14",
        ),
        replace=_native_dpa_dispatch_te213,
        rationale=(
            "Vendor TE 2.13 DotProductAttention.forward runs get_attention_backend "
            "and then sets use_flash_attention = True, so FP32 activations, "
            "dropout and head dims outside [64, 192] reach the FA2/MUSA shim, "
            "which rejects them. Direct TE models (te.pytorch.TransformerLayer "
            "in the megatron-FSDP suite) bypass the Megatron wrapper patch: "
            "distributed/mfsdp_v1/test_mfsdp_fully_shard.py fails with "
            "'FlashAttention only supports FP16 and BF16 data types'."
        ),
        strategy=(
            "Dispatch dense calls and, on Core 0.20.1/S5000, FP32 unpadded THD "
            "self-attention with shared sequence boundaries through the same dense "
            "backend for each segment. TE 2.13's four new arguments must keep "
            "their defaults or the call stays TE's. Under the auto policy only "
            "the measured RC5 shim gaps (FP32, D=192/256, training dropout, q "
            "head dim outside [64, 192]) are dispatched; every other call and "
            "Megatron's own subclass run TE unchanged. force/upstream keep their "
            "meaning. Declines unless the hard-coded flash line and the audited "
            "FA2/MUSA shim fingerprints are both present."
        ),
        upstream=(
            "TransformerEngine pytorch/attention/dot_product_attention/"
            "dot_product_attention.py:DotProductAttention.forward (vendor 2.13 "
            "213a232e); flash_attn/backends/musa.py _check_common, "
            "_check_varlen_tensors"
        ),
        remove_when=(
            "Remove when the vendor TE honors get_attention_backend instead of "
            "forcing flash: disable this id and re-run "
            "distributed/mfsdp_v1/test_mfsdp_fully_shard.py with FP32 "
            "te_transformer models."
        ),
    ),
)


def _rope_audio_windows(policies, count, device):
    """Map the two Core audio mask policies back to the original sequence order."""
    import torch

    windows = {}
    for policy in policies:
        if not isinstance(policy, dict) or set(policy) != {
            "mask_type",
            "window_size",
            "sequence_ids",
        }:
            return None
        mask, window, ids = (
            policy["mask_type"],
            policy["window_size"],
            policy["sequence_ids"],
        )
        if (
            not isinstance(window, tuple)
            or len(window) != 2
            or not all(type(x) is int for x in window)
        ):
            return None
        if mask == "padding" and window == (-1, -1):
            left = None
        elif mask == "padding_causal" and window[0] >= -1 and window[1] == 0:
            left = window[0]
        else:
            return None
        if (
            type(ids) is not torch.Tensor
            or ids.ndim != 1
            or ids.dtype not in (torch.int32, torch.int64)
            or ids.device != device
        ):
            return None
        for index in ids.detach().cpu().tolist():
            if not 0 <= index < count or index in windows:
                return None
            windows[index] = left
    if len(windows) != count:
        return None
    return [windows[i] for i in range(count)]


def _rope_audio_attention(query, key, value, spans, windows):
    """Evaluate each sequence on device, bounding the score tensor per query tile."""
    import torch

    heads, dim = query.shape[1:]
    blocks = []
    with torch.autocast(device_type=query.device.type, enabled=False):
        for (start, length, _), left in zip(spans, windows, strict=True):
            if length == 0:
                continue
            q, k, v = (
                x.narrow(0, start, length).transpose(0, 1).float()
                for x in (query, key, value)
            )
            tile = max(1, 1048576 // (heads * length))
            for begin in range(0, length, tile):
                end = min(length, begin + tile)
                k0 = max(0, begin - left) if left is not None and left >= 0 else 0
                k1 = length if left is None else end
                scores = (q[:, begin:end] @ k[:, k0:k1].transpose(1, 2)) * (dim**-0.5)
                if left is not None:
                    rows = torch.arange(begin, end, device=q.device)[:, None]
                    cols = torch.arange(k0, k1, device=q.device)[None, :]
                    mask = cols > rows
                    if left >= 0:
                        mask = mask | (cols < rows - left)
                    scores = scores.masked_fill(mask, float("-inf"))
                out = scores.softmax(-1) @ v[:, k0:k1]
                blocks.append(out.transpose(0, 1).to(query.dtype))
    return torch.cat(blocks).reshape(query.shape[0], heads * dim)


def _rope_audio_mixed_policies(original):
    import inspect

    if not _musa_live():
        return None
    try:
        from transformer_engine.pytorch import DotProductAttention
    except ImportError:
        return None
    if (
        "thd_attention_policies"
        in inspect.signature(DotProductAttention.forward).parameters
    ):
        return None
    import torch

    @functools.wraps(original)
    def _run_packed_te_attention(
        self,
        query,
        key,
        value,
        cu_seqlens,
        max_seqlen,
        *,
        is_causal,
        attention_policies=None,
    ):
        if (
            attention_policies is not None
            and type(query) is torch.Tensor
            and query.device.type == "musa"
            and query.dtype in (torch.float32, torch.bfloat16)
            and query.ndim == 3
            and all(query.shape)
            and all(
                type(x) is torch.Tensor
                and x.shape == query.shape
                and x.dtype == query.dtype
                and x.device == query.device
                for x in (key, value)
            )
            and type(cu_seqlens) is torch.Tensor
            and cu_seqlens.ndim == 1
            and cu_seqlens.dtype == torch.int32
            and cu_seqlens.device == query.device
            and type(max_seqlen) is int
            and max_seqlen > 0
            and isinstance(getattr(attention_policies, "policies", None), (tuple, list))
            and not torch.compiler.is_compiling()
            and torch.musa.get_device_capability(query.device) == (3, 1)
            and _frozen_selection()[0].policy == "auto"
        ):
            from transformer_engine.pytorch import DotProductAttention

            attention = self._packed_te_attention()
            with torch.musa.device(query.device):
                if (
                    type(attention) is DotProductAttention
                    and getattr(attention, "cp_group", None) is None
                    and not _effective_dropout(attention)
                    and not torch.musa.is_current_stream_capturing()
                ):
                    spans = _packed_spans(cu_seqlens, None, query.shape[0])
                    windows = _rope_audio_windows(
                        attention_policies.policies, len(spans), query.device
                    )
                    if windows is not None and all(
                        n <= max_seqlen for _, n, _ in spans
                    ):
                        with torch.autocast("musa", enabled=False):
                            return _rope_audio_attention(
                                query, key, value, spans, windows
                            )
        return original(
            self,
            query,
            key,
            value,
            cu_seqlens,
            max_seqlen,
            is_causal=is_causal,
            attention_policies=attention_policies,
        )

    return _run_packed_te_attention


PATCHES += (
    AttrPatch(
        id="megatron.audio.rope-packed-policies",
        target="megatron.core.models.audio.nemo_rope_transformer_encoder:MultiHeadAttention._run_packed_te_attention",
        # nemo_rope_transformer_encoder.py is byte-identical in core_v0.20.0 (685fb8b)
        # and core_v0.20.1 (f7aa73b); the defect is TE 2.13 rejecting
        # thd_attention_policies, independent of torch_musa. <0.21/<2.14 conservative.
        version_gates=(
            "megatron-core >=0.20,<0.21",
            "transformer_engine >=2.13,<2.14",
        ),
        replace=_rope_audio_mixed_policies,
        rationale="Core 0.20.1 passes grouped per-sequence mask policies to packed RoPE audio attention. Vendor TE 2.13 rejects the thd_attention_policies keyword.",
        strategy="Honor the padding, causal and left-context masks in original token order using tiled FP32 device attention for eager S5000 BF16/FP32 training. Scalar policies retain the original TE path.",
        upstream="Megatron-Core 0.20.1 nemo_rope_transformer_encoder.MultiHeadAttention._run_packed_te_attention and RopeTransformerEncoder.forward_packed.",
        remove_when="The installed TE supports grouped THD policies and the original mixed-window audio test and training gradients pass on MUSA.",
    ),
)


def _with_stable_csa_lookup(original, lookup):
    from ...ops.row_lookup import bind_row_lookup

    return bind_row_lookup(
        original, "kv_flat", "safe_indices.reshape(-1)", lookup, "index"
    )


def _csa_repeated_kv(original):

    if not _musa_live():
        return None
    import torch

    from ...ops.row_lookup import make_stable_row_lookup

    stable = _with_stable_csa_lookup(original, make_stable_row_lookup(torch))
    if stable is None:
        return None

    @functools.wraps(original)
    def attention(query, kv_full, attn_sink, topk_indices, softmax_scale):
        if (
            type(kv_full) is torch.Tensor
            and kv_full.device.type == "musa"
            and kv_full.dtype == torch.bfloat16
            and kv_full.requires_grad
            and torch.is_grad_enabled()
            and all(
                type(t) is torch.Tensor
                and t.device == kv_full.device
                and t.layout == torch.strided
                for t in (query, attn_sink, topk_indices)
            )
            and kv_full.layout == torch.strided
            and query.dtype == torch.bfloat16
            and topk_indices.dtype in (torch.int32, torch.int64)
            and query.ndim == 4
            and kv_full.ndim == 3
            and topk_indices.ndim == 3
            and all(n > 0 for n in kv_full.shape)
            and topk_indices.numel() > 0
            and not torch.compiler.is_compiling()
            and torch.musa.get_device_capability(kv_full.device) == (3, 1)
        ):
            with torch.musa.device(kv_full.device):
                if not torch.musa.is_current_stream_capturing():
                    return stable(
                        query, kv_full, attn_sink, topk_indices, softmax_scale
                    )
        return original(query, kv_full, attn_sink, topk_indices, softmax_scale)

    return attention


PATCHES += (
    AttrPatch(
        id="megatron.csa.repeated-kv-gradient",
        target="megatron.core.transformer.experimental_attention_variant.csa:unfused_compressed_sparse_attn",
        rebind_prefixes=("megatron.core.transformer.experimental_attention_variant",),
        # Audited on torch_musa 2.9.0.post1 and 2.13.0.post1+ea6d1ac: skewed
        # BF16 index_select backward precision loss still reproduces on 2.13.
        version_gates=("megatron-core >=0.20,<0.21", "torch_musa >=2.9,<2.14"),
        replace=_csa_repeated_kv,
        rationale="Core's native compressed sparse attention gathers the same KV row for many queries. On S5000 the BF16 backward accumulates that row in varying order and loses precision.",
        strategy="Reuse the deterministic row lookup with FP32 segmented sums for trainable BF16 KV. Preserve Core's score, sink, masking, softmax, output dtype and inference path.",
        upstream="Core 0.20.1 experimental_attention_variant/csa.py unfused_compressed_sparse_attn and the MUSA 2.9/2.13 index_select backward.",
        remove_when="The native BF16 gather backward is repeatable, agrees with a high precision reference on skewed indices, and produces repeatable compressor gradients in DeepSeek V4.",
    ),
)
