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
    from ...activation import ENGINE

    config = ENGINE.config.config
    selection = config.options_for(_PATCH_ID) or config.attention()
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
    self, query, key, value, packed, num_splits, mask_name, attention_mask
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
    if group is not None and (isinstance(group, (list, tuple)) or group.size() > 1):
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
        _PATCH_ID,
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


def _packed_forward(self, query, key, value, mask_name, packed, original):
    """Segmented THD via per-sequence vendor calls (ported fix).

    The MUSA flash wrapper drops cu_seqlens and yields NaN once physical
    offsets are padded, so each sequence is dispatched separately in sbhd
    layout through the same dense dispatch.  Empty sequences keep
    zero-valued outputs with gradient edges.
    """
    import torch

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
    """Recognize the RC5 FA2/muDNN shim that produced Qwen3.5 backward NaNs.

    TE 2.13 has a backend selector but this vendor shim still needs the
    measured capability windows: the real D=256 run fails although small
    random-input probes can pass. Do not infer that other native selectors
    need interception merely because the legacy hard-coded marker is gone.
    """
    from ..._engine.compat import check_version_gate, distribution_version

    if distribution_version("transformer_engine") is None:
        return False
    blocked, _ = check_version_gate("transformer_engine >=2.13,<2.14")
    if blocked:
        return False
    return all(
        module_source_contains(module, marker) is True
        for module, marker in (
            (
                "flash_attn.flash_attn_interface",
                "from flash_attn.backends import musa as flash_attn_musa",
            ),
            ("flash_attn.backends.musa", "_MIN_MUSA_DIM = 64"),
            ("flash_attn.backends.musa", "_MAX_MUSA_DIM = 192"),
            (
                "flash_attn.backends.musa",
                'dense_bwd_op = _resolve_extension_op("dense_bwd")',
            ),
        )
    )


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
                and attention_mask is None
                and attention_bias is None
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


def _native_dispatch(
    original, signature, self, args, kwargs, *, patch_id, rc5_gaps_only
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
        or layout not in ("sbhd", "bshd")
        or mask_type is None
        or arguments.get("cu_seqlens_q") is not None
        or arguments.get("cu_seqlens_kv") is not None
        or arguments.get("checkpoint_core_attention", False)
        or arguments.get("alibi_slopes") is not None
        or (window is not None and tuple(window) not in ((-1, -1), (-1, 0)))
        or bias_type not in ("no_bias", "post_scale_bias")
        or (bias_type == "no_bias") != (bias is None)
    ):
        return original(self, *args, **kwargs)
    mask_name = _mask_type_name(mask_type)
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
        return _native_dispatch(
            original,
            signature,
            self,
            args,
            kwargs,
            patch_id=_NATIVE_TE213_PATCH_ID,
            rc5_gaps_only=True,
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


PATCHES = (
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
            "[attention] / TRAINING_MUSA_ADAPTOR_ATTN_* / "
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
        # (previous variant). Same megatron envelope as that variant.
        version_gates=(
            "megatron-core >=0.16,<0.20",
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
            "Same in-place forward replacement and dense-only scope as the TE 2.0 "
            "variant, with the 2.13 signature; the four new arguments must keep "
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
