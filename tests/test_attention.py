"""Megatron attention patch tests: domain eligibility, meta construction,
packed-THD span parsing (CPU-safe, SimpleNamespace stubs)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

# torch-free at import time (stubs only): bind the module before the skip gate
from training_musa_adaptor._engine import compat
from training_musa_adaptor._engine.errors import PatchTargetMissing
from training_musa_adaptor.patches.megatron import attention as attn

torch = pytest.importorskip("torch")


def _module(**overrides):
    fields = dict(
        training=False,
        attention_dropout=0.0,
        qkv_format="sbhd",
        window_size=None,
        config=SimpleNamespace(
            fp8_dot_product_attention=False,
            fp8_multi_head_attention=False,
            qk_clip=False,
            log_max_attention_logit=False,
            apply_query_key_layer_scaling=False,
            softmax_type="vanilla",
            context_parallel_size=1,
        ),
        cp_group=None,
        num_splits=None,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _qkv(head_dim=64, v_dim=None, dtype=torch.bfloat16):
    v_dim = v_dim or head_dim
    q = torch.randn(512, 2, 16, head_dim, dtype=dtype)
    k = torch.randn(512, 2, 16, head_dim, dtype=dtype)
    v = torch.randn(512, 2, 16, v_dim, dtype=dtype)
    return q, k, v


class TestEligibility:
    def test_plain_call_eligible(self):
        q, k, v = _qkv()
        assert attn._eligible(_module(), q, k, v, None, None, "causal", None)

    @pytest.mark.parametrize(
        "flag",
        [
            "fp8_dot_product_attention",
            "fp8_multi_head_attention",
            "qk_clip",
            "log_max_attention_logit",
            "apply_query_key_layer_scaling",
        ],
    )
    def test_config_protocol_flags_rejected(self, flag):
        module = _module()
        setattr(module.config, flag, True)
        q, k, v = _qkv()
        assert not attn._eligible(module, q, k, v, None, None, "causal", None)

    def test_non_vanilla_softmax_rejected(self):
        module = _module()
        module.config.softmax_type = "learned"
        q, k, v = _qkv()
        assert not attn._eligible(module, q, k, v, None, None, "causal", None)

    def test_num_splits_rejected(self):
        q, k, v = _qkv()
        assert not attn._eligible(_module(), q, k, v, None, 2, "causal", None)
        assert not attn._eligible(
            _module(num_splits=2), q, k, v, None, None, "causal", None
        )

    def test_window_restrictions(self):
        q, k, v = _qkv()
        assert attn._eligible(
            _module(window_size=(-1, -1)), q, k, v, None, None, "causal", None
        )
        assert attn._eligible(
            _module(window_size=(-1, 0)), q, k, v, None, None, "causal", None
        )
        assert not attn._eligible(
            _module(window_size=(16, 0)), q, k, v, None, None, "causal", None
        )
        # (-1, 0) with a non-causal mask is contradictory -> upstream
        assert not attn._eligible(
            _module(window_size=(-1, 0)), q, k, v, None, None, "no_mask", None
        )

    def test_cp_rejected(self):
        group = SimpleNamespace(size=lambda: 2)
        q, k, v = _qkv()
        assert not attn._eligible(
            _module(cp_group=group), q, k, v, None, None, "causal", None
        )
        module = _module()
        module.config.context_parallel_size = 2
        assert not attn._eligible(module, q, k, v, None, None, "causal", None)

    def test_mask_domain(self):
        q, k, v = _qkv()
        assert not attn._eligible(_module(), q, k, v, None, None, "bogus_mask", None)
        # dense: padding/arbitrary without a mask tensor -> upstream
        assert not attn._eligible(_module(), q, k, v, None, None, "padding", None)
        assert not attn._eligible(_module(), q, k, v, None, None, "arbitrary", None)
        # packed THD: padding qualifier is allowed without a mask tensor
        # (spans drop it per sequence -- the restored old-code guard)
        packed = SimpleNamespace(cp_group=None, local_cp_size=None)
        assert attn._eligible(_module(), q, k, v, packed, None, "padding_causal", None)


class TestBuildMeta:
    def test_te_causal_window_normalized(self):
        """Regression: TE normalizes causal modules to (-1, 0);
        the encoding must not reach implementations."""
        q, k, v = _qkv()
        meta = attn._build_meta(
            _module(window_size=(-1, 0)), q, k, v, None, None, None, "causal", "sbhd"
        )
        assert meta.sliding_window is None
        assert meta.mask_kind == "causal"

    def test_no_window_normalized(self):
        q, k, v = _qkv()
        meta = attn._build_meta(
            _module(window_size=(-1, -1)), q, k, v, None, None, None, "causal", "sbhd"
        )
        assert meta.sliding_window is None

    def test_may_require_backward_from_training(self):
        q, k, v = _qkv()
        with torch.no_grad():
            meta = attn._build_meta(
                _module(training=True), q, k, v, None, None, None, "causal", "sbhd"
            )
            assert meta.may_require_backward is True
            meta = attn._build_meta(
                _module(training=False), q, k, v, None, None, None, "causal", "sbhd"
            )
            assert meta.may_require_backward is False

    def test_may_require_backward_from_grad_inputs(self):
        q, k, v = _qkv()
        q.requires_grad_(True)
        meta = attn._build_meta(
            _module(training=False), q, k, v, None, None, None, "causal", "sbhd"
        )
        assert meta.may_require_backward is True

    def test_effective_dropout(self):
        assert attn._effective_dropout(
            _module(training=True, attention_dropout=0.2)
        ) == pytest.approx(0.2)
        assert (
            attn._effective_dropout(_module(training=False, attention_dropout=0.2))
            == 0.0
        )

    def test_shape_fields(self):
        q, k, v = _qkv(head_dim=192, v_dim=128)
        meta = attn._build_meta(_module(), q, k, v, None, None, None, "causal", "sbhd")
        assert meta.heads_q == 16 and meta.heads_kv == 16
        assert meta.head_dim_qk == 192 and meta.head_dim_v == 128
        assert meta.seq_q == 512 and meta.seq_k == 512 and meta.batch == 2


class TestPackedSpans:
    def _cu(self, values):
        return torch.tensor(values, dtype=torch.int32)

    def test_valid_spans(self):
        spans = attn._packed_spans(
            self._cu([0, 128, 128, 224]), self._cu([0, 192, 256, 384]), 384
        )
        assert spans == [(0, 128, 192), (192, 0, 64), (256, 96, 128)]

    def test_valid_without_padding(self):
        spans = attn._packed_spans(self._cu([0, 128, 224]), None, 224)
        assert spans == [(0, 128, 128), (128, 96, 96)]

    @pytest.mark.parametrize(
        "lengths",
        [[], [0], [128, 224], [0, 128, 999], [0, 96, 64], [0, 224, 128]],
    )
    def test_invalid_spans(self, lengths):
        with pytest.raises(ValueError):
            attn._packed_spans(self._cu(lengths), None, 224)


class TestFactoryDecline:
    def test_factory_declines_without_flash_marker(self, monkeypatch):
        monkeypatch.setattr(
            attn, "module_source_contains", lambda module, needle: False
        )
        assert attn._tedpa_forward(lambda self, *a, **k: None) is None

    def test_factory_wraps_with_marker(self, monkeypatch):
        monkeypatch.setattr(attn, "module_source_contains", lambda module, needle: True)

        def original(self, *a, **k):
            return "original"

        wrapper = attn._tedpa_forward(original)
        assert wrapper is not None
        module = _module()
        # CPU tensor: non-MUSA calls keep the original path
        q, k, v = _qkv()
        assert (
            wrapper(module, q, k, v, None, SimpleNamespace(name="causal")) == "original"
        )


def test_non_musa_forward_does_not_probe_adaptation(monkeypatch):
    from unittest.mock import Mock

    original = Mock(return_value="upstream")
    monkeypatch.setattr(attn, "module_source_contains", lambda *args: True)
    monkeypatch.setattr(attn, "_eligible", lambda *args: pytest.fail("must not probe"))
    query = SimpleNamespace(device=SimpleNamespace(type="cpu"))
    module, key, value, mask, bias, packed = (object() for _ in range(6))
    forward = attn._tedpa_forward(original)
    assert (
        forward(module, query, key, value, mask, "causal", bias, packed, 2)
        == "upstream"
    )
    original.assert_called_once_with(
        module,
        query,
        key,
        value,
        mask,
        "causal",
        attention_bias=bias,
        packed_seq_params=packed,
        num_splits=2,
    )


def test_list_causal_window_rejects_noncausal_mask():
    q, k, v = _qkv()
    assert not attn._eligible(
        _module(window_size=[-1, 0]), q, k, v, None, None, "no_mask", None
    )


@pytest.mark.parametrize("precision", [False, True])
def test_core20_explicit_backward_precision_reaches_te(monkeypatch, precision):
    Tensor, original, dense, _ = _rc5_scope_setup(monkeypatch)
    forward = attn._tedpa_forward_core20(original)
    q, k, v = [Tensor(16) for _ in range(3)]
    module, packed = _module(), object()
    assert (
        forward(module, q, k, v, None, "causal", None, packed, 2, precision) == "native"
    )
    original.assert_called_once_with(
        module,
        q,
        k,
        v,
        None,
        "causal",
        attention_bias=None,
        packed_seq_params=packed,
        num_splits=2,
        bf16_backward=precision,
    )
    dense.assert_not_called()


def test_core20_packed_dispatch_runs_inside_public_cp_binding(monkeypatch):
    from unittest.mock import Mock

    Tensor, original, _, _ = _rc5_scope_setup(monkeypatch)
    module = _module(training=True, attention_dropout=0.1)
    module.kept_packed_seq_params = {"qkv_format", "cp_group", "local_cp_size"}
    packed = SimpleNamespace(qkv_format="thd")
    dispatch = Mock(return_value="packed result")
    monkeypatch.setattr(attn, "_packed_forward", dispatch)
    patch = next(p for p in attn.PATCHES if p.id == attn._PATCH_ID + ".core20")
    assert patch.target.endswith(":TEDotProductAttention._forward")
    q, k, v = [Tensor(64, ndim=3) for _ in range(3)]
    assert (
        patch.replace(original)(
            module, q, k, v, None, "causal", packed_seq_params=packed
        )
        == "packed result"
    )
    assert module.kept_packed_seq_params == {"qkv_format"}
    dispatch.assert_called_once_with(module, q, k, v, "causal", packed, original)
    original.assert_not_called()


# --- TransformerEngine's own DotProductAttention (direct te.pytorch models) ---


def _te_native_forward(calls):
    """TE DotProductAttention.forward's signature (MT-TE 2.0.0)."""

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
        calls.append(
            dict(
                q=query_layer, mask=attention_mask, fmt=qkv_format, inf=inference_params
            )
        )
        return "te-native"

    return forward


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setattr(attn, "_musa_live", lambda: True)
    monkeypatch.setattr(attn, "module_source_contains", lambda *a: True)
    calls = []
    wrapper = attn._native_dpa_dispatch(_te_native_forward(calls))
    assert wrapper is not None
    return wrapper, calls


def _musa_tensor():
    return SimpleNamespace(device=SimpleNamespace(type="musa"))


def _te_module(**attrs):
    base = {"qkv_format": "sbhd", "attn_mask_type": "causal", "training": False}
    return SimpleNamespace(**{**base, **attrs})


def test_native_dispatch_declines_without_musa_or_hardcoded_flash(monkeypatch):
    monkeypatch.setattr(attn, "_musa_live", lambda: False)
    assert attn._native_dpa_dispatch(_te_native_forward([])) is None
    monkeypatch.setattr(attn, "_musa_live", lambda: True)
    monkeypatch.setattr(attn, "module_source_contains", lambda *a: False)
    assert attn._native_dpa_dispatch(_te_native_forward([])) is None


def test_native_dispatch_leaves_megatron_subclasses_to_their_own_patch(
    native, monkeypatch
):
    wrapper, calls = native
    monkeypatch.setattr(
        attn, "_frozen_selection", lambda: pytest.fail("selected twice")
    )
    MegatronWrapper = type(
        "TEDotProductAttention",
        (),
        {"__module__": "megatron.core.extensions.transformer_engine"},
    )
    q = _musa_tensor()
    assert wrapper(MegatronWrapper(), q, q, q, None) == "te-native"
    assert calls[0]["q"] is q


def test_native_dispatch_passes_non_default_extras_through(native, monkeypatch):
    wrapper, calls = native
    monkeypatch.setattr(
        attn, "_frozen_selection", lambda: pytest.fail("extras must stay upstream")
    )
    q, marker = _musa_tensor(), object()
    assert wrapper(_te_module(), q, q, q, inference_params=marker) == "te-native"
    assert calls[0]["inf"] is marker
    # Packed calls and non-MUSA inputs are TE's as well.
    assert wrapper(_te_module(), q, q, q, qkv_format="thd") == "te-native"
    cpu = SimpleNamespace(device=SimpleNamespace(type="cpu"))
    assert wrapper(_te_module(), cpu, cpu, cpu) == "te-native"


def test_native_dense_call_uses_the_shared_selection(native, monkeypatch):
    wrapper, calls = native
    seen = {}
    monkeypatch.setattr(attn, "_eligible", lambda *a: True)
    monkeypatch.setattr(attn, "_build_meta", lambda *a: "meta")
    monkeypatch.setattr(
        attn,
        "_frozen_selection",
        lambda: (SimpleNamespace(policy="auto"), ("cands",), ("pre",)),
    )

    def select_and_run(
        site, candidates, pre, meta, call, *, original_supports, call_original
    ):
        seen.update(site=site, meta=meta, call=call)
        return call_original(call)

    monkeypatch.setattr(attn._ops, "select_and_run", select_and_run)
    q, mask = _musa_tensor(), object()
    module = _te_module()

    assert (
        wrapper(module, q, q, q, mask, "bshd", attn_mask_type="padding") == "te-native"
    )
    assert (
        seen["site"] == "transformer_engine.dot-product-attention.capability-dispatch"
    )
    assert seen["meta"] == "meta"
    assert seen["call"].module is module and seen["call"].attention_mask is mask
    # The native (MuDNN flash) route is TE's forward with the caller's exact arguments.
    assert calls == [dict(q=q, mask=mask, fmt="bshd", inf=None)]


@pytest.mark.parametrize("have_te", [False, True])
def test_megatron_attention_resolves_forward_only_with_te(
    engine, stub_module, monkeypatch, have_te
):
    monkeypatch.setattr(compat, "distribution_version", lambda name: "0.19.1")
    patch = next(p for p in attn.PATCHES if p.id == attn._PATCH_ID)
    stub_module(
        patch.module_name,
        HAVE_TE=have_te,
        TEDotProductAttention=type("TEDotProductAttention", (), {}),
    )
    engine.register([patch])
    if have_te:
        with pytest.raises(PatchTargetMissing, match=r"TEDotProductAttention\.forward"):
            engine.install()
    else:
        engine.install()
        row = engine.report()["patches"][0]
        assert row["status"] == "skipped"
        assert row["detail"] == "Megatron-Core reports HAVE_TE=False"


def test_native_patch_is_registered_with_checked_gates():
    patch = {p.id: p for p in attn.PATCHES}[
        "transformer_engine.dot-product-attention.capability-dispatch"
    ]
    assert (
        patch.target
        == "transformer_engine.pytorch.attention:DotProductAttention.forward"
    )
    assert patch.version_gates == (
        "megatron-core >=0.16,<0.20",
        "transformer_engine >=2.0,<2.1",
    )


def _te213_native_forward(calls):
    """TE DotProductAttention.forward's signature (vendor TE 2.13.0)."""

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
        calls.append(dict(q=query_layer, fmt=qkv_format, fp8_output=fp8_output))
        return "te-native"

    return forward


@pytest.fixture
def native213(monkeypatch):
    import torch

    class Tensor:
        def __init__(self, dim=128, dtype=torch.bfloat16):
            self.dtype = dtype
            self.device = SimpleNamespace(type="musa")
            self.ndim = 4
            self.shape = (16, 2, 8, dim)

    monkeypatch.setattr(torch, "Tensor", Tensor)
    monkeypatch.setattr(attn, "_musa_live", lambda: True)
    monkeypatch.setattr(attn, "module_source_contains", lambda *a: True)
    monkeypatch.setattr(attn, "_te213_musa_flash_shim", lambda: True)
    monkeypatch.setattr(attn, "_eligible", lambda *a: True)
    monkeypatch.setattr(attn, "_build_meta", lambda *a: "meta")
    seen = []

    def select_and_run(
        site, candidates, pre, meta, call, *, original_supports, call_original
    ):
        seen.append(site)
        return "adapted"

    monkeypatch.setattr(attn._ops, "select_and_run", select_and_run)
    calls = []
    wrapper = attn._native_dpa_dispatch_te213(_te213_native_forward(calls))
    assert wrapper is not None
    return wrapper, calls, seen, Tensor


def _policy(monkeypatch, policy):
    monkeypatch.setattr(
        attn,
        "_frozen_selection",
        lambda: (SimpleNamespace(policy=policy), ("cands",), ("pre",)),
    )


@pytest.mark.parametrize(
    "probe", ["no_musa", "no_hardcode", "hardcode_unknown", "no_shim"]
)
def test_native213_declines_outside_the_audited_build(monkeypatch, probe):
    monkeypatch.setattr(attn, "_musa_live", lambda: probe != "no_musa")
    monkeypatch.setattr(
        attn,
        "module_source_contains",
        lambda *a: {"no_hardcode": False, "hardcode_unknown": None}.get(probe, True),
    )
    monkeypatch.setattr(attn, "_te213_musa_flash_shim", lambda: probe != "no_shim")
    assert attn._native_dpa_dispatch_te213(_te213_native_forward([])) is None


def test_native213_hardcode_fingerprint_targets_the_defining_module(monkeypatch):
    probes = []
    monkeypatch.setattr(attn, "_musa_live", lambda: True)
    monkeypatch.setattr(
        attn, "module_source_contains", lambda *a: probes.append(a) or False
    )
    attn._native_dpa_dispatch_te213(_te213_native_forward([]))
    assert probes == [
        (
            "transformer_engine.pytorch.attention.dot_product_attention."
            "dot_product_attention",
            "use_flash_attention = True #TODO:huang.huang set fa manually now!",
        )
    ]


def test_native213_auto_dispatches_only_measured_gaps(native213, monkeypatch):
    import torch

    wrapper, calls, seen, Tensor = native213
    _policy(monkeypatch, "auto")
    bf16 = Tensor(128)
    assert wrapper(_te_module(), bf16, bf16, bf16) == "te-native"
    assert seen == [] and calls[0]["q"] is bf16
    for gap in (Tensor(64, torch.float32), Tensor(32), Tensor(256)):
        assert wrapper(_te_module(), gap, gap, gap) == "adapted"
    dropout = _te_module(training=True, attention_dropout=0.1)
    assert wrapper(dropout, bf16, bf16, bf16) == "adapted"
    assert (
        seen
        == ["transformer_engine.dot-product-attention.capability-dispatch.te213"] * 4
    )
    assert len(calls) == 1


def test_native213_force_dispatches_every_eligible_call(native213, monkeypatch):
    wrapper, calls, seen, Tensor = native213
    _policy(monkeypatch, "force")
    q = Tensor(128)
    assert wrapper(_te_module(), q, q, q) == "adapted"
    assert not calls


@pytest.mark.parametrize(
    "extra",
    [
        {"bottom_right_diagonal": True},
        {"pad_between_seqs": True},
        {"fp8_output": True},
        {"num_splits": 2},
    ],
)
def test_native213_new_arguments_must_keep_defaults(native213, monkeypatch, extra):
    import torch

    wrapper, calls, seen, Tensor = native213
    _policy(monkeypatch, "auto")
    q = Tensor(64, torch.float32)
    assert wrapper(_te_module(), q, q, q, **extra) == "te-native"
    assert not seen


@pytest.mark.parametrize(
    "diagonal,mask,expected",
    [
        (False, "causal", "adapted"),
        (True, "causal_bottom_right", "adapted"),
        (True, "causal", "te-native"),
        (False, "causal_bottom_right", "te-native"),
    ],
)
def test_native213_mask_consistent_diagonal_is_handled(
    native213, monkeypatch, diagonal, mask, expected
):
    """MultiheadAttention passes the alignment it derived from the mask type."""
    import torch

    wrapper, calls, seen, Tensor = native213
    _policy(monkeypatch, "auto")
    q = Tensor(64, torch.float32)
    module = _te_module(attn_mask_type=mask)
    assert wrapper(module, q, q, q, bottom_right_diagonal=diagonal) == expected


def test_native213_signature_and_registration(native213):
    import inspect

    wrapper = native213[0]
    assert inspect.signature(wrapper, follow_wrapped=False) == inspect.signature(
        wrapper.__wrapped__
    )
    patch = {p.id: p for p in attn.PATCHES}[
        "transformer_engine.dot-product-attention.capability-dispatch.te213"
    ]
    assert patch.target == (
        "transformer_engine.pytorch.attention.dot_product_attention."
        "dot_product_attention:DotProductAttention.forward"
    )
    assert patch.version_gates == (
        "megatron-core >=0.16,<0.21",
        "transformer_engine >=2.13,<2.14",
    )


def test_native_actual_signature_and_invalid_call_precede_dispatch(native, monkeypatch):
    import inspect

    wrapped, calls = native
    assert inspect.signature(wrapped, follow_wrapped=False) == inspect.signature(
        wrapped.__wrapped__
    )
    monkeypatch.setattr(
        attn,
        "_is_megatron_wrapper",
        lambda module: pytest.fail("invalid binding entered dispatch"),
    )
    q = _musa_tensor()
    with pytest.raises(TypeError):
        wrapped(_te_module(), q, q, q, unknown=True)
    assert not calls


@pytest.mark.parametrize(
    "version,expected",
    [
        (None, False),
        ("2.12.0", False),
        ("2.13.0+213a232e", True),
        ("2.20.2+14b44a12", True),
        ("2.21.0", False),
    ],
)
def test_rc5_shim_requires_audited_te_version(monkeypatch, version, expected):
    from training_musa_adaptor._engine import compat

    monkeypatch.setattr(compat, "distribution_version", lambda _name: version)
    monkeypatch.setattr(
        attn,
        "module_source_contains",
        lambda module, marker: module != "transformer_engine.musa.pytorch.attention",
    )
    assert (attn._tedpa_forward(lambda *a, **kw: None) is not None) is expected


@pytest.mark.parametrize(
    "missing",
    [
        "from flash_attn.backends import musa as flash_attn_musa",
        "_MIN_MUSA_DIM = 64",
        "_MAX_MUSA_DIM = 192",
        'dense_bwd_op = _resolve_extension_op("dense_bwd")',
    ],
)
def test_rc5_shim_declines_when_backend_fingerprint_differs(monkeypatch, missing):
    from training_musa_adaptor._engine import compat

    monkeypatch.setattr(compat, "distribution_version", lambda _name: "2.13.0")
    monkeypatch.setattr(
        attn,
        "module_source_contains",
        lambda module, marker: (
            module != "transformer_engine.musa.pytorch.attention" and marker != missing
        ),
    )
    assert attn._tedpa_forward(lambda *a, **kw: None) is None


def _rc5_scope_setup(monkeypatch, policy="auto"):
    from unittest.mock import Mock

    import torch

    class Tensor:
        def __init__(self, dim, ndim=4, dtype=torch.bfloat16):
            self.dtype = dtype
            self.device = SimpleNamespace(type="musa")
            self.ndim = ndim
            self.shape = (240, 2, 8, dim) if ndim == 4 else (240, 8, dim)

    monkeypatch.setattr(torch, "Tensor", Tensor)
    monkeypatch.setattr(attn, "module_source_contains", lambda *args: False)
    monkeypatch.setattr(attn, "_te213_musa_flash_shim", lambda: True)
    monkeypatch.setattr(
        attn, "_frozen_selection", lambda: (SimpleNamespace(policy=policy), (), ())
    )
    monkeypatch.setattr(attn, "_eligible", lambda *args: True)
    monkeypatch.setattr(attn, "_musa_live", lambda: True)
    dense = Mock(return_value="adapted")
    original = Mock(return_value="native")
    monkeypatch.setattr(attn, "_dense_dispatch", dense)
    return Tensor, original, dense, attn._tedpa_forward(original)


@pytest.mark.parametrize(
    "dims,ndim",
    [
        ((72, 72, 72), 4),
        ((80, 80, 80), 4),
        ((128, 128, 128), 4),
        ((256, 256, 128), 4),
        ((256, 256, 256), 3),
        ((72, 72, 72), 3),
    ],
)
def test_rc5_auto_preserves_native_other_shapes(monkeypatch, dims, ndim):
    Tensor, original, dense, forward = _rc5_scope_setup(monkeypatch)
    q, k, v = [Tensor(dim, ndim) for dim in dims]
    module, mask, bias = _module(), object(), object()
    mask_type, packed = SimpleNamespace(name="causal"), object()
    assert forward(module, q, k, v, mask, mask_type, bias, packed, 7) == "native"
    original.assert_called_once_with(
        module,
        q,
        k,
        v,
        mask,
        mask_type,
        attention_bias=bias,
        packed_seq_params=packed,
        num_splits=7,
    )
    dense.assert_not_called()


@pytest.mark.parametrize("dim,policy", [(192, "auto"), (256, "auto"), (128, "force")])
def test_rc5_dense256_auto_and_explicit_force_reach_dispatch(monkeypatch, dim, policy):
    Tensor, original, dense, forward = _rc5_scope_setup(monkeypatch, policy)
    q, k, v = [Tensor(dim) for _ in range(3)]
    assert (
        forward(_module(), q, k, v, None, SimpleNamespace(name="causal")) == "adapted"
    )
    original.assert_not_called()
    dense.assert_called_once()


@pytest.mark.parametrize(
    "dim,overrides",
    [
        (32, {}),
        (48, {}),
        (224, {}),
        (128, {"training": True, "attention_dropout": 0.1}),
    ],
)
def test_rc5_routes_calls_the_native_shim_refuses(monkeypatch, dim, overrides):
    """The shim raises NotImplementedError for dropout and a q head dim outside
    [64, 192]; those calls go through the dispatcher instead."""
    Tensor, original, dense, forward = _rc5_scope_setup(monkeypatch)
    q, k, v = [Tensor(dim) for _ in range(3)]
    module = _module(**overrides)
    assert forward(module, q, k, v, None, SimpleNamespace(name="causal")) == "adapted"
    original.assert_not_called()
    dense.assert_called_once()


@pytest.mark.parametrize(
    "dim,overrides",
    [
        (64, {}),
        (192 - 64, {"training": False, "attention_dropout": 0.1}),
        (128, {"training": True, "attention_dropout": 0.0}),
    ],
)
def test_rc5_native_accepted_calls_stay_native(monkeypatch, dim, overrides):
    """Window edge and eval-mode dropout (not applied) keep the native path."""
    Tensor, original, dense, forward = _rc5_scope_setup(monkeypatch)
    q, k, v = [Tensor(dim) for _ in range(3)]
    assert (
        forward(_module(**overrides), q, k, v, None, SimpleNamespace(name="causal"))
        == "native"
    )
    original.assert_called_once()
    dense.assert_not_called()


@pytest.mark.parametrize("training,expected", [(True, "adapted"), (False, "native")])
def test_rc5_mixed_head_dims_route_only_when_backward_may_run(
    monkeypatch, training, expected
):
    """MLA's 192/128 dims fail the MuDNN flash backward, not its forward."""
    Tensor, original, dense, forward = _rc5_scope_setup(monkeypatch)
    q, k, v = Tensor(192), Tensor(192), Tensor(128)
    module = _module(training=training)
    assert forward(module, q, k, v, None, SimpleNamespace(name="causal")) == expected
    assert dense.call_count == (expected == "adapted")
    assert original.call_count == (expected == "native")


def test_rc5_fp32_and_padded_thd_use_existing_contracts(monkeypatch):
    from unittest.mock import Mock

    import torch

    Tensor, original, dense, forward = _rc5_scope_setup(monkeypatch)
    q, k, v = [Tensor(64, dtype=torch.float32) for _ in range(3)]
    assert (
        forward(_module(), q, k, v, None, SimpleNamespace(name="causal")) == "adapted"
    )
    dense.assert_called_once()
    packed_dispatch = Mock(return_value="packed")
    monkeypatch.setattr(attn, "_packed_forward", packed_dispatch)
    packed = SimpleNamespace(
        qkv_format="thd", cu_seqlens_q_padded=object(), cu_seqlens_kv_padded=object()
    )
    q, k, v = [Tensor(64, ndim=3) for _ in range(3)]
    assert (
        forward(
            _module(),
            q,
            k,
            v,
            None,
            SimpleNamespace(name="causal"),
            packed_seq_params=packed,
        )
        == "packed"
    )
    packed_dispatch.assert_called_once()
    original.assert_not_called()


def test_rc5_fp32_unpadded_thd_reaches_the_packed_dispatch(monkeypatch):
    """TE's FlashAttention asserts fp16/bf16 for packed THD too (Qwen3-VL's FP32
    vision encoder on Megatron-Bridge 0.6.2: thd_thd_thd without padded offsets)."""
    from unittest.mock import Mock

    import torch

    Tensor, original, dense, forward = _rc5_scope_setup(monkeypatch)
    packed_dispatch = Mock(return_value="packed")
    monkeypatch.setattr(attn, "_packed_forward", packed_dispatch)
    packed = SimpleNamespace(
        qkv_format="thd", cu_seqlens_q_padded=None, cu_seqlens_kv_padded=None
    )
    q, k, v = [Tensor(72, ndim=3, dtype=torch.float32) for _ in range(3)]
    mask_type = SimpleNamespace(name="padding")
    assert forward(_module(), q, k, v, None, mask_type, packed_seq_params=packed) == (
        "packed"
    )
    packed_dispatch.assert_called_once()
    original.assert_not_called()
    q, k, v = [Tensor(72, ndim=3) for _ in range(3)]  # bf16 stays native
    assert forward(_module(), q, k, v, None, mask_type, packed_seq_params=packed) == (
        "native"
    )


@pytest.mark.parametrize("causal", [False, True])
def test_packed_gqa_tile_uses_global_output_with_empty_and_padded_sequences(causal):
    from training_musa_adaptor.patches.megatron import context_parallel as cp

    rng = torch.Generator().manual_seed(3239)

    def sample(tokens, heads):
        return torch.randn(tokens, heads, 8, generator=rng).double().requires_grad_()

    q, k, v = sample(5, 4), sample(6, 2), sample(6, 2)
    dout = sample(5, 4).detach()
    outputs, normalizers = [], []
    for qpart, kpart, vpart in zip(
        q.split([3, 0, 2]), k.split([2, 0, 4]), v.split([2, 0, 4]), strict=True
    ):
        if not len(qpart):
            continue
        qt = qpart.transpose(0, 1)
        kt = kpart.repeat_interleave(2, dim=1).transpose(0, 1)
        vt = vpart.repeat_interleave(2, dim=1).transpose(0, 1)
        scores = qt @ kt.transpose(1, 2) * 0.25
        if causal:
            scores = scores.masked_fill(
                torch.arange(len(kpart))[None, :]
                > torch.arange(len(qpart))[:, None] + len(kpart) - len(qpart),
                -torch.inf,
            )
        # Other ranks contribute to the denominator and output of every query.
        remote_scores = torch.randn(4, len(qpart), 2, generator=rng).double()
        remote_values = torch.randn(4, 2, 8, generator=rng).double()
        all_scores = torch.cat((remote_scores, scores), dim=-1)
        normalizers.append(all_scores.logsumexp(-1))
        outputs.append(
            (all_scores.softmax(-1) @ torch.cat((remote_values, vt), dim=1)).transpose(
                0, 1
            )
        )
    output = torch.cat(outputs)
    reference = torch.autograd.grad(output, (q, k, v), dout)

    def padded(tensor):
        tensor = tensor.detach().float()
        return torch.cat((tensor, torch.full_like(tensor[:1], torch.nan)))

    cu_q = torch.tensor([0, 3, 3, 5], dtype=torch.int32)
    cu_k = torch.tensor([0, 2, 2, 6], dtype=torch.int32)
    lse = padded(torch.cat(normalizers, dim=1).T).T
    got = cp._packed_gqa_backward(
        padded(q),
        padded(k),
        padded(v),
        padded(dout),
        padded(output),
        lse,
        cu_q,
        cu_k,
        0.25,
        causal,
    )
    for actual, expected in zip(got, reference, strict=True):
        torch.testing.assert_close(actual[:-1].double(), expected, rtol=2e-5, atol=1e-6)
        assert actual[-1].count_nonzero() == 0


def test_cp_ring_dropout_tiles_use_global_normalization_and_replay_the_mask():
    from training_musa_adaptor.patches.megatron import context_parallel as cp

    generator = torch.Generator().manual_seed(127)

    def sample():
        return torch.randn(2, 67, 2, 16, generator=generator).to(torch.bfloat16)

    q, k1, v1, k2, v2, dy = [sample() for _ in range(6)]
    seeds = [torch.tensor(177680), torch.tensor(3977641)]
    dropout, scale = 0.1, 0.25
    state = torch.random.get_rng_state()
    parts = [(k1, v1, True, seeds[0]), (k2, v2, False, seeds[1])]
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        tiles = [
            cp._tile_forward(q, k, v, causal, scale, dropout, seed)
            for k, v, causal, seed in parts
        ]
    global_lse = torch.logaddexp(tiles[0][1], tiles[1][1])
    merged = sum(
        out.float() * (lse - global_lse).exp().transpose(1, 2).unsqueeze(-1)
        for out, lse, _ in tiles
    ).to(q.dtype)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        tile_grads = [
            cp._tile_backward(
                q, k, v, causal, scale, dropout, seed, merged, dy, global_lse
            )
            for k, v, causal, seed in parts
        ]
    assert torch.equal(torch.random.get_rng_state(), state)

    query, key, values = [
        t.double().requires_grad_()
        for t in (q, torch.cat((k1, k2), 1), torch.cat((v1, v2), 1))
    ]
    scores = query.transpose(1, 2) @ key.transpose(1, 2).transpose(-1, -2) * scale
    future = torch.ones(67, 67, dtype=torch.bool).triu(1)
    scores = scores.masked_fill(
        torch.cat((future, torch.zeros_like(future)), 1), float("-inf")
    )
    masks = []
    for seed in seeds:
        rng = torch.Generator().manual_seed(int(seed))
        draws = [torch.rand(2, 2, length, 67, generator=rng) for length in (64, 3)]
        masks.append((torch.cat(draws, 2) >= dropout).double() / (1 - dropout))
    dense = (
        (scores.softmax(-1) * torch.cat(masks, -1)) @ values.transpose(1, 2)
    ).transpose(1, 2)
    reference = torch.autograd.grad(dense, (query, key, values), dy.double())
    grads = [
        sum(t[0].float() for t in tile_grads),
        torch.cat([t[1] for t in tile_grads], 1),
        torch.cat([t[2] for t in tile_grads], 1),
    ]
    torch.testing.assert_close(
        global_lse.double(), scores.logsumexp(-1), rtol=1e-6, atol=1e-6
    )
    for actual, expected in zip([merged, *grads], [dense, *reference], strict=True):
        assert (actual.double() - expected).norm() / expected.norm() < 0.01


@pytest.mark.parametrize("section", ["diagonal", "upper-triangle", "lower-triangle"])
def test_packed_ring_converts_only_the_selected_lse_tile(monkeypatch, section):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch

    from training_musa_adaptor.patches.megatron import context_parallel as cp

    native_lse = torch.empty(2, 4, 64)
    compact_lse = torch.empty(4, 96)
    full_lse, half_lse = torch.empty(4, 96), torch.empty(4, 48)
    provider = SimpleNamespace(
        _compact_varlen_lse=Mock(return_value=compact_lse),
        _expand_varlen_lse=Mock(return_value=native_lse),
        _same_api_enabled=Mock(return_value=False),
    )
    monkeypatch.setattr(cp, "musa_available", lambda: True)
    monkeypatch.setattr(cp, "te213_musa_flash_shim", lambda: True)
    monkeypatch.setattr(cp, "_packed_lse_provider", lambda _: provider)
    monkeypatch.setattr(cp, "_packed_tile", lambda *args: True)
    monkeypatch.setattr(cp, "_eligible", lambda *args: False)
    q = torch.empty(48 if section == "upper-triangle" else 96, 4, 128)
    offsets = [object(), object()]
    out, rng = object(), object()

    def forward(*args):
        return out, native_lse, rng

    monkeypatch.setitem(forward.__globals__, "is_graph_capturing", lambda: False)
    result = cp._forward(forward)(
        False, "thd", {}, None, 64, 64, q, q, q, offsets[1], None, section
    )
    assert result[0] is out and result[1] is compact_lse and result[2] is rng
    limit = 32 if section == "upper-triangle" else 64
    provider._compact_varlen_lse.assert_called_once_with(
        native_lse, offsets[1], q.size(0), limit
    )

    def backward(*args):
        return args[11], args[12]

    bwd = cp._backward(backward)
    args = (
        False,
        "thd",
        64,
        64,
        offsets,
        offsets,
        0,
        2,
        {},
        None,
        [torch.empty(0)] * 2,
        full_lse,
        half_lse,
        q,
        q,
        q,
        q,
        q,
        section,
    )
    full, half = bwd(*args)
    if section == "upper-triangle":
        assert full is full_lse and half is native_lse
    else:
        assert full is native_lse and half is half_lse
    provider._expand_varlen_lse.assert_called_once_with(
        half_lse if section == "upper-triangle" else full_lse,
        offsets[1],
        q.size(0),
        limit,
    )
    provider._same_api_enabled.return_value = True
    full, half = bwd(*args)
    assert full is full_lse and half is half_lse
    assert provider._expand_varlen_lse.call_count == 1


@pytest.mark.parametrize("mask", ["padding", "padding_causal"])
def test_direct_te_fp32_packed_segments_keep_sequence_boundaries(monkeypatch, mask):
    from contextlib import nullcontext
    from unittest.mock import Mock

    import torch.nn.functional as F

    gen = torch.Generator().manual_seed(85)
    q, k, v = [
        torch.randn(5, 2, 4, generator=gen, requires_grad=True) for _ in range(3)
    ]
    cu = torch.tensor([0, 2, 2, 5], dtype=torch.int32)
    args = dict(cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=3, max_seqlen_kv=3)
    monkeypatch.setattr(
        torch,
        "musa",
        SimpleNamespace(
            device=lambda _: nullcontext(),
            get_device_capability=lambda _: (3, 1),
            is_current_stream_capturing=lambda: False,
        ),
        raising=False,
    )
    _policy(monkeypatch, "auto")
    monkeypatch.setattr(
        attn, "_attn_mask_type_value", lambda name: SimpleNamespace(name=name)
    )
    module = _module(attn_mask_type=mask)
    original = Mock()

    def select(site, candidates, rejections, meta, call, **callbacks):
        assert site == attn._NATIVE_TE213_PATCH_ID
        assert meta.layout == "sbhd" and call.module is module
        qq, kk, vv = (t.permute(1, 2, 0, 3) for t in (call.query, call.key, call.value))
        return F.scaled_dot_product_attention(
            qq, kk, vv, is_causal=meta.mask_kind == "causal"
        ).permute(2, 0, 1, 3)

    monkeypatch.setattr(attn._ops, "select_and_run", select)
    pred = attn._native_packed_fp32(
        original, module, args, q, k, v, mask, attn._NATIVE_TE213_PATCH_ID
    )
    ids = torch.tensor([0, 0, 2, 2, 2])
    allowed = ids[:, None] == ids[None, :]
    if mask == "padding_causal":
        allowed = allowed.tril()
    ref = (
        F.scaled_dot_product_attention(
            q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), attn_mask=allowed
        )
        .transpose(0, 1)
        .reshape(5, 8)
    )
    torch.testing.assert_close(pred, ref)
    grad = torch.randn(ref.shape, generator=gen)
    for got, want in zip(
        torch.autograd.grad(pred, (q, k, v), grad),
        torch.autograd.grad(ref, (q, k, v), grad),
        strict=True,
    ):
        torch.testing.assert_close(got, want)
    original.assert_not_called()
    with pytest.raises(ValueError, match="max_seqlen"):
        attn._native_packed_fp32(
            original,
            module,
            dict(args, max_seqlen_q=1, max_seqlen_kv=1),
            q,
            k,
            v,
            mask,
            "test",
        )
    separate = dict(args, cu_seqlens_kv=cu.clone())
    assert (
        attn._native_packed_fp32(original, module, separate, q, k, v, mask, "test")
        is NotImplemented
    )
    _policy(monkeypatch, "upstream")
    assert (
        attn._native_packed_fp32(original, module, args, q, k, v, mask, "test")
        is NotImplemented
    )


@pytest.mark.parametrize("width", [16, 32, 64, 128, 256])
def test_dsa_butterflies_and_gradient_match_dense_hadamard(width):
    g = torch.Generator().manual_seed(891)
    x = (
        torch.randn(3, width, 2, generator=g)
        .to(torch.bfloat16)
        .transpose(1, 2)
        .requires_grad_()
    )
    grad = torch.randn(x.shape, generator=g).to(x.dtype)
    # An entry of a Sylvester matrix is negative exactly when the bitwise
    # product of its two indices has odd parity.
    matrix = (
        torch.tensor(
            [
                [(-1.0) ** ((i & j).bit_count()) for j in range(width)]
                for i in range(width)
            ],
            dtype=torch.float64,
        )
        * width**-0.5
    )
    from training_musa_adaptor.patches.megatron import dsa

    pred = dsa._normalized_hadamard().apply(x)
    torch.testing.assert_close(pred, (x.double() @ matrix).to(x.dtype), rtol=0, atol=0)
    got = torch.autograd.grad(pred, x, grad)[0]
    torch.testing.assert_close(
        got, (grad.double() @ matrix).to(x.dtype), rtol=0, atol=0
    )


def test_sparse_mla_forward_retains_upstream_tuning_on_cpu(monkeypatch):
    def original(
        q, kv, indices, sm_scale=None, d_v=512, block_I=64, num_stages=2, threads=256
    ):
        return q, kv, indices, sm_scale, d_v, block_I, num_stages, threads

    from training_musa_adaptor.patches.megatron import dsa

    monkeypatch.setattr(dsa, "_musa_live", lambda: True)
    monkeypatch.setattr(compat, "source_digest_matches", lambda *_: True)
    monkeypatch.setitem(original.__globals__, "HAVE_TILELANG", False)
    assert dsa._dsa_sparse_mla_forward(original) is None
    monkeypatch.setitem(original.__globals__, "HAVE_TILELANG", True)
    monkeypatch.setitem(original.__globals__, "_get_cached_kernel", None)
    monkeypatch.setitem(original.__globals__, "_normalize_sm_scale", float)
    q = torch.zeros(3, 16, 576, dtype=torch.bfloat16)
    kv = torch.zeros(5, 1, 576, dtype=q.dtype)
    idx = torch.zeros(3, 1, 64, dtype=torch.int32)
    got = dsa._dsa_sparse_mla_forward(original)(q, kv, idx, 0.17, 512, 16, 1, 64)
    assert got[0] is q and got[1] is kv and got[2] is idx
    assert got[3:] == (0.17, 512, 16, 1, 64)


def test_sparse_mla_backward_preserves_optional_delta_on_cpu(monkeypatch):
    def original(q, kv, o, do, indices, lse, sm_scale=None, delta=None):
        return q, kv, o, do, indices, lse, sm_scale, delta

    from training_musa_adaptor.patches.megatron import dsa

    monkeypatch.setattr(dsa, "_musa_live", lambda: True)
    monkeypatch.setattr(compat, "source_digest_matches", lambda *_: True)
    monkeypatch.setitem(original.__globals__, "HAVE_TILELANG", False)
    assert dsa._dsa_sparse_mla_backward(original) is None
    monkeypatch.setitem(original.__globals__, "HAVE_TILELANG", True)
    monkeypatch.setitem(original.__globals__, "_get_cached_kernel", None)
    monkeypatch.setitem(original.__globals__, "_normalize_sm_scale", float)
    wrapper = dsa._dsa_sparse_mla_backward(original)
    q, kv, indices, lse, grad, delta = [torch.empty(1) for _ in range(6)]
    result = wrapper(q, kv, None, grad, indices, lse, 0.17, delta)
    assert all(
        got is want
        for got, want in zip(result[:6], (q, kv, None, grad, indices, lse), strict=True)
    )
    assert result[6] == 0.17 and result[7] is delta


def test_dsa_indexer_backward_preserves_cpu_and_requires_tilelang(monkeypatch):
    def original(index_q, weights, index_k, topk_indices, grad_scores, use_relu=True):
        return index_q, weights, index_k, topk_indices, grad_scores, use_relu

    from training_musa_adaptor.patches.megatron import dsa

    monkeypatch.setattr(dsa, "_musa_live", lambda: True)
    monkeypatch.setattr(compat, "source_digest_matches", lambda *_: True)
    monkeypatch.setitem(original.__globals__, "HAVE_TILELANG", False)
    assert dsa._dsa_indexer_backward(original) is None
    monkeypatch.setitem(original.__globals__, "HAVE_TILELANG", True)
    monkeypatch.setitem(original.__globals__, "_get_cached_kernel", None)
    args = (
        torch.zeros(1, 8, 16),
        torch.ones(1, 8),
        torch.zeros(9, 16),
        torch.zeros(1, 7, dtype=torch.int32),
        torch.ones(1, 7),
        False,
    )
    got = dsa._dsa_indexer_backward(original)(*args)
    assert all(actual is expected for actual, expected in zip(got, args, strict=True))


def test_dsa_sparse_target_delegates_cpu_and_checks_both_source_bodies(monkeypatch):
    def original(query, key, topk_indices, softmax_scale):
        return query, key, topk_indices, softmax_scale

    kernel = object()
    monkeypatch.setitem(original.__globals__, "_get_target_kernel", kernel)
    from training_musa_adaptor.patches.megatron import dsa

    monkeypatch.setattr(dsa, "_musa_live", lambda: True)
    args = (
        torch.empty(1, 2, 576, dtype=torch.bfloat16),
        torch.empty(7, 576, dtype=torch.bfloat16),
        torch.zeros(1, 64, dtype=torch.int32),
        0.125,
    )
    result = dsa._dsa_sparse_target(original)(*args)
    assert all(
        actual is expected for actual, expected in zip(result, args, strict=True)
    )


def test_rope_audio_mixed_masks_preserve_order_and_gradients():
    import torch.nn.functional as F

    g = torch.Generator().manual_seed(91)
    qkv = [torch.randn(8, 2, 4, generator=g, requires_grad=True) for _ in range(3)]
    cu = torch.tensor([0, 2, 2, 7, 8], dtype=torch.int32)
    groups = [
        {
            "mask_type": "padding_causal",
            "window_size": (1, 0),
            "sequence_ids": torch.tensor([2, 0]),
        },
        {
            "mask_type": "padding",
            "window_size": (-1, -1),
            "sequence_ids": torch.tensor([3, 1]),
        },
    ]
    windows = attn._rope_audio_windows(groups, 4, cu.device)
    assert windows == [1, None, 1, None]
    assert attn._rope_audio_windows(groups[:1], 4, cu.device) is None
    assert attn._rope_audio_windows(groups + groups[:1], 4, cu.device) is None
    spans = attn._packed_spans(cu, None, 8)
    actual = attn._rope_audio_attention(*qkv, spans, windows)
    cpu = [v.detach().double().requires_grad_() for v in qkv]
    outputs = []
    for (start, length, _), left in zip(spans, windows, strict=True):
        if not length:
            continue
        ar = torch.arange(length)
        distance = ar[:, None] - ar
        mask = None if left is None else ((distance >= 0) & (distance <= left))
        qs = [x[start : start + length].transpose(0, 1) for x in cpu]
        outputs.append(
            F.scaled_dot_product_attention(*qs, attn_mask=mask).transpose(0, 1)
        )
    expected = torch.cat(outputs).flatten(1)
    go = torch.randn(actual.shape, generator=g)
    grad = torch.autograd.grad(actual, qkv, go)
    refs = torch.autograd.grad(expected, cpu, go.double())
    for a, b in zip([actual, *grad], [expected, *refs], strict=True):
        torch.testing.assert_close(a.double(), b, rtol=3e-5, atol=2e-6)


@pytest.mark.parametrize("heads,rows,widths", [(128, 65, [32, 32, 1]), (16, 37, [37])])
def test_sparse_target_preserves_row_order_and_zero_columns(heads, rows, widths):
    query = torch.arange(rows).bfloat16()[:, None, None].expand(rows, heads, 576)
    key = torch.arange(576).bfloat16()[None]
    indices = (
        torch.arange(rows, dtype=torch.int32)[:, None].expand(rows, 1024).contiguous()
    )
    launches = []
    keys = []

    def kernel(q, k, idx):
        launches.append(q.size(0))
        keys.append(k)
        assert q.is_contiguous() and q.shape[1:] == (heads, 640)
        assert (
            torch.count_nonzero(q[..., 576:]) == torch.count_nonzero(k[..., 576:]) == 0
        )
        assert torch.equal(k[..., :576], key)
        torch.testing.assert_close(q[:, 0, 0].float(), idx[:, 0].float())
        return q[:, 0, 0].float().unsqueeze(1)

    from training_musa_adaptor.patches.megatron import dsa

    out = dsa._run_sparse_target(kernel, query, key, indices)
    assert launches == widths and all(k is keys[0] for k in keys)
    torch.testing.assert_close(out.flatten(), torch.arange(rows).float())


@pytest.mark.parametrize("width", [7, 1024, 2048])
def test_wide_sparse_target_masks_invalid_keys_and_preserves_repeats(width):
    rng = torch.Generator().manual_seed(249)
    q = torch.randn(11, 5, 18, generator=rng).bfloat16()
    k = torch.randn(13, 18, generator=rng).bfloat16()
    ids = torch.randint(-2, 15, (11, width), generator=rng, dtype=torch.int32)
    ids[0] = -1
    ids[1, :3] = 6
    scale = 0.25
    from training_musa_adaptor.patches.megatron import dsa

    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = dsa._wide_sparse_target(q, k, ids, scale)
    expected = torch.zeros(11, width, dtype=torch.float64)
    for row in range(q.size(0)):
        valid = (ids[row] >= 0) & (ids[row] < k.size(0))
        if valid.any():
            selected = k[ids[row, valid].long()].double()
            probabilities = (q[row].double() @ selected.T * scale).softmax(-1)
            expected[row, valid] = probabilities.sum(0)
    assert result.dtype == torch.float32
    torch.testing.assert_close(result.double(), expected, rtol=2e-6, atol=1e-7)


@pytest.mark.parametrize("width", [16, 32])
def test_narrow_packed_ring_preserves_scale_and_gradient_columns(monkeypatch, width):
    from types import SimpleNamespace

    from training_musa_adaptor.patches.megatron import context_parallel as cp

    monkeypatch.setattr(cp, "musa_available", lambda: True)
    monkeypatch.setattr(cp, "te213_musa_flash_shim", lambda: True)
    monkeypatch.setattr(
        cp,
        "_packed_lse_provider",
        lambda _: SimpleNamespace(_same_api_enabled=lambda: True),
    )
    # Exercise the reviewed native ABI on CPU. Physical S5000 dispatch has its
    # own true CP2/CP4 forward/backward sweep.
    monkeypatch.setattr(
        cp,
        "_packed_tile",
        lambda provider, fa3, layout, q, opt, dimensions=(128,): q.size(-1)
        in dimensions,
    )
    monkeypatch.setattr(
        torch,
        "musa",
        SimpleNamespace(is_current_stream_capturing=lambda: False),
        raising=False,
    )
    scale = 0.173
    opts = {"softmax_scale": scale, "dropout_p": 0.0}
    q, k, v = (torch.randn(7, heads, width).bfloat16() for heads in (4, 2, 2))
    out, dy = torch.randn_like(q), torch.randn_like(q)
    lse = torch.randn(4, 7)
    offsets = torch.tensor([0, 7], dtype=torch.int32)
    rng = torch.empty(0)

    def check(t, original):
        assert t.size(-1) == 128
        assert torch.equal(t[..., :width], original)
        assert torch.count_nonzero(t[..., width:]) == 0

    def forward(*args):
        assert args[2]["softmax_scale"] == scale
        for padded, original in zip(args[6:9], (q, k, v), strict=True):
            check(padded, original)
        return args[6], lse, rng

    monkeypatch.setitem(forward.__globals__, "is_graph_capturing", lambda: False)
    y, saved_lse, saved_rng = cp._forward(forward)(
        False, "thd", opts, None, 7, 7, q, k, v, offsets, offsets, "diagonal"
    )
    assert (
        torch.equal(y, q)
        and y.is_contiguous()
        and saved_lse is lse
        and saved_rng is rng
    )

    def backward(*args):
        assert args[8]["softmax_scale"] == scale and args[11] is lse
        for padded, original in zip(args[13:18], (q, k, v, out, dy), strict=True):
            check(padded, original)
        return args[13:16]

    grads = cp._backward(backward)(
        False,
        "thd",
        7,
        7,
        [offsets] * 2,
        [offsets] * 2,
        0,
        2,
        opts,
        None,
        [rng] * 2,
        lse,
        lse,
        q,
        k,
        v,
        out,
        dy,
        "diagonal",
    )
    for grad, original in zip(grads, (q, k, v), strict=True):
        assert torch.equal(grad, original) and grad.is_contiguous()


def test_csa_repeated_kv_preserves_forward_and_sums_duplicate_rows():
    import torch

    from training_musa_adaptor.ops.row_lookup import make_stable_row_lookup
    from training_musa_adaptor.patches.megatron import attention as port

    def audited_shape(kv_flat, safe_indices):
        return kv_flat.index_select(0, safe_indices.reshape(-1))

    def other(kv_flat, safe_indices):
        return kv_flat[safe_indices]

    fn = port._with_stable_csa_lookup(audited_shape, make_stable_row_lookup(torch))
    assert port._with_stable_csa_lookup(other, make_stable_row_lookup(torch)) is None
    kv = torch.arange(20, dtype=torch.float32).reshape(5, 4).requires_grad_()
    ids = torch.tensor([[2, 4, 2, 0], [4, 2, 2, 0]])
    got = fn(kv, ids)
    torch.testing.assert_close(got, audited_shape(kv, ids), rtol=0, atol=0)
    dy = torch.arange(32, dtype=torch.float32).reshape_as(got).requires_grad_()
    (grad,) = torch.autograd.grad(got, kv, dy, create_graph=True)
    expected = torch.stack([dy[ids.flatten() == i].sum(0) for i in range(len(kv))])
    torch.testing.assert_close(grad, expected, rtol=0, atol=0)
    tangent = torch.arange(5, dtype=torch.float32)[:, None].expand_as(kv)
    (second,) = torch.autograd.grad(grad, dy, tangent)
    torch.testing.assert_close(second, tangent[ids.flatten()], rtol=0, atol=0)


def test_packed_self_attention_uses_padding_lengths_only_with_the_audited_contract(
    monkeypatch,
):
    q = torch.arange(5 * 4 * 16, dtype=torch.bfloat16).reshape(5, 4, 16)
    lengths = torch.tensor([0, 2, 5], dtype=torch.int32)
    packed = SimpleNamespace(
        qkv_format="thd", cu_seqlens_q=lengths, cu_seqlens_kv=lengths
    )
    mask = torch.zeros(1, 1, 5, 5, dtype=torch.bool)
    module = _module(training=True)
    monkeypatch.setattr(attn, "_verified_packed_te_stack", lambda: True)
    monkeypatch.setattr(
        torch,
        "musa",
        SimpleNamespace(
            get_device_capability=lambda _: (3, 1),
            is_current_stream_capturing=lambda: False,
        ),
        raising=False,
    )

    def eligible(value, kind="causal"):
        return attn._packed_self_padding_mask(module, q, q, q, value, kind, packed)

    for name in ("causal", "padding_causal", "no_mask", "padding"):
        assert eligible(mask, name) and eligible(~mask, name)
    assert not eligible(mask, "arbitrary")
    assert not eligible(mask.float()) and not eligible(mask[:, :, :-1])
    packed.cu_seqlens_kv = lengths.clone()
    assert not eligible(mask)
    packed.cu_seqlens_kv = lengths
    packed.cu_seqlens_kv_padded = lengths
    assert not eligible(mask)
    packed.cu_seqlens_kv_padded = None
    module.config.context_parallel_size = 2
    assert not eligible(mask)


@pytest.mark.parametrize("layout", ["dense", "expand", "transpose", "step"])
def test_multimodal_cp_gradient_packs_by_rank_then_batch(monkeypatch, layout):
    from training_musa_adaptor.patches.megatron import context_parallel as cp

    a = torch.arange(2 * 12 * 5).reshape(2, 12, 5).float()
    if layout == "expand":
        a = a[:, :1].expand_as(a)
    elif layout == "transpose":
        a = a.transpose(1, 2).contiguous().transpose(1, 2)
    elif layout == "step":
        a = torch.stack((a, a + 9), dim=2).flatten(1, 2)[:, ::2]
    before = a.clone()
    group = object()

    def collect(local, packed, *, group):
        assert group is expected_group
        assert packed.is_contiguous()
        torch.testing.assert_close(
            packed, torch.cat(a.chunk(3, dim=1), dim=0), rtol=0, atol=0
        )
        local.copy_(packed[2:4])

    expected_group = group
    monkeypatch.setattr(torch.distributed, "reduce_scatter_tensor", collect)
    got = cp._scatter_sequence_gradient(a, 3, group)
    torch.testing.assert_close(got, a[:, 4:8], rtol=0, atol=0)
    torch.testing.assert_close(a, before, rtol=0, atol=0)


@pytest.mark.parametrize("size", [2, 4])
def test_padded_cp_tracks_each_ranks_two_chunks(size):
    from training_musa_adaptor.patches.megatron.context_parallel import (
        _local_valid_tokens,
        _mask_packed_tokens,
    )

    lengths = (0, 3, 8, 1, 0)
    spans = (8, 8, 8, 16, 0)
    actual = torch.tensor((0, *lengths), dtype=torch.int32).cumsum(0, dtype=torch.int32)
    physical = torch.tensor((0, *spans), dtype=torch.int32).cumsum(0, dtype=torch.int32)
    for rank in range(size):
        want = []
        for span, length in zip(spans, lengths, strict=True):
            chunks = torch.tensor_split(torch.arange(span) < length, 2 * size)
            want.extend((chunks[rank], chunks[2 * size - rank - 1]))
        expected = torch.cat(want)
        valid = _local_valid_tokens(actual, physical, len(expected), size, rank)
        torch.testing.assert_close(valid, expected)
        source = torch.ones(len(valid), 3, requires_grad=True)
        output = _mask_packed_tokens(source, valid)
        (gradient,) = torch.autograd.grad(output.sum(), source)
        torch.testing.assert_close(output, expected[:, None].expand_as(source).float())
        torch.testing.assert_close(gradient, output)


def test_te220_cp_padded_selector_retries_fa2_only_on_eligible_nobackend(
    monkeypatch, stub_module
):
    from dataclasses import dataclass
    from types import SimpleNamespace

    from training_musa_adaptor.patches.megatron import context_parallel as cp

    @dataclass
    class Params:
        pad_between_seqs: bool = True
        context_parallel: bool = True
        cp_comm_type: str = "p2p"
        cp_size: int = 4
        qkv_type: object = torch.Tensor
        qkv_dtype: object = torch.bfloat16
        qkv_layout: str = "thd_thd_thd"
        attn_mask_type: str = "padding_causal"
        max_seqlen_q: int = 16
        max_seqlen_kv: int = 16
        num_tokens_q: int = 32
        num_tokens_kv: int = 32
        num_heads: int = 8
        num_gqa_groups: int = 4
        head_dim_qk: int = 64
        head_dim_v: int = 64
        attention_dropout: float = 0.0
        softcap: float = 0.0
        fp8: bool = False
        fp8_output: bool = False
        return_max_logit: bool = False
        core_attention_bias_type: str = "no_bias"
        core_attention_bias_shape: object = None
        softmax_type: str = "vanilla"
        window_size: object = (-1, 0)
        inference_params: object = None
        has_score_mod: bool = False
        cuda_graph: bool = False

    monkeypatch.setattr(cp, "musa_available", lambda: True)
    monkeypatch.setattr(cp, "te213_musa_flash_shim", lambda: True)
    monkeypatch.setattr(cp, "_packed_lse_provider", lambda _: SimpleNamespace())
    monkeypatch.setattr(
        cp, "configured_attention_selection", lambda: SimpleNamespace(policy="auto")
    )
    monkeypatch.setattr(
        torch,
        "musa",
        SimpleNamespace(get_device_capability=lambda: (3, 1)),
        raising=False,
    )
    monkeypatch.delenv("NVTE_FLASH_ATTN", raising=False)
    monkeypatch.delenv("NVTE_FLASH_ATTN_V2", raising=False)

    active_ring = SimpleNamespace(_tma_padded_ring_te220=True)
    cp_mod = stub_module(cp._TARGET, attn_forward_func_with_cp=active_ring)

    seen = []

    def original(attention_params=None):
        seen.append(attention_params.pad_between_seqs)
        if attention_params.pad_between_seqs:
            return (False, None, False, None, False, [False, False, False])
        return (True, "2.8.3.post4", False, None, False, [True, False, False])

    wrapped = cp._padded_cp_backend_selector_te220(original)
    out = wrapped(Params())
    assert out[0] is True and seen == [True, False]

    # NVTE_FLASH_ATTN=0 stays NoBackend (does not bypass explicit disable).
    seen.clear()
    monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
    out = wrapped(Params())
    assert out[0] is False and seen == [True]

    # Unsupported head_dim stays NoBackend.
    seen.clear()
    monkeypatch.delenv("NVTE_FLASH_ATTN")
    out = wrapped(Params(head_dim_qk=32, head_dim_v=32))
    assert out[0] is False and seen == [True]

    # Padded cross-attention (mismatched Q/KV sequence or token lengths) stays NoBackend.
    for bad in (
        Params(max_seqlen_q=8, max_seqlen_kv=12),
        Params(num_tokens_q=16, num_tokens_kv=24),
        Params(num_heads=7, num_gqa_groups=4),
    ):
        seen.clear()
        out = wrapped(bad)
        assert out[0] is False and seen == [True]

    # Standalone ring disabled (or uninstalled) must not admit FA2 for padded THD CP.
    seen.clear()
    cp_mod.attn_forward_func_with_cp = lambda *a, **kw: None
    out = wrapped(Params())
    assert out[0] is False and seen == [True]


def test_te220_cp_padded_ring_rejects_unhandled_padded_cross_attention(monkeypatch):
    from types import SimpleNamespace

    from training_musa_adaptor.patches.megatron import context_parallel as cp

    monkeypatch.setattr(cp, "musa_available", lambda: True)
    monkeypatch.setattr(cp, "te213_musa_flash_shim", lambda: True)
    monkeypatch.setattr(cp, "_packed_lse_provider", lambda _: SimpleNamespace())
    monkeypatch.setattr(
        cp, "configured_attention_selection", lambda: SimpleNamespace(policy="auto")
    )
    monkeypatch.setattr(
        torch,
        "musa",
        SimpleNamespace(
            get_device_capability=lambda dev=None: (3, 1),
            is_current_stream_capturing=lambda: False,
        ),
        raising=False,
    )

    called = []

    def original(
        is_training,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_kv,
        max_seqlen_q,
        max_seqlen_kv,
        cu_seqlens_q_padded,
        cu_seqlens_kv_padded,
        dropout_p,
        cp_group,
        cp_global_ranks,
        cp_stream,
        cp_comm_type,
        softmax_scale=None,
        qkv_format="bshd",
        attn_mask_type="causal",
        attn_bias_type="no_bias",
        attn_bias=None,
        deterministic=False,
        use_fused_attention=False,
        window_size=None,
        softcap=0.0,
        fp8=False,
        fp8_meta=None,
        quantizers=None,
        pad_between_seqs=False,
        use_flash_attn_3=False,
        use_flash_attn_4=False,
        softmax_type="vanilla",
        softmax_offset=None,
        fp8_output=False,
        layer_number=1,
        return_max_logit=False,
        load_balancing_strategy="dual_chunk_swap",
    ):
        called.append(True)
        return q

    wrapped = cp._padded_causal_ring_te220(original)
    assert getattr(wrapped, "_tma_padded_ring_te220", False) is True

    # Equal max_seqlen (12) and equal total padded tokens (32), but Q=[8, 12] vs KV=[12, 8].
    cu_q = torch.tensor([0, 8, 20], dtype=torch.int32)
    cu_kv = torch.tensor([0, 12, 20], dtype=torch.int32)
    cu_pad = torch.tensor([0, 16, 32], dtype=torch.int32)
    monkeypatch.setattr(cp, "_has_padded_offsets", lambda _t, lq, lk, pq, pk: True)
    fake_q = SimpleNamespace(
        device=SimpleNamespace(type="musa"),
        layout=torch.strided,
        ndim=3,
        dtype=torch.bfloat16,
        shape=(16, 4, 64),
        size=lambda i: (16, 4, 64)[i],
    )
    monkeypatch.setattr(torch, "Tensor", type(fake_q))
    with pytest.raises(RuntimeError, match="matching Q/KV sequence offsets"):
        wrapped(
            True,
            fake_q,
            fake_q,
            fake_q,
            cu_q,
            cu_kv,
            12,
            12,
            cu_pad,
            cu_pad,
            0.0,
            None,
            [0, 1],
            None,
            "p2p",
            qkv_format="thd",
            attn_mask_type="padding_causal",
            pad_between_seqs=True,
        )
    assert not called


@pytest.mark.parametrize(
    "patch_id,te_ver,musa_ver,allowed",
    [
        (
            "megatron.attention.cp-ring-dropout.backward.te220",
            "2.13.0",
            "2.13.0.post1",
            False,
        ),
        (
            "megatron.attention.cp-ring-dropout.backward.te220",
            "2.20.2+14b44a12",
            "2.13.0.post1",
            True,
        ),
        (
            "megatron.attention.cp-ring-dropout.backward.te220",
            "2.21.0",
            "2.13.0.post1",
            False,
        ),
        (
            "megatron.attention.cp-ring-dropout.forward.te220",
            "2.20.2+14b44a12",
            "2.13.0.post1",
            True,
        ),
        (
            "megatron.attention.cp-ring-padded-offsets.te220",
            "2.20.2+14b44a12",
            "2.9.0.post1",
            False,
        ),
        (
            "megatron.attention.cp-ring-padded-offsets.te220",
            "2.20.2+14b44a12",
            "2.13.0.post1+ea6d1ac",
            True,
        ),
        (
            "megatron.attention.cp-ring-padded-offsets.te220",
            "2.20.2+14b44a12",
            "2.14.0rc1",
            False,
        ),
        (
            "megatron.attention.cp-padded-selector.te220",
            "2.13.0",
            "2.13.0.post1",
            False,
        ),
        (
            "megatron.attention.cp-padded-selector.te220",
            "2.20.2+14b44a12",
            "2.13.0.post1+ea6d1ac",
            True,
        ),
        (
            "megatron.attention.cp-padded-selector.te220",
            "2.21.0",
            "2.13.0.post1+ea6d1ac",
            False,
        ),
    ],
)
def test_te220_cp_ring_gates(monkeypatch, patch_id, te_ver, musa_ver, allowed):
    from training_musa_adaptor._engine import compat
    from training_musa_adaptor.patches.megatron import context_parallel as cp

    versions = {
        "transformer_engine": te_ver,
        "transformer-engine": te_ver,
        "flash-attn": "2.8.3.post4",
        "flash_attn": "2.8.3.post4",
        "torch_musa": musa_ver,
        "torch-musa": musa_ver,
    }
    monkeypatch.setattr(compat, "distribution_version", lambda name: versions.get(name))
    spec = next(p for p in cp.PATCHES if p.id == patch_id)
    blocked = any(compat.check_version_gate(g)[0] for g in spec.version_gates)
    assert (not blocked) is allowed


def test_te_selected_local_sink_declines_on_unreadable_source(monkeypatch):
    import inspect

    monkeypatch.setattr(
        inspect, "getsourcelines", lambda fn: (_ for _ in ()).throw(OSError("no src"))
    )
    assert attn._te_selected_local_sink(lambda self: None) is None


def test_tedpa_forward_core20_force_error_reports_core20_patch_id(monkeypatch):
    from types import SimpleNamespace

    from training_musa_adaptor.ops.attention import NoCompatibleImplementation

    monkeypatch.setattr(attn, "_musa_live", lambda: True)
    monkeypatch.setattr(
        attn,
        "_frozen_selection",
        lambda: (
            SimpleNamespace(policy="force", implementations=("mate",)),
            (),
            (),
        ),
    )

    def original(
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
        return "native"

    wrapped = attn._tedpa_forward_core20(original)
    q = SimpleNamespace(device=SimpleNamespace(type="musa"))
    with pytest.raises(NoCompatibleImplementation) as exc_info:
        wrapped(
            SimpleNamespace(),
            q,
            q,
            q,
            None,
            SimpleNamespace(name="causal"),
            bf16_backward=True,
        )
    assert "megatron.te.attention.capability-dispatch.core20" in str(exc_info.value)
