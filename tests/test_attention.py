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
        "megatron-core >=0.16,<0.20",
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
    [(None, False), ("2.12.0", False), ("2.13.0+213a232e", True), ("2.14.0", False)],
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
