"""Attention ops tests: capability windows, candidates, selection (CPU-safe)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from training_musa_adaptor.ops import attention as ops

BF16 = "torch.bfloat16"
FP32 = "torch.float32"


def meta(**overrides) -> ops.AttentionMeta:
    fields = dict(
        dtype=BF16,
        dtype_mixed=False,
        device_type="musa",
        plain_tensors=True,
        heads_q=32,
        heads_kv=32,
        head_dim_qk=128,
        head_dim_v=128,
        layout="sbhd",
        batch=2,
        seq_q=512,
        seq_k=512,
        packed=False,
        mask_kind="causal",
        has_attention_mask=False,
        has_attention_bias=False,
        sliding_window=None,
        softmax_scale=None,
        has_alibi=False,
        training=False,
        dropout_p=0.0,
        may_require_backward=False,
        deterministic=False,
        cp_size=1,
        fp8=False,
        extra_outputs=False,
    )
    fields.update(overrides)
    return ops.AttentionMeta(**fields)


def supports(name: str, m: ops.AttentionMeta) -> tuple[bool, str]:
    return ops.IMPLEMENTATIONS[name].supports(m)


class TestMudnnWindow:
    def test_bf16_supported_dim(self):
        ok, _ = supports("mudnn", meta())
        assert ok

    @pytest.mark.parametrize("dtype", [FP32, "torch.float64"])
    def test_wider_dtypes_rejected(self, dtype):
        ok, reason = supports("mudnn", meta(dtype=dtype))
        assert not ok and "dtype" in reason

    def test_mixed_dtypes_rejected(self):
        ok, _ = supports("mudnn", meta(dtype_mixed=True))
        assert not ok

    @pytest.mark.parametrize("head_dim", [32, 56, 256])
    def test_head_dim_outside_forward_window(self, head_dim):
        ok, reason = supports("mudnn", meta(head_dim_qk=head_dim, head_dim_v=head_dim))
        assert not ok and "forward window" in reason

    @pytest.mark.parametrize("head_dim", [144, 168, 176, 184, 192])
    def test_backward_window_rejects_broken_dims_in_training(self, head_dim):
        ok, reason = supports(
            "mudnn",
            meta(head_dim_qk=head_dim, head_dim_v=head_dim, may_require_backward=True),
        )
        assert not ok and "backward" in reason
        # inference-only keeps the fast forward for the full window
        ok2, _ = supports("mudnn", meta(head_dim_qk=head_dim, head_dim_v=head_dim))
        assert ok2

    @pytest.mark.parametrize("safe_dim", [64, 80, 96, 112, 128, 160])
    def test_backward_safe_dims_supported_in_training(self, safe_dim):
        ok, _ = supports(
            "mudnn",
            meta(head_dim_qk=safe_dim, head_dim_v=safe_dim, may_require_backward=True),
        )
        assert ok

    def test_backward_window_rejects_mixed_dims(self):
        ok, reason = supports(
            "mudnn", meta(head_dim_qk=192, head_dim_v=128, may_require_backward=True)
        )
        assert not ok and "backward" in reason

    def test_dropout_rejected(self):
        ok, _ = supports("mudnn", meta(dropout_p=0.1))
        assert not ok

    def test_packed_rejected(self):
        ok, _ = supports("mudnn", meta(packed=True))
        assert not ok

    def test_cpu_rejected(self):
        ok, reason = supports("mudnn", meta(device_type="cpu"))
        assert not ok and "musa" in reason


class TestMateWindow:
    @pytest.fixture(autouse=True)
    def _capable_mate(self, monkeypatch):
        # Window rules only; the release-dependent backward capability has
        # its own tests below.
        monkeypatch.setattr(ops, "_mate_tilelang_backward", lambda: (True, ""))

    @pytest.mark.parametrize("head_dim", [144, 168, 176, 184, 192])
    def test_equal_broken_dims_supported(self, head_dim):
        ok, _ = supports(
            "mate",
            meta(head_dim_qk=head_dim, head_dim_v=head_dim, may_require_backward=True),
        )
        assert ok

    @pytest.mark.parametrize("dqk,dv", [(192, 128), (160, 128)])
    def test_verified_mixed_pairs_supported(self, dqk, dv):
        ok, _ = supports(
            "mate", meta(head_dim_qk=dqk, head_dim_v=dv, may_require_backward=True)
        )
        assert ok

    @pytest.mark.parametrize("dqk,dv", [(128, 64), (256, 128), (192, 160)])
    def test_unverified_mixed_pairs_rejected(self, dqk, dv):
        ok, _ = supports("mate", meta(head_dim_qk=dqk, head_dim_v=dv))
        assert not ok

    def test_inside_mudnn_safe_window_not_claimed(self):
        ok, _ = supports("mate", meta(head_dim_qk=128, head_dim_v=128))
        assert not ok

    def test_dropout_bias_mask_rejected(self):
        assert not supports("mate", meta(head_dim_qk=192, dropout_p=0.1))[0]
        assert not supports("mate", meta(head_dim_qk=192, has_attention_bias=True))[0]
        assert not supports("mate", meta(head_dim_qk=192, mask_kind="padding"))[0]
        assert not supports("mate", meta(head_dim_qk=192, mask_kind="arbitrary"))[0]

    def test_bottom_right_requires_equal_lengths(self):
        assert supports(
            "mate",
            meta(
                head_dim_qk=192, mask_kind="causal_bottom_right", seq_q=128, seq_k=128
            ),
        )[0]
        assert not supports(
            "mate",
            meta(
                head_dim_qk=192, mask_kind="causal_bottom_right", seq_q=128, seq_k=256
            ),
        )[0]

    def test_gqa_indivisibility_rejected(self):
        assert not supports("mate", meta(head_dim_qk=192, heads_q=7, heads_kv=3))[0]

    def test_unnormalized_window_encoding_rejected(self):
        """TE's (-1, 0) causal encoding must be normalized by the patch;
        the raw encoding must not reach the implementations."""
        ok, reason = supports("mate", meta(head_dim_qk=192, sliding_window=(-1, 0)))
        assert not ok and "window" in reason

    def test_packed_rejected(self):
        assert not supports("mate", meta(head_dim_qk=192, packed=True))[0]


class TestTEUnfusedWindow:
    def test_plain_dtypes_supported(self):
        assert supports("te_unfused", meta())[0]
        assert supports("te_unfused", meta(dtype=FP32))[0]

    def test_packed_rejected(self):
        assert not supports("te_unfused", meta(packed=True))[0]

    def test_cp_rejected(self):
        assert not supports("te_unfused", meta(cp_size=2))[0]

    def test_padding_without_mask_rejected(self):
        ok, _ = supports(
            "te_unfused", meta(mask_kind="padding", has_attention_mask=False)
        )
        assert not ok


class TestClosedSlots:
    def test_flash_attn_closed(self):
        ok, reason = supports("flash_attn", meta())
        assert not ok and "backward" in reason

    def test_sdpa_math_closed(self):
        ok, reason = supports("torch_sdpa_math", meta())
        assert not ok and "math" in reason


class TestResolveCandidates:
    def test_auto_default_order_with_reference_fallback(self):
        candidates, pre = ops.resolve_candidates("auto", (), "reference")
        assert [c.name for c in candidates if c.kind == "implementation"] == [
            "mudnn",
            "mate",
            "te_unfused",
        ]
        assert pre == []

    def test_auto_with_upstream_fallback_appends_original(self):
        candidates, _ = ops.resolve_candidates("auto", (), "upstream")
        assert candidates[-1].kind == "original"

    def test_auto_with_error_fallback_no_tail(self):
        candidates, _ = ops.resolve_candidates("auto", (), "error")
        assert [c.name for c in candidates] == ["mudnn", "mate"]

    def test_prefer_listed_first_then_default(self):
        candidates, pre = ops.resolve_candidates("prefer", ("mate",), "error")
        assert [c.name for c in candidates] == ["mate", "mudnn"]

    def test_prefer_unknown_recorded_and_continues(self):
        candidates, pre = ops.resolve_candidates("prefer", ("nope", "mate"), "error")
        assert ("nope", "unknown implementation") in pre
        assert [c.name for c in candidates] == ["mate", "mudnn"]

    def test_force_single(self):
        candidates, _ = ops.resolve_candidates("force", ("te_unfused",), "error")
        assert [(c.kind, c.name) for c in candidates] == [
            ("implementation", "te_unfused")
        ]

    def test_force_unknown_raises(self):
        with pytest.raises(ops.NoCompatibleImplementation):
            ops.resolve_candidates("force", ("nope",), "error")

    def test_upstream_single_original(self):
        candidates, _ = ops.resolve_candidates("upstream", (), "error")
        assert [(c.kind,) for c in candidates] == [("original",)]


class TestSelectAndRun:
    def _call(self, name):
        return SimpleNamespace(module=None, meta=meta())

    def _original(self, call):
        return "original-ran"

    def _original_supports(self, call):
        return True, ""

    def test_supports_rejected_means_run_not_called(self):
        ran = []
        impl = ops.IMPLEMENTATIONS["mate"]
        original_run = impl.run_fn
        impl.run_fn = lambda payload, call: ran.append("mate")
        try:
            candidates, pre = ops.resolve_candidates(
                "prefer", ("mate", "mudnn"), "error"
            )
            # mate cannot serve dim 128; mudnn can (fake its run too)
            mudnn = ops.IMPLEMENTATIONS["mudnn"]
            mudnn_run = mudnn.run_fn
            mudnn.run_fn = lambda payload, call: "mudnn-ran"
            try:
                result = ops.select_and_run(
                    "test",
                    candidates,
                    pre,
                    meta(),
                    self._call("x"),
                    self._original_supports,
                    self._original,
                )
            finally:
                mudnn.run_fn = mudnn_run
            assert result == "mudnn-ran"
            assert ran == []
        finally:
            impl.run_fn = original_run

    def test_execution_exception_never_retries(self):
        boom = RuntimeError("mid-kernel failure")
        mudnn = ops.IMPLEMENTATIONS["mudnn"]
        original_run = mudnn.run_fn
        mudnn.run_fn = lambda payload, call: (_ for _ in ()).throw(boom)
        try:
            candidates, _ = ops.resolve_candidates("auto", (), "reference")
            with pytest.raises(RuntimeError, match="mid-kernel"):
                ops.select_and_run(
                    "test",
                    candidates,
                    [],
                    meta(),
                    self._call("x"),
                    self._original_supports,
                    self._original,
                )
        finally:
            mudnn.run_fn = original_run

    def test_fallback_upstream_calls_original(self):
        # dim 32: nothing supports it, original does
        candidates, pre = ops.resolve_candidates("auto", (), "upstream")
        result = ops.select_and_run(
            "test",
            candidates,
            pre,
            meta(head_dim_qk=32, head_dim_v=32),
            self._call("x"),
            self._original_supports,
            self._original,
        )
        assert result == "original-ran"

    def test_nothing_applies_raises_with_reasons(self):
        candidates, pre = ops.resolve_candidates("auto", (), "error")
        with pytest.raises(ops.NoCompatibleImplementation) as excinfo:
            ops.select_and_run(
                "test",
                candidates,
                pre,
                meta(head_dim_qk=32, head_dim_v=32),
                self._call("x"),
                self._original_supports,
                self._original,
            )
        assert "mudnn" in str(excinfo.value) and "mate" in str(excinfo.value)

    def test_original_candidate_rejected_when_unsupported(self):
        candidates, _ = ops.resolve_candidates("auto", (), "upstream")
        with pytest.raises(ops.NoCompatibleImplementation) as excinfo:
            ops.select_and_run(
                "test",
                candidates,
                [],
                meta(head_dim_qk=32, head_dim_v=32),
                self._call("x"),
                lambda call: (False, "original not ok"),
                self._original,
            )
        assert "original: original not ok" in str(excinfo.value)


class TestMateBackwardCapability:
    """mate's backward serves the 144-192 window only from 0.2.5 (TileLang
    varlen backward for every head dim); 0.2.3/0.2.4 fall back to muDNN."""

    @pytest.fixture(autouse=True)
    def _fresh_cache(self):
        ops._mate_tilelang_backward.cache_clear()
        yield
        ops._mate_tilelang_backward.cache_clear()

    @pytest.mark.parametrize(
        "installed,capable",
        [
            ("0.2.3", False),
            ("0.2.4", False),
            ("0.2.5", True),
            ("0.2.6", True),
            ("0.2.7", True),
            ("0.2.8", True),
            ("0.2.8+musa", True),
            ("0.2.9", False),
            (None, False),
        ],
    )
    def test_backward_requires_a_tilelang_backward_release(
        self, monkeypatch, installed, capable
    ):
        from training_musa_adaptor._engine import compat as _compat

        monkeypatch.setattr(_compat, "distribution_version", lambda name: installed)
        ok, reason = supports(
            "mate", meta(head_dim_qk=192, head_dim_v=192, may_require_backward=True)
        )
        assert ok is capable, reason
        if not capable:
            assert ("unknown" if installed is None else installed) in reason

    def test_forward_only_calls_do_not_need_the_backward(self, monkeypatch):
        from training_musa_adaptor._engine import compat as _compat

        monkeypatch.setattr(_compat, "distribution_version", lambda name: "0.2.3")
        ok, reason = supports(
            "mate", meta(head_dim_qk=192, head_dim_v=192, may_require_backward=False)
        )
        assert ok, reason


@pytest.fixture
def te_unfused_cache_probe(monkeypatch):
    import sys
    from types import ModuleType

    from training_musa_adaptor._engine import compat

    cache = {"native_shared_cache": True}
    owner = ModuleType(
        "transformer_engine.pytorch.attention.dot_product_attention.dot_product_attention"
    )
    owner._alibi_cache = cache
    monkeypatch.setitem(sys.modules, owner.__name__, owner)
    ops._te_unfused_alibi_cache.cache_clear()
    yield compat, cache
    ops._te_unfused_alibi_cache.cache_clear()


@pytest.mark.parametrize("version", [None, "2.0.0+b260a55d"])
def test_te_unfused_preserves_legacy_three_tensor_arguments(
    monkeypatch, te_unfused_cache_probe, version
):
    compat, _cache = te_unfused_cache_probe
    monkeypatch.setattr(compat, "distribution_version", lambda _name: version)
    q, k, v = (SimpleNamespace(shape=(8, 2, 4, 128)) for _ in range(3))

    class LegacyBackend:
        def __call__(self, query_layer, key_layer, value_layer, **kwargs):
            assert (query_layer, key_layer, value_layer) == (q, k, v)
            assert kwargs["qkv_layout"] == "sbhd_sbhd_sbhd"
            return "legacy-result"

    call = SimpleNamespace(
        module=SimpleNamespace(unfused_attention=LegacyBackend()),
        query=q,
        key=k,
        value=v,
        meta=meta(),
        attention_mask=None,
        attention_bias=None,
    )
    assert ops._run_te_unfused(None, call) == "legacy-result"


def test_te213_unfused_receives_exact_native_cache(monkeypatch, te_unfused_cache_probe):
    compat, cache = te_unfused_cache_probe
    monkeypatch.setattr(compat, "distribution_version", lambda _name: "2.13.0+213a232e")
    q, k, v = (SimpleNamespace(shape=(8, 2, 4, 256)) for _ in range(3))
    error = RuntimeError("native failure must propagate")

    class Backend213:
        def __call__(self, _alibi_cache, query_layer, key_layer, value_layer, **kwargs):
            assert _alibi_cache is cache
            assert (query_layer, key_layer, value_layer) == (q, k, v)
            assert kwargs["qkv_layout"] == "sbhd_sbhd_sbhd"
            raise error

    call = SimpleNamespace(
        module=SimpleNamespace(unfused_attention=Backend213()),
        query=q,
        key=k,
        value=v,
        meta=meta(head_dim_qk=256, head_dim_v=256),
        attention_mask=None,
        attention_bias=None,
    )
    with pytest.raises(RuntimeError) as caught:
        ops._run_te_unfused(None, call)
    assert caught.value is error


class TestMateHeadDim256:
    """mate 0.2.4 and 0.2.8 run equal head dim 256 forward and backward in
    TileLang; only those releases were measured, so neighbours are not assumed."""

    @pytest.fixture(autouse=True)
    def _fresh_cache(self):
        ops._mate_d256_tilelang.cache_clear()
        yield
        ops._mate_d256_tilelang.cache_clear()

    @pytest.mark.parametrize("backward", [True, False])
    @pytest.mark.parametrize(
        "installed,capable",
        [
            ("0.2.3", False),
            ("0.2.4", True),
            ("0.2.4.post1", True),
            ("0.2.5", False),
            ("0.2.6", False),
            ("0.2.7", False),
            ("0.2.8", True),
            ("0.2.8+musa", True),
            ("0.2.9", False),
            (None, False),
        ],
    )
    def test_only_the_measured_releases_serve_256(
        self, monkeypatch, installed, capable, backward
    ):
        from training_musa_adaptor._engine import compat as _compat

        monkeypatch.setattr(_compat, "distribution_version", lambda name: installed)
        ok, reason = supports(
            "mate",
            meta(
                heads_q=16,
                heads_kv=4,
                head_dim_qk=256,
                head_dim_v=256,
                may_require_backward=backward,
            ),
        )
        assert ok is capable, reason
        if not capable:
            assert "256" in reason

    def test_other_window_rules_still_apply_to_256(self, monkeypatch):
        from training_musa_adaptor._engine import compat as _compat

        monkeypatch.setattr(_compat, "distribution_version", lambda name: "0.2.4")
        for override in (
            dict(dropout_p=0.1),
            dict(dtype="torch.float32"),
            dict(mask_kind="padding", has_attention_mask=True),
            dict(heads_q=16, heads_kv=3),
        ):
            ok, _ = supports("mate", meta(head_dim_qk=256, head_dim_v=256, **override))
            assert not ok, override

    def test_mudnn_still_declines_256(self):
        ok, _ = supports("mudnn", meta(head_dim_qk=256, head_dim_v=256))
        assert not ok


@pytest.mark.parametrize("needs_varlen", [True, False])
def test_run_mate_uses_varlen_when_the_release_requires_it(monkeypatch, needs_varlen):
    seen = {}

    def dense(q, k, v, **kwargs):
        seen.update(path="dense", kwargs=kwargs)
        return q

    def as_varlen(fn, q, k, v, **kwargs):
        seen.update(path="varlen", fn=fn, kwargs=kwargs)
        return q

    monkeypatch.setattr(ops, "mate_dense_needs_varlen", lambda q, k, v: needs_varlen)
    monkeypatch.setattr(ops, "run_mate_dense_as_varlen", as_varlen)
    monkeypatch.setattr(ops, "_mate_explicit_backends", lambda: {})
    torch = pytest.importorskip("torch")
    q = torch.zeros(5, 2, 4, 8)  # sbhd
    call = SimpleNamespace(
        module=SimpleNamespace(softmax_scale=0.5, deterministic=True),
        query=q,
        key=q,
        value=q,
        meta=meta(layout="sbhd", mask_kind="causal"),
    )
    out = ops._run_mate(dense, call)
    assert out.shape == (5, 2, 32)
    assert seen["path"] == ("varlen" if needs_varlen else "dense")
    assert seen["kwargs"] == dict(causal=True, softmax_scale=0.5, deterministic=True)
    if needs_varlen:
        assert seen["fn"] is dense


@pytest.mark.parametrize(
    "installed,expected",
    [
        ("0.2.7", {}),
        ("0.2.8", dict(backend="mutlass", bwd_backend="tilelang")),
        ("0.2.8+musa", dict(backend="mutlass", bwd_backend="tilelang")),
        ("0.2.9", {}),
        (None, {}),
    ],
)
def test_run_mate_requests_measured_backends_on_mate_028(
    monkeypatch, installed, expected
):
    from training_musa_adaptor._engine import compat as _compat

    monkeypatch.setattr(_compat, "distribution_version", lambda name: installed)
    ops._mate_explicit_backends.cache_clear()
    try:
        assert ops._mate_explicit_backends() == expected
        seen = {}

        def dense(q, k, v, **kwargs):
            seen.update(kwargs)
            return q

        monkeypatch.setattr(ops, "mate_dense_needs_varlen", lambda q, k, v: False)
        torch = pytest.importorskip("torch")
        q = torch.zeros(2, 5, 4, 8)  # bshd
        call = SimpleNamespace(
            module=SimpleNamespace(softmax_scale=None),
            query=q,
            key=q,
            value=q,
            meta=meta(layout="bshd", mask_kind="no_mask"),
        )
        ops._run_mate(dense, call)
        assert seen == dict(
            causal=False, softmax_scale=None, deterministic=False, **expected
        )
    finally:
        ops._mate_explicit_backends.cache_clear()


@pytest.mark.musa
def test_real_te_attention_with_head_dim_256_runs_on_mate():
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env
    from training_musa_adaptor._engine.compat import check_version_gate

    for name in ("torch_musa", "transformer_engine", "mate"):
        if importlib.util.find_spec(name) is None:
            pytest.skip(f"{name} unavailable")
    if check_version_gate(f"mate {ops._MATE_D256}")[0]:
        pytest.skip(f"head dim 256 is measured only on mate {ops._MATE_D256}")
    # This smoke verifies the adaptor's TE 2.13 direct-DPA mate dispatch;
    # TE 2.20+ honors its own selector and flash_attn.backends.musa routes
    # D=256 to MATE natively (patch gated to transformer_engine >=2.13,<2.14).
    if check_version_gate("transformer_engine >=2.13,<2.14")[0]:
        pytest.skip("direct TE DotProductAttention mate dispatch is gated to TE 2.13")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("mate_d256_smoke.py"))],
        env=integration_env(),
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode == 77:
        pytest.skip("no MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count('"status": "passed"') == 2
