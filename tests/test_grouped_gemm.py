"""Grouped GEMM reference: numerics, autograd and vendor-precedence."""

import pytest

from training_musa_adaptor.patches.megatron import grouped_gemm as _grouped_gemm

torch = pytest.importorskip("torch")


def test_gmm_matches_per_expert_matmul_reference():
    generator = torch.Generator().manual_seed(3)
    counts = [2, 0, 3]
    total = sum(counts)
    a = torch.randn(total, 5, generator=generator)
    b = torch.randn(3, 5, 4, generator=generator)
    out = _grouped_gemm.gmm(a, b, torch.tensor(counts), trans_b=False)
    assert out.shape == (total, 4)
    start = 0
    for count, weight in zip(counts, b, strict=True):
        expected = a[start : start + count] @ weight
        torch.testing.assert_close(out[start : start + count], expected)
        start += count


def test_gmm_trans_b():
    a = torch.randn(4, 3)
    b = torch.randn(2, 5, 3)  # stored as [E, N, K]; trans_b uses b^T per expert
    counts = [2, 2]
    out = _grouped_gemm.gmm(a, b, torch.tensor(counts), trans_b=True)
    assert out.shape == (4, 5)
    start = 0
    for count, weight in zip(counts, b, strict=True):
        expected = a[start : start + count] @ weight.transpose(-2, -1)
        torch.testing.assert_close(out[start : start + count], expected)
        start += count


def test_gmm_rejects_inconsistent_counts():
    a = torch.randn(4, 3)
    with pytest.raises(ValueError, match="tokens_per_expert sums"):
        _grouped_gemm.gmm(a, torch.randn(2, 3, 4), torch.tensor([1, 1]))


def test_gmm_keeps_autograd_and_empty_expert_gradients():
    a = torch.randn(5, 4, requires_grad=True)
    b = torch.randn(2, 4, 3, requires_grad=True)
    counts = torch.tensor([5, 0])
    out = _grouped_gemm.gmm(a, b, counts)
    out.sum().backward()
    assert a.grad is not None and a.grad.shape == a.shape
    # The empty expert still owns a zero gradient instead of losing the edge.
    assert b.grad is not None
    assert torch.equal(b.grad[1], torch.zeros_like(b.grad[1]))
    assert torch.count_nonzero(b.grad[0]) > 0


def test_ops_patch_declines_when_vendor_exists(monkeypatch):
    import sys

    module = types_module()
    monkeypatch.setitem(sys.modules, _grouped_gemm._UTIL, module)
    monkeypatch.setitem(module.__dict__, "grouped_gemm", object())
    assert _grouped_gemm._grouped_gemm_ops(object()) is None
    assert _grouped_gemm._grouped_gemm_is_available(object()) is None
    assert _grouped_gemm._assert_grouped_gemm_is_available(object()) is None


def types_module():
    import sys
    import types

    name = "megatron.core.transformer.moe.grouped_gemm_util"
    module = sys.modules.get(name) or types.ModuleType(name)
    return module


def test_ops_patch_installs_when_vendor_missing(monkeypatch):
    import sys
    import types

    name = _grouped_gemm._UTIL
    module = types.ModuleType(name)
    monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(module, "grouped_gemm", None, raising=False)

    ops = _grouped_gemm._grouped_gemm_ops(None)
    assert isinstance(ops, _grouped_gemm._GroupedGemmOps)
    available = _grouped_gemm._grouped_gemm_is_available(lambda: False)
    assert available() is True
    assert_fn = _grouped_gemm._assert_grouped_gemm_is_available(lambda: None)
    assert_fn()  # patched flag says available: no assertion


def test_assert_reports_when_fallback_off(monkeypatch):
    import sys
    import types

    name = _grouped_gemm._UTIL
    module = types.ModuleType(name)
    monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(module.__dict__, "grouped_gemm", None)
    monkeypatch.setitem(module.__dict__, "grouped_gemm_is_available", lambda: False)
    assert_fn = _grouped_gemm._assert_grouped_gemm_is_available(lambda: None)
    with pytest.raises(AssertionError, match="Grouped GEMM is not available"):
        assert_fn()


def test_grouped_gemm_patches_are_registered():
    ids = {p.id for p in _grouped_gemm.PATCHES}
    assert {
        "megatron.moe.grouped-gemm.torch-ops",
        "megatron.moe.grouped-gemm.available-flag",
        "megatron.moe.grouped-gemm.assert-noop",
    } <= ids
    for patch in _grouped_gemm.PATCHES:
        if patch.id in {
            "megatron.moe.grouped-gemm.available-flag",
            "megatron.moe.grouped-gemm.assert-noop",
        }:
            assert patch.requires == ("megatron.moe.grouped-gemm.torch-ops",)


@pytest.mark.parametrize("counts", [[2, 2, 0], [4], [-1, 5]])
def test_gmm_rejects_invalid_expert_partitions(counts):
    with pytest.raises(ValueError, match="tokens_per_expert"):
        _grouped_gemm.gmm(torch.randn(4, 3), torch.randn(2, 3, 5), torch.tensor(counts))


def test_gmm_zero_experts_preserves_gradient_edges():
    a = torch.empty(0, 3, requires_grad=True)
    b = torch.empty(0, 3, 5, requires_grad=True)
    output = _grouped_gemm.gmm(a, b, torch.empty(0, dtype=torch.long))
    assert output.shape == (0, 5)
    output.sum().backward()
    assert a.grad is not None
    assert b.grad is not None


@pytest.mark.parametrize("layout", ["TN", "NN", "NT"])
def test_deterministic_expert_destinations_preserve_output_storage(layout):
    rows, inner, cols = [3, 0, 5], 7, 11
    if layout == "NT":
        a = [torch.empty(count, inner) for count in rows]
        b = [torch.empty(count, cols) for count in rows]
        outputs = [torch.empty(cols, inner) for _ in rows]
        assert (
            _grouped_gemm._expert_destinations(a, b, outputs, layout, False, rows)
            is outputs
        )
    else:
        a = [
            torch.empty((cols, inner) if layout == "TN" else (inner, cols))
            for _ in rows
        ]
        b = [torch.empty(count, inner) for count in rows]
        full = torch.empty(sum(rows), cols)
        blocks = _grouped_gemm._expert_destinations(a, b, [full], layout, True, rows)
        assert [block.size(0) for block in blocks] == rows
        for idx, block in enumerate(blocks):
            block.fill_(idx + 1)
        assert torch.equal(
            full[:, 0], torch.tensor([1] * 3 + [3] * 5, dtype=full.dtype)
        )


def test_invalid_partition_and_late_shape_error_leave_outputs_untouched():
    a = [torch.empty(4, 3), torch.empty(4, 3)]
    b = [torch.empty(2, 3), torch.empty(2, 7)]
    buffer = torch.full((4, 4), 18.0)
    for sizes in ([2, -1], [2], [1, 2], [2, 2]):
        assert (
            _grouped_gemm._expert_destinations(a, b, [buffer], "TN", True, sizes)
            is None
        )
    assert torch.equal(buffer, torch.full_like(buffer, 18.0))


@pytest.mark.parametrize("decorated", [False, True])
def test_deterministic_te_grouped_binding_and_cpu_delegation(monkeypatch, decorated):
    import functools

    calls = []

    def original(*args, **kwargs):
        calls.append((args, kwargs))
        return "native"

    monkeypatch.setattr(_grouped_gemm, "musa_available", lambda: True)
    monkeypatch.setitem(
        original.__globals__,
        "general_gemm",
        lambda *args, **kwargs: pytest.fail("single GEMM on CPU"),
    )
    monkeypatch.setitem(original.__globals__, "_empty_tensor", lambda: torch.empty(0))
    target = (
        functools.update_wrapper(functools.partial(original), original)
        if decorated
        else original
    )
    wrapped = _grouped_gemm._deterministic_te_grouped(target)
    t = torch.zeros(4, 4, dtype=torch.bfloat16)
    for request in ("0", "1"):
        monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", request)
        assert (
            wrapped(
                [t],
                [t],
                [t],
                [None],
                t.dtype,
                m_splits=[4],
                grad=True,
                use_split_accumulator=True,
            )
            == "native"
        )
    assert len(calls) == 2
    assert calls[0][1]["grad"] and calls[0][1]["use_split_accumulator"]


def test_expert_precision_override_uses_effective_fuser_and_native_layout(
    monkeypatch, stub_module
):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    class Parent:
        def __init__(self):
            self.parent_called = True

    class Experts(Parent):
        def __init__(
            self, num_local_experts, config, submodules, pg_collection=None, name=None
        ):
            super().__init__()
            self.config = config
            self.linear_fc1, self.linear_fc2 = submodules
            if self.config.use_transformer_engine_op_fuser:
                assert self._is_fused_impl_supported(), "missing fused op"
            self._with_fused_impl: bool = (
                self.config.use_transformer_engine_op_fuser
                and self.linear_fc1.will_execute_quantized(is_context_quantized=True)
                and self.linear_fc2.will_execute_quantized(is_context_quantized=True)
            )
            self._use_grouped_tensor = self.config.moe_use_grouped_tensor
            self.identity = (num_local_experts, pg_collection, name)

    extension = SimpleNamespace(_TE_GROUPED_LINEAR_SUPPORTS_GROUPED_TENSOR=False)
    monkeypatch.setitem(
        sys.modules, "megatron.core.extensions.transformer_engine", extension
    )
    monkeypatch.setattr(_grouped_gemm, "musa_available", lambda: True)
    device = SimpleNamespace(
        is_available=lambda: True, get_device_capability=Mock(return_value=(3, 1))
    )
    stub_module("torch", musa=device)
    original = Experts.__init__
    wrapped = _grouped_gemm._expert_precision_override(original)
    config = SimpleNamespace(
        use_transformer_engine_op_fuser=True,
        moe_use_grouped_tensor=True,
        quant_recipe=object(),
    )
    for left, right in [(False, False), (True, False), (False, True), (True, True)]:
        model = Experts.__new__(Experts)
        model._is_fused_impl_supported = Mock(return_value=True)
        linears = [
            SimpleNamespace(will_execute_quantized=Mock(return_value=v))
            for v in (left, right)
        ]
        wrapped(model, 2, config, linears, name="experts")
        assert model.parent_called and model.identity == (2, None, "experts")
        assert model._use_grouped_tensor == model._with_fused_impl == (left and right)
        assert model._is_fused_impl_supported.call_count == int(left and right)
        assert config.moe_use_grouped_tensor

    model._is_fused_impl_supported.return_value = False
    with pytest.raises(AssertionError, match="missing fused op"):
        wrapped(model, 2, config, linears)
    linears[0].will_execute_quantized.return_value = False
    device.get_device_capability.return_value = (2, 2)
    with pytest.raises(AssertionError, match="missing fused op"):
        wrapped(model, 2, config, linears)
    device.get_device_capability.return_value = (3, 1)
    config.quant_recipe = None
    with pytest.raises(AssertionError, match="missing fused op"):
        wrapped(model, 2, config, linears)
    extension._TE_GROUPED_LINEAR_SUPPORTS_GROUPED_TENSOR = True
    assert _grouped_gemm._expert_precision_override(original) is None


def test_expert_precision_override_declines_on_unreadable_source(monkeypatch):
    import inspect
    import sys
    from types import SimpleNamespace

    def dummy_init(self):
        return None

    extension = SimpleNamespace(_TE_GROUPED_LINEAR_SUPPORTS_GROUPED_TENSOR=False)
    monkeypatch.setitem(
        sys.modules, "megatron.core.extensions.transformer_engine", extension
    )
    monkeypatch.setattr(_grouped_gemm, "musa_available", lambda: True)
    monkeypatch.setattr(
        inspect, "getsourcelines", lambda fn: (_ for _ in ()).throw(OSError("no src"))
    )
    assert _grouped_gemm._expert_precision_override(dummy_init) is None
