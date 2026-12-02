"""Module-local MoE adapters: FP64 top-k reference and namespace forwarding."""

from types import SimpleNamespace

import pytest

from training_musa_adaptor.patches.megatron import moe as _moe

torch = pytest.importorskip("torch")


def _proxy():
    return _moe._MoeTorchProxy(torch)


@pytest.mark.parametrize("dim", [1, -1, None])
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("sorted_", [True, False])
def test_fp64_topk_matches_cpu_reference(dim, largest, sorted_):
    """The FP64 reference matches torch.topk semantics on CPU input."""
    generator = torch.Generator().manual_seed(7)
    scores = torch.rand(8, 6, dtype=torch.float64, generator=generator)
    values, indices = _moe._fp64_topk(torch, scores, 2, dim, largest, sorted_)
    expected = torch.topk(
        scores, k=2, dim=1 if dim is None else dim, largest=largest, sorted=sorted_
    )
    torch.testing.assert_close(values, expected.values)
    assert torch.equal(indices, expected.indices)
    assert values.dtype == torch.float64
    assert indices.dtype == torch.int64


def test_fp64_topk_keeps_gradients_on_the_original_tensor():
    scores = torch.rand(4, 8, dtype=torch.float64, requires_grad=True)
    values, indices = _moe._fp64_topk(torch, scores, 3, 1, True, True)
    assert values.requires_grad
    values.sum().backward()
    assert scores.grad is not None
    # Only the selected positions carry gradient.
    assert int(scores.grad.count_nonzero()) == 4 * 3


def test_proxy_adapts_only_fp64_and_forwards_the_rest(monkeypatch):
    proxy = _proxy()
    sentinel = object()
    monkeypatch.setattr(torch, "custom_kernel", lambda: sentinel, raising=False)
    # Non-float64 input uses the native kernel.
    out = proxy.topk(torch.rand(4, 8), 2, dim=1)
    expected = torch.topk(torch.rand(4, 8), 2, dim=1)  # shape contract only
    assert out.values.shape == expected.values.shape
    # Unknown attributes forward to the real namespace.
    assert proxy.custom_kernel() is sentinel
    assert proxy.zeros(2).shape == (2,)
    # out= is delegated verbatim.
    values = torch.empty(4, 2, dtype=torch.float32)
    indices = torch.empty(4, 2, dtype=torch.int64)
    proxy.topk(torch.rand(4, 8), 2, dim=1, out=(values, indices))
    assert values.abs().sum() > 0


def test_fp64_musa_input_uses_reference_path(monkeypatch):
    pytest.importorskip("torch_musa")
    if not torch.musa.is_available():
        pytest.skip("no visible MUSA device")
    scores = torch.rand(8, 6, dtype=torch.float64, device="musa", requires_grad=True)
    reference = scores.detach().cpu().requires_grad_()
    values, indices = _proxy().topk(scores, 2, dim=1)
    expected = torch.topk(reference, k=2, dim=1)
    torch.testing.assert_close(values.cpu(), expected.values)
    assert values.device.type == "musa"
    assert indices.device == scores.device
    weights = torch.arange(16, dtype=torch.float64).reshape(8, 2) / 8 + 1e-12
    values.backward(weights.to("musa"))
    expected.values.backward(weights)
    torch.testing.assert_close(scores.grad.cpu(), reference.grad, atol=0, rtol=0)


def test_topk_patch_targets_moe_utils_namespace():
    patch = next(p for p in _moe.PATCHES if p.id == "megatron.moe.topk.fp64-reference")
    assert patch.target == "megatron.core.transformer.moe.moe_utils:torch"
    assert "TopkOut" in patch.rationale


# --- P05: fused permute/unpermute demotion -------------------------------


def _permute_env(stub_module, dtype_marker="fp32"):
    calls = []

    def original(
        tokens,
        routing_map,
        probs=None,
        num_out_tokens=None,
        fused=False,
        drop_and_pad=False,
    ):
        calls.append(
            {
                "fused": fused,
                "probs": probs,
                "num_out_tokens": num_out_tokens,
                "drop_and_pad": drop_and_pad,
            }
        )
        return "permuted", None, "indices"

    reduce_op = SimpleNamespace(SUM="SUM")
    stub_module(
        "torch",
        float32="fp32",
        float64="fp64",
        float16="fp16",
        bfloat16="bf16",
        distributed=SimpleNamespace(ReduceOp=reduce_op),
        musa=SimpleNamespace(is_available=lambda: True),
    )
    stub_module("torch.distributed", ReduceOp=reduce_op)
    patch = next(
        p for p in _moe.PATCHES if p.id == "megatron.moe.permutation.unfused-musa"
    )
    wrapped = patch.replace(original)

    class Tensor:
        device = SimpleNamespace(type="musa")
        shape = (4, 2)

        def __init__(self, dtype):
            self.dtype = dtype

    return wrapped, calls, Tensor


def test_permute_demotes_fused_for_broken_dtypes(stub_module):
    wrapped, calls, Tensor = _permute_env(stub_module)
    routing_map = "map"
    assert wrapped(Tensor("fp32"), routing_map, fused=True, num_out_tokens=8) == (
        "permuted",
        None,
        "indices",
    )
    assert calls[-1] == {
        "fused": False,
        "probs": None,
        "num_out_tokens": 8,
        "drop_and_pad": False,
    }
    # float64 is broken as well
    wrapped(Tensor("fp64"), routing_map, fused=True)
    assert calls[-1]["fused"] is False
    # float16/bfloat16 keep the fused kernel
    wrapped(Tensor("fp16"), routing_map, fused=True)
    assert calls[-1]["fused"] is True
    wrapped(Tensor("bf16"), routing_map, fused=True)
    assert calls[-1]["fused"] is True
    # an explicit fused=False never gets upgraded
    wrapped(Tensor("fp32"), routing_map, fused=False)
    assert calls[-1]["fused"] is False


def test_unpermute_requires_its_permute_companion(stub_module):
    calls = []

    def original(
        tokens,
        sorted_indices,
        restore_shape,
        probs=None,
        routing_map=None,
        fused=False,
        drop_and_pad=False,
    ):
        calls.append(fused)
        return "restored"

    reduce_op = SimpleNamespace(SUM="SUM")
    stub_module(
        "torch",
        float32="fp32",
        float64="fp64",
        float16="fp16",
        bfloat16="bf16",
        distributed=SimpleNamespace(ReduceOp=reduce_op),
        musa=SimpleNamespace(is_available=lambda: True),
    )
    stub_module("torch.distributed", ReduceOp=reduce_op)
    patches = {p.id: p for p in _moe.PATCHES}
    unpermute = patches["megatron.moe.unpermutation.unfused-musa"]
    assert unpermute.requires == ("megatron.moe.permutation.unfused-musa",)

    tensor = SimpleNamespace(dtype="fp32", device=SimpleNamespace(type="musa"))
    wrapped = unpermute.replace(original)
    assert wrapped(tensor, "idx", torch.Size([4, 2]), fused=True) == "restored"
    assert calls[-1] is False


def _permute_core17_env(stub_module, default_alignment=-1):
    calls = []

    def original(
        tokens,
        routing_map,
        probs=None,
        num_out_tokens=None,
        fused=False,
        drop_and_pad=False,
        tokens_per_expert=None,
        align_size=default_alignment,
    ):
        calls.append(
            {
                "args": (),
                "kwargs": dict(
                    probs=probs,
                    num_out_tokens=num_out_tokens,
                    fused=fused,
                    drop_and_pad=drop_and_pad,
                    tokens_per_expert=tokens_per_expert,
                    align_size=align_size,
                ),
            }
        )
        return "permuted"

    reduce_op = SimpleNamespace(SUM="SUM")
    stub_module(
        "torch",
        float32="fp32",
        float64="fp64",
        float16="fp16",
        bfloat16="bf16",
        distributed=SimpleNamespace(ReduceOp=reduce_op),
        musa=SimpleNamespace(is_available=lambda: True),
    )
    stub_module("torch.distributed", ReduceOp=reduce_op)
    patch = next(
        p
        for p in _moe.PATCHES
        if p.id == "megatron.moe.permutation.unfused-musa.core17"
    )
    wrapped = patch.replace(original)

    class Tensor:
        device = SimpleNamespace(type="musa")
        shape = (4, 2)

        def __init__(self, dtype):
            self.dtype = dtype

    return wrapped, calls, Tensor


def test_permute_core17_forwards_new_kwargs_and_demotes(stub_module):
    """The core>=0.17 variant forwards tokens_per_expert/align_size untouched
    and flips only the fused keyword for broken dtypes."""
    wrapped, calls, Tensor = _permute_core17_env(stub_module)
    wrapped(
        Tensor("fp32"),
        "map",
        fused=True,
        num_out_tokens=8,
        tokens_per_expert="t",
        align_size=16,
    )
    assert calls[-1] == {
        "args": (),
        "kwargs": {
            "fused": False,
            "num_out_tokens": 8,
            "tokens_per_expert": "t",
            "align_size": 16,
            "probs": None,
            "drop_and_pad": False,
        },
    }
    # float16/bfloat16 keep the fused kernel, new kwargs still forwarded
    wrapped(Tensor("fp16"), "map", fused=True, align_size=-1)
    assert calls[-1]["kwargs"] == {
        "fused": True,
        "align_size": -1,
        "probs": None,
        "num_out_tokens": None,
        "drop_and_pad": False,
        "tokens_per_expert": None,
    }
    # a call without the fused keyword passes through untouched
    wrapped(Tensor("fp64"), "map")
    assert calls[-1] == {
        "args": (),
        "kwargs": {
            "fused": False,
            "align_size": -1,
            "probs": None,
            "num_out_tokens": None,
            "drop_and_pad": False,
            "tokens_per_expert": None,
        },
    }


def test_moe_core17_unpermute_pairs_with_its_permute_companion(stub_module):
    reduce_op = SimpleNamespace(SUM="SUM")
    stub_module(
        "torch",
        float32="fp32",
        float64="fp64",
        float16="fp16",
        bfloat16="bf16",
        distributed=SimpleNamespace(ReduceOp=reduce_op),
        musa=SimpleNamespace(is_available=lambda: True),
    )
    stub_module("torch.distributed", ReduceOp=reduce_op)
    patches = {p.id: p for p in _moe.PATCHES}
    permute = patches["megatron.moe.permutation.unfused-musa.core17"]
    unpermute = patches["megatron.moe.unpermutation.unfused-musa.core17"]
    assert unpermute.requires == (permute.id,)

    calls = []

    def original(
        permuted_tokens,
        sorted_indices,
        restore_shape,
        probs=None,
        routing_map=None,
        fused=False,
        drop_and_pad=False,
        pad_offsets=None,
    ):
        calls.append(
            dict(
                probs=probs,
                routing_map=routing_map,
                fused=fused,
                drop_and_pad=drop_and_pad,
                pad_offsets=pad_offsets,
            )
        )
        return "restored"

    fp32 = SimpleNamespace(
        dtype="fp32", device=SimpleNamespace(type="musa"), shape=(4, 2)
    )
    bf16 = SimpleNamespace(
        dtype="bf16", device=SimpleNamespace(type="musa"), shape=(4, 2)
    )
    wrapped = unpermute.replace(original)
    assert (
        wrapped(fp32, "idx", torch.Size([4, 2]), fused=True, pad_offsets="p")
        == "restored"
    )
    assert calls[-1] == {
        "fused": False,
        "pad_offsets": "p",
        "probs": None,
        "routing_map": None,
        "drop_and_pad": False,
    }
    # bfloat16 keeps the fused kernel
    wrapped(bf16, "idx", torch.Size([4, 2]), fused=True)
    assert calls[-1] == {
        "fused": True,
        "pad_offsets": None,
        "probs": None,
        "routing_map": None,
        "drop_and_pad": False,
    }


def test_moe_permutation_gates_tile_core_0_11_through_0_19():
    """The 0.11-0.16 patch and the core17 variant must tile the release
    lines: exactly one of them applies for any core in 0.11..0.19, and
    none applies on 0.20.x, where the core17 permute contract is
    source-confirmed broken (see the version_gates comment)."""
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    gates = {
        p.id: p.version_gates
        for p in _moe.PATCHES
        if p.id.startswith("megatron.moe.permutation.unfused-musa")
    }
    assert set(gates) == {
        "megatron.moe.permutation.unfused-musa",
        "megatron.moe.permutation.unfused-musa.core17",
    }
    for version in (
        "0.11.0",
        "0.13.0",
        "0.16.1",
        "0.17.0rc0.dev5",
        "0.17.0rc0",
        "0.17.0",
        "0.18.0",
        "0.19.0",
    ):
        hits = [
            pid
            for pid, specs in gates.items()
            if any(
                SpecifierSet(spec.split(" ", 1)[1], prereleases=True).contains(
                    Version(version)
                )
                for spec in specs
            )
        ]
        assert len(hits) == 1, (version, hits)
    # core_v0.20.0 breaks the core17 permute contract: permute gains
    # return_batch_invariant_inverse_map, which core_v0.20.1's a2a
    # dispatcher passes explicitly and the fixed-signature wrapper cannot
    # accept. <0.20 is a confirmed boundary; 0.20.x has no owner until a
    # core20 variant exists (known gap, tracked in the ledger).
    for version in ("0.20.0", "0.20.1"):
        hits = [
            pid
            for pid, specs in gates.items()
            if any(
                SpecifierSet(spec.split(" ", 1)[1], prereleases=True).contains(
                    Version(version)
                )
                for spec in specs
            )
        ]
        assert hits == [], (version, hits)


def test_topk_factory_does_not_probe_device_or_consume_rng(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("patch application executed a device probe")

    monkeypatch.setattr(_moe, "_musa_live", forbidden)
    monkeypatch.setattr(torch, "arange", forbidden)
    monkeypatch.setattr(torch, "topk", forbidden)
    monkeypatch.setattr(_moe._compat, "distribution_version", lambda _: "2.9.0.post1")
    state = torch.get_rng_state().clone()
    result = _moe._moe_torch_namespace(torch)
    assert isinstance(result, _moe._MoeTorchProxy)
    assert result._torch is torch
    assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize(
    "version,expected",
    [
        (None, []),
        ("2.7.0", []),
        ("2.7.1", ["megatron.moe.topk.fp64-reference"]),
        ("2.7.1.post1", ["megatron.moe.topk.fp64-reference"]),
        ("2.8.0", []),
        ("2.9.0rc1", []),
        ("2.9.0.post1", ["megatron.moe.topk.fp64-reference.torch29"]),
        ("2.9.1", ["megatron.moe.topk.fp64-reference.torch29"]),
        ("2.10.0", ["megatron.moe.topk.fp64-reference.torch29"]),
        ("2.13.0.post1", ["megatron.moe.topk.fp64-reference.torch29"]),
        ("2.14.0", []),
    ],
)
def test_topk_vendor_ranges_are_disjoint(
    engine, stub_module, monkeypatch, version, expected
):
    from dataclasses import replace

    from training_musa_adaptor._engine import compat

    versions = {
        "megatron-core": "0.16.1",
        "torch-musa": version,
        "torch": "2.9.0.post1",
    }
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    stub_module("torch_musa")
    original = object()
    target = stub_module("moe_topk_gate", torch=original)
    candidates = [
        replace(p, target="moe_topk_gate:torch", rebind_prefixes=())
        for p in _moe.PATCHES
        if p.id.startswith("megatron.moe.topk.fp64-reference")
    ]
    engine.register(candidates)
    engine.install()
    records = engine.report()["patches"]
    applied = [r["id"] for r in records if r["status"] == "applied"]
    assert applied == expected
    if not expected:
        assert target.torch is original
    for record in records:
        if record["id"] not in expected:
            assert record["status"] == "skipped"
            assert ("does not match" if version is not None else "declined") in record[
                "detail"
            ]


def test_fp64_topk_preserves_named_result():
    scores = torch.tensor([0.1, 0.3, 0.2], dtype=torch.float64)
    result = _moe._fp64_topk(torch, scores, 2, None, True, True)
    assert isinstance(result, torch.return_types.topk)
    torch.testing.assert_close(
        result.values, torch.tensor([0.3, 0.2], dtype=torch.float64)
    )
    assert result.indices.tolist() == [1, 2]


def test_fp64_musa_out_is_delegated(monkeypatch):
    from unittest.mock import Mock

    native = Mock(return_value=object())
    namespace = SimpleNamespace(float64=torch.float64, topk=native)
    scores = SimpleNamespace(dtype=torch.float64, device=SimpleNamespace(type="musa"))
    outputs = (object(), object())
    monkeypatch.setattr(_moe, "_musa_live", lambda: True)
    result = _moe._MoeTorchProxy(namespace).topk(scores, 2, out=outputs)
    native.assert_called_once_with(
        scores, 2, dim=-1, largest=True, sorted=True, out=outputs
    )
    assert result is native.return_value


# ---------------------------------------------------------------------------
# fused-router bridge (torch_musa_op_extension)
# ---------------------------------------------------------------------------
def _bridge_entry_points():
    from torch_musa_op_extension.router import (
        fused_compute_score_for_moe_aux_loss,
        fused_moe_aux_loss,
        fused_topk_with_score_function,
    )

    return (
        fused_topk_with_score_function,
        fused_moe_aux_loss,
        fused_compute_score_for_moe_aux_loss,
    )


tk_router = pytest.importorskip(
    "torch_musa_op_extension.router",
    reason="torch_musa_op_extension fused router required",
)


@pytest.fixture()
def router_bridge_live(monkeypatch):
    monkeypatch.setattr(_moe, "_musa_live", lambda: True)
    monkeypatch.setattr(
        _moe, "_torch_musa_op_extension_router_entry_points", _bridge_entry_points
    )
    return True


def test_fused_router_bridge_replaces_none_placeholder(router_bridge_live):
    """The three None placeholders become torch_musa_op_extension' implementations."""
    assert _moe._TOPK_BRIDGE(None) is _bridge_entry_points()[0]
    assert _moe._AUX_LOSS_BRIDGE(None) is _bridge_entry_points()[1]
    assert _moe._SCORE_BRIDGE(None) is _bridge_entry_points()[2]


def test_fused_router_bridge_declines_for_real_te_symbol(router_bridge_live):
    """A genuine TE>=2.7 implementation must win over the bridge."""
    sentinel = object()
    assert _moe._TOPK_BRIDGE(sentinel) is None
    assert _moe._AUX_LOSS_BRIDGE(sentinel) is None
    assert _moe._SCORE_BRIDGE(sentinel) is None


def test_fused_router_bridge_declines_without_musa(monkeypatch):
    monkeypatch.setattr(_moe, "_musa_live", lambda: False)
    monkeypatch.setattr(
        _moe, "_torch_musa_op_extension_router_entry_points", _bridge_entry_points
    )
    assert _moe._TOPK_BRIDGE(None) is None


def test_fused_router_bridge_declines_without_torch_musa_op_extension(monkeypatch):
    monkeypatch.setattr(_moe, "_musa_live", lambda: True)
    monkeypatch.setattr(
        _moe, "_torch_musa_op_extension_router_entry_points", lambda: None
    )
    assert _moe._TOPK_BRIDGE(None) is None
    assert _moe._AUX_LOSS_BRIDGE(None) is None
    assert _moe._SCORE_BRIDGE(None) is None


def test_bridged_topk_matches_megatron_reference_semantics(router_bridge_live):
    """The bridged symbol answers Megatron's keyword call with reference math.

    Megatron calls the symbol as
    ``fused_topk_with_score_function(logits=, topk=, use_pre_softmax=,
    num_groups=, group_topk=, scaling_factor=, score_function=,
    expert_bias=)`` and expects ``(routing_probs, routing_map)``; the oracle
    is Megatron's own unfused branch.
    """
    topk_fn = _moe._TOPK_BRIDGE(None)
    torch.manual_seed(0)
    logits = torch.randn(64, 8, dtype=torch.float32)

    probs, routing_map = topk_fn(
        logits=logits,
        topk=2,
        use_pre_softmax=False,
        num_groups=None,
        group_topk=None,
        scaling_factor=None,
        score_function="softmax",
        expert_bias=None,
    )
    # Megatron's unfused reference (moe_utils.topk_softmax_with_capacity).
    scores, top_indices = torch.topk(logits, k=2, dim=1)
    ref_probs_k = torch.softmax(scores, dim=-1, dtype=torch.float32).type_as(logits)
    ref_probs = torch.zeros_like(logits).scatter(1, top_indices, ref_probs_k)
    ref_map = torch.zeros_like(logits).int().scatter(1, top_indices, 1).bool()
    assert torch.equal(probs, ref_probs)
    assert torch.equal(routing_map, ref_map)


def test_bridged_aux_loss_matches_megatron_reference(router_bridge_live):
    aux_fn = _moe._AUX_LOSS_BRIDGE(None)
    torch.manual_seed(1)
    probs = torch.rand(32, 4, dtype=torch.float32)
    tokens_per_expert = torch.randint(0, 16, (4,), dtype=torch.int64)
    loss = aux_fn(
        probs=probs,
        tokens_per_expert=tokens_per_expert,
        total_num_tokens=128,
        num_experts=4,
        topk=2,
        coeff=0.01,
    )
    expected = (probs.sum(dim=0) * tokens_per_expert).sum() * (
        4 * 0.01 / (2 * 128 * 128)
    )
    torch.testing.assert_close(loss, expected, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("with_out", [False, True])
def test_topk_default_dimension_matches_native(with_out):
    scores = torch.tensor([[1.0, 3.0, 2.0], [6.0, 4.0, 5.0]])
    kwargs = {}
    if with_out:
        kwargs["out"] = (torch.empty(2, 2), torch.empty(2, 2, dtype=torch.int64))
    actual = _proxy().topk(scores, 2, **kwargs)
    expected = torch.topk(scores, 2)
    torch.testing.assert_close(actual.values, expected.values)
    assert torch.equal(actual.indices, expected.indices)


@pytest.mark.parametrize("default_alignment", [-1, 0])
def test_core17_positional_fused_and_version_default(stub_module, default_alignment):
    import inspect

    wrapped, calls, Tensor = _permute_core17_env(stub_module, default_alignment)
    assert inspect.signature(wrapped, follow_wrapped=False) == inspect.signature(
        wrapped.__wrapped__
    )
    wrapped(Tensor("fp32"), "map", None, 8, True, False, "counts", 16)
    assert calls[-1]["kwargs"]["fused"] is False
    assert calls[-1]["kwargs"]["align_size"] == 16
    wrapped(Tensor("fp16"), "map")
    assert calls[-1]["kwargs"]["align_size"] == default_alignment
    calls.clear()
    with pytest.raises(TypeError):
        wrapped(Tensor("fp32"), "map", None, 8, True, fused=True)
    assert not calls


def test_core17_unpermute_positional_fused(monkeypatch):
    monkeypatch.setattr(_moe, "_fused_permute_unsupported", lambda value: True)
    calls = []

    def original(
        permuted_tokens,
        sorted_indices,
        restore_shape,
        probs=None,
        routing_map=None,
        fused=False,
        drop_and_pad=False,
        pad_offsets=None,
    ):
        calls.append((fused, pad_offsets))
        return permuted_tokens

    wrapped = _moe._moe_unpermute_unfused_core17(original)
    value = object()
    assert (
        wrapped(value, "indices", (4, 2), None, None, True, False, "offsets") is value
    )
    assert calls == [(False, "offsets")]
