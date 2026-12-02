# 契约要点（对应 REVIEW_2026-09-28 R1/R2/R3）:
# - SDPA 包装器保留完整位置/关键字契约（dropout_p/is_causal 位置传参不报错），
#   非 MUSA 纯透传；仅 fp32+bool mask 在 musa 上重编码；
# - 全遮蔽行语义 = bool mask 参考的精确零（前向输出与 Q/K/V 梯度），有限填充
#   全遮蔽行使用零 bias 后置零，前向/反向与 CPU 参考比较；
# - RandomSampler 归一化仅在 musa 生效：musa generator → 同种子 CPU
#   generator（序列逐位一致）；CPU/CUDA generator 与 None 原样透传；
# - scatter 仅提升 musa int32 index；原地/非原地、src/value、梯度、int64 与
#   非 MUSA 透传均有覆盖；SDPA/scatter 门控保持 torch_musa >=2.7,<2.8（实际
#   核查版本），六个补丁（sampler/short-value-pad/
#   long-right-replicate/multinomial double×2/unit-stride）门控到 <2.14
#   （2.13.0.post1 缺陷持续且修复路径已设备验证；2.14 为未核实发布边界）。
"""Operator-repair patch tests (SDPA bool mask, scatter index, sampler)."""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn.functional as F

from training_musa_adaptor.patches import PATCH_SUITES, PATCHES, SUITES
from training_musa_adaptor.patches.torch import ops as _torch_ops

SDPA_ID = "torch.ops.sdpa.fp32-bool-mask"
SCATTER_ID = "torch.ops.scatter.int32-index"
SCATTER_I_ID = "torch.ops.scatter.int32-index-inplace"
SAMPLER_ID = "torch.random-sampler.musa-cpu-generator"


def _replace(patch_id):
    patch = next(p for p in _torch_ops.PATCHES if p.id == patch_id)
    return patch.replace


@pytest.fixture(scope="module")
def torch_musa_runtime():
    runtime = pytest.importorskip("torch")
    pytest.importorskip("torch_musa")
    if not runtime.musa.is_available():
        pytest.skip("no visible MUSA device")
    pytest.importorskip("torchada")
    return runtime


# ---------------------------------------------------------------------------
# registration / gates
# ---------------------------------------------------------------------------


def test_registration_and_suite():
    ids = {p.id for p in _torch_ops.PATCHES}
    assert ids == {
        SDPA_ID,
        SCATTER_ID,
        SCATTER_I_ID,
        SAMPLER_ID,
        "torch.ops.sdpa.half-bool-mask",
        "torch.ops.sdpa.short-value-pad",
        "torch.ops.pad.long-right-replicate",
        "torch.ops.sdpa.flash-small-head-pad",
        "torch.ops.sdpa.materialize-broadcast-mask",
        "torchada.multinomial.preserve-native-rng",
        "torch.ops.multinomial.double-selection",
        "torch.ops.multinomial.double-tensor-selection",
        "torch.ops.sdpa.unit-stride-operands",
        "torch.ops.sdpa.odd-half-head-math",
        "torch.ops.sdpa.empty-additive-rows",
        "torch.ops.sdpa.fp32-single-query-math",
    }
    assert _torch_ops in SUITES["torch_ops"]
    assert all(patch in PATCHES for patch in _torch_ops.PATCHES)
    for pid in ids:
        assert PATCH_SUITES[pid] == "torch_ops"


@pytest.mark.parametrize(
    "patch_id,gate,boundary,admits_2_13",
    [
        (SDPA_ID, ("torch_musa >=2.7,<2.8",), "2.8", False),
        (SCATTER_ID, ("torch_musa >=2.7,<2.8",), "2.8", False),
        (SCATTER_I_ID, ("torch_musa >=2.7,<2.8",), "2.8", False),
        (SAMPLER_ID, ("torch_musa >=2.7,<2.14",), "2.14", True),
        (
            "torch.ops.sdpa.short-value-pad",
            ("torch_musa >=2.7.1,<2.14",),
            "2.14",
            True,
        ),
        (
            "torch.ops.pad.long-right-replicate",
            ("torch_musa >=2.7.1,<2.14",),
            "2.14",
            True,
        ),
    ],
)
def test_gates_are_scoped_to_verified_build(patch_id, gate, boundary, admits_2_13):
    patch = next(p for p in _torch_ops.PATCHES if p.id == patch_id)
    assert patch.version_gates == gate
    from training_musa_adaptor._engine import compat as _compat

    distribution, specifier = _compat.parse_version_gate(gate[0])
    spec = _compat._specifier_set(distribution, specifier)
    assert spec.contains("2.7.1")
    # Vendor policy: the sampler,
    # short-value-pad and long-right-replicate defects persist on
    # 2.13.0.post1 (device-verified), so their gates extend to <2.14 — the
    # 2.14 line is the unverified release boundary, not an audited
    # incompatibility — and the 2.8 vendor build stays admitted. The
    # SDPA/scatter fixes keep their audited narrow <2.8 scope (2.13 fixed
    # the original premises; retirement candidates, see the ledger). PEP 440
    # range checks ignore the vendor local build suffix.
    assert spec.contains("2.8.0") is admits_2_13
    assert spec.contains("2.13.0.post1") is admits_2_13
    assert spec.contains("2.13.0.post1+ea6d1ac") is admits_2_13
    assert not spec.contains(boundary)


# ---------------------------------------------------------------------------
# R1: positional / keyword contract
# ---------------------------------------------------------------------------


def test_sdpa_positional_contract_preserved_on_cpu():
    """R1 regression: (q, k, v, None, 0.0, False) must keep working after the
    wrap; on CPU the wrapper is a pure passthrough."""
    wrapped = _replace(SDPA_ID)(F.scaled_dot_product_attention)
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 2, 4, 8) for _ in range(3))
    expected = F.scaled_dot_product_attention(q, k, v, None, 0.0, False)
    out = wrapped(q, k, v, None, 0.0, False)
    assert torch.equal(out, expected)


def test_sdpa_keyword_and_extended_kwargs_on_cpu():
    wrapped = _replace(SDPA_ID)(F.scaled_dot_product_attention)
    torch.manual_seed(1)
    q = torch.randn(1, 2, 4, 8)
    k, v = (torch.randn(1, 2, 8, 8) for _ in range(2))
    mask = torch.ones(1, 2, 4, 8, dtype=torch.bool)
    expected = F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False, scale=0.5
    )
    out = wrapped(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False, scale=0.5)
    assert torch.equal(out, expected)


def test_sdpa_mask_passed_positionally_is_handled_slotwise():
    """A bool mask in the 4th positional slot is the only rewritten slot."""
    calls = {}

    def fake_original(*args, **kwargs):
        calls["args"] = args
        calls["kwargs"] = kwargs
        return "sentinel"

    wrapped = _replace(SDPA_ID)(fake_original)
    mask = torch.ones(2, 2, dtype=torch.bool)
    out = wrapped("q", "k", "v", mask, 0.5, True)
    assert out == "sentinel"
    # CPU tensors: no rewrite at all, positional shape preserved
    assert calls["args"] == ("q", "k", "v", mask, 0.5, True)
    assert calls["kwargs"] == {"scale": None, "enable_gqa": False}


def test_sdpa_non_float32_or_non_bool_untouched(monkeypatch):
    """bf16 masks and float masks are never converted (musa bf16 is correct)."""
    seen = {}

    def fake_original(*args, **kwargs):
        seen["mask"] = args[3] if len(args) >= 4 else kwargs.get("attn_mask")
        return "sentinel"

    wrapped = _replace(SDPA_ID)(fake_original)

    # fake a musa fp32 query via a stub object with the attributes the wrapper reads
    class _FakeTensor:
        dtype = torch.bfloat16
        device = types.SimpleNamespace(type="musa")

    wrapped(_FakeTensor(), "k", "v", torch.ones(2, 2, dtype=torch.bool))
    assert isinstance(seen["mask"], torch.Tensor) and seen["mask"].dtype == torch.bool

    class _FakeFP32:
        dtype = torch.float32
        device = types.SimpleNamespace(type="musa")

    float_mask = torch.zeros(2, 2)
    wrapped(_FakeFP32(), "k", "v", float_mask)
    assert seen["mask"] is float_mask


# ---------------------------------------------------------------------------
# R2: fully-masked row semantics (hardware contract)
# ---------------------------------------------------------------------------


@pytest.mark.musa
def test_sdpa_bool_mask_matches_cpu_reference_including_fully_masked(
    torch_musa_runtime,
):
    """fp32 + bool mask on musa must equal the CPU bool-mask reference:
    finite everywhere, fully-masked rows exactly zero, partial rows equal."""
    wrapped = _replace(SDPA_ID)(F.scaled_dot_product_attention)
    torch.manual_seed(0)
    q = torch.randn(1, 1, 3, 8, device="musa", dtype=torch.float32)
    k = torch.randn(1, 1, 3, 8, device="musa", dtype=torch.float32)
    v = torch.randn(1, 1, 3, 8, device="musa", dtype=torch.float32)
    mask = torch.zeros(1, 1, 3, 3, dtype=torch.bool, device="musa")
    mask[0, 0, 0, :] = False  # fully masked row
    mask[0, 0, 1, 0] = True  # partial row
    mask[0, 0, 2, :] = True  # unmasked row

    out = wrapped(q, k, v, attn_mask=mask)
    assert torch.isfinite(out).all().item()
    ref = F.scaled_dot_product_attention(
        q.cpu(), k.cpu(), v.cpu(), attn_mask=mask.cpu()
    )
    out_cpu = out.cpu()
    # (1) bool convention: fully-masked rows are exact zeros
    assert (out_cpu[0, 0, 0] == 0).all().item(), "fully-masked row must be zero"
    # (2) partial rows: identical to the native float-mask encoding on the
    # same device (the rewrite must not change partial-row math)
    neg = torch.finfo(torch.float32).min
    float_mask = torch.zeros_like(mask, dtype=torch.float32).masked_fill(~mask, neg)
    native = F.scaled_dot_product_attention(q, k, v, attn_mask=float_mask)
    # only partial rows are comparable: the native path leaves junk (uniform
    # V average) in fully-masked rows, which the wrapper zeroes by contract
    assert torch.equal(
        out[0, 0, 1:], native[0, 0, 1:]
    ), "partial rows must match the native path"
    # (3) CPU cross-check at device-numerics tolerance (musa fp32 SDPA vs CPU
    # differs by ~1e-3 relative -- the separate eager/SDPA vendor family)
    torch.testing.assert_close(out_cpu[0, 0, 1], ref[0, 0, 1], rtol=1e-2, atol=1e-3)
    torch.testing.assert_close(out_cpu[0, 0, 2], ref[0, 0, 2], rtol=1e-2, atol=1e-3)


@pytest.mark.musa
@pytest.mark.parametrize("all_masked", [False, True])
def test_sdpa_masked_gradients_match_cpu(torch_musa_runtime, all_masked):
    """Check actual Q/K/V gradients, including exact zeros, not just finiteness."""
    wrapped = _replace(SDPA_ID)(F.scaled_dot_product_attention)
    generator = torch.Generator(device="cpu").manual_seed(2)
    refs = [
        torch.randn(1, 2, 3, 8, generator=generator).requires_grad_() for _ in range(3)
    ]
    inputs = [x.detach().to("musa").requires_grad_() for x in refs]
    mask = torch.zeros(1, 1, 3, 3, dtype=torch.bool)
    if not all_masked:
        mask[..., 1, 0] = True
        mask[..., 2, :] = True
    ref = F.scaled_dot_product_attention(*refs, attn_mask=mask)
    out = wrapped(*inputs, attn_mask=mask.to("musa"))
    gradient = torch.randn(ref.shape, generator=generator)
    ref.backward(gradient)
    out.backward(gradient.to("musa"))
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-2, atol=1e-3)
    assert torch.count_nonzero(out[..., 0, :]).item() == 0
    assert torch.count_nonzero(inputs[0].grad[..., 0, :]).item() == 0
    for actual, expected in zip(inputs, refs, strict=True):
        torch.testing.assert_close(
            actual.grad.cpu(), expected.grad, rtol=1e-2, atol=1e-3
        )
        if all_masked:
            assert torch.count_nonzero(actual.grad).item() == 0


@pytest.mark.musa
def test_sdpa_left_padding_and_positional_form_on_musa(torch_musa_runtime):
    """R1 acceptance: the BridgeTower/OneFormer positional regression and the
    BERT/Arcee left-padding case both route through the fixed wrapper."""
    wrapped = _replace(SDPA_ID)(F.scaled_dot_product_attention)
    torch.manual_seed(3)
    q = torch.randn(1, 2, 6, 8, device="musa", dtype=torch.float32)
    k = torch.randn(1, 2, 6, 8, device="musa", dtype=torch.float32)
    v = torch.randn(1, 2, 6, 8, device="musa", dtype=torch.float32)
    # left padding: first two key positions masked
    mask = torch.ones(1, 1, 6, 6, dtype=torch.bool, device="musa")
    mask[..., :2] = False
    out_positional = wrapped(q, k, v, mask, 0.0, False)
    out_keyword = wrapped(q, k, v, attn_mask=mask)
    assert torch.isfinite(out_positional).all().item()
    assert torch.allclose(out_positional, out_keyword)


# ---------------------------------------------------------------------------
# R3: sampler generator normalization
# ---------------------------------------------------------------------------


def test_random_sampler_passthrough_on_cpu():
    """CPU generator / None / non-musa: the wrapped iter defers to torch."""
    from torch.utils.data.sampler import RandomSampler

    wrapped = _replace(SAMPLER_ID)(RandomSampler.__iter__)
    data = list(range(12))
    torch.manual_seed(5)
    sampler = RandomSampler(data, generator=torch.Generator().manual_seed(123))
    sampler2 = RandomSampler(data, generator=torch.Generator().manual_seed(123))
    assert list(wrapped(sampler)) == list(RandomSampler.__iter__(sampler2))


@pytest.mark.parametrize(
    "replacement,num_samples,epoch", [(False, 16, 2), (True, 20, 0)]
)
def test_real_seedable_sampler_sequence(monkeypatch, replacement, num_samples, epoch):
    pytest.importorskip("accelerate")
    from accelerate.data_loader import SeedableRandomSampler
    from torch.utils.data.sampler import RandomSampler

    def make():
        sampler = SeedableRandomSampler(
            data_source=list(range(16)),
            replacement=replacement,
            num_samples=num_samples,
            data_seed=42,
            generator=torch.Generator(device="cpu").manual_seed(42),
        )
        sampler.set_epoch(epoch)
        return sampler

    reference = make()
    expected = list(reference)  # consume before patching the base class
    wrapped = _replace(SAMPLER_ID)(RandomSampler.__iter__)
    monkeypatch.setattr(RandomSampler, "__iter__", wrapped)
    patched = make()
    assert list(patched) == expected
    assert patched.epoch == reference.epoch == epoch + 1


@pytest.mark.musa
def test_seedable_musa_generator_matches_cpu_sequence(monkeypatch, torch_musa_runtime):
    from accelerate.data_loader import SeedableRandomSampler
    from torch.utils.data.sampler import RandomSampler

    def make(device):
        return SeedableRandomSampler(
            data_source=list(range(16)),
            data_seed=42,
            generator=torch.Generator(device=device).manual_seed(42),
        )

    reference = make("cpu")
    expected = [list(reference), list(reference)]
    monkeypatch.setattr(
        RandomSampler, "__iter__", _replace(SAMPLER_ID)(RandomSampler.__iter__)
    )
    sampler = make("musa")
    assert [list(sampler), list(sampler)] == expected
    assert sampler.epoch == 2


def test_normalization_is_lazy_and_preserves_seed():
    """Normalize using the seed at first consumption, without claiming RNG-state transfer."""
    import types

    # A musa-device generator cannot be constructed on a CPU runner; the
    # wrapper reads only generator.device.type, so a duck-typed stub covers
    # the branch (real-generator behavior is covered by musa tests).
    class _FakeMusaGenerator:
        device = types.SimpleNamespace(type="musa")
        _seed = 314159

        def initial_seed(self):
            return self._seed

    class _FakeSampler:
        def __init__(self, generator):
            self.generator = generator

        def __iter__(self):
            # stand-in for torch's body: the caller consumes self.generator
            return iter(["drawn-with", str(self.generator.initial_seed())])

    wrapped = _replace(SAMPLER_ID)(_FakeSampler.__iter__)
    sampler = _FakeSampler(_FakeMusaGenerator())
    iterator = wrapped(sampler)
    assert sampler.generator.device.type == "musa"  # iter() is lazy
    sampler.generator._seed = 271828  # changes before next() must be observed
    assert list(iterator) == ["drawn-with", "271828"]
    assert sampler.generator.device.type == "cpu"
    assert sampler.generator.initial_seed() == 271828


def test_explicit_cpu_and_none_untouched():
    """R3: a caller-provided CPU generator and generator=None are never
    rewritten (the wrapper only acts on musa-device generators)."""
    from torch.utils.data.sampler import RandomSampler

    wrapped = _replace(SAMPLER_ID)(RandomSampler.__iter__)
    data = list(range(6))
    gen = torch.Generator().manual_seed(11)
    sampler = RandomSampler(data, generator=gen)
    list(wrapped(sampler))
    assert sampler.generator is gen

    sampler_none = RandomSampler(data, generator=None)
    list(wrapped(sampler_none))
    assert sampler_none.generator is None  # torch built its own inside iter


@pytest.mark.parametrize("version", ["2.7.1", "2.9.0.post1", "2.13.0.post1"])
@pytest.mark.parametrize("factory_device", ["cpu", "musa"])
def test_sampler_normalization_respects_torch29_factory(
    monkeypatch, version, factory_device
):
    from training_musa_adaptor._engine import compat

    monkeypatch.setattr(
        compat,
        "distribution_version",
        lambda name: version if name in ("torch-musa", "torch_musa") else None,
    )
    fake = lambda *a, **k: types.SimpleNamespace(
        device=types.SimpleNamespace(type=factory_device)
    )
    monkeypatch.setattr(torch, "randperm", fake)
    monkeypatch.setattr(torch, "randint", fake)
    generator = types.SimpleNamespace(
        device=types.SimpleNamespace(type="musa"), initial_seed=lambda: 1234
    )
    sampler = types.SimpleNamespace(generator=generator)

    def original(owner):
        yield owner.generator

    result = list(_replace(SAMPLER_ID)(original)(sampler))[0]
    # 2.13.0.post1 rides the same modern probe route as the 2.9 line with
    # the same probe semantics (device-verified:
    # default-musa factories keep the native musa generator pairing, so the
    # factory probe decides instead of unconditional CPU normalization).
    if version != "2.7.1" and factory_device == "musa":
        assert result is generator
    else:
        assert result.device.type == "cpu" and result.initial_seed() == 1234


def test_torch27_sampler_normalization_does_not_probe_factory(monkeypatch):
    """The legacy 2.7 path keeps its unconditional CPU normalization."""
    from training_musa_adaptor._engine import compat

    monkeypatch.setattr(
        compat,
        "distribution_version",
        lambda name: "2.7.1" if name in ("torch-musa", "torch_musa") else None,
    )
    monkeypatch.setattr(
        torch,
        "randperm",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("2.7 must not probe")),
    )
    monkeypatch.setattr(
        torch,
        "randint",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("2.7 must not probe")),
    )
    generator = types.SimpleNamespace(
        device=types.SimpleNamespace(type="musa"), initial_seed=lambda: 1234
    )
    sampler = types.SimpleNamespace(generator=generator, replacement=False)

    def original(owner):
        yield owner.generator

    result = list(_replace(SAMPLER_ID)(original)(sampler))[0]
    assert result.device.type == "cpu" and result.initial_seed() == 1234


# ---------------------------------------------------------------------------
# scatter contract
# ---------------------------------------------------------------------------


def test_scatter_int64_and_cpu_passthrough():
    """int64 indices and CPU tensors: pure passthrough (no rewrite)."""
    seen = {}

    def fake_original(self, dim, index, *args, **kwargs):
        seen["index"] = index
        return "sentinel"

    wrapped = _replace(SCATTER_ID)(fake_original)

    class _FakeTensor:
        device = types.SimpleNamespace(type="cpu")

    idx = torch.zeros(2, dtype=torch.int64)
    assert wrapped(_FakeTensor(), 0, idx) == "sentinel"
    assert seen["index"] is idx

    idx32 = torch.zeros(2, dtype=torch.int32)
    wrapped(_FakeTensor(), 0, idx32)
    assert seen["index"] is idx32  # CPU int32: untouched


def test_scatter_musa_int32_promoted(monkeypatch):
    """musa int32 index -> int64, value-preserving; src/value forms and
    in-place variant share the promotion."""
    import types

    seen = {}

    def fake_original(self, dim, index, *args, **kwargs):
        seen["index"] = index
        return "sentinel"

    class _FakeTensor:
        device = types.SimpleNamespace(type="musa")

    wrapped = _replace(SCATTER_ID)(fake_original)
    idx32 = torch.tensor([0, 1], dtype=torch.int32)
    wrapped(_FakeTensor(), 1, idx32, 0.5)
    assert seen["index"].dtype == torch.int64
    assert seen["index"].cpu().tolist() == idx32.cpu().tolist()

    wrapped_inplace = _replace(SCATTER_I_ID)(fake_original)
    wrapped_inplace(_FakeTensor(), 1, idx32, src=torch.ones(2))
    assert seen["index"].dtype == torch.int64

    # kwargs index form
    wrapped(_FakeTensor(), 1, index=idx32)
    assert seen["index"].dtype == torch.int64


@pytest.mark.parametrize("selection", ["both", "only", "disable"])
def test_scatter_binds_while_torch_root_is_initializing(
    engine, monkeypatch, selection, tmp_path
):
    import inspect

    from training_musa_adaptor._engine import compat as _compat

    specs = [p for p in _torch_ops.PATCHES if p.id in {SCATTER_ID, SCATTER_I_ID}]
    assert {p.module_name for p in specs} == {"torch._tensor"}
    originals = [inspect.getattr_static(torch.Tensor, p.attr_leaf) for p in specs]
    owned = [p.attr_leaf in vars(torch.Tensor) for p in specs]
    monkeypatch.setattr(_compat, "distribution_version", lambda name: "2.7.1")
    monkeypatch.setattr(torch.__spec__, "_initializing", True)
    if selection == "only":
        from tests.conftest import write_patch_config

        monkeypatch.setenv(
            "TRAINING_MUSA_ADAPTOR_CONFIG",
            write_patch_config(tmp_path, only=[SCATTER_ID]),
        )
    elif selection == "disable":
        monkeypatch.setenv("TRAINING_MUSA_ADAPTOR_DISABLE", SCATTER_I_ID)
    engine.register(specs)
    engine.install(eager=False)
    # Equivalent to the first watched module after torch.backends activation.
    engine._ensure_config()
    try:
        for spec, original in zip(specs, originals, strict=True):
            current = inspect.getattr_static(torch.Tensor, spec.attr_leaf)
            if spec.id == SCATTER_I_ID and selection != "both":
                assert current is original
                record = next(
                    p for p in engine.report()["patches"] if p["id"] == spec.id
                )
                assert record["status"] == "skipped"
                assert record["detail"] == "disabled by configuration"
            else:
                assert current.__wrapped__ is original
                assert engine.is_applied(spec.id)
        engine.install()
    finally:
        engine.uninstall()
    for spec, original, was_owned in zip(specs, originals, owned, strict=True):
        assert inspect.getattr_static(torch.Tensor, spec.attr_leaf) is original
        assert (spec.attr_leaf in vars(torch.Tensor)) == was_owned


@pytest.mark.musa
def test_scatter_musa_real_tensors(torch_musa_runtime):
    """Real musa tensors: int32 index scatter works and matches int64
    reference; gradient flows through src."""
    wrapped = _replace(SCATTER_ID)(torch.Tensor.scatter)
    wrapped_inplace = _replace(SCATTER_I_ID)(torch.Tensor.scatter_)
    base = torch.zeros(3, 4, device="musa")
    index32 = torch.tensor([[0, 2], [1, 2]], dtype=torch.int32, device="musa")
    src = torch.arange(4, device="musa", dtype=torch.float32).reshape(2, 2)

    # out-of-place (patched) vs int64 reference: value-identical
    copy = base.clone()
    result = wrapped(copy, 0, index32, src)
    copy_ref = base.clone()
    ref = torch.Tensor.scatter(copy_ref, 0, index32.to(torch.int64), src)
    assert torch.equal(result, ref)

    # in-place (patched) agrees with the out-of-place result
    copy_inplace = base.clone()
    wrapped_inplace(copy_inplace, 0, index32, src)
    assert torch.equal(copy_inplace, result)

    # gradient flows through src
    src_grad = torch.arange(4, device="musa", dtype=torch.float32).reshape(2, 2)
    src_grad.requires_grad_(True)
    out = wrapped(base, 0, index32, src_grad)
    out.sum().backward()
    assert src_grad.grad is not None
    assert torch.isfinite(src_grad.grad).all().item()


@pytest.mark.musa
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_sdpa_half_precision_passthrough(torch_musa_runtime, dtype):
    wrapped = _replace(SDPA_ID)(F.scaled_dot_product_attention)
    q = torch.randn(1, 2, 4, 8, device="musa", dtype=dtype)
    mask = torch.ones(1, 1, 4, 4, device="musa", dtype=torch.bool)
    mask[..., -1] = False
    expected = F.scaled_dot_product_attention(q, q, q, mask)
    actual = wrapped(q, q, q, mask)
    assert torch.isfinite(actual).all().item()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_broadcast_mask_cpu_preserves_call_and_exception():
    from unittest.mock import Mock

    original = Mock(return_value=object())
    wrapped = _torch_ops.replace_sdpa_broadcast_mask(original)
    q = torch.ones(2, 3, 5, 8)
    mask = torch.ones(1, 3, 5, 5)
    assert wrapped(q, q, q, mask, 0.1, False, scale=0.7) is original.return_value
    original.assert_called_once_with(
        q, q, q, mask, 0.1, False, scale=0.7, enable_gqa=False
    )
    original.side_effect = RuntimeError("native failure")
    with pytest.raises(RuntimeError, match="native failure"):
        wrapped(query=q, key=q, value=q, attn_mask=mask)
    assert original.call_count == 2


# The four broadcast-mask-family ids kept one audited gate declaration:
# 2.13.0.post1 native fixed the original
# premises (device-verified), so they stay narrow and are retirement
# candidates rather than window-extension candidates. unit-stride-operands
# split off — its defect persists on 2.13 (muDNN flash rejects the
# transposed-contiguous K/V layout, "Validate k stride", device-verified) —
# so its gate extends to <2.14 and it pins its own declaration here.
# Generic version-parsing semantics (vendor suffix / interval bounds) live
# in test_version_gates.py.
_BROADCAST_IDS = (
    "torch.ops.sdpa.materialize-broadcast-mask",
    "torch.ops.sdpa.odd-half-head-math",
    "torch.ops.sdpa.empty-additive-rows",
    "torch.ops.sdpa.fp32-single-query-math",
)
_BROADCAST_GATES = ("torch_musa >=2.7.1,<2.10.0",)
_UNIT_STRIDE_ID = "torch.ops.sdpa.unit-stride-operands"
_UNIT_STRIDE_GATES = ("torch_musa >=2.7.1,<2.14",)
_GATE_ROWS = tuple(
    pytest.param(patch_id, _BROADCAST_GATES, id=patch_id) for patch_id in _BROADCAST_IDS
) + (
    pytest.param(_UNIT_STRIDE_ID, _UNIT_STRIDE_GATES, id=_UNIT_STRIDE_ID),
)


@pytest.mark.parametrize("patch_id,gates", _GATE_ROWS)
def test_broadcast_mask_gate_declaration_and_apply(
    engine, stub_module, monkeypatch, patch_id, gates
):
    from dataclasses import replace
    from unittest.mock import Mock

    from training_musa_adaptor._engine import compat as _compat

    versions = {"torch": "2.7.1", "torch-musa": "2.7.1"}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    spec = next(p for p in _torch_ops.PATCHES if p.id == patch_id)
    assert spec.version_gates == gates
    old, new = object(), object()
    target = stub_module("broadcast_mask_gate_target", value=old)
    factory = Mock(return_value=new)
    engine.register(
        [replace(spec, target="broadcast_mask_gate_target:value", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "applied" and target.value is new
    factory.assert_called_once_with(old)


@pytest.mark.parametrize(
    "torch_version,musa_version,accepted",
    [
        ("2.7.1", "2.7.1", True),
        ("2.7.1+vendor", "2.7.1+vendor", True),
        ("2.7.1", "2.7.0", False),
        # musa 2.9.1 is acceptable because the broadcast-mask family gate is
        # "torch_musa >=2.7.1,<2.10.0"; the paired torch clause is not declared
        # (torch and torch_musa ship version-matched, so the musa window alone
        # carries the vendor boundary and no torch-version row can be declined).
        ("2.7.1", "2.9.1", True),
        # The family stays narrow: 2.13.0.post1 native fixed the original
        # premises (device-verified), so these ids
        # are retirement candidates rather than window-extension candidates.
        ("2.7.1", "2.13.0.post1", False),
    ],
)
def test_broadcast_mask_version_gate(
    engine, stub_module, monkeypatch, torch_version, musa_version, accepted
):
    from dataclasses import replace
    from unittest.mock import Mock

    from training_musa_adaptor._engine import compat as _compat

    versions = {"torch": torch_version, "torch-musa": musa_version}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    old, new = object(), object()
    target = stub_module("broadcast_mask_gate_target", value=old)
    factory = Mock(return_value=new)
    spec = next(p for p in _torch_ops.PATCHES if p.id == _BROADCAST_IDS[0])
    engine.register(
        [replace(spec, target="broadcast_mask_gate_target:value", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if accepted:
        assert record["status"] == "applied" and target.value is new
        factory.assert_called_once_with(old)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.value is old
        factory.assert_not_called()


@pytest.mark.parametrize(
    "musa_version,accepted",
    [
        ("2.7.1", True),
        ("2.10.0", True),
        ("2.13.0.post1", True),
        ("2.13.0.post1+ea6d1ac", True),
        ("2.13.1", True),
        ("2.7.0", False),
        ("2.14", False),
        ("2.14.0rc1", False),
    ],
)
def test_unit_stride_operands_version_gate(
    engine, stub_module, monkeypatch, musa_version, accepted
):
    from dataclasses import replace
    from unittest.mock import Mock

    from training_musa_adaptor._engine import compat as _compat

    # muDNN flash rejects the transposed-
    # contiguous K/V layout ("Validate k stride") on 2.13.0.post1
    # (device-verified), so the gate admits 2.10-2.13. 2.14 is the
    # unverified release boundary; a same-base prerelease of it stays out
    # (2.14.0rc1 is not < 2.14 under PEP 440 prerelease rules), while the
    # vendor local build suffix is ignored by range checks.
    versions = {"torch": "2.7.1", "torch-musa": musa_version}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    spec = next(p for p in _torch_ops.PATCHES if p.id == _UNIT_STRIDE_ID)
    old, new = object(), object()
    target = stub_module("unit_stride_gate_target", value=old)
    factory = Mock(return_value=new)
    engine.register(
        [replace(spec, target="unit_stride_gate_target:value", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if accepted:
        assert record["status"] == "applied" and target.value is new
        factory.assert_called_once_with(old)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.value is old
        factory.assert_not_called()


@pytest.mark.musa
def test_broadcast_mask_device_gradients():
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = Path(__file__).with_name("sdpa_broadcast_smoke.py")
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    env["PYTHONPATH"] = (
        str(script.parents[1] / "src") + os.pathsep + env.get("PYTHONPATH", "")
    )
    result = subprocess.run(
        [sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode == 77:
        pytest.skip("no visible MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count('"status": "passed"') == 13
    assert "SINGLETON:" in result.stdout


@pytest.mark.parametrize(
    "factory",
    [_torch_ops.replace_sdpa_last_dim_layout, _torch_ops.replace_sdpa_odd_half_head],
)
def test_sdpa_layout_cpu_delegates(factory):
    from unittest.mock import Mock

    original = Mock(return_value=object())
    q = torch.ones(2, 3, 4, 9)
    assert factory(original)(q, q, q, dropout_p=0.2) is original.return_value
    original.assert_called_once_with(
        q, q, q, None, 0.2, False, scale=None, enable_gqa=False
    )


def test_sdpa_layout_does_not_probe_backends_for_unaffected_inputs(monkeypatch):
    from unittest.mock import Mock

    probe = Mock(side_effect=AssertionError("irrelevant backend probe"))
    monkeypatch.setattr(torch.backends.cuda, "math_sdp_enabled", probe)
    original = Mock(return_value=object())
    q = torch.ones(1, 2, 3, 8)
    assert (
        _torch_ops.replace_sdpa_last_dim_layout(original)(q, q, q)
        is original.return_value
    )
    probe.assert_not_called()


@pytest.mark.musa
def test_sdpa_layout_device_gradients_and_autocast():
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = Path(__file__).with_name("sdpa_layout_smoke.py")
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    env["PYTHONPATH"] = (
        str(script.parents[1] / "src") + os.pathsep + env.get("PYTHONPATH", "")
    )
    result = subprocess.run(
        [sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode == 77:
        pytest.skip("no visible MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count('"status": "passed"') == 17
    assert "DELEGATION:" in result.stdout


def test_empty_additive_rows_cpu_delegates_and_order():
    from unittest.mock import Mock

    original = Mock(return_value=object())
    q = torch.ones(1, 2, 3, 4)
    mask = torch.full((1, 2, 3, 3), -float("inf"))
    wrapped = _torch_ops.replace_sdpa_empty_additive_rows(original)
    assert wrapped(q, q, q, mask, 0.2, False) is original.return_value
    original.assert_called_once_with(
        q, q, q, mask, 0.2, False, scale=None, enable_gqa=False
    )
    ids = [p.id for p in _torch_ops.PATCHES]
    assert ids.index("torch.ops.sdpa.empty-additive-rows") < ids.index(
        "torch.ops.sdpa.materialize-broadcast-mask"
    )


@pytest.mark.musa
def test_empty_additive_rows_device_reference():
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = Path(__file__).with_name("sdpa_empty_rows_smoke.py")
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    env["PYTHONPATH"] = (
        str(script.parents[1] / "src") + os.pathsep + env.get("PYTHONPATH", "")
    )
    result = subprocess.run(
        [sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode == 77:
        pytest.skip("no visible MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count('"status": "passed"') == 4
