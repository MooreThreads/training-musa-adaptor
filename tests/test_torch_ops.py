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
#   （2.13.0.post1 缺陷持续且修复路径已设备验证；2.14 为未核实发布边界）；
# - index_put_ capture 门控 >=2.13,<2.14：deterministic 开启时
#   index_put_with_sort_stub 的 muDNN 路径在 MUSA stream capture 中 err 901
#   且首个失败粘滞毒化进程（3315 用例级联）；wrapper 仅在 det ON + capture
#   内 python 调用时关-调-恢复（捕获期 host 侧选 kernel，图内不改策略），
#   其余路径原样透传；
# - solve_triangular 门控 >=2.13,<2.14：2.13 镜像 torch 无 LAPACK（CPU
#   GEMM 可用但三角求解全抛 BLAS），GDN chunk torch 体逐 chunk 求解崩溃；
#   工厂 2x2 探针在健康栈主动拒绝，包装器仅服务 out-less 左解、CPU 方阵
#   浮点、批维精确匹配的 A/B 对（逐行替换、out-of-place、保梯度），1-D B/
#   out=/right/子类/广播/非 CPU 透传原生（含原生对 1-D B 的先拒绝）。
# - linalg qr/svd 门控 >=2.13,<2.14：同根 LAPACK 缺口（镜像 build
#   torch._C.has_lapack False；geqrf/svd 的 TORCH_CHECK 分别在
#   BatchLinearAlgebraKernel.cpp :406/:1116），orthogonal_（唯一 LAPACK 步
#   linalg.qr，rwkv 73 例）与 esmfold2 Kabsch svd（6 例，driver=None）在
#   CPU 全灭；工厂只读 build 元数据（LAPACK 栈或无 numpy 主动拒绝，零
#   kernel 探针），包装器按 native_functions.yaml schema 重声明签名、仅
#   服务 CPU fp32/fp64 非空矩阵（qr 限 mode reduced/complete、svd 限
#   driver=None、grad 录制透传复现原生失败），以原生 structseq 类型返回
#   （.Q/.R/.U/.S/.Vh 与元组解包兼容）；mode='r'、半精度/复数、0 元素、
#   子类、非 CPU（musa qr 原生可用）透传。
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
        "torch.ops.sdpa.degenerate-mask-stride",
        "torch.ops.avg-pool2d-ceil-window-crop",
        "torch.ops.max-pool2d-ceil-window-crop",
        "torch.ops.index-put.capture-deterministic",
        "torch.linalg.solve-triangular.cpu-fallback",
        "torch.linalg.qr.cpu-fallback",
        "torch.linalg.svd.cpu-fallback",
        "torch.linalg.det.cpu-fallback",
        "torch.ops.bucketize.mixed-int-musa",
        "torch.ops.equal.fp8-musa",
        "torch.ops.equal.fp8-tensor-musa",
        "torch.ops.norm.empty-musa",
        "torch.ops.mean.empty-musa",
        "torch.ops.mean.empty-tensor-musa",
    }
    assert _torch_ops in SUITES["torch_ops"]
    assert all(patch in PATCHES for patch in _torch_ops.PATCHES)
    for pid in ids:
        assert PATCH_SUITES[pid] == "torch_ops"


@pytest.mark.parametrize(
    "patch_id,gate,boundary,admits_2_7,admits_2_8,admits_2_13",
    [
        (SDPA_ID, ("torch_musa >=2.7,<2.8",), "2.8", True, False, False),
        (SCATTER_ID, ("torch_musa >=2.7,<2.8",), "2.8", True, False, False),
        (SCATTER_I_ID, ("torch_musa >=2.7,<2.8",), "2.8", True, False, False),
        (SAMPLER_ID, ("torch_musa >=2.7,<2.14",), "2.14", True, True, True),
        (
            "torch.ops.sdpa.short-value-pad",
            ("torch_musa >=2.7.1,<2.14",),
            "2.14",
            True,
            True,
            True,
        ),
        (
            "torch.ops.pad.long-right-replicate",
            ("torch_musa >=2.7.1,<2.14",),
            "2.14",
            True,
            True,
            True,
        ),
        (
            "torch.ops.index-put.capture-deterministic",
            ("torch_musa >=2.13,<2.14",),
            "2.14",
            False,
            False,
            True,
        ),
    ],
)
def test_gates_are_scoped_to_verified_build(
    patch_id, gate, boundary, admits_2_7, admits_2_8, admits_2_13
):
    patch = next(p for p in _torch_ops.PATCHES if p.id == patch_id)
    assert patch.version_gates == gate
    from training_musa_adaptor._engine import compat as _compat

    distribution, specifier = _compat.parse_version_gate(gate[0])
    spec = _compat._specifier_set(distribution, specifier)
    assert spec.contains("2.7.1") is admits_2_7
    # Vendor policy: the sampler,
    # short-value-pad and long-right-replicate defects persist on
    # 2.13.0.post1 (device-verified), so their gates extend to <2.14 — the
    # 2.14 line is the unverified release boundary, not an audited
    # incompatibility — and the 2.8 vendor build stays admitted. The
    # SDPA/scatter fixes keep their audited narrow <2.8 scope (2.13 fixed
    # the original premises; retirement candidates, see the ledger). The
    # index_put capture defect enters with the post-tag 2.13-line build
    # (audited absent in tags up to 2.13.0.post1), so its floor is 2.13:
    # the official 2.13.0.post1 release is admitted harmlessly (the
    # wrapper conditions off at capture time on builds that even have the
    # deterministic branch). PEP 440 range checks ignore the vendor local
    # build suffix.
    assert spec.contains("2.8.0") is admits_2_8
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


# ---------------------------------------------------------------------------
# degenerate-mask-stride: T5 decode 退化 4-D 加性 mask 超距 stride
# ---------------------------------------------------------------------------

_DEGEN_ID = "torch.ops.sdpa.degenerate-mask-stride"
_DEGEN_GATES = ("torch_musa >=2.13,<2.14",)


def test_degenerate_mask_stride_gate_declaration_and_apply(
    engine, stub_module, monkeypatch
):
    from dataclasses import replace
    from unittest.mock import Mock

    from training_musa_adaptor._engine import compat as _compat

    versions = {"torch": "2.13.0.post1", "torch-musa": "2.13.0.post1"}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    spec = next(p for p in _torch_ops.PATCHES if p.id == _DEGEN_ID)
    assert spec.version_gates == _DEGEN_GATES
    old, new = object(), object()
    target = stub_module("degenerate_mask_gate_target", value=old)
    factory = Mock(return_value=new)
    engine.register(
        [replace(spec, target="degenerate_mask_gate_target:value", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "applied" and target.value is new
    factory.assert_called_once_with(old)


@pytest.mark.parametrize(
    "musa_version,accepted",
    [
        ("2.12.9", False),
        ("2.12.9+vendor", False),
        ("2.13.0", True),
        ("2.13.0.post1", True),
        ("2.13.0.post1+ea6d1ac", True),
        ("2.13.5", True),
        ("2.7.1", False),
        ("2.14", False),
        ("2.14.0rc1", False),
    ],
)
def test_degenerate_mask_stride_version_gate(
    engine, stub_module, monkeypatch, musa_version, accepted
):
    from dataclasses import replace
    from unittest.mock import Mock

    from training_musa_adaptor._engine import compat as _compat

    # muDNN v3500 拒绝退化超距 stride mask（2.13.0.post1 设备复现）；
    # 2.10-2.12 无本地源码可核查，下界只取已核实的 2.13 线；2.14 为
    # 未核实发布边界（同基 prerelease 2.14.0rc1 在 PEP 440 下不满足
    # < 2.14），厂商 local 后缀被区间检查忽略。
    versions = {"torch": "2.13.0.post1", "torch-musa": musa_version}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    spec = next(p for p in _torch_ops.PATCHES if p.id == _DEGEN_ID)
    old, new = object(), object()
    target = stub_module("degenerate_mask_gate_target", value=old)
    factory = Mock(return_value=new)
    engine.register(
        [replace(spec, target="degenerate_mask_gate_target:value", replace=factory)]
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


def test_degenerate_mask_stride_signature_declared():
    """§3.2：实际参数声明（co_varnames/defaults），不依赖跟随 __wrapped__ 的
    inspect.signature。"""
    wrapped = _torch_ops.replace_sdpa_degenerate_mask_stride(
        lambda *args, **kwargs: None
    )
    code = wrapped.__code__
    assert code.co_argcount == 6
    assert code.co_varnames[: code.co_argcount] == (
        "query",
        "key",
        "value",
        "attn_mask",
        "dropout_p",
        "is_causal",
    )
    assert code.co_kwonlyargcount == 2
    assert code.co_varnames[
        code.co_argcount : code.co_kwonlyargcount + code.co_argcount
    ] == (
        "scale",
        "enable_gqa",
    )
    assert wrapped.__defaults__ == (None, 0.0, False)
    assert wrapped.__kwdefaults__ == {"scale": None, "enable_gqa": False}


def test_degenerate_mask_view_relayout_semantics_on_cpu():
    """view(-1).view(shape) 语义锁定：零拷贝、值/形状/dtype 恒等、stride 归一；
    contiguous() 对该布局是 no-op（is_contiguous 忽略 size-1 维 stride）。"""
    values = torch.arange(4, dtype=torch.float32).reshape(1, 1, 4) * 1e-3
    mask = values.permute(2, 0, 1).unsqueeze(0)
    assert tuple(mask.shape) == (1, 4, 1, 1)
    assert tuple(mask.stride()) == (4, 1, 4, 4)
    assert mask.is_contiguous()
    assert mask.contiguous() is mask
    fixed = mask.view(-1).view(mask.shape)
    assert tuple(fixed.stride()) == (4, 1, 1, 1)
    assert fixed.shape == mask.shape and fixed.dtype == mask.dtype
    assert torch.equal(fixed, mask)
    assert fixed.data_ptr() == mask.data_ptr()


def test_degenerate_mask_stride_cpu_preserves_call_and_exception():
    from unittest.mock import Mock

    original = Mock(return_value=object())
    wrapped = _torch_ops.replace_sdpa_degenerate_mask_stride(original)
    q = torch.ones(2, 3, 5, 8)
    mask = torch.ones(1, 1, 3).permute(2, 0, 1).unsqueeze(0)
    assert tuple(mask.stride()) == (3, 1, 3, 3)
    assert wrapped(q, q, q, mask, 0.1, False, scale=0.7) is original.return_value
    original.assert_called_once_with(
        q, q, q, mask, 0.1, False, scale=0.7, enable_gqa=False
    )
    original.side_effect = RuntimeError("native failure")
    with pytest.raises(RuntimeError, match="native failure"):
        wrapped(query=q, key=q, value=q, attn_mask=mask)
    assert original.call_count == 2


@pytest.mark.musa
def test_degenerate_mask_stride_normalized_on_musa(torch_musa_runtime):
    """工厂命中路径：musa permute 链 mask 被 view 归一，其余实参原样传递。"""
    calls = {}

    def fake_original(*args, **kwargs):
        calls["args"] = args
        calls["kwargs"] = kwargs
        return "sentinel"

    wrapped = _torch_ops.replace_sdpa_degenerate_mask_stride(fake_original)
    query, key, value = object(), object(), object()
    mask = (torch.randn(1, 1, 4, device="musa") * 1e-3).permute(2, 0, 1).unsqueeze(0)
    assert tuple(mask.stride()) == (4, 1, 4, 4)
    assert wrapped(query, key, value, mask, 0.0, False, scale=1.0) == "sentinel"
    seen = calls["args"][3]
    assert seen is not mask
    assert tuple(seen.stride()) == (4, 1, 1, 1)
    assert torch.equal(seen, mask)
    assert calls["args"] == (query, key, value, seen, 0.0, False)
    assert calls["kwargs"] == {"scale": 1.0, "enable_gqa": False}


@pytest.mark.musa
def test_degenerate_mask_stride_passthrough_variants(torch_musa_runtime):
    """不误伤：标准排布、末维非 1、bool、3-D 与 None mask 原样透传。"""
    seen = {}

    def fake_original(*args, **kwargs):
        seen["mask"] = args[3] if len(args) >= 4 else kwargs.get("attn_mask")
        return "sentinel"

    wrapped = _torch_ops.replace_sdpa_degenerate_mask_stride(fake_original)
    query = object()
    normal = torch.randn(1, 4, 1, 1, device="musa")
    wrapped(query, query, query, normal)
    assert seen["mask"] is normal
    wide = (torch.randn(1, 2, 4, device="musa") * 1e-3).permute(2, 0, 1).unsqueeze(0)
    assert tuple(wide.shape) == (1, 4, 1, 2)
    wrapped(query, query, query, wide)
    assert seen["mask"] is wide
    boolean = (
        torch.ones(1, 1, 4, dtype=torch.bool, device="musa")
        .permute(2, 0, 1)
        .unsqueeze(0)
    )
    wrapped(query, query, query, boolean)
    assert seen["mask"] is boolean
    three_d = torch.randn(4, 1, 1, device="musa")
    wrapped(query, query, query, three_d)
    assert seen["mask"] is three_d
    wrapped(query, query, query, None, 0.0, False)
    assert seen["mask"] is None


@pytest.mark.musa
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_degenerate_mask_stride_end_to_end_on_musa(torch_musa_runtime, dtype):
    """T5 decode 形态验收：原生 math/flash 拒绝该布局，wrap 后通过且与常规
    排布 mask 的原生输出 bitwise 相等（探针 maxdiff=0.0）。原生失败断言是
    缺陷在场的哨兵：vendor 修复后触发退役评估（remove_when）。"""
    torch.manual_seed(4)
    q = torch.randn(4, 4, 1, 8, device="musa", dtype=dtype)
    k = torch.randn(4, 4, 1, 8, device="musa", dtype=dtype)
    v = torch.randn(4, 4, 1, 8, device="musa", dtype=dtype)
    values = torch.randn(1, 1, 4, device="musa", dtype=dtype) * 1e-3
    mask = values.permute(2, 0, 1).unsqueeze(0)
    assert tuple(mask.stride()) == (4, 1, 4, 4)
    with pytest.raises(RuntimeError, match="MUDNN failed"):
        F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1.0)
    wrapped = _replace(_DEGEN_ID)(F.scaled_dot_product_attention)
    out = wrapped(q, k, v, attn_mask=mask, scale=1.0)
    assert torch.isfinite(out).all().item()
    reference = F.scaled_dot_product_attention(
        q, k, v, attn_mask=values.reshape(1, 4, 1, 1), scale=1.0
    )
    assert torch.equal(out, reference)


# ---------------------------------------------------------------------------
# pooling ceil-window crop (muDNN v3500 floor-formula false rejection)
# ---------------------------------------------------------------------------

_POOL_AVG_ID = "torch.ops.avg-pool2d-ceil-window-crop"
_POOL_MAX_ID = "torch.ops.max-pool2d-ceil-window-crop"
_POOL_GATES = ("torch_musa >=2.13,<2.14",)


@pytest.mark.parametrize("patch_id", [_POOL_AVG_ID, _POOL_MAX_ID])
def test_pool_ceil_crop_gate_declaration_and_apply(
    engine, stub_module, monkeypatch, patch_id
):
    from dataclasses import replace
    from unittest.mock import Mock

    from training_musa_adaptor._engine import compat as _compat

    versions = {"torch": "2.13.0.post1", "torch-musa": "2.13.0.post1"}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    spec = next(p for p in _torch_ops.PATCHES if p.id == patch_id)
    assert spec.version_gates == _POOL_GATES
    old, new = object(), object()
    target = stub_module("pool_ceil_crop_gate_target", value=old)
    factory = Mock(return_value=new)
    engine.register(
        [replace(spec, target="pool_ceil_crop_gate_target:value", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "applied" and target.value is new
    factory.assert_called_once_with(old)


@pytest.mark.parametrize(
    "musa_version,accepted",
    [
        ("2.7.1", False),
        ("2.12.9+vendor", False),
        ("2.13.0", True),
        ("2.13.0.post1", True),
        ("2.13.0.post1+ea6d1ac", True),
        ("2.13.5", True),
        ("2.14", False),
        ("2.14.0rc1", False),
    ],
)
@pytest.mark.parametrize("patch_id", [_POOL_AVG_ID, _POOL_MAX_ID])
def test_pool_ceil_crop_version_gate(
    engine, stub_module, monkeypatch, patch_id, musa_version, accepted
):
    from dataclasses import replace
    from unittest.mock import Mock

    from training_musa_adaptor._engine import compat as _compat

    # muDNN v3500 ceil 窗口 floor 公式假拒绝（2.13.0.post1 设备复现）；
    # 2.7-2.12 线未在设备上探测（缺陷首次在 2.13 镜像栈捕获），下界只取
    # 已核实的 2.13 线；2.14 为未核实发布边界（同基 prerelease 2.14.0rc1
    # 在 PEP 440 下不满足 < 2.14），厂商 local 后缀被区间检查忽略。
    versions = {"torch": "2.13.0.post1", "torch-musa": musa_version}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    spec = next(p for p in _torch_ops.PATCHES if p.id == patch_id)
    old, new = object(), object()
    target = stub_module("pool_ceil_crop_gate_target", value=old)
    factory = Mock(return_value=new)
    engine.register(
        [replace(spec, target="pool_ceil_crop_gate_target:value", replace=factory)]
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
    "factory,expected_varnames,expected_defaults",
    [
        (
            _torch_ops.replace_avg_pool2d_ceil_window_crop,
            (
                "input",
                "kernel_size",
                "stride",
                "padding",
                "ceil_mode",
                "count_include_pad",
                "divisor_override",
            ),
            (None, 0, False, True, None),
        ),
        (
            _torch_ops.replace_max_pool2d_ceil_window_crop,
            (
                "input",
                "kernel_size",
                "stride",
                "padding",
                "dilation",
                "ceil_mode",
                "return_indices",
            ),
            (None, 0, 1, False, False),
        ),
    ],
)
def test_pool_ceil_crop_signature_declared(
    factory, expected_varnames, expected_defaults
):
    """§3.2：实际参数声明（co_varnames/defaults），不依赖跟随 __wrapped__ 的
    inspect.signature；参数名/顺序/默认值对照 torch v2.13.0.post1
    F.avg_pool2d 与 F.max_pool2d 的 docstr 声明逐参一致。"""
    wrapped = factory(lambda *args, **kwargs: None)
    code = wrapped.__code__
    assert code.co_argcount == 7
    assert code.co_varnames[: code.co_argcount] == expected_varnames
    assert code.co_kwonlyargcount == 0
    assert wrapped.__defaults__ == expected_defaults
    assert wrapped.__kwdefaults__ is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_pool_ceil_crop_equivalence_on_cpu(dtype):
    """裁剪等价数学锚（CPU 金标准）：触发维 H=5∈(k-s,k)=(4,7) 裁 7→5，
    W=9≥k=4 不裁（混合维）；ceil 越界窗口分母=有效元素数（全 1 输入出 1）。"""
    torch.manual_seed(4)
    x = torch.randn(2, 3, 5, 9).to(dtype)
    assert torch.equal(
        F.avg_pool2d(x, (7, 4), (3, 2), 0, True),
        F.avg_pool2d(x, (5, 4), (3, 2), 0, True),
    )
    assert torch.equal(
        F.max_pool2d(x, (7, 4), (3, 2), 0, 1, True),
        F.max_pool2d(x, (5, 4), (3, 2), 0, 1, True),
    )
    ones = torch.ones(1, 1, 5, 4, dtype=dtype)
    pooled = F.avg_pool2d(ones, (7, 4), (3, 4), 0, True)
    assert tuple(pooled.shape) == (1, 1, 1, 1)
    assert torch.equal(pooled, ones[:, :, :1, :1])


def test_pool_ceil_crop_divisor_override_equivalence_on_cpu():
    """divisor_override：两侧分母同（override 常数）、分子同（有效元素和）——
    裁剪不改 divisor 语义。"""
    torch.manual_seed(5)
    x = torch.randn(2, 3, 5, 9)
    assert torch.equal(
        F.avg_pool2d(x, (7, 4), (3, 2), 0, True, True, 5),
        F.avg_pool2d(x, (5, 4), (3, 2), 0, True, True, 5),
    )


def test_pool_ceil_crop_floor_invalid_window_is_rejected_on_cpu():
    """H=4 ≤ k-s=4：ceil 输出 0，PyTorch 本身拒绝——该区 patch 必须透传
    （不吞错、不试图修非法窗口）。"""
    with pytest.raises(RuntimeError, match="Output size is too small"):
        F.avg_pool2d(torch.randn(1, 1, 4, 9), (7, 3), (3, 3), 0, True)


@pytest.mark.parametrize("patch_id", [_POOL_AVG_ID, _POOL_MAX_ID])
def test_pool_ceil_crop_cpu_preserves_call_and_exception(patch_id):
    from unittest.mock import Mock

    avg = patch_id == _POOL_AVG_ID
    factory = _replace(patch_id)
    original = Mock(return_value=object())
    wrapped = factory(original)
    x = torch.randn(1, 1, 5, 9)  # 触发区形状但 CPU 设备 → 原样透传
    if avg:
        wrapped(x, (7, 4), (3, 2), 0, True)
        original.assert_called_once_with(x, (7, 4), (3, 2), 0, True, True, None)
    else:
        wrapped(x, (7, 4), (3, 2), 0, 1, True)
        original.assert_called_once_with(x, (7, 4), (3, 2), 0, 1, True, False)
    original.reset_mock()
    original.side_effect = RuntimeError("native failure")
    with pytest.raises(RuntimeError, match="native failure"):
        if avg:
            wrapped(input=x, kernel_size=(7, 4), ceil_mode=True)
        else:
            wrapped(input=x, kernel_size=(7, 4), dilation=1, ceil_mode=True)
    assert original.call_count == 1


@pytest.mark.musa
@pytest.mark.parametrize("patch_id", [_POOL_AVG_ID, _POOL_MAX_ID])
def test_pool_ceil_crop_kernel_rewritten_on_musa(torch_musa_runtime, patch_id):
    """工厂命中路径：触发维 kernel 裁到输入维（现场 (B,C,8,8)→(8,8)、混合维
    (7,4)→(5,4)），stride/ceil_mode 原样；max 的 return_indices 路径不裁。"""
    calls = {}

    def fake_original(*args, **kwargs):
        calls["args"] = args
        return "sentinel"

    wrapped = _replace(patch_id)(fake_original)
    avg = patch_id == _POOL_AVG_ID
    x = torch.randn(2, 3, 8, 8, device="musa")
    if avg:
        assert wrapped(x, 64, 64, 0, True) == "sentinel"
        assert calls["args"] == (x, (8, 8), 64, 0, True, True, None)
    else:
        assert wrapped(x, 64, 64, 0, 1, True) == "sentinel"
        assert calls["args"] == (x, (8, 8), 64, 0, 1, True, False)
        assert wrapped(x, 64, 64, 0, 1, True, True) == "sentinel"
        assert calls["args"] == (x, 64, 64, 0, 1, True, True)
    y = torch.randn(2, 3, 5, 9, device="musa")
    if avg:
        wrapped(y, (7, 4), (3, 2), 0, True)
        assert calls["args"] == (y, (5, 4), (3, 2), 0, True, True, None)
    else:
        wrapped(y, (7, 4), (3, 2), 0, 1, True)
        assert calls["args"] == (y, (5, 4), (3, 2), 0, 1, True, False)


@pytest.mark.musa
@pytest.mark.parametrize("patch_id", [_POOL_AVG_ID, _POOL_MAX_ID])
def test_pool_ceil_crop_passthrough_variants_on_musa(torch_musa_runtime, patch_id):
    """不误伤：H≥k、ceil=False、padding>0、3-D、fp64、dilation>1（max）原样
    透传（kernel 参数不被改写）。"""
    seen = {}

    def fake_original(*args, **kwargs):
        seen["args"] = args
        return "sentinel"

    wrapped = _replace(patch_id)(fake_original)
    avg = patch_id == _POOL_AVG_ID
    fits = torch.randn(2, 3, 10, 10, device="musa")
    trig = torch.randn(2, 3, 5, 9, device="musa")
    if avg:
        wrapped(fits, 3, 2, 0, True)
        assert seen["args"] == (fits, 3, 2, 0, True, True, None)
        wrapped(trig, (7, 4), (3, 2), (1, 1), True)
        assert seen["args"][1] == (7, 4)
        wrapped(trig, (7, 4), (3, 2), 0, False)
        assert seen["args"][1] == (7, 4)
    else:
        wrapped(fits, 3, 2, 0, 1, True)
        assert seen["args"] == (fits, 3, 2, 0, 1, True, False)
        wrapped(trig, (7, 4), (3, 2), 0, 2, True)
        assert seen["args"][1] == (7, 4)
        wrapped(trig, (7, 4), (3, 2), (1, 1), 1, True)
        assert seen["args"][1] == (7, 4)
        wrapped(trig, (7, 4), (3, 2), 0, 1, True, True)
        assert seen["args"][1] == (7, 4)
    three_d = torch.randn(2, 3, 8, device="musa")
    if avg:
        wrapped(three_d, 64, 64, 0, True)
    else:
        wrapped(three_d, 64, 64, 0, 1, True)
    assert seen["args"][1] == 64
    double = torch.randn(2, 3, 8, 8, device="musa", dtype=torch.float64)
    if avg:
        wrapped(double, 64, 64, 0, True)
    else:
        wrapped(double, 64, 64, 0, 1, True)
    assert seen["args"][1] == 64


@pytest.mark.musa
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_pool_avg_ceil_crop_end_to_end_on_musa(torch_musa_runtime, dtype):
    """触发区端到端：原生调用 MUDNN failed（缺陷在场哨兵，vendor 修复后触发
    退役评估）；wrap 后与手动裁剪原生调用 bitwise 相等，与 CPU 金标准一致
    （fp16/bf16 探针 bitwise=0；fp32 设备求和顺序差异，探针 maxdiff 6e-11）。"""
    torch.manual_seed(4)
    x = torch.randn(2, 3, 5, 9, device="musa", dtype=dtype)
    with pytest.raises(RuntimeError, match="MUDNN failed"):
        F.avg_pool2d(x, (7, 4), (3, 2), 0, True)
    wrapped = _replace(_POOL_AVG_ID)(F.avg_pool2d)
    out = wrapped(x, (7, 4), (3, 2), 0, True)
    manual = F.avg_pool2d(x, (5, 4), (3, 2), 0, True)
    assert torch.equal(out, manual)
    ref = F.avg_pool2d(x.detach().to("cpu"), (7, 4), (3, 2), 0, True).to("musa")
    if dtype is torch.float32:
        torch.testing.assert_close(out, ref)
    else:
        assert torch.equal(out, ref)


@pytest.mark.musa
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_pool_max_ceil_crop_end_to_end_on_musa(torch_musa_runtime, dtype):
    """max 触发区端到端：MUDNN failed 哨兵 + 修复输出与手动裁剪原生调用、
    CPU 金标准双双 bitwise 相等（max 全 dtype 探针 maxdiff=0）。"""
    torch.manual_seed(4)
    x = torch.randn(2, 3, 5, 9, device="musa", dtype=dtype)
    with pytest.raises(RuntimeError, match="MUDNN failed"):
        F.max_pool2d(x, (7, 4), (3, 2), 0, 1, True)
    wrapped = _replace(_POOL_MAX_ID)(F.max_pool2d)
    out = wrapped(x, (7, 4), (3, 2), 0, 1, True)
    manual = F.max_pool2d(x, (5, 4), (3, 2), 0, 1, True)
    assert torch.equal(out, manual)
    ref = F.max_pool2d(x.detach().to("cpu"), (7, 4), (3, 2), 0, 1, True).to("musa")
    assert torch.equal(out, ref)


@pytest.mark.musa
def test_pool_ceil_crop_gradients_on_musa(torch_musa_runtime):
    """梯度窗口同步裁剪：wrap 反向梯度 == 手动裁剪原生调用反向梯度（bitwise，
    覆盖 43 用例中 test_training/test_save_load 的反向路径）。"""
    torch.manual_seed(7)
    base = torch.randn(2, 3, 5, 9, device="musa")

    x1 = base.clone().requires_grad_(True)
    wrapped_avg = _replace(_POOL_AVG_ID)(F.avg_pool2d)
    wrapped_avg(x1, (7, 4), (3, 2), 0, True).sum().backward()
    x2 = base.clone().requires_grad_(True)
    F.avg_pool2d(x2, (5, 4), (3, 2), 0, True).sum().backward()
    assert torch.equal(x1.grad, x2.grad)

    x3 = base.clone().requires_grad_(True)
    wrapped_max = _replace(_POOL_MAX_ID)(F.max_pool2d)
    wrapped_max(x3, (7, 4), (3, 2), 0, 1, True).sum().backward()
    x4 = base.clone().requires_grad_(True)
    F.max_pool2d(x4, (5, 4), (3, 2), 0, 1, True).sum().backward()
    assert torch.equal(x3.grad, x4.grad)


# ---------------------------------------------------------------------------
# index_put_ capture determinism (muDNN err 901 + process-sticky poisoning)
# ---------------------------------------------------------------------------

_INDEX_PUT_ID = "torch.ops.index-put.capture-deterministic"
_INDEX_PUT_GATES = ("torch_musa >=2.13,<2.14",)


def _packetize(original):
    """给合成 original 函数补齐 OpOverloadPacket 工厂所需属性
    （_qualified_op_name / op / _overload_names；__name__ 函数自带）。
    空 overload 名列表使 super().__init__ 的 torchbind schema 探测
    any([]) 短路，合成 stub 不触发任何 torch._C schema 查询。"""
    original._qualified_op_name = "aten::index_put_"
    original.op = original
    original._overload_names = []
    return original


def test_index_put_gate_declaration_and_apply(engine, stub_module, monkeypatch):
    from dataclasses import replace
    from unittest.mock import Mock

    from training_musa_adaptor._engine import compat as _compat

    versions = {"torch": "2.13.0.post1", "torch-musa": "2.13.0.post1"}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    spec = next(p for p in _torch_ops.PATCHES if p.id == _INDEX_PUT_ID)
    assert spec.version_gates == _INDEX_PUT_GATES
    old, new = object(), object()
    target = stub_module("index_put_gate_target", value=old)
    factory = Mock(return_value=new)
    engine.register(
        [replace(spec, target="index_put_gate_target:value", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "applied" and target.value is new
    factory.assert_called_once_with(old)


@pytest.mark.parametrize(
    "musa_version,accepted",
    [
        ("2.7.1", False),
        ("2.9.1.post1", False),
        ("2.11.0.post1", False),
        ("2.12.9+vendor", False),
        ("2.13.0", True),
        ("2.13.0.post1", True),
        ("2.13.0.post1+ea6d1ac", True),
        ("2.13.5", True),
        ("2.14", False),
        ("2.14.0rc1", False),
    ],
)
def test_index_put_version_gate(
    engine, stub_module, monkeypatch, musa_version, accepted
):
    from dataclasses import replace
    from unittest.mock import Mock

    from training_musa_adaptor._engine import compat as _compat

    # 下界 2.13：deterministic IndexPut 分发（index_put_with_sort_stub）只存在于
    # 2.13.0.post1 tag 之后的 2.13 线 build（本地 ea6d1ac 源码复核；
    # 2.9.1.post1 / 2.11.0.post1 / 2.11.0.post2 / 2.13.0.post1 四个上游 tag
    # 拉源码核均无该分支，2.7.1 / 2.9.0 tag 源码未获取——均在 gate 外）。
    # 官方 2.13.0.post1 release 无 deterministic 分支仍被覆盖：wrapper 条件
    # 命中时关 det 调原 op，该版本走同一 stub，结果不变（无害误命中）。
    # 2.14 为未核实发布边界（2.14.0rc1 同基 prerelease 不满足 < 2.14），
    # 厂商 local 后缀被区间检查忽略。
    versions = {"torch": "2.13.0.post1", "torch-musa": musa_version}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    spec = next(p for p in _torch_ops.PATCHES if p.id == _INDEX_PUT_ID)
    old, new = object(), object()
    target = stub_module("index_put_gate_target", value=old)
    factory = Mock(return_value=new)
    engine.register(
        [replace(spec, target="index_put_gate_target:value", replace=factory)]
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


def test_index_put_real_target_applies_through_engine(engine, monkeypatch):
    """真实挂点走完整 registry 流程（owner 为 torch 根模块，attr 路径
    ops.aten.index_put_：exec 边界与已导入晚绑定都在 torch 完整初始化后，
    torch._ops 模块边界会落在 torch._initializing 中段而 resolve 失败）：
    require_attr 逐段 getattr 触发 _OpNamespace lazy 解析并缓存 →
    getattr_static 取得 packet → setattr 挂
    wrapper（python 层 torch.ops.aten.index_put_ 调用被拦截且 CPU 数值正确，
    det OFF 透传）→ uninstall 后 namespace 属性恢复为原 packet。"""
    import inspect

    from training_musa_adaptor._engine import compat as _compat

    versions = {"torch": "2.13.0.post1", "torch-musa": "2.13.0.post1"}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    packet = torch.ops.aten.index_put_
    spec = next(p for p in _torch_ops.PATCHES if p.id == _INDEX_PUT_ID)
    engine.register([spec])
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "applied"
    mounted = inspect.getattr_static(torch.ops.aten, "index_put_")
    assert mounted is not packet and callable(mounted)
    # 挂接期间 python 层调用（det OFF → 透传）在 CPU 上数值正确。
    t = torch.zeros(2, 2, 9, 32)
    idx = torch.tensor([3], dtype=torch.int64)
    v = torch.ones(2, 2, 1, 32)
    torch.ops.aten.index_put_(t, [None, None, idx], v, False)
    assert float(t[:, :, 3, :].sum()) == 128.0
    engine.uninstall()
    assert inspect.getattr_static(torch.ops.aten, "index_put_") is packet
    t2 = torch.zeros(2, 2, 9, 32)
    torch.ops.aten.index_put_(t2, [None, None, idx], v, False)
    assert float(t2[:, :, 3, :].sum()) == 128.0


def test_index_put_factory_signature_declared():
    """§3.2：packet 协议保持。replacement 是继承 OpOverloadPacket 的
    代理实例：isinstance、overloads()、__name__、repr/str、hash（两者
    都是 hash(_op)）与 op 句柄同原 packet 一致；__call__ 实际参数声明
    与父类 OpOverloadPacket.__call__ 逐字一致——通用透传
    (self, /, *args, **kwargs)，self 为 positional-only
    （co_posonlyargcount=1，与 aten 参数名 "self" 无冲突），inspect
    .signature 双向对照（两个 __call__ 均无 __wrapped__ 可跟随）。
    .default 经父类 __getattr__ 动态 resolve 出真 OpOverload（独立
    实例，直调走原生分发，不经代理 __call__）。合成 original（函数 +
    _packetize 补属性、空 overload 名）不触发 torch._C schema 查询，
    工厂照常返回可用代理。"""
    import inspect

    from torch._ops import OpOverload, OpOverloadPacket

    packet = torch.ops.aten.index_put_
    wrapped = _replace(_INDEX_PUT_ID)(packet)
    assert isinstance(wrapped, OpOverloadPacket)
    assert wrapped.overloads() == packet.overloads()
    assert wrapped.__name__ == "index_put_"
    assert str(wrapped) == str(packet)
    assert repr(wrapped) == repr(packet)
    assert hash(wrapped) == hash(packet)
    assert wrapped.op is packet.op
    # __call__ 与父类逐字一致：实际参数声明（positional-only self、
    # *args/**kwargs）+ inspect.signature 双重对照。
    call_code = type(wrapped).__call__.__code__
    parent_code = OpOverloadPacket.__call__.__code__
    assert call_code.co_argcount == parent_code.co_argcount == 1
    assert call_code.co_posonlyargcount == parent_code.co_posonlyargcount == 1
    assert (
        call_code.co_varnames[:3]
        == parent_code.co_varnames[:3]
        == (
            "self",
            "args",
            "kwargs",
        )
    )
    assert (call_code.co_flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS)) == (
        parent_code.co_flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS)
    )
    assert inspect.signature(type(wrapped).__call__) == inspect.signature(
        OpOverloadPacket.__call__
    )
    # .default 动态 resolve：真 OpOverload、独立于原 packet 缓存、
    # 直调走原生分发（CPU 数值正确，不经过代理 __call__）。
    default_overload = wrapped.default
    assert isinstance(default_overload, OpOverload)
    assert default_overload is not packet.default
    t = torch.zeros(2, 2, 9, 32)
    idx = torch.tensor([3], dtype=torch.int64)
    v = torch.ones(2, 2, 1, 32)
    default_overload(t, [None, None, idx], v, False)
    assert float(t[:, :, 3, :].sum()) == 128.0

    # 合成 original：_packetize 补齐工厂所需属性，空 overload 名。
    def _bare(self, indices, values, accumulate=False):
        return (self, indices, values, accumulate)

    stub_wrapper = _torch_ops.replace_index_put_capture(_packetize(_bare))
    assert isinstance(stub_wrapper, OpOverloadPacket)
    assert stub_wrapper.overloads() == []
    # torch 2.13 的 packet __getattr__ 直接走 torch._C schema 层 resolve
    # （与 _overload_names 无关）：stub 的 qualified 名是真实 op 名，
    # .default 照常动态 resolve 出真 OpOverload——空 overload 名列表只
    # 影响 overloads() 枚举与 init 的 schema 探测短路，不拦属性解析。
    assert isinstance(stub_wrapper.default, OpOverload)
    t2 = torch.zeros(2, 2, 9, 32)
    stub_wrapper(t2, [None, None, idx], v, True)
    assert float(t2[:, :, 3, :].sum()) == 0.0


def test_index_put_workaround_flips_det_only_inside_capture(monkeypatch):
    """命中路径：det ON + capture 内 → 先关再调原 op、finally 恢复
    （off→call→on 顺序），original 收到原样 4 位置参数，返回值透传。"""
    state = {"det": True}
    monkeypatch.setattr(
        torch, "are_deterministic_algorithms_enabled", lambda: state["det"]
    )
    flips = []

    def fake_use(flag):
        flips.append(bool(flag))
        state["det"] = bool(flag)

    monkeypatch.setattr(torch, "use_deterministic_algorithms", fake_use)
    monkeypatch.setattr(
        torch,
        "musa",
        types.SimpleNamespace(is_current_stream_capturing=lambda: True),
        raising=False,
    )
    seen = {}

    def fake_original(self, indices, values, accumulate=False):
        seen["args"] = (self, indices, values, accumulate)
        seen["det_at_call"] = state["det"]
        return "sentinel"

    wrapped = _torch_ops.replace_index_put_capture(_packetize(fake_original))
    t, v = object(), object()
    assert wrapped(t, [None, None], v, True) == "sentinel"
    assert seen["args"] == (t, [None, None], v, True)
    assert seen["det_at_call"] is False
    assert flips == [False, True]
    assert state["det"] is True


@pytest.mark.parametrize(
    "variant",
    ["det-off", "no-musa", "no-probe", "not-capturing"],
)
def test_index_put_passthrough_outside_capture(monkeypatch, variant):
    """不命中路径等价类：det OFF、torch.musa 缺失、capture 探针缺失、
    capture 外——全部原样透传且不动确定性开关。"""
    state = {"det": variant != "det-off"}
    monkeypatch.setattr(
        torch, "are_deterministic_algorithms_enabled", lambda: state["det"]
    )
    flips = []
    monkeypatch.setattr(
        torch, "use_deterministic_algorithms", lambda flag: flips.append(bool(flag))
    )
    if variant == "no-musa":
        monkeypatch.delattr(torch, "musa", raising=False)
    elif variant == "no-probe":
        monkeypatch.setattr(torch, "musa", types.SimpleNamespace(), raising=False)
    elif variant == "not-capturing":
        monkeypatch.setattr(
            torch,
            "musa",
            types.SimpleNamespace(is_current_stream_capturing=lambda: False),
            raising=False,
        )
    seen = {}

    def fake_original(self, indices, values, accumulate=False):
        seen["args"] = (self, indices, values, accumulate)
        return "sentinel"

    wrapped = _torch_ops.replace_index_put_capture(_packetize(fake_original))
    t, v = object(), object()
    assert wrapped(t, [None, None], v, True) == "sentinel"
    assert seen["args"] == (t, [None, None], v, True)
    assert flips == []
    assert state["det"] is (variant != "det-off")


def test_index_put_original_exception_propagates_and_restores(monkeypatch):
    """§5.3：original 抛错时异常原样传播（不吞不换），finally 仍恢复 det。"""
    state = {"det": True}
    monkeypatch.setattr(
        torch, "are_deterministic_algorithms_enabled", lambda: state["det"]
    )
    flips = []

    def fake_use(flag):
        flips.append(bool(flag))
        state["det"] = bool(flag)

    monkeypatch.setattr(torch, "use_deterministic_algorithms", fake_use)
    monkeypatch.setattr(
        torch,
        "musa",
        types.SimpleNamespace(is_current_stream_capturing=lambda: True),
        raising=False,
    )

    def boom(self, indices, values, accumulate=False):
        raise RuntimeError("native failure")

    wrapped = _torch_ops.replace_index_put_capture(_packetize(boom))
    with pytest.raises(RuntimeError, match="native failure"):
        wrapped(object(), [None], object(), True)
    assert flips == [False, True]
    assert state["det"] is True


def test_index_put_det_eager_passthrough_on_cpu():
    """真实确定性开关 + 真实 packet，eager（不在捕获中）纯透传：CPU 数值
    正确（位置形式，以及 self 位置 + 其余关键字形式——packet __call__ 的
    self 为 positional-only，与原生 packet 调用形式一致）、det 保持开启
    ——捕获外绝不改写全局开关。"""
    wrapped = _replace(_INDEX_PUT_ID)(torch.ops.aten.index_put_)
    torch.use_deterministic_algorithms(True)
    try:
        idx = torch.tensor([3], dtype=torch.int64)
        t = torch.zeros(2, 2, 9, 32)
        v = torch.ones(2, 2, 1, 32)
        wrapped(t, [None, None, idx], v, False)
        assert float(t[:, :, 3, :].sum()) == 128.0
        t2 = torch.zeros(2, 2, 9, 32)
        wrapped(t2, indices=[None, None, idx], values=v, accumulate=False)
        assert torch.equal(t2, t)
        assert torch.are_deterministic_algorithms_enabled()
    finally:
        torch.use_deterministic_algorithms(False)


@pytest.mark.musa
def test_index_put_capture_workaround_end_to_end_on_musa(
    torch_musa_runtime, monkeypatch
):
    """#2468 场景最小复现（挂 wrapper 后）：det ON + MUSAGraph 捕获内
    python 层 aten.index_put_ 调用被拦截，关-调-恢复记录 capture 兼容
    kernel，replay 数值等于 eager det 基准；det 恢复，捕获后 eager det
    透传不受影响。原生失败复现（det ON 捕获内直调 packet）以 muDNN
    err 901 粘滞毒化整个测试进程（v9-C：首个失败后所有捕获级联失败），
    故失败哨兵由真实 #2468 验收与 /tmp/tma-upstream-1202 v9 独立进程
    矩阵承担，不在此进程内重放。"""
    ns = torch.ops.aten
    wrapper = _replace(_INDEX_PUT_ID)(torch.ops.aten.index_put_)
    monkeypatch.setattr(ns, "index_put_", wrapper)
    idx = torch.tensor([3], dtype=torch.int64, device="musa")

    def mk():
        return (
            torch.zeros(2, 2, 9, 32, device="musa"),
            torch.ones(2, 2, 1, 32, device="musa"),
        )

    try:
        torch.use_deterministic_algorithms(True)
        ref_t, ref_v = mk()
        torch.ops.aten.index_put_(ref_t, [None, None, idx], ref_v, False)
        torch.musa.synchronize()
        assert float(ref_t[:, :, 3, :].sum()) == 128.0
        expected = ref_t.clone()

        g = torch.musa.MUSAGraph()
        s = torch.musa.Stream()
        cap_t, cap_v = mk()
        with torch.musa.graph(g, stream=s, capture_error_mode="thread_local"):
            torch.ops.aten.index_put_(cap_t, [None, None, idx], cap_v, False)
        torch.musa.synchronize()
        g.replay()
        torch.musa.synchronize()
        assert torch.equal(cap_t, expected)
        assert torch.are_deterministic_algorithms_enabled()

        post_t, post_v = mk()
        torch.ops.aten.index_put_(post_t, [None, None, idx], post_v, False)
        torch.musa.synchronize()
        assert torch.equal(post_t, expected)
    finally:
        torch.use_deterministic_algorithms(False)


# ---------------------------------------------------------------------------
# linalg solve_triangular CPU fallback (LAPACK-less 2.13 mirror build)
# ---------------------------------------------------------------------------

_SOLVE_ID = "torch.linalg.solve-triangular.cpu-fallback"
_SOLVE_GATES = ("torch_musa >=2.13,<2.14",)


def test_solve_triangular_gate_declaration_and_apply(engine, stub_module, monkeypatch):
    from dataclasses import replace
    from unittest.mock import Mock

    from training_musa_adaptor._engine import compat as _compat

    versions = {"torch": "2.13.0.post1", "torch-musa": "2.13.0.post1"}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    spec = next(p for p in _torch_ops.PATCHES if p.id == _SOLVE_ID)
    assert spec.version_gates == _SOLVE_GATES
    old, new = object(), object()
    target = stub_module("solve_triangular_gate_target", value=old)
    factory = Mock(return_value=new)
    engine.register(
        [replace(spec, target="solve_triangular_gate_target:value", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "applied" and target.value is new
    factory.assert_called_once_with(old)


@pytest.mark.parametrize(
    "musa_version,accepted",
    [
        ("2.7.1", False),
        ("2.9.0.post1", False),
        ("2.12.9+vendor", False),
        ("2.13.0", True),
        ("2.13.0.post1", True),
        ("2.13.0.post1+ea6d1ac", True),
        ("2.13.5", True),
        ("2.14", False),
        ("2.14.0rc1", False),
    ],
)
def test_solve_triangular_version_gate(
    engine, stub_module, monkeypatch, musa_version, accepted
):
    from dataclasses import replace
    from unittest.mock import Mock

    from training_musa_adaptor._engine import compat as _compat

    # 2.7.1/2.9.0.post1 轮的 CPU GDN chunk 验收已原生使用 solve_triangular
    # （可用），缺陷首次在 2.13 无 LAPACK 镜像栈捕获，下界只取已核实 2.13
    # 线；2.14 为未核实发布边界（2.14.0rc1 在 PEP 440 下不满足 <2.14），
    # 厂商 local 后缀被区间检查忽略。
    versions = {"torch": "2.13.0.post1", "torch-musa": musa_version}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    spec = next(p for p in _torch_ops.PATCHES if p.id == _SOLVE_ID)
    old, new = object(), object()
    target = stub_module("solve_triangular_gate_target", value=old)
    factory = Mock(return_value=new)
    engine.register(
        [replace(spec, target="solve_triangular_gate_target:value", replace=factory)]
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


def test_solve_triangular_signature_declared():
    """§3.2：包装器原样重声明 C builtin 签名（A, B, *, upper, left=True,
    unitriangular=False, out=None），实际参数声明不依赖 __wrapped__。"""
    from unittest.mock import Mock

    original = Mock(side_effect=RuntimeError("requires compiling PyTorch with BLAS"))
    wrapped = _replace(_SOLVE_ID)(original)
    code = wrapped.__code__
    assert code.co_argcount == 2
    assert code.co_varnames[:2] == ("A", "B")
    assert code.co_kwonlyargcount == 4
    assert code.co_varnames[2:6] == ("upper", "left", "unitriangular", "out")
    assert wrapped.__defaults__ is None
    assert wrapped.__kwdefaults__ == {"left": True, "unitriangular": False, "out": None}


def test_solve_triangular_factory_declines_when_native_works():
    from unittest.mock import Mock

    original = Mock(return_value=torch.eye(2))
    assert _replace(_SOLVE_ID)(original) is None
    # 探针固定为 2x2 左下三角系统；原生成功即主动拒绝且不再包装。
    args, kwargs = original.call_args
    assert kwargs == {"upper": False}
    assert tuple(args[0].shape) == (2, 2) and tuple(args[1].shape) == (2, 2)


def test_solve_triangular_factory_propagates_unrelated_probe_errors():
    from unittest.mock import Mock

    original = Mock(side_effect=RuntimeError("mudnn err 9001"))
    with pytest.raises(RuntimeError, match="err 9001"):
        _replace(_SOLVE_ID)(original)


def _triangular_system(batch, n, *, upper, unitriangular, m=3, seed=6):
    """构造可独立验证的三角系统：solve_A @ X_true == B（unitriangular 时
    solve_A 对角取 1 而 A 保留非 1 对角：求解语义=对角被忽略）。"""
    torch.manual_seed(seed)
    A = (
        torch.triu(torch.randn(*batch, n, n))
        if upper
        else torch.tril(torch.randn(*batch, n, n))
    )
    idx = torch.arange(n)
    A[..., idx, idx] = torch.rand(*batch, n).abs() + 1.5
    solve_A = A
    if unitriangular:
        solve_A = A.clone()
        solve_A[..., idx, idx] = 1.0
    X_true = torch.randn(*batch, n, m)
    return A, solve_A, solve_A @ X_true, X_true


def _blas_broken_original():
    from unittest.mock import Mock

    return Mock(side_effect=RuntimeError("requires compiling PyTorch with BLAS"))


@pytest.mark.parametrize("upper", [True, False])
@pytest.mark.parametrize("unitriangular", [True, False])
@pytest.mark.parametrize("batch", [(), (2,)])
def test_solve_triangular_substitution_matches_constructed_solution(
    upper, unitriangular, batch
):
    """数值锚（CPU 金标准构造解）：upper/lower 对称覆盖、unitriangular 对角
    语义、2-D 与批量 3-D；X 误差与 solve_A@X 残差均在 1e-5 量级，且求解
    全程零触达原生。"""
    A, solve_A, B, X_true = _triangular_system(
        batch, 5, upper=upper, unitriangular=unitriangular
    )
    original = _blas_broken_original()
    wrapped = _replace(_SOLVE_ID)(original)
    X = wrapped(A, B, upper=upper, unitriangular=unitriangular)
    assert X.shape == B.shape
    assert original.call_count == 1  # 仅工厂 2x2 探针
    torch.testing.assert_close(X, X_true, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(solve_A @ X, B, rtol=1e-4, atol=1e-5)


def test_solve_triangular_is_out_of_place_and_handles_empty_system():
    """非别名契约：B 逐行只读（值不变），X 不与 B 共享存储；0-size 系统
    （空 chunk 情形）返回 B 的克隆。"""
    A, solve_A, B, X_true = _triangular_system((), 4, upper=False, unitriangular=False)
    B_before = B.clone()
    wrapped = _replace(_SOLVE_ID)(_blas_broken_original())
    X = wrapped(A, B, upper=False)
    assert X.data_ptr() != B.data_ptr()
    assert torch.equal(B, B_before)
    empty = wrapped(torch.zeros(0, 0), torch.randn(0, 3), upper=True)
    assert tuple(empty.shape) == (0, 3)


@pytest.mark.parametrize("upper", [True, False])
@pytest.mark.parametrize("unitriangular", [True, False])
def test_solve_triangular_gradients_flow(upper, unitriangular):
    """梯度契约：sum(X) 反传后 A/B 梯度存在且有限；unitriangular 时 A
    对角不参与计算 → 对角梯度恒 0，非 unit 时对角参与除法 → 非零。"""
    n = 4
    torch.manual_seed(7)
    strict = (
        torch.triu(torch.randn(n, n), 1) if upper else torch.tril(torch.randn(n, n), -1)
    )
    A = (strict + torch.diag_embed(torch.rand(n).abs() + 1.5)).requires_grad_(True)
    B = torch.randn(n, 2).requires_grad_(True)
    wrapped = _replace(_SOLVE_ID)(_blas_broken_original())
    X = wrapped(A, B, upper=upper, unitriangular=unitriangular)
    X.sum().backward()
    assert A.grad is not None and torch.isfinite(A.grad).all()
    assert B.grad is not None and torch.isfinite(B.grad).all()
    if unitriangular:
        assert torch.equal(A.grad.diagonal(), torch.zeros(n))
    else:
        assert float(A.grad.diagonal().abs().sum()) > 0.0


@pytest.mark.parametrize("upper", [True, False])
def test_solve_triangular_gradcheck(upper):
    """解析梯度对照数值梯度（float64 小系统，autograd.gradcheck）。"""
    n = 3
    torch.manual_seed(8)
    strict = (
        torch.triu(torch.randn(n, n, dtype=torch.float64), 1)
        if upper
        else torch.tril(torch.randn(n, n, dtype=torch.float64), -1)
    )
    A = (
        strict + torch.diag_embed(torch.rand(n, dtype=torch.float64) + 1.5)
    ).requires_grad_(True)
    B = torch.randn(n, 2, dtype=torch.float64).requires_grad_(True)
    wrapped = _replace(_SOLVE_ID)(_blas_broken_original())
    assert torch.autograd.gradcheck(lambda a, b: wrapped(a, b, upper=upper), (A, B))


@pytest.mark.parametrize(
    "dtype,rtol,atol",
    [
        (torch.float32, 1e-4, 1e-5),
        (torch.float64, 1e-6, 1e-8),
        (torch.float16, 5e-2, 5e-2),
        (torch.bfloat16, 0.15, 0.15),
    ],
)
def test_solve_triangular_routes_supported_float_dtypes(dtype, rtol, atol):
    """路由契约：四种受支持浮点 dtype 均由替换体服务（原生零触达），
    半精度按其自然精度对照构造解。"""
    A, solve_A, B, X_true = _triangular_system((), 4, upper=True, unitriangular=False)
    A, B, X_true = A.to(dtype), B.to(dtype), X_true.to(dtype)
    original = _blas_broken_original()
    wrapped = _replace(_SOLVE_ID)(original)
    X = wrapped(A, B, upper=True)
    assert original.call_count == 1
    torch.testing.assert_close(X, X_true, rtol=rtol, atol=atol)


def test_solve_triangular_delegates_out_of_contract_calls():
    """契约外调用透传捕获原函数（含异常与原生对 1-D B 的先拒绝语义）：
    out=、left=False、1-D B、非方阵 A、dtype 不匹配、ndim/广播批次、非
    CPU 设备、Tensor 子类与非浮点。"""
    from unittest.mock import Mock, call

    class SubTensor(torch.Tensor):
        pass

    sentinel = object()
    # 工厂探针先走 BLAS 失败路径（→ 出包装器），随后所有委托调用返回哨兵。
    original = Mock(
        side_effect=[RuntimeError("requires compiling PyTorch with BLAS")]
        + [sentinel] * 12
    )
    wrapped = _replace(_SOLVE_ID)(original)
    assert wrapped is not None
    A = torch.tril(torch.randn(4, 4)) + 4 * torch.eye(4)
    out = torch.empty(4, 2)
    cases = [
        (A, torch.randn(4, 2), dict(upper=False, out=out)),
        (A, torch.randn(4, 2), dict(upper=False, left=False)),
        (A, torch.randn(4), dict(upper=False)),
        (torch.randn(3, 4), torch.randn(4, 2), dict(upper=False)),
        (A, torch.randn(4, 2).double(), dict(upper=False)),
        (torch.randn(2, 4, 4), torch.randn(4, 2), dict(upper=False)),
        (torch.randn(2, 4, 4), torch.randn(3, 4, 2), dict(upper=False)),
        (
            torch.tril(torch.ones(4, 4, device="meta")),
            torch.ones(4, 2, device="meta"),
            dict(upper=False),
        ),
        (A.as_subclass(SubTensor), torch.randn(4, 2), dict(upper=False)),
        (A.long(), torch.ones(4, 2, dtype=torch.long), dict(upper=False)),
    ]
    for a, b, kwargs in cases:
        assert wrapped(a, b, **kwargs) is sentinel
        assert original.call_args == call(
            a,
            b,
            upper=kwargs["upper"],
            left=kwargs.get("left", True),
            unitriangular=kwargs.get("unitriangular", False),
            out=kwargs.get("out"),
        )
    original.reset_mock()
    original.side_effect = RuntimeError("native failure")
    with pytest.raises(RuntimeError, match="native failure"):
        wrapped(A, torch.randn(4), upper=False)  # 1-D B 委托路径异常透传


def test_solve_triangular_real_native_self_disables_or_serves():
    """真实栈自检：捕获真实 builtin 过工厂——本机 2.13 镜像（无 LAPACK）
    得到替换体并正确求解；原生可用的栈工厂主动拒绝（None）后直调原生
    成立。两种栈上该路径都给出正确解。"""
    native = torch.linalg.solve_triangular
    wrapped = _replace(_SOLVE_ID)(native)
    A, solve_A, B, X_true = _triangular_system(
        (), 4, upper=False, unitriangular=False, seed=9
    )
    X = (wrapped if wrapped is not None else native)(A, B, upper=False)
    torch.testing.assert_close(X, X_true, rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# linalg qr/svd CPU fallback (LAPACK-less 2.13 mirror build)
# ---------------------------------------------------------------------------

_QR_ID = "torch.linalg.qr.cpu-fallback"
_SVD_ID = "torch.linalg.svd.cpu-fallback"
_DET_ID = "torch.linalg.det.cpu-fallback"
_LAPACK_FALLBACK_GATES = ("torch_musa >=2.13,<2.14",)


def _lapackless_wrapper(monkeypatch, patch_id, original):
    """把工厂的 build 判据钉在无 LAPACK 线（torch._C.has_lapack=False，
    只影响工厂决策；包装器服务路径不复查该标志），返回非 None 包装器。"""
    monkeypatch.setattr(torch._C, "has_lapack", False)
    wrapped = _replace(patch_id)(original)
    assert wrapped is not None
    return wrapped


@pytest.mark.parametrize(
    "patch_id,target_name",
    [
        (_QR_ID, "linalg_qr_gate_target"),
        (_SVD_ID, "linalg_svd_gate_target"),
        (_DET_ID, "linalg_det_gate_target"),
    ],
)
def test_linalg_fallback_gate_declaration_and_apply(
    engine, stub_module, monkeypatch, patch_id, target_name
):
    from dataclasses import replace
    from unittest.mock import Mock

    from training_musa_adaptor._engine import compat as _compat

    versions = {"torch": "2.13.0.post1", "torch-musa": "2.13.0.post1"}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    spec = next(p for p in _torch_ops.PATCHES if p.id == patch_id)
    assert spec.version_gates == _LAPACK_FALLBACK_GATES
    old, new = object(), object()
    target = stub_module(target_name, value=old)
    factory = Mock(return_value=new)
    engine.register([replace(spec, target=f"{target_name}:value", replace=factory)])
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "applied" and target.value is new
    factory.assert_called_once_with(old)


@pytest.mark.parametrize(
    "musa_version,accepted",
    [
        ("2.7.1", False),
        ("2.9.0.post1", False),
        ("2.12.9+vendor", False),
        ("2.13.0", True),
        ("2.13.0.post1", True),
        ("2.13.0.post1+ea6d1ac", True),
        ("2.13.5", True),
        ("2.14", False),
        ("2.14.0rc1", False),
    ],
)
@pytest.mark.parametrize("patch_id", [_QR_ID, _SVD_ID, _DET_ID])
def test_linalg_fallback_version_gate(
    engine, stub_module, monkeypatch, patch_id, musa_version, accepted
):
    from dataclasses import replace
    from unittest.mock import Mock

    from training_musa_adaptor._engine import compat as _compat

    # 2.7.1/2.9.0.post1 线 CPU linalg 家族原生可用（solve_triangular 在
    # 那些轮的验收亲证，同一 BatchLinearAlgebraKernel.cpp TORCH_CHECK 家
    # 族）；geqrf/svd 的 LAPACK 缺失首次在 2.13 无 LAPACK 镜像栈捕获，
    # 下界只取已核实 2.13 线；2.14 为未核实发布边界（2.14.0rc1 在
    # PEP 440 下不满足 <2.14），厂商 local 后缀被区间检查忽略；精确构
    # 建判据由工厂 has_lapack 探针承担（窄于本区间）。
    versions = {"torch": "2.13.0.post1", "torch-musa": musa_version}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    spec = next(p for p in _torch_ops.PATCHES if p.id == patch_id)
    old, new = object(), object()
    target = stub_module("linalg_fallback_gate_target", value=old)
    factory = Mock(return_value=new)
    engine.register(
        [replace(spec, target="linalg_fallback_gate_target:value", replace=factory)]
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


def test_linalg_qr_signature_declared(monkeypatch):
    """§3.2：包装器按 native_functions.yaml schema 原样重声明
    qr(A, mode='reduced')（两参均 positional-or-keyword），实际参数声明
    不依赖 __wrapped__。"""
    from unittest.mock import Mock

    wrapped = _lapackless_wrapper(monkeypatch, _QR_ID, Mock())
    code = wrapped.__code__
    assert code.co_argcount == 2
    assert code.co_varnames[:2] == ("A", "mode")
    assert code.co_kwonlyargcount == 0
    assert wrapped.__defaults__ == ("reduced",)
    assert wrapped.__kwdefaults__ is None


def test_linalg_svd_signature_declared(monkeypatch):
    """§3.2：包装器按 native_functions.yaml schema 原样重声明
    svd(A, full_matrices=True, *, driver=None)（A/full_matrices 位置或
    关键字，driver 仅关键字、public schema 无 out）。"""
    from unittest.mock import Mock

    wrapped = _lapackless_wrapper(monkeypatch, _SVD_ID, Mock())
    code = wrapped.__code__
    assert code.co_argcount == 2
    assert code.co_varnames[:2] == ("A", "full_matrices")
    assert code.co_kwonlyargcount == 1
    assert code.co_varnames[2:3] == ("driver",)
    assert wrapped.__defaults__ == (True,)
    assert wrapped.__kwdefaults__ == {"driver": None}


def test_linalg_fallback_factory_declines_on_lapack_build(monkeypatch):
    """工厂拒绝契约（build 元数据判据，零 kernel 探针）：has_lapack=True
    的栈主动返回 None，捕获的原始句柄一次都不被调用。"""
    from unittest.mock import Mock

    monkeypatch.setattr(torch._C, "has_lapack", True)
    original = Mock()
    assert _replace(_QR_ID)(original) is None
    assert _replace(_SVD_ID)(original) is None
    assert _replace(_DET_ID)(original) is None
    original.assert_not_called()


def test_linalg_fallback_factory_declines_without_numpy(monkeypatch):
    """工厂拒绝契约（无 host 回退）：numpy 不可导入时保留诚实的 LAPACK
    失败（返回 None），不静默换路。"""
    import sys
    from unittest.mock import Mock

    monkeypatch.setattr(torch._C, "has_lapack", False)
    monkeypatch.setitem(sys.modules, "numpy", None)
    assert _replace(_QR_ID)(Mock()) is None
    assert _replace(_SVD_ID)(Mock()) is None
    assert _replace(_DET_ID)(Mock()) is None


@pytest.mark.parametrize(
    "shape,dtype",
    [((6, 4), torch.float32), ((4, 6), torch.float64), ((2, 3, 5), torch.float32)],
)
def test_linalg_qr_substitution_matches_factorization(monkeypatch, shape, dtype):
    """数值锚（因式分解契约，形状语义对齐 torch 文档）：Q@R 重建 A、R 上
    三角、Q 列正交、输出 dtype 随输入；返回原生 structseq 类型
    （torch.return_types.linalg_qr：元组解包与 .Q/.R 同时可用）；工厂只
    读 build 元数据，捕获的原生零触达。"""
    from unittest.mock import Mock

    torch.manual_seed(16)
    A = torch.randn(*shape, dtype=dtype)
    wrapped = _lapackless_wrapper(monkeypatch, _QR_ID, Mock())
    result = wrapped(A)
    assert isinstance(result, tuple) and len(result) == 2
    assert type(result) is torch.return_types.linalg_qr
    Q, R = result
    assert result.Q is Q and result.R is R
    k = min(shape[-2], shape[-1])
    assert tuple(Q.shape) == (*shape[:-2], shape[-2], k)
    assert tuple(R.shape) == (*shape[:-2], k, shape[-1])
    assert Q.dtype is dtype and R.dtype is dtype
    torch.testing.assert_close(Q @ R, A, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(torch.triu(R), R, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(
        Q.transpose(-2, -1) @ Q,
        torch.eye(k).expand(*Q.shape[:-2], k, k).to(dtype),
        rtol=1e-4,
        atol=1e-5,
    )


def test_linalg_qr_complete_mode(monkeypatch):
    """mode='complete' 契约：Q 为方阵（m×m）、R 保持 m×n；重建与正交性
    同数值锚。"""
    from unittest.mock import Mock

    torch.manual_seed(17)
    A = torch.randn(5, 3)
    wrapped = _lapackless_wrapper(monkeypatch, _QR_ID, Mock())
    Q, R = wrapped(A, mode="complete")
    assert tuple(Q.shape) == (5, 5) and tuple(R.shape) == (5, 3)
    torch.testing.assert_close(Q @ R, A, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(
        Q.transpose(-2, -1) @ Q, torch.eye(5), rtol=1e-4, atol=1e-5
    )


@pytest.mark.parametrize(
    "shape,full_matrices",
    [((6, 4), True), ((6, 4), False), ((2, 3, 3), True), ((4, 6), False)],
)
def test_linalg_svd_substitution_matches_factorization(
    monkeypatch, shape, full_matrices
):
    """数值锚（因式分解契约，full/thin/batched 形状对齐 torch 文档）：
    U/S/Vh 满足 U@diag(S)@Vh=A（full 取前 k 列/行）、U/Vh 前 k 列/行正交、
    S 非负降序；返回原生 structseq 类型（.U/.S/.Vh 与元组解包可用）；
    工厂只读 build 元数据，捕获的原生零触达。"""
    from unittest.mock import Mock

    torch.manual_seed(18)
    A = torch.randn(*shape)
    wrapped = _lapackless_wrapper(monkeypatch, _SVD_ID, Mock())
    result = wrapped(A, full_matrices=full_matrices)
    assert isinstance(result, tuple) and len(result) == 3
    assert type(result) is torch.return_types.linalg_svd
    U, S, Vh = result
    assert result.U is U and result.S is S and result.Vh is Vh
    m, n, k = shape[-2], shape[-1], min(shape[-2], shape[-1])
    Ucols = m if full_matrices else k
    Vhrows = n if full_matrices else k
    assert tuple(U.shape) == (*shape[:-2], m, Ucols)
    assert tuple(S.shape) == (*shape[:-2], k)
    assert tuple(Vh.shape) == (*shape[:-2], Vhrows, n)
    recon = (U[..., :, :k] * S[..., None, :]) @ Vh[..., :k, :]
    torch.testing.assert_close(recon, A, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(
        U[..., :, :k].transpose(-2, -1) @ U[..., :, :k],
        torch.eye(k).expand(*shape[:-2], k, k),
        rtol=1e-4,
        atol=1e-5,
    )
    torch.testing.assert_close(
        Vh[..., :k, :] @ Vh[..., :k, :].transpose(-2, -1),
        torch.eye(k).expand(*shape[:-2], k, k),
        rtol=1e-4,
        atol=1e-5,
    )
    assert (S >= -1e-6).all()
    assert (torch.diff(S, dim=-1) <= 1e-4).all()


@pytest.mark.parametrize(
    "patch_id,rebuild",
    [
        (_QR_ID, lambda out: out.Q @ out.R),
        (
            _SVD_ID,
            lambda out: (out.U[..., :, : out.S.shape[-1]] * out.S[..., None, :])
            @ out.Vh[..., : out.S.shape[-1], :],
        ),
    ],
)
def test_linalg_fallback_grad_boundary_and_read_only(monkeypatch, patch_id, rebuild):
    """grad 守卫与只读契约：grad_enabled 且 requires_grad 时透传捕获原生
    （复现原生失败、不静默丢梯度——哨兵与异常都转发）；no_grad 下
    requires_grad 张量走服务路径，输入值不被修改（detach 只读 host 视图，
    numpy 拷入自身工作区）。"""
    from unittest.mock import Mock

    torch.manual_seed(19)
    A = torch.randn(5, 4).requires_grad_(True)
    before = A.detach().clone()
    with torch.no_grad():
        wrapped = _lapackless_wrapper(monkeypatch, patch_id, Mock())
        out = wrapped(A)
    torch.testing.assert_close(rebuild(out), A.detach(), rtol=1e-4, atol=1e-5)
    assert torch.equal(A, before)
    sentinel = object()
    wrapped = _lapackless_wrapper(monkeypatch, patch_id, Mock(return_value=sentinel))
    assert wrapped(A) is sentinel
    boom = _lapackless_wrapper(
        monkeypatch, patch_id, Mock(side_effect=RuntimeError("native failure"))
    )
    with pytest.raises(RuntimeError, match="native failure"):
        boom(A)


def test_linalg_qr_delegates_out_of_contract_calls(monkeypatch):
    """契约外调用透传捕获原函数（参数原样转发）：mode='r'（numpy 返回裸
    R 而原生返回元组）、0 元素、ndim<2、half/bfloat16/complex（原生
    dispatch 语义未核，ATen 只分派浮点+复数）、非 CPU 设备、Tensor 子类
    与非 Tensor。"""
    from unittest.mock import Mock, call

    class SubTensor(torch.Tensor):
        pass

    sentinel = object()
    original = Mock(return_value=sentinel)
    wrapped = _lapackless_wrapper(monkeypatch, _QR_ID, original)
    A = torch.randn(4, 3)
    cases = [
        (A, dict(mode="r")),
        (torch.zeros(0, 3), {}),
        (torch.randn(4), {}),
        (torch.randn(4, 3, dtype=torch.float16), {}),
        (torch.randn(4, 3, dtype=torch.bfloat16), {}),
        (torch.randn(4, 3, dtype=torch.complex64), {}),
        (torch.randn(4, 3, device="meta"), {}),
        (A.as_subclass(SubTensor), {}),
        ([[1.0, 2.0], [3.0, 4.0]], {}),
    ]
    for a, kwargs in cases:
        assert wrapped(a, **kwargs) is sentinel
        assert original.call_args == call(a, mode=kwargs.get("mode", "reduced"))


def test_linalg_svd_delegates_out_of_contract_calls(monkeypatch):
    """契约外调用透传捕获原函数（参数原样转发）：driver 非 None（numpy
    无 driver 参数）、0 元素、ndim<2、half/complex、非 CPU 设备、Tensor
    子类与非 Tensor。"""
    from unittest.mock import Mock, call

    class SubTensor(torch.Tensor):
        pass

    sentinel = object()
    original = Mock(return_value=sentinel)
    wrapped = _lapackless_wrapper(monkeypatch, _SVD_ID, original)
    A = torch.randn(4, 3)
    cases = [
        (A, dict(driver="gesvd")),
        (A, dict(full_matrices=False, driver="gesvd")),
        (torch.zeros(0, 3), {}),
        (torch.randn(4), {}),
        (torch.randn(4, 3, dtype=torch.float16), {}),
        (torch.randn(4, 3, dtype=torch.complex64), {}),
        (torch.randn(4, 3, device="meta"), {}),
        (A.as_subclass(SubTensor), {}),
        ([[1.0, 2.0], [3.0, 4.0]], {}),
    ]
    for a, kwargs in cases:
        assert wrapped(a, **kwargs) is sentinel
        assert original.call_args == call(
            a,
            full_matrices=kwargs.get("full_matrices", True),
            driver=kwargs.get("driver"),
        )


def test_linalg_qr_real_native_self_serves_or_declines():
    """真实栈自检：捕获真实 builtin 过工厂——本机 2.13 镜像（无 LAPACK）
    得到替换体并正确分解；LAPACK 栈工厂主动拒绝（None）后直调原生成立。
    两种栈上都得到正确分解。"""
    torch.manual_seed(20)
    A = torch.randn(6, 4)
    fn = _replace(_QR_ID)(torch.linalg.qr) or torch.linalg.qr
    Q, R = fn(A)
    torch.testing.assert_close(Q @ R, A, rtol=1e-4, atol=1e-5)


def test_linalg_svd_real_native_self_serves_or_declines():
    """真实栈自检（svd）：同 qr；无 LAPACK 镜像线由替换体给出正确分解。"""
    torch.manual_seed(21)
    A = torch.randn(6, 4)
    fn = _replace(_SVD_ID)(torch.linalg.svd) or torch.linalg.svd
    U, S, Vh = fn(A)
    # full 模式 U 为 6x6 方阵：先取前 k=4 列再乘 S。
    torch.testing.assert_close((U[:, : S.shape[-1]] * S) @ Vh, A, rtol=1e-4, atol=1e-5)


def test_linalg_qr_musa_tensor_passes_to_native(torch_musa_runtime, monkeypatch):
    """MUSA 输入透传契约：torch_musa 的 geqrf kernel 原生可用（探针亲证，
    Q/R reduced 形态正确），替换体不接管 MUSA 调用。"""
    from unittest.mock import Mock

    A = torch.randn(3, 4, device="musa")
    sentinel = object()
    wrapped = _lapackless_wrapper(monkeypatch, _QR_ID, Mock(return_value=sentinel))
    assert wrapped(A) is sentinel


def test_linalg_svd_musa_tensor_passes_to_native(torch_musa_runtime, monkeypatch):
    """MUSA 输入透传契约（svd 无可用 MUSA kernel 是独立 vendor 缺口：
    原生如实抛 LAPACK 错误，不由本补丁扩大范围接管——ms-swift GaLore
    补丁覆盖其自身 MUSA 受害点）。"""
    from unittest.mock import Mock

    A = torch.randn(3, 4, device="musa")
    sentinel = object()
    wrapped = _lapackless_wrapper(monkeypatch, _SVD_ID, Mock(return_value=sentinel))
    assert wrapped(A) is sentinel


def test_linalg_det_signature_declared(monkeypatch):
    """§3.2：包装器按 native_functions.yaml schema 原样重声明
    det(A, *, out=None)（A 位置或关键字，out 仅关键字——public
    linalg_det.out 变体使 det 拥有真实 out 关键字，区别于 qr/svd 的
    无 out 公开 schema）。"""
    from unittest.mock import Mock

    wrapped = _lapackless_wrapper(monkeypatch, _DET_ID, Mock())
    code = wrapped.__code__
    assert code.co_argcount == 1
    assert code.co_varnames[:1] == ("A",)
    assert code.co_kwonlyargcount == 1
    assert code.co_varnames[1:2] == ("out",)
    assert wrapped.__defaults__ is None
    assert wrapped.__kwdefaults__ == {"out": None}


def _gauss_det(A):
    """独立数值参考：partial-pivot 高斯消去（纯 torch 基础算子，不
    依赖 LAPACK 家族任何算子），供 det 数值锚对照。"""
    M = A.clone()
    n = M.shape[0]
    sign = 1.0
    for i in range(n):
        p = i + int(M[i:, i].abs().argmax())
        if p != i:
            M[[i, p]] = M[[p, i]]
            sign = -sign
        if M[i, i] == 0:
            return torch.zeros((), dtype=A.dtype)
        M[i + 1 :] = M[i + 1 :] - (M[i + 1 :, i] / M[i, i]).unsqueeze(1) * M[i]
    return sign * torch.prod(torch.diagonal(M)).to(A.dtype)


@pytest.mark.parametrize(
    "shape,dtype",
    [((3, 3), torch.float32), ((5, 5), torch.float64), ((2, 3, 3), torch.float32)],
)
def test_linalg_det_substitution_matches_determinant(monkeypatch, shape, dtype):
    """数值锚（行列式契约，形状语义对齐 torch 文档 det 返回
    A.shape[:-2]）：2-D -> 0-dim、batched -> (B,)、dtype 随输入、输入
    不被修改；数值对独立参考（partial-pivot 高斯消去，纯 torch 基础
    算子）与代数性质 det(A@B)=det(A)det(B) 双锚；batch 语义 =
    逐矩阵单算一致；工厂只读 build 元数据，捕获的原生零触达。"""
    from unittest.mock import Mock

    torch.manual_seed(22)
    A = torch.randn(*shape, dtype=dtype)
    wrapped = _lapackless_wrapper(monkeypatch, _DET_ID, Mock())
    before = A.clone()
    dA = wrapped(A)
    assert type(dA) is torch.Tensor
    assert tuple(dA.shape) == A.shape[:-2]
    assert dA.dtype is dtype
    assert torch.equal(A, before)
    B = torch.randn(*shape, dtype=dtype)
    dAB = wrapped(A @ B)
    torch.testing.assert_close(dA * wrapped(B), dAB, rtol=1e-3, atol=1e-4)
    if len(shape) == 2:
        torch.testing.assert_close(dA, _gauss_det(A), rtol=1e-3, atol=1e-4)
    else:
        for i in range(shape[0]):
            torch.testing.assert_close(dA[i], wrapped(A[i]), rtol=1e-5, atol=1e-8)


def test_linalg_det_exact_anchors(monkeypatch):
    """精确锚：对角/三角矩阵 det = 对角乘积（精确）；2x2 手算 -2；
    奇异矩阵（行线性相关）det ~ 0。"""
    from unittest.mock import Mock

    torch.manual_seed(23)
    wrapped = _lapackless_wrapper(monkeypatch, _DET_ID, Mock())
    torch.testing.assert_close(
        wrapped(torch.diag(torch.tensor([2.0, -3.0, 0.5]))), torch.tensor(-3.0)
    )
    L = torch.tril(torch.randn(4, 4), diagonal=-1)
    dvals = torch.tensor([1.5, -2.0, 0.25, 3.0])
    torch.testing.assert_close(wrapped(L + torch.diag(dvals)), dvals.prod())
    torch.testing.assert_close(
        wrapped(torch.tensor([[1.0, 2.0], [3.0, 4.0]])), torch.tensor(-2.0)
    )
    S = torch.randn(3, 3)
    S[2] = S[0] + S[1]
    assert abs(float(wrapped(S))) < 1e-5


def test_linalg_det_grad_boundary_and_read_only(monkeypatch):
    """grad 守卫与只读契约（det 版）：grad_enabled 且 requires_grad 时透传
    捕获原生（复现原生失败、不静默丢梯度——哨兵与异常都转发）；no_grad 下
    requires_grad 张量走服务路径，输入值不被修改（detach 只读 host 视图，
    numpy 拷入自身工作区）。"""
    from unittest.mock import Mock

    torch.manual_seed(24)
    A = torch.randn(4, 4).requires_grad_(True)
    before = A.detach().clone()
    with torch.no_grad():
        wrapped = _lapackless_wrapper(monkeypatch, _DET_ID, Mock())
        out = wrapped(A)
    assert type(out) is torch.Tensor and tuple(out.shape) == ()
    assert torch.equal(A, before)
    sentinel = object()
    wrapped = _lapackless_wrapper(monkeypatch, _DET_ID, Mock(return_value=sentinel))
    assert wrapped(A) is sentinel
    boom = _lapackless_wrapper(
        monkeypatch, _DET_ID, Mock(side_effect=RuntimeError("native failure"))
    )
    with pytest.raises(RuntimeError, match="native failure"):
        boom(A)


def test_linalg_det_delegates_out_of_contract_calls(monkeypatch):
    """契约外调用透传捕获原函数（参数原样转发）：out 非 None（.out 变体
    无 numpy 对应物且无受害点）、非方阵（原生方阵错误保留）、0 元素、
    ndim<2、half/bfloat16/complex（原生 dispatch 语义未核）、非 CPU 设备、
    Tensor 子类与非 Tensor。"""
    from unittest.mock import Mock, call

    class SubTensor(torch.Tensor):
        pass

    sentinel = object()
    original = Mock(return_value=sentinel)
    wrapped = _lapackless_wrapper(monkeypatch, _DET_ID, original)
    A = torch.randn(4, 4)
    outbuf = torch.empty(())
    cases = [
        (A, dict(out=outbuf)),
        (torch.randn(4, 3), {}),
        (torch.zeros(0, 0), {}),
        (torch.randn(4), {}),
        (torch.randn(3, 3, dtype=torch.float16), {}),
        (torch.randn(3, 3, dtype=torch.bfloat16), {}),
        (torch.randn(3, 3, dtype=torch.complex64), {}),
        (torch.randn(3, 3, device="meta"), {}),
        (A.as_subclass(SubTensor), {}),
        ([[1.0, 2.0], [3.0, 4.0]], {}),
    ]
    for a, kwargs in cases:
        assert wrapped(a, **kwargs) is sentinel
        assert original.call_args == call(a, out=kwargs.get("out"))


def test_linalg_det_real_native_self_serves_or_declines():
    """真实栈自检（det）：捕获真实 builtin 过工厂——本机 2.13 镜像（无
    LAPACK）得到替换体并给出正确行列式；LAPACK 栈工厂主动拒绝（None）
    后直调原生成立。两种栈上 det(2*eye(3)) 都等于 8。"""
    A = torch.eye(3) * 2.0
    fn = _replace(_DET_ID)(torch.linalg.det) or torch.linalg.det
    torch.testing.assert_close(fn(A), torch.tensor(8.0))


def test_linalg_det_musa_tensor_passes_to_native(torch_musa_runtime, monkeypatch):
    """MUSA 输入透传契约（det 在 MUSA 的可用性属 vendor 侧问题：与 svd
    同族，本补丁不接管 MUSA 调用，原生行为如实保留）。"""
    from unittest.mock import Mock

    A = torch.randn(3, 3, device="musa")
    sentinel = object()
    wrapped = _lapackless_wrapper(monkeypatch, _DET_ID, Mock(return_value=sentinel))
    assert wrapped(A) is sentinel


def test_bucketize_mixed_int_cpu_passthrough():
    # Real CPU calls keep exact native behavior including both overloads and errors.
    wrapped = _torch_ops.replace_bucketize_mixed_int(torch.bucketize)
    a = torch.tensor([0, 2, 5], dtype=torch.int64)
    b = torch.tensor([1, 3], dtype=torch.int32)
    torch.testing.assert_close(
        wrapped(a, b, right=True), torch.bucketize(a, b, right=True)
    )
    torch.testing.assert_close(
        wrapped(2, b, right=True), torch.bucketize(2, b, right=True)
    )
    with pytest.raises(TypeError):
        wrapped(a, b, True)


def test_bucketize_mixed_int_promotes_only_musa_int32_operand(stub_module):
    from unittest.mock import Mock

    class Tensor:
        layout = "strided"
        is_nested = False

        def __init__(self, dtype, dev="musa"):
            self.dtype = dtype
            self.device = types.SimpleNamespace(type=dev)
            self.to = Mock(return_value=("promoted", dtype))

    stub_module(
        "torch",
        Tensor=Tensor,
        nn=types.SimpleNamespace(Parameter=type("Parameter", (Tensor,), {})),
        strided="strided",
        int32="i32",
        int64="i64",
    )
    orig = Mock(return_value="sentinel")
    wrapped = _torch_ops.replace_bucketize_mixed_int(orig)

    i64 = Tensor("i64")
    i32 = Tensor("i32")
    i64.device = i32.device
    assert wrapped(i64, i32, right=True) == "sentinel"
    i32.to.assert_called_once_with("i64")
    i64.to.assert_not_called()
    orig.assert_called_once_with(i64, ("promoted", "i32"), right=True)

    orig.reset_mock()
    i32.to.reset_mock()
    assert wrapped(i32, i64, out_int32=True) == "sentinel"
    i32.to.assert_called_once_with("i64")
    orig.assert_called_once_with(("promoted", "i32"), i64, out_int32=True)

    orig.reset_mock()
    i32.to.reset_mock()
    assert wrapped(3, i32, right=True) == "sentinel"
    i32.to.assert_called_once_with("i64")
    orig.assert_called_once_with(3, ("promoted", "i32"), right=True)

    # Same-dtype and CPU delegate without calling .to().
    orig.reset_mock()
    i64_b = Tensor("i64")
    i64_b.device = i64.device
    assert wrapped(i64, i64_b) == "sentinel"
    orig.assert_called_once_with(i64, i64_b)
    i64.to.assert_not_called()

    orig.reset_mock()
    cpu64 = Tensor("i64", dev="cpu")
    cpu32 = Tensor("i32", dev="cpu")
    cpu64.device = cpu32.device
    assert wrapped(cpu64, cpu32) == "sentinel"
    orig.assert_called_once_with(cpu64, cpu32)
    cpu32.to.assert_not_called()


def test_fp8_equal_promotes_only_musa_e4m3_and_e5m2(stub_module):
    from unittest.mock import Mock

    class Tensor:
        layout = "strided"
        is_nested = False

        def __init__(self, dtype, dev="musa"):
            self.dtype = dtype
            self.device = types.SimpleNamespace(type=dev)
            self.float = Mock(return_value=("fp32", dtype))

    stub_module(
        "torch",
        Tensor=Tensor,
        nn=types.SimpleNamespace(Parameter=type("Parameter", (Tensor,), {})),
        strided="strided",
        float8_e4m3fn="e4m3",
        float8_e5m2="e5m2",
        float32="fp32",
    )
    for factory, kw_ok in (
        (_torch_ops.replace_fp8_equal, True),
        (_torch_ops.replace_fp8_tensor_equal, False),
    ):
        orig = Mock(return_value=True)
        wrapped = factory(orig)
        a = Tensor("e4m3")
        b = Tensor("e4m3")
        b.device = a.device
        assert wrapped(a, b) is True
        a.float.assert_called_once_with()
        b.float.assert_called_once_with()
        orig.assert_called_once_with(("fp32", "e4m3"), ("fp32", "e4m3"))

        # Non-FP8 or CPU delegates without .float().
        orig.reset_mock()
        cpu_a = Tensor("e4m3", dev="cpu")
        cpu_b = Tensor("e4m3", dev="cpu")
        cpu_b.device = cpu_a.device
        assert wrapped(cpu_a, cpu_b) is True
        cpu_a.float.assert_not_called()
        orig.assert_called_once_with(cpu_a, cpu_b)

        if not kw_ok:
            with pytest.raises(TypeError):
                wrapped(self=a, other=b)


def test_empty_musa_norm_routes_to_vector_norm(stub_module):
    from unittest.mock import Mock

    class Tensor:
        layout = "strided"
        is_nested = False

        def __init__(self, n, dev="musa"):
            self._n = n
            self.device = types.SimpleNamespace(type=dev)

        def numel(self):
            return self._n

    vec = Mock(return_value="vec_zero")
    stub_module(
        "torch",
        Tensor=Tensor,
        SymInt=int,
        nn=types.SimpleNamespace(Parameter=type("Parameter", (Tensor,), {})),
        strided="strided",
        linalg=types.SimpleNamespace(vector_norm=vec),
    )
    orig = Mock(return_value="orig_val")
    wrapped = _torch_ops.replace_empty_musa_norm(orig)

    empty_m = Tensor(0, "musa")
    assert wrapped(empty_m) == "vec_zero"
    vec.assert_called_once_with(empty_m, 2, None, False, dtype=None)
    orig.assert_not_called()

    vec.reset_mock()
    out_buf = object()
    assert (
        wrapped(empty_m, p=1, dim=0, keepdim=True, out=out_buf, dtype="fp32")
        == "vec_zero"
    )
    vec.assert_called_once_with(empty_m, 1, [0], True, dtype="fp32", out=out_buf)
    orig.assert_not_called()

    # Non-empty MUSA, CPU empty, and nuclear norm stay on original.
    vec.reset_mock()
    orig.reset_mock()
    non_empty_m = Tensor(6, "musa")
    assert wrapped(non_empty_m, p="fro") == "orig_val"
    orig.assert_called_once_with(
        non_empty_m, p="fro", dim=None, keepdim=False, out=None, dtype=None
    )
    vec.assert_not_called()

    orig.reset_mock()
    empty_cpu = Tensor(0, "cpu")
    assert wrapped(empty_cpu) == "orig_val"
    orig.assert_called_once()
    vec.assert_not_called()

    orig.reset_mock()
    assert wrapped(empty_m, p="nuc") == "orig_val"
    orig.assert_called_once()
    vec.assert_not_called()


def test_empty_musa_mean_routes_to_sum_div_zero(stub_module):
    from unittest.mock import Mock

    class _DType:
        def __init__(self, *, is_floating_point=False, is_complex=False):
            self.is_floating_point = is_floating_point
            self.is_complex = is_complex

    f32 = _DType(is_floating_point=True)
    f64 = _DType(is_floating_point=True)
    i64 = _DType()

    class _DivResult:
        def __init__(self, label):
            self.label = label

        def __truediv__(self, other):
            return (self.label, "/", other)

        def div_(self, other):
            return (self.label, "div_", other)

    class Tensor:
        layout = "strided"
        is_nested = False

        def __init__(self, n, dev, dt=f32):
            self._n = n
            self.device = types.SimpleNamespace(type=dev)
            self.dtype = dt

        def numel(self):
            return self._n

    sum_mock = Mock(return_value=_DivResult("summed"))
    stub_module(
        "torch",
        Tensor=Tensor,
        dtype=_DType,
        float64=f64,
        nn=types.SimpleNamespace(Parameter=type("Parameter", (Tensor,), {})),
        strided="strided",
        sum=sum_mock,
    )
    orig = Mock(return_value="orig_val")
    orig.__name__ = "mean"
    wrapped_fn = _torch_ops.replace_empty_musa_mean(orig)
    wrapped_m = _torch_ops.replace_empty_musa_tensor_mean(orig)

    empty_m = Tensor(0, "musa", f32)
    assert wrapped_fn(empty_m) == ("summed", "/", 0)
    sum_mock.assert_called_once_with(empty_m, (), False)
    orig.assert_not_called()
    assert wrapped_fn.__dict__["_tma_cpu_double_builtin"][1] == "aten::mean"

    sum_mock.reset_mock()
    assert wrapped_m(empty_m, 0, True, dtype=f32) == ("summed", "/", 0)
    sum_mock.assert_called_once_with(empty_m, 0, True, dtype=f32)
    orig.assert_not_called()

    sum_mock.reset_mock()
    out_buf = Tensor(0, "musa", f32)
    out_buf.device = empty_m.device
    assert wrapped_fn(empty_m, dim=0, out=out_buf) == ("summed", "div_", 0)
    sum_mock.assert_called_once_with(empty_m, 0, False, out=out_buf)
    orig.assert_not_called()

    # Non-empty MUSA, CPU empty, FP64 (handled by double.py), and integral without float dtype delegate.
    for case in (
        Tensor(4, "musa", f32),
        Tensor(0, "cpu", f32),
        Tensor(0, "musa", f64),
        Tensor(0, "musa", i64),
    ):
        sum_mock.reset_mock()
        orig.reset_mock()
        assert wrapped_m(case) == "orig_val"
        orig.assert_called_once_with(case)
        sum_mock.assert_not_called()

    # Integral empty MUSA with explicit float32 dtype uses sum/0.
    sum_mock.reset_mock()
    orig.reset_mock()
    empty_i64 = Tensor(0, "musa", i64)
    assert wrapped_m(empty_i64, dtype=f32) == ("summed", "/", 0)
    sum_mock.assert_called_once_with(empty_i64, (), False, dtype=f32)
    orig.assert_not_called()


@pytest.mark.parametrize(
    "patch_id,musa_version,allowed",
    [
        ("torch.ops.bucketize.mixed-int-musa", "2.9.0.post1", False),
        ("torch.ops.bucketize.mixed-int-musa", "2.13.0.post1+ea6d1ac", True),
        ("torch.ops.bucketize.mixed-int-musa", "2.14.0rc1", False),
        ("torch.ops.equal.fp8-musa", "2.8.0", False),
        ("torch.ops.equal.fp8-musa", "2.9.0.post1", True),
        ("torch.ops.equal.fp8-musa", "2.13.0.post1+ea6d1ac", True),
        ("torch.ops.equal.fp8-musa", "2.14.0rc1", False),
        ("torch.ops.equal.fp8-tensor-musa", "2.9.0.post1", True),
        ("torch.ops.equal.fp8-tensor-musa", "2.14.0", False),
        ("torch.ops.norm.empty-musa", "2.8.0", False),
        ("torch.ops.norm.empty-musa", "2.9.0.post1", True),
        ("torch.ops.norm.empty-musa", "2.13.0.post1+ea6d1ac", True),
        ("torch.ops.norm.empty-musa", "2.14.0rc1", False),
        ("torch.ops.mean.empty-musa", "2.8.0", False),
        ("torch.ops.mean.empty-musa", "2.9.0.post1", True),
        ("torch.ops.mean.empty-musa", "2.13.0.post1+ea6d1ac", True),
        ("torch.ops.mean.empty-musa", "2.14.0rc1", False),
        ("torch.ops.mean.empty-tensor-musa", "2.9.0.post1", True),
        ("torch.ops.mean.empty-tensor-musa", "2.14.0", False),
    ],
)
def test_bucketize_and_fp8_equal_gates(monkeypatch, patch_id, musa_version, allowed):
    from training_musa_adaptor._engine import compat

    spec = next(p for p in _torch_ops.PATCHES if p.id == patch_id)
    monkeypatch.setattr(compat, "distribution_version", lambda name: musa_version)
    blocked, _ = compat.check_version_gate(spec.version_gates[0])
    assert (not blocked) is allowed
