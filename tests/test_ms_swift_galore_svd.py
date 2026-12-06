"""GaLore's numpy SVD fallback only covers LAPACK-less host stacks."""

import sys
from dataclasses import replace

import numpy
import pytest
import torch

from training_musa_adaptor.patches.ms_swift import galore_svd as patch


def _original(self, weights, rank, type):
    raise AssertionError("upstream svd must not run on audited host stacks")


@pytest.fixture
def replacement(monkeypatch):
    """Factory output under a forced LAPACK-less build."""
    monkeypatch.setattr(torch._C, "has_lapack", False, raising=False)
    built = patch.replace_get_orthogonal_matrix(_original)
    assert built is not None
    return built


# ------------------------------------------------------------------
# Factory probe
# ------------------------------------------------------------------


def test_factory_applies_on_lapackless_build(monkeypatch):
    monkeypatch.setattr(torch._C, "has_lapack", False, raising=False)
    built = patch.replace_get_orthogonal_matrix(_original)
    assert built is not None
    assert built.__wrapped__ is _original


def test_factory_declines_on_lapack_build(monkeypatch):
    monkeypatch.setattr(torch._C, "has_lapack", True, raising=False)
    assert patch.replace_get_orthogonal_matrix(_original) is None


def test_factory_declines_when_probe_attribute_missing(monkeypatch):
    # A missing has_lapack attribute is no evidence of a LAPACK gap.
    monkeypatch.delattr(torch._C, "has_lapack", raising=False)
    assert patch.replace_get_orthogonal_matrix(_original) is None


def test_factory_declines_without_numpy(monkeypatch):
    monkeypatch.setattr(torch._C, "has_lapack", False, raising=False)
    monkeypatch.setitem(sys.modules, "numpy", None)
    assert patch.replace_get_orthogonal_matrix(_original) is None


# ------------------------------------------------------------------
# Numerical contract on host tensors
# ------------------------------------------------------------------


def test_right_type_shape_dtype_device_orthogonality(replacement):
    torch.manual_seed(0)
    weights = torch.randn(8, 4)
    B = replacement(None, weights, 2, "right")
    assert B.shape == (2, 4)
    assert B.dtype == torch.float32
    assert B.device.type == "cpu"
    assert torch.allclose(B @ B.t(), torch.eye(2), atol=1e-5)
    # Rows agree with an independent numpy SVD up to per-row sign; the
    # factor choice (Vh rows, not U) is part of the upstream contract.
    _, _, ref_vh = numpy.linalg.svd(weights.numpy(), full_matrices=False)
    agreement = B @ torch.from_numpy(ref_vh[:2]).t()
    assert torch.allclose(agreement.abs(), torch.eye(2), atol=1e-5)


def test_left_type_shape_and_orthogonality(replacement):
    torch.manual_seed(1)
    weights = torch.randn(4, 8)
    A = replacement(None, weights, 3, "left")
    assert A.shape == (4, 3)
    assert A.dtype == torch.float32
    assert torch.allclose(A.t() @ A, torch.eye(3), atol=1e-5)


def test_full_type_returns_both_factors(replacement):
    torch.manual_seed(2)
    weights = torch.randn(6, 5)
    A, B = replacement(None, weights, 2, "full")
    assert A.shape == (6, 2)
    assert B.shape == (2, 5)
    assert torch.allclose(A.t() @ A, torch.eye(2), atol=1e-5)
    assert torch.allclose(B @ B.t(), torch.eye(2), atol=1e-5)


def test_bfloat16_round_trip_preserves_dtype(replacement):
    torch.manual_seed(3)
    weights = torch.randn(8, 4, dtype=torch.bfloat16)
    A, B = replacement(None, weights, 2, "full")
    assert A.dtype == torch.bfloat16
    assert B.dtype == torch.bfloat16
    assert A.device.type == "cpu" and B.device.type == "cpu"
    # Columns/rows stay orthogonal after the bf16 round trip.
    assert torch.allclose(A.float().t() @ A.float(), torch.eye(2), atol=0.06)
    assert torch.allclose(B.float() @ B.float().t(), torch.eye(2), atol=0.06)


def test_invalid_type_raises_upstream_message(replacement):
    weights = torch.randn(8, 4)
    with pytest.raises(ValueError, match="type should be left, right or full"):
        replacement(None, weights, 2, "bogus")


def test_unaudited_device_falls_back_to_original(monkeypatch):
    monkeypatch.setattr(torch._C, "has_lapack", False, raising=False)
    calls = []

    def original(self, weights, rank, type):
        calls.append((rank, type))
        return "upstream-result"

    built = patch.replace_get_orthogonal_matrix(original)
    weights = torch.randn(8, 4, device="meta")
    assert built(None, weights, 2, "right") == "upstream-result"
    assert calls == [(2, "right")]


# ------------------------------------------------------------------
# MUSA device contract (device round trip project() relies on)
# ------------------------------------------------------------------


def _musa_available() -> bool:
    try:
        torch.empty(1, device="musa")
    except Exception:
        return False
    return True


@pytest.mark.skipif(not _musa_available(), reason="no MUSA device")
def test_musa_tensor_returns_musa_result(replacement):
    torch.manual_seed(4)
    weights = torch.randn(8, 4, device="musa")
    B = replacement(None, weights, 2, "right")
    assert B.device.type == "musa"
    assert B.dtype == torch.float32
    # project() multiplies the result against the gradient immediately:
    # an on-device matmul must succeed without any host copy.
    projected = torch.matmul(weights, B.t())
    assert projected.device.type == "musa"
    assert torch.allclose(B @ B.t(), torch.eye(2, device="musa"), atol=1e-5)


@pytest.mark.skipif(not _musa_available(), reason="no MUSA device")
def test_musa_bfloat16_round_trip(replacement):
    torch.manual_seed(5)
    weights = torch.randn(8, 4, dtype=torch.bfloat16, device="musa")
    A, B = replacement(None, weights, 2, "full")
    assert A.device.type == "musa" and B.device.type == "musa"
    assert A.dtype == torch.bfloat16 and B.dtype == torch.bfloat16
    assert torch.matmul(weights, B.t()).device.type == "musa"


# ------------------------------------------------------------------
# Signature and call contract
# ------------------------------------------------------------------


def test_wraps_metadata_and_code_object(replacement):
    assert replacement.__wrapped__ is _original
    assert replacement.__name__ == _original.__name__
    code = replacement.__code__
    assert code.co_argcount == 4
    assert code.co_varnames[:4] == ("self", "weights", "rank", "type")
    # No *args/**kwargs absorption (CO_VARARGS 0x04 | CO_VARKEYWORD 0x08).
    assert code.co_flags & 0x0C == 0


def test_call_contract_positional_and_keyword(replacement):
    weights = torch.randn(8, 4)
    by_keyword = replacement(self=None, weights=weights, rank=2, type="right")
    assert by_keyword.shape == (2, 4)
    with pytest.raises(TypeError):
        replacement(None, weights, 2, "right", "extra")


# ------------------------------------------------------------------
# Registration, gates and reversibility through the real engine
# ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("distribution", "version", "allowed"),
    [
        ("ms-swift", "3.12.6", False),  # module path does not exist yet
        ("ms-swift", "4.0.0", True),  # lower bound: target path exists
        ("ms-swift", "4.2.0", True),
        ("ms-swift", "4.5.3", True),
        ("ms-swift", "4.6.1", True),  # audited tail of the 4.6 line
        ("ms-swift", "4.7.0", False),  # unaudited conservative boundary
        ("ms-swift", "5.0.0", False),
        ("ms-swift", "4.0.0rc0", False),  # prerelease below the lower bound
        ("ms-swift", "4.6.0rc1", True),  # prerelease inside the interval
        ("ms-swift", "4.6.1+musa", True),  # vendor local suffix
        ("torch", "2.8.0", True),  # no torch clause declared
        ("torch", "3.1.0", True),
        ("torch-musa", "2.7.1", True),
    ],
)
def test_registration_gate_and_reversible_bindings(
    engine, stub_module, monkeypatch, distribution, version, allowed
):
    from training_musa_adaptor._engine import compat

    class GaLoreProjector:
        def get_orthogonal_matrix(self, weights, rank, type):
            raise AssertionError("gate test must not execute the method")

    original = GaLoreProjector.get_orthogonal_matrix
    module = stub_module("swift_galore_gate", GaLoreProjector=GaLoreProjector)
    versions = {
        "ms-swift": "4.5.3",
        "torch": "2.9.0.post1",
        "torch-musa": "2.9.0.post1",
    }
    versions[distribution] = version
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    # The factory probe must see a LAPACK-less build for the allowed cases;
    # on this stack torch._C.has_lapack is False already, but force it so
    # the test also passes on LAPACK-capable builds.
    monkeypatch.setattr(torch._C, "has_lapack", False, raising=False)
    engine.register(
        [
            replace(
                p,
                target=p.target.replace(
                    "swift.optimizers.galore.galore_projector",
                    "swift_galore_gate",
                ),
                rebind_prefixes=(),
            )
            for p in patch.PATCHES
        ]
    )
    engine.install()
    records = engine.report()["patches"]
    assert [r["status"] for r in records] == ["applied" if allowed else "skipped"]
    if not allowed:
        assert all("does not match" in r["detail"] for r in records)
    bound = module.GaLoreProjector.get_orthogonal_matrix
    if allowed:
        assert bound is not original and bound.__wrapped__ is original
    else:
        assert bound is original
    engine.uninstall()
    assert module.GaLoreProjector.get_orthogonal_matrix is original


def test_factory_decline_reported_by_engine(engine, stub_module, monkeypatch):
    from training_musa_adaptor._engine import compat

    class GaLoreProjector:
        def get_orthogonal_matrix(self, weights, rank, type):
            raise AssertionError("decline test must not execute the method")

    original = GaLoreProjector.get_orthogonal_matrix
    module = stub_module("swift_galore_decline", GaLoreProjector=GaLoreProjector)
    versions = {
        "ms-swift": "4.6.1",
        "torch": "2.9.0.post1",
        "torch-musa": "2.9.0.post1",
    }
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    # A LAPACK-capable build: the gate passes, the factory declines, and
    # the engine must report the exact decline reason without touching
    # the binding.
    monkeypatch.setattr(torch._C, "has_lapack", True, raising=False)
    engine.register(
        [
            replace(
                p,
                target=p.target.replace(
                    "swift.optimizers.galore.galore_projector",
                    "swift_galore_decline",
                ),
                rebind_prefixes=(),
            )
            for p in patch.PATCHES
        ]
    )
    engine.install()
    records = engine.report()["patches"]
    assert [r["status"] for r in records] == ["skipped"]
    assert records[0]["detail"] == "patch declined to run"
    assert module.GaLoreProjector.get_orthogonal_matrix is original
    engine.uninstall()
    assert module.GaLoreProjector.get_orthogonal_matrix is original
