"""Zero-centered RMSNorm on the MUSA TE 2.13 fork: 1 + gamma, nothing else touched."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import Mock

import pytest

from training_musa_adaptor import backends
from training_musa_adaptor.patches.transformer_engine import rmsnorm as patch

torch = pytest.importorskip("torch")

PATCH_ID = "transformer_engine.rmsnorm.zero-centered-gamma"
(SPEC,) = [p for p in patch.PATCHES if p.id == PATCH_ID]


@pytest.fixture(autouse=True)
def _clean_state():
    yield
    patch._uninstall_rmsnorm_zero_centered()


@pytest.fixture
def drops(monkeypatch):
    def set_(value):
        probe = Mock(return_value=value)
        monkeypatch.setattr(patch, "_rmsnorm_drops_zero_centered", probe)
        return probe

    return set_


def _gamma():
    return (torch.randn(8) * 0.05).to(torch.bfloat16)


def _passed_gamma(original, index):
    (args,) = [c.args for c in original.call_args_list]
    return args[index], args[-1]


CALLS = [
    (
        patch._rmsnorm_fwd_zero_centered,
        lambda g: ("x", g, 1e-6, None, None, "bf16", 0),
        1,
    ),
    (patch._rmsnorm_bwd_zero_centered, lambda g: ("dz", "x", "rs", g, 0), 3),
    (patch._rmsnorm_bwd_add_zero_centered, lambda g: ("dz", "x", "add", "rs", g, 0), 4),
]


@pytest.mark.parametrize("factory, head, index", CALLS)
def test_zero_centered_calls_run_as_one_plus_gamma(drops, factory, head, index):
    drops(True)
    original = Mock(return_value="out")
    gamma = _gamma()
    assert factory(original, Mock())(*head(gamma), True) == "out"
    passed, flag = _passed_gamma(original, index)
    assert flag is False
    assert passed.dtype is gamma.dtype
    assert torch.equal(passed, (gamma.float() + 1).to(gamma.dtype))
    others = [a for i, a in enumerate(original.call_args.args[:-1]) if i != index]
    assert others == [a for i, a in enumerate(head(gamma)) if i != index]


@pytest.mark.parametrize("factory, head, index", CALLS)
def test_a_kernel_that_honors_the_flag_is_untouched(drops, factory, head, index):
    drops(False)
    original = Mock()
    gamma = _gamma()
    factory(original, Mock())(*head(gamma), True)
    passed, flag = _passed_gamma(original, index)
    assert passed is gamma and flag is True


@pytest.mark.parametrize("factory, head, index", CALLS)
def test_non_centered_calls_never_probe(drops, factory, head, index):
    probe = drops(True)
    original = Mock()
    gamma = _gamma()
    factory(original, Mock())(*head(gamma), False)
    passed, flag = _passed_gamma(original, index)
    assert passed is gamma and flag is False
    probe.assert_not_called()


def _rows_inputs(dtype=torch.bfloat16):
    torch.manual_seed(5)
    x = torch.randn(6, 16).to(dtype)
    gamma = (torch.randn(16) * 0.01).to(dtype)
    return x, gamma


def _reference(x, gamma, dz, eps=1e-6):
    xr = x.double().requires_grad_()
    gr = gamma.double().requires_grad_()
    y = xr * torch.rsqrt(xr.square().mean(-1, keepdim=True) + eps) * (gr + 1)
    y.backward(dz.double())
    return y.detach(), xr.grad, gr.grad


def test_zero_centered_rows_run_in_fp32_without_the_kernel(drops, monkeypatch):
    drops(True)
    monkeypatch.setattr(patch, "_torch_dtype", lambda otype: torch.bfloat16)
    original = Mock()
    x, gamma = _rows_inputs()
    y, mu, rsigma = patch._rmsnorm_fwd_zero_centered(original, Mock())(
        x, gamma, 1e-6, None, None, "bf16", 0, True
    )
    original.assert_not_called()
    assert mu is None and y.dtype is torch.bfloat16
    assert rsigma.dtype is torch.float32 and rsigma.shape == (6,)
    dz = torch.randn_like(x)
    ref_y, ref_dx, ref_dgamma = _reference(x, gamma, dz)
    torch.testing.assert_close(y.double(), ref_y, rtol=1e-2, atol=1e-2)
    dx, dgamma = patch._rmsnorm_bwd_zero_centered(original, Mock())(
        dz, x, rsigma, gamma, 0, True
    )
    original.assert_not_called()
    assert (dx.dtype, dgamma.dtype) == (x.dtype, gamma.dtype)
    torch.testing.assert_close(dx.double(), ref_dx, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dgamma.double(), ref_dgamma, rtol=2e-2, atol=2e-2)
    add = torch.randn_like(x)
    dx_add, dgamma_add = patch._rmsnorm_bwd_add_zero_centered(original, Mock())(
        dz, x, add, rsigma, gamma, 0, True
    )
    original.assert_not_called()
    torch.testing.assert_close(
        dx_add.double(), (ref_dx + add.double()), rtol=2e-2, atol=2e-2
    )
    assert torch.equal(dgamma_add, dgamma)


def test_explicit_output_keeps_its_identity(drops, monkeypatch):
    drops(True)
    monkeypatch.setattr(patch, "_torch_dtype", lambda otype: torch.float32)
    x, gamma = _rows_inputs(torch.float32)
    out = torch.empty_like(x)
    y, _, _ = patch._rmsnorm_fwd_zero_centered(Mock(), Mock())(
        x, gamma, 1e-6, out, None, "fp32", 0, True
    )
    assert y is out
    torch.testing.assert_close(y, _reference(x, gamma, torch.ones_like(x))[0].float())


def test_quantized_calls_keep_the_kernel_with_one_plus_gamma(drops, monkeypatch):
    drops(True)
    monkeypatch.setattr(patch, "_torch_dtype", lambda otype: torch.bfloat16)
    original = Mock(return_value="out")
    x, gamma = _rows_inputs()
    quantizer = object()
    fixed = patch._rmsnorm_fwd_zero_centered(original, Mock())
    assert fixed(x, gamma, 1e-6, None, quantizer, "bf16", 0, True) == "out"
    passed, flag = _passed_gamma(original, 1)
    assert flag is False and torch.equal(passed, (gamma.float() + 1).to(gamma.dtype))


@pytest.mark.parametrize("output, expected", [(0.0, True), (1.0, False)])
def test_probe_measures_once_per_device(monkeypatch, output, expected):
    monkeypatch.setattr(patch, "_bf16_otype", lambda: "bf16")
    fwd = Mock(side_effect=lambda x, w, *rest: [torch.full_like(x, output), None, None])
    device = torch.device("cpu")
    assert patch._rmsnorm_drops_zero_centered(fwd, device) is expected
    assert patch._rmsnorm_drops_zero_centered(fwd, device) is expected
    fwd.assert_called_once()
    x, w, eps, ln_out, quantizer, otype, sm_margin, flag = fwd.call_args.args
    assert float(w.abs().max()) == 0.0 and flag is True and otype == "bf16"


@pytest.fixture
def holders(stub_module, monkeypatch):
    monkeypatch.setattr(backends, "musa_available", lambda: True)
    fwd, bwd, bwd_add = Mock(name="fwd"), Mock(name="bwd"), Mock(name="bwd_add")
    tex = stub_module(
        "transformer_engine_torch",
        rmsnorm_fwd=fwd,
        rmsnorm_bwd=bwd,
        rmsnorm_bwd_add=bwd_add,
    )
    star = stub_module(
        "transformer_engine.pytorch.cpp_extensions",
        rmsnorm_fwd=fwd,
        rmsnorm_bwd=bwd,
        rmsnorm_bwd_add=bwd_add,
    )
    ops = stub_module(
        "transformer_engine.pytorch.ops.basic.rmsnorm", rmsnorm_fwd=fwd, rmsnorm_bwd=bwd
    )
    foreign = stub_module("not_transformer_engine", rmsnorm_fwd=fwd)
    return (fwd, bwd, bwd_add), (tex, star, ops), foreign


def test_install_rebinds_every_te_holder_and_undo_restores(holders):
    originals, modules, foreign = holders
    assert patch._install_rmsnorm_zero_centered() is None
    for module in modules:
        for original in originals:
            name = {
                originals[0]: "rmsnorm_fwd",
                originals[1]: "rmsnorm_bwd",
                originals[2]: "rmsnorm_bwd_add",
            }[original]
            if name in vars(module):
                assert getattr(module, name).__wrapped__ is original
    assert (
        foreign.rmsnorm_fwd is originals[0]
    ), "only transformer_engine modules are rebound"
    assert patch._install_rmsnorm_zero_centered() is False, "already owned"
    patch._uninstall_rmsnorm_zero_centered()
    tex, star, ops = modules
    assert (tex.rmsnorm_fwd, star.rmsnorm_bwd, ops.rmsnorm_bwd) == (
        originals[0],
        originals[1],
        originals[1],
    )


def test_undo_keeps_a_later_owners_binding(holders):
    originals, (tex, _, _), _ = holders
    patch._install_rmsnorm_zero_centered()
    later = Mock()
    tex.rmsnorm_fwd = later
    patch._uninstall_rmsnorm_zero_centered()
    assert tex.rmsnorm_fwd is later


def test_declines_without_a_live_musa_device(holders, monkeypatch):
    originals, (tex, _, _), _ = holders
    monkeypatch.setattr(backends, "musa_available", lambda: False)
    assert patch._install_rmsnorm_zero_centered() is False
    assert tex.rmsnorm_fwd is originals[0]


@pytest.mark.parametrize(
    "version, applies",
    [
        ("2.0.0+651a47b7", False),
        ("2.12.0", False),
        ("2.13.0+213a232e", True),
        ("2.13.1", True),
        ("2.14.0", False),
    ],
)
def test_gate_bounds(engine, fake_package, monkeypatch, version, applies):
    import importlib

    from training_musa_adaptor._engine import compat as _compat

    monkeypatch.setattr(_compat, "distribution_version", lambda name: version)
    trigger = fake_package("rmsnorm_gate_trigger", "")
    run = Mock(return_value=None)
    engine.register([replace(SPEC, trigger=trigger, run=run, undo=None)])
    engine.install()
    importlib.import_module(trigger)
    record = engine.report()["patches"][0]
    assert (record["status"] == "applied") is applies, record
    assert run.called is applies


@pytest.mark.musa
def test_real_te_modules_match_the_fp32_reference(tmp_path):
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env, write_patch_config
    from training_musa_adaptor._engine.compat import check_version_gate

    if (
        importlib.util.find_spec("torch_musa") is None
        or importlib.util.find_spec("transformer_engine") is None
    ):
        pytest.skip("torch_musa / transformer_engine unavailable")
    for gate in SPEC.version_gates:
        blocked, reason = check_version_gate(gate)
        if blocked:
            pytest.skip(reason)
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("te_rmsnorm_zero_centered_smoke.py")),
        ],
        env=integration_env(
            {
                "TRAINING_MUSA_ADAPTOR_CONFIG": write_patch_config(
                    tmp_path, only=[PATCH_ID]
                )
            }
        ),
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode == 77:
        pytest.skip("no MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count('"status": "passed"') == 6
