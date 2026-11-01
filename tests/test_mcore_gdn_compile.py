"""Bridge selective GDN compile binding and actual invocation contracts."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.mcore_bridge import qwen35_gdn_compile as patch


@pytest.fixture
def native_registration(monkeypatch):
    for name in (
        "_NATIVE_REGIONS",
        "_NATIVE_HANDLES",
        "_NATIVE_LIBRARY",
        "_NATIVE_CLEANUP_FAILURE",
    ):
        assert getattr(patch, name) is None
        monkeypatch.setattr(patch, name, None)
    yield
    library = patch._NATIVE_LIBRARY
    if library is not None:
        library._destroy()


def test_native_regions_meta_and_process_lifetime(native_registration):
    # Meta exercises dispatcher/autograd schemas without a device or FLA import.
    fwd, bwd = Mock(), Mock()
    regions = patch._native_regions((fwd, bwd))
    assert patch._native_regions((fwd, bwd)) is regions
    namespace = torch.ops.training_musa_adaptor
    x = torch.empty(
        2, 65, 3, 128, device="meta", dtype=torch.bfloat16, requires_grad=True
    )
    y, rstd = namespace.qwen35_gdn_l2_fwd(x)
    assert y.shape == x.shape and y.dtype == x.dtype
    assert rstd.shape == x.shape[:-1] and rstd.dtype == torch.float32
    assert y.requires_grad and not rstd.requires_grad
    dx = torch.autograd.grad(y.sum(), x)[0]
    assert dx.shape == x.shape and dx.dtype == x.dtype
    alpha = torch.empty(2, 65, 6, device="meta", requires_grad=True)
    result = namespace.qwen35_gdn_softplus(alpha)
    assert torch.autograd.grad(result.sum(), alpha)[0].shape == alpha.shape
    fwd.assert_not_called()
    bwd.assert_not_called()
    with pytest.raises(RuntimeError, match="dispatchers changed"):
        patch._native_regions((Mock(), bwd))
    assert patch._native_regions((fwd, bwd)) is regions


def test_partial_registration_preserves_foreign_operator(native_registration):
    foreign = torch.library.Library("training_musa_adaptor", "FRAGMENT")
    foreign.define("qwen35_gdn_softplus(Tensor x) -> Tensor")
    try:
        with pytest.raises(RuntimeError, match="same name and overload"):
            patch._native_regions((Mock(), Mock()))
        namespace = torch.ops.training_musa_adaptor
        assert hasattr(namespace, "qwen35_gdn_softplus")
        assert not hasattr(namespace, "qwen35_gdn_l2_fwd")
        assert not hasattr(namespace, "qwen35_gdn_l2_bwd")
        assert patch._NATIVE_LIBRARY is None and patch._NATIVE_REGIONS is None
    finally:
        foreign._destroy()
    assert patch._native_regions((Mock(), Mock())) is patch._NATIVE_REGIONS


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_native_registration_failure_cleanup(
    native_registration, monkeypatch, cleanup_fails
):
    failure = RuntimeError("schema registration failed")
    cleanup = RuntimeError("library cleanup failed")
    library = Mock()
    library.define.side_effect = failure
    if cleanup_fails:
        library._destroy.side_effect = cleanup
    create = Mock(return_value=library)
    monkeypatch.setattr(torch.library, "Library", create)
    with pytest.raises(RuntimeError) as caught:
        patch._native_regions((Mock(), Mock()))
    assert caught.value is (cleanup if cleanup_fails else failure)
    library._destroy.assert_called_once()
    assert patch._NATIVE_REGIONS is None
    if cleanup_fails:
        with pytest.raises(
            RuntimeError, match="registration cleanup failed"
        ) as blocked:
            patch._native_regions((Mock(), Mock()))
        assert "library cleanup failed" in str(blocked.value)
        assert isinstance(patch._NATIVE_CLEANUP_FAILURE, str)
        create.assert_called_once()
        # Permit fixture cleanup of this synthetic failed owner.
        library._destroy.side_effect = None


def test_cpu_and_unknown_owners_preserve_original():
    def unrelated(self, hidden_states, attention_mask):
        return hidden_states

    assert patch.replace_gdn(unrelated) is None
    assert not patch._eligible(
        None, torch.ones(1, 2, 3), None, None, None, None, None, None, None, {}
    )


@pytest.mark.parametrize(
    "bridge,core,fla,allowed",
    [
        ("1.6.1", "0.19.2", "0.5.2", False),
        ("1.6.2", "0.19.1", "0.5.2", True),
        ("1.6.5+vendor", "0.19.2", "0.5.2", True),
        ("1.7.0rc1", "0.19.2", "0.5.2", False),
        ("1.6.5", "0.18.0", "0.5.2", False),
        ("1.6.5", "0.20.0", "0.5.2", False),
        ("1.6.5", "0.19.2", "0.5.1", False),
        ("1.6.5", "0.19.2", "0.5.3", False),
    ],
)
def test_gate_and_ownership(
    bridge, core, fla, allowed, engine, stub_module, monkeypatch
):
    from training_musa_adaptor._engine import compat

    monkeypatch.setattr(
        compat,
        "distribution_version",
        {
            "mcore-bridge": bridge,
            "megatron-core": core,
            "torch": "2.9.0.post1",
            "torch-musa": "2.9.0.post1",
            "fla-core": fla,
        }.get,
    )
    original = Mock()
    cls = type("GatedDeltaNet", (), {"forward": original})
    stub_module(patch._OWNER, GatedDeltaNet=cls)
    factory = Mock(return_value=object())
    engine.register((replace(patch.PATCHES[0], replace=factory),))
    engine.install()
    row = engine.report()["patches"][0]
    if allowed:
        assert row["status"] == "applied"
        factory.assert_called_once_with(original)
        engine.install()
        factory.assert_called_once()
        engine.uninstall()
    else:
        assert row["status"] == "skipped" and "does not match" in row["detail"]
        factory.assert_not_called()
    assert cls.forward is original


@pytest.mark.integration
@pytest.mark.musa
@pytest.mark.parametrize(
    "script,marker,count,extra",
    [
        (
            "qwen35_mcore_gdn_compile_smoke.py",
            '"event": "MCORE_GDN_COMPILE_PASS"',
            3,
            (),
        ),
        ("gdn_l2_compile_smoke.py", "FLA_L2_COMPILE_PASS", 1, ()),
        pytest.param(
            "qwen35_mcore_gdn_compile_smoke.py",
            '"event": "MCORE_GDN_COMPILE_PASS"',
            3,
            ("--autocast",),
            id="bf16-autocast",
        ),
    ],
)
def test_real_mcore_gdn_compile(script, marker, count, extra):
    import os
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env

    if os.environ.get("TMA_RUN_INTEGRATION") != "1":
        pytest.skip("set TMA_RUN_INTEGRATION=1 with MUSA, mcore-bridge and TileLang")
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name(script)),
            *extra,
        ],
        env=integration_env(),
        text=True,
        capture_output=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count(marker) == count


@pytest.mark.parametrize(
    "overrides",
    [
        {"mask": object()},
        {"packed": object()},
        {"cache": object()},
        {"kwargs": {"padding_free": True}},
        {"training": False},
        {"grad": False},
        {"dtype": torch.float32},
        {"device": "cuda"},
        {"device": "cpu"},
    ],
)
def test_preflight_rejects_before_model_or_device_mutation(overrides, monkeypatch):
    from types import SimpleNamespace

    class Tensor:
        device = SimpleNamespace(type=overrides.get("device", "musa"))
        dtype = overrides.get("dtype", torch.bfloat16)
        ndim = 3
        shape = (64, 1, 128)

    monkeypatch.setattr(torch, "Tensor", Tensor)
    monkeypatch.setattr(torch, "is_grad_enabled", lambda: overrides.get("grad", True))
    model = SimpleNamespace(training=overrides.get("training", True))
    assert not patch._eligible(
        model,
        Tensor(),
        overrides.get("mask"),
        None,
        overrides.get("cache"),
        None,
        overrides.get("packed"),
        None,
        None,
        overrides.get("kwargs", {}),
    )


def test_preflight_rejects_pipeline_or_expert_parallelism(monkeypatch):
    import types

    hidden = types.SimpleNamespace(
        device=types.SimpleNamespace(type="musa"),
        dtype=torch.bfloat16,
        ndim=3,
        shape=(1, 64, 128),
    )
    model = types.SimpleNamespace(
        training=True,
        config=types.SimpleNamespace(
            context_parallel_size=1,
            pipeline_model_parallel_size=2,
            expert_model_parallel_size=1,
            fp8=False,
            fp8_param=False,
        ),
    )
    monkeypatch.setattr(torch, "Tensor", type(hidden))
    assert not patch._eligible(
        model, hidden, None, None, None, None, None, None, None, {}
    )


def test_unknown_source_rejected_without_compile(fake_package, monkeypatch):
    import importlib

    name = fake_package(
        "unknown_mcore_gdn",
        """
        def l2norm(x): return x
        def forward(self, hidden_states, attention_mask):
            return hidden_states, None
    """,
    )
    module = importlib.import_module(name)
    module.forward.__module__ = patch._OWNER
    module.l2norm.__module__ = "fla.modules.l2norm"
    monkeypatch.setattr(patch, "distribution_version", lambda _: "known")
    compiler = Mock(side_effect=AssertionError("unknown target compiled"))
    monkeypatch.setattr(patch, "native_compile", lambda: compiler)
    assert patch.replace_gdn(module.forward) is None
    compiler.assert_not_called()


@pytest.mark.integration
@pytest.mark.musa
@pytest.mark.parametrize("world", [1, 2])
def test_new_process_gdn_resume(world, tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    import numpy as np

    from tests.conftest import integration_env

    if os.environ.get("TMA_RUN_INTEGRATION") != "1":
        pytest.skip("set TMA_RUN_INTEGRATION=1 with the audited MUSA GDN stack")
    command = [sys.executable]
    if world > 1:
        command += [
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={world}",
        ]
    command += [str(Path(__file__).with_name("qwen35_gdn_resume_smoke.py"))]
    command += ["--master-optimizer"]
    for name, extra in [
        ("enabled", []),
        ("baseline", ["--baseline"]),
        ("resumed", ["--resume", str(tmp_path / "enabled")]),
        ("baseline-resumed", ["--baseline", "--resume", str(tmp_path / "baseline")]),
    ]:
        result = subprocess.run(
            command + ["--output", str(tmp_path / name)] + extra,
            env=integration_env(),
            capture_output=True,
            text=True,
            timeout=900,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stdout.count("GDN_RESTART_PASS") == world
    for rank in range(world):
        states = {
            name: torch.load(
                tmp_path / name / f"final-{rank}.pt",
                map_location="cpu",
                weights_only=False,
            )
            for name in ("enabled", "baseline", "resumed", "baseline-resumed")
        }
        for first, second in [("enabled", "resumed"), ("baseline", "baseline-resumed")]:
            a, b = states[first], states[second]
            for key in ("model", "optimizer", "scheduler"):
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
            for key in ("torch", "musa", "tracker"):
                torch.testing.assert_close(a["rng"][key], b["rng"][key], rtol=0, atol=0)
            assert a["rng"]["python"] == b["rng"]["python"]
            np.testing.assert_equal(a["rng"]["numpy"], b["rng"]["numpy"])
        # Between algorithms retain the independently measured 2% relative
        # bound, while same-algorithm restart must be bitwise exact above.
        for key, value in states["enabled"]["model"].items():
            expected = states["baseline"]["model"][key]
            assert torch.isfinite(value).all()
            error = (
                value.double() - expected.double()
            ).norm() / expected.double().norm().clamp_min(1e-12)
            assert error.item() < 0.02, (key, error.item())
        for key in ("torch", "musa", "tracker"):
            torch.testing.assert_close(
                states["enabled"]["rng"][key],
                states["baseline"]["rng"][key],
                rtol=0,
                atol=0,
            )


@pytest.mark.integration
@pytest.mark.musa
def test_full_dense_moe_lm_with_native_master_optimizer():
    import os
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env

    if os.environ.get("TMA_RUN_INTEGRATION") != "1":
        pytest.skip("set TMA_RUN_INTEGRATION=1 with the audited Megatron/MUSA stack")
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("qwen35_gdn_full_model_smoke.py")),
            "--master-optimizer",
        ],
        env=integration_env(),
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count('"event": "FULL_GDN_MODEL_PASS"') == 4


@pytest.mark.integration
@pytest.mark.musa
def test_eight_rank_pp_ep_training_state(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env

    if os.environ.get("TMA_RUN_INTEGRATION") != "1":
        pytest.skip("set TMA_RUN_INTEGRATION=1 with eight idle MUSA devices")
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=8",
        str(Path(__file__).with_name("qwen35_gdn_pp_ep_smoke.py")),
    ]
    for name, extra in [("baseline", ["--baseline"]), ("enabled", [])]:
        result = subprocess.run(
            command + ["--output", str(tmp_path / name)] + extra,
            env=integration_env(),
            text=True,
            capture_output=True,
            timeout=900,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stdout.count("GDN_PP_EP_PASS") == 8

    def compare(actual, expected, path):
        if isinstance(actual, torch.Tensor):
            assert (
                actual.shape == expected.shape and actual.dtype == expected.dtype
            ), path
            if not actual.numel():
                return
            assert torch.isfinite(actual).all() and torch.isfinite(expected).all(), path
            error = (
                actual.double() - expected.double()
            ).norm() / expected.double().norm().clamp_min(1e-12)
            assert error.item() < 0.02, (
                path,
                error.item(),
                (actual.double() - expected.double()).abs().max().item(),
            )
        elif isinstance(actual, dict):
            assert actual.keys() == expected.keys(), path
            for key in actual:
                compare(actual[key], expected[key], path + "." + str(key))
        elif isinstance(actual, (tuple, list)):
            for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
                compare(left, right, path + "." + str(index))
        else:
            assert actual == expected, (path, actual, expected)

    for rank in range(8):
        actual = torch.load(
            tmp_path / "enabled" / f"rank-{rank}.pt",
            map_location="cpu",
            weights_only=False,
        )
        expected = torch.load(
            tmp_path / "baseline" / f"rank-{rank}.pt",
            map_location="cpu",
            weights_only=False,
        )
        compare(actual, expected, f"rank-{rank}")
