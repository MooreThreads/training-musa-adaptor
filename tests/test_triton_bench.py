"""Benchmark local work without waiting for an unrelated communication stream."""

from types import SimpleNamespace

import pytest
import torch

from training_musa_adaptor.patches.torch import triton_bench as patch


@pytest.fixture
def bench(monkeypatch, stub_module):
    calls = []
    stream = SimpleNamespace(synchronize=lambda: calls.append("sync"))

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self, active_stream):
            assert active_stream is stream

        def elapsed_time(self, end):
            return 5.0

    musa = SimpleNamespace(current_stream=lambda: stream, Event=Event)
    monkeypatch.setattr(torch, "musa", musa, raising=False)
    driver = SimpleNamespace(
        get_device_interface=lambda: musa,
        get_empty_cache_for_benchmark=lambda: SimpleNamespace(
            zero_=lambda: calls.append("flush")
        ),
    )
    runtime = stub_module("triton.runtime", driver=SimpleNamespace(active=driver))
    stub_module("triton", runtime=runtime)
    monkeypatch.setattr(patch, "distribution_version", lambda name: "known")

    def original(
        fn,
        warmup=25,
        rep=100,
        grad_to_none=None,
        quantiles=None,
        return_mode="mean",
        device_type=None,
    ):
        calls.append(
            (fn, warmup, rep, grad_to_none, quantiles, return_mode, device_type)
        )
        return "original"

    original.__module__ = "triton.testing"
    return patch.replace_do_bench(original), calls, driver


def test_current_stream_timing_flush_gradients_and_statistics(bench):
    wrapped, calls, _ = bench
    tensor = SimpleNamespace(grad=object())
    result = wrapped(
        lambda: calls.append("kernel"),
        warmup=2,
        rep=3,
        grad_to_none=[tensor],
        return_mode="all",
    )
    assert result == [5.0] * 3
    assert calls.count("kernel") == 11
    assert calls.count("flush") == 8
    assert calls.count("sync") == 3
    assert tensor.grad is None
    assert wrapped(lambda: None, warmup=0, rep=0, quantiles=[0.5]) == 5.0


def test_other_driver_passthrough_and_kernel_failure(bench):
    wrapped, calls, driver = bench
    callback = lambda: None
    driver.get_device_interface = lambda: object()
    assert wrapped(callback, 1, 2, [], [0.5], "min", "cuda") == "original"
    assert calls == [(callback, 1, 2, [], [0.5], "min", "cuda")]
    driver.get_device_interface = lambda: torch.musa
    calls.clear()

    def fail():
        raise RuntimeError("kernel failed")

    with pytest.raises(RuntimeError, match="kernel failed"):
        wrapped(fail)
    assert not calls
    with pytest.raises(TypeError):
        wrapped(callback, unknown=True)

    def unexpected_driver():
        raise RuntimeError("invalid mode must not initialize the driver")

    driver.get_device_interface = unexpected_driver
    with pytest.raises(AssertionError):
        wrapped(callback, return_mode="invalid")


def test_decline_unknown_signature_or_metadata(bench, monkeypatch):
    original = bench[0].__wrapped__
    monkeypatch.setattr(patch, "distribution_version", lambda name: None)
    assert patch.replace_do_bench(original) is None
    monkeypatch.setattr(patch, "distribution_version", lambda name: "known")

    def unsupported():
        pass

    unsupported.__module__ = "triton.testing"
    assert patch.replace_do_bench(unsupported) is None
    original.__module__ = "third_party"
    assert patch.replace_do_bench(original) is None


@pytest.mark.parametrize(
    "triton,musa,allowed",
    [
        ("3.1.0", "2.9.0.post1", False),
        ("3.2.0rc1", "2.9.0.post1", False),
        ("3.2.0", "2.9.0.post1", True),
        ("3.2.0+musa", "2.9.0.post1", True),
        ("3.3.0", "2.9.0.post1", False),
        ("3.2.0", "2.7.1", False),
        ("3.2.0", "2.8.0", False),
        ("3.2.0", "2.9.0", True),
        ("3.2.0", "2.9.1", True),
        ("3.2.0", "2.10.0", False),
    ],
)
def test_gate_binding_and_restore(
    bench, engine, stub_module, monkeypatch, triton, musa, allowed
):
    from training_musa_adaptor._engine import compat

    versions = {"triton-musa": triton, "torch-musa": musa}
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    original = bench[0].__wrapped__
    target = stub_module("triton.testing", do_bench=original)
    engine.register(patch.PATCHES)
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied"
        assert target.do_bench is not original
        engine.uninstall()
        assert target.do_bench is original
    else:
        assert record["status"] == "skipped"
        assert "does not match" in record["detail"]
        assert target.do_bench is original


@pytest.mark.musa
@pytest.mark.integration
def test_pending_mccl_benchmark():
    import os
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env

    if os.environ.get("TMA_RUN_INTEGRATION") != "1":
        pytest.skip("set TMA_RUN_INTEGRATION=1 with two MUSA devices")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=2",
            str(Path(__file__).with_name("triton_bench_pending_smoke.py")),
        ],
        env=integration_env(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS 0" in result.stdout and "PASS 1" in result.stdout
