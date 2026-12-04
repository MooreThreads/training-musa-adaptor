"""Bound the inductor benchmark device-type resolution on shimmed MUSA builds."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.torch import inductor as patch

BENCH_PATCH = next(
    item
    for item in patch.PATCHES
    if item.id == "torch.inductor.benchmark-default-device-musa"
)


@pytest.fixture
def fingerprint(monkeypatch):
    """Bypass the source probe: stub modules have no readable source."""
    monkeypatch.setattr(patch.compat, "module_source_contains", lambda *a, **k: True)


@pytest.fixture
def torch_state(monkeypatch):
    """Set torch backend availability signals; monkeypatch restores them."""

    def set_state(
        *,
        version_cuda=None,
        has_musa=True,
        cuda_available=True,
        musa_available=True,
    ):
        monkeypatch.setattr(torch.version, "cuda", version_cuda, raising=False)
        if has_musa:
            monkeypatch.setattr(
                torch,
                "musa",
                SimpleNamespace(is_available=lambda: musa_available),
                raising=False,
            )
        else:
            monkeypatch.delattr(torch, "musa", raising=False)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)

    return set_state


def test_shim_state_resolves_musa(fingerprint, torch_state):
    torch_state()
    original = Mock(return_value="cuda")
    wrapper = patch.replace_get_default_gpu_device_type(original)
    assert wrapper() == "musa"
    original.assert_not_called()


@pytest.mark.parametrize(
    "version_cuda,has_musa,cuda_available,musa_available",
    [
        (None, True, False, True),  # no shim: collector sees musa alone
        ("13.0", True, True, True),  # real CUDA build keeps upstream assert
        (None, False, True, False),  # no torch.musa attribute
        (None, True, True, False),  # musa present but unavailable
    ],
)
def test_other_states_delegate(
    fingerprint, torch_state, version_cuda, has_musa, cuda_available, musa_available
):
    torch_state(
        version_cuda=version_cuda,
        has_musa=has_musa,
        cuda_available=cuda_available,
        musa_available=musa_available,
    )
    original = Mock(return_value="cuda")
    wrapper = patch.replace_get_default_gpu_device_type(original)
    assert wrapper() == "cuda"
    original.assert_called_once_with()


def test_original_error_propagates(fingerprint, torch_state):
    torch_state(cuda_available=False)
    error = RuntimeError("native collector")
    wrapper = patch.replace_get_default_gpu_device_type(Mock(side_effect=error))
    with pytest.raises(RuntimeError) as caught:
        wrapper()
    assert caught.value is error


def test_wrapper_signature_is_argumentless(fingerprint, torch_state):
    torch_state()
    wrapper = patch.replace_get_default_gpu_device_type(Mock())
    code = wrapper.__code__
    assert code.co_argcount == 0
    assert code.co_varnames[: code.co_argcount] == ()


@pytest.mark.parametrize("probe", [False, None])
def test_source_probe_declines(monkeypatch, probe):
    monkeypatch.setattr(patch.compat, "module_source_contains", lambda *a, **k: probe)
    assert patch.replace_get_default_gpu_device_type(Mock()) is None


def test_source_probe_error_is_not_swallowed(monkeypatch):
    def boom(*args, **kwargs):
        raise OSError("unreadable source")

    monkeypatch.setattr(patch.compat, "module_source_contains", boom)
    with pytest.raises(OSError, match="unreadable source"):
        patch.replace_get_default_gpu_device_type(Mock())


def test_engine_apply_and_restore(engine, stub_module, fingerprint, torch_state):
    def native_collector():
        raise AssertionError("shim counted two backends")

    module = stub_module(
        "torch._inductor.runtime.benchmarking",
        _get_default_gpu_device_type=native_collector,
    )
    engine.register([BENCH_PATCH])
    engine.install()
    assert module._get_default_gpu_device_type is not native_collector

    torch_state()
    assert module._get_default_gpu_device_type() == "musa"

    torch_state(cuda_available=False)
    with pytest.raises(AssertionError, match="shim counted two backends"):
        module._get_default_gpu_device_type()

    engine.uninstall()
    assert module._get_default_gpu_device_type is native_collector


@pytest.mark.parametrize(
    "version,allowed",
    [
        ("2.12.9", False),
        ("2.13.0", True),
        ("2.13.0.post1+ea6d1ac", True),
        ("2.13.5", True),
        ("2.14.0", False),
        ("3.0.0", False),
    ],
)
def test_version_gate(engine, stub_module, monkeypatch, fingerprint, version, allowed):
    versions = {"torch-musa": version}
    monkeypatch.setattr(patch.compat, "distribution_version", versions.get)
    native = Mock(side_effect=AssertionError("unreachable"))
    module = stub_module(
        "torch._inductor.runtime.benchmarking",
        _get_default_gpu_device_type=native,
    )
    engine.register([BENCH_PATCH])
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied"
        assert module._get_default_gpu_device_type is not native
    else:
        assert record["status"] == "skipped"
        assert "does not match" in record["detail"]
        assert module._get_default_gpu_device_type is native
    native.assert_not_called()
