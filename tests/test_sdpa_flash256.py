"""Dispatch must reject unsupported requests before importing FA3."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from training_musa_adaptor.patches.torch import sdpa_flash as patch


@pytest.mark.parametrize(
    "case",
    [
        "scale_zero",
        "scale_negative",
        "mask",
        "dropout",
        "causal_rectangular",
        "math",
        "efficient",
        "deterministic",
        "cpu",
        "float32",
    ],
)
def test_rejected_calls_delegate(stub_module, monkeypatch, case):
    class Tensor:
        layout = "strided"
        is_nested = False
        ndim = 4
        device = SimpleNamespace(type="musa")
        dtype = "half"
        shape = (1, 8, 16, 256)

        def stride(self, dim):
            return 1

        def numel(self):
            return 32768

    flags = {"flash": True, "math": False, "efficient": False, "cudnn": False}
    torch = stub_module(
        "torch",
        Tensor=Tensor,
        nn=SimpleNamespace(Parameter=Tensor),
        strided="strided",
        float16="half",
        bfloat16="bf16",
        float32="float",
        backends=SimpleNamespace(
            cuda=SimpleNamespace(
                flash_sdp_enabled=lambda: flags["flash"],
                math_sdp_enabled=lambda: flags["math"],
                mem_efficient_sdp_enabled=lambda: flags["efficient"],
                cudnn_sdp_enabled=lambda: flags["cudnn"],
            )
        ),
        are_deterministic_algorithms_enabled=lambda: case == "deterministic",
        is_grad_enabled=lambda: False,
        is_autocast_enabled=lambda device: False,
    )
    monkeypatch.setattr(patch, "module_source_contains", lambda *args: True)
    q, k, v = Tensor(), Tensor(), Tensor()
    mask = None
    dropout = 0.0
    causal = False
    scale = None
    if case == "scale_zero":
        scale = 0.0
    if case == "scale_negative":
        scale = -0.1
    if case == "mask":
        mask = object()
    if case == "dropout":
        dropout = 0.1
    if case == "causal_rectangular":
        q.shape = (1, 8, 3, 256)
        causal = True
    if case in flags:
        flags[case] = True
    if case == "cpu":
        q.device = SimpleNamespace(type="cpu")
    if case == "float32":
        q.dtype = k.dtype = v.dtype = torch.float32
    original = Mock(return_value=object())
    actual = patch.replace_sdpa(original)(q, k, v, mask, dropout, causal, scale=scale)
    assert actual is original.return_value
    original.assert_called_once_with(
        q, k, v, mask, dropout, causal, scale=scale, enable_gqa=False
    )


@pytest.mark.parametrize("probe", [False, None])
def test_unknown_provider_rejects(stub_module, monkeypatch, probe):
    stub_module("torch")
    monkeypatch.setattr(patch, "module_source_contains", lambda *args: probe)
    assert patch.replace_sdpa(Mock()) is None


@pytest.mark.musa
def test_real_flash256(tmp_path):
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env, write_patch_config

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("sdpa_flash256_smoke.py"))],
        env=integration_env(
            {
                "TRAINING_MUSA_ADAPTOR_CONFIG": write_patch_config(
                    tmp_path,
                    only=[
                        "torch.ops.sdpa.flash-head256-local-fa3",
                        "mate",
                        "torch.musa-graph.relaxed-capture-allocation",
                    ],
                )
            }
        ),
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode == 77:
        pytest.skip("no MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"graph_exact": true' in result.stdout
    assert '"default_context_rescue": true' in result.stdout


@pytest.mark.parametrize(
    "package,version",
    [
        ("torch-musa", "2.7.0"),
        ("torch-musa", "2.14"),
        ("torch-musa", "2.14.0rc1"),
        ("flash-attn-3", "0.2.3+musa"),
        ("flash-attn-3", "0.2.9+musa"),
        ("mate", "0.2.3"),
        ("mate", "0.2.9"),
    ],
)
def test_gate_rejection(engine, stub_module, monkeypatch, package, version):
    from dataclasses import replace

    from training_musa_adaptor._engine import compat

    versions = {
        "torch": "2.7.1",
        "torch-musa": "2.7.1",
        "flash-attn-3": "0.2.6+musa",
        "mate": "0.2.6",
    }
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", lambda name: versions[name])
    target = stub_module("flash256_gate", sdpa=object())
    before = target.sdpa
    factory = Mock()
    engine.register(
        [replace(patch.PATCHES[0], target="flash256_gate:sdpa", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "skipped" and "does not match" in record["detail"]
    assert target.sdpa is before
    factory.assert_not_called()


@pytest.mark.parametrize(
    "stack",
    [
        ("2.7.1", "0.2.4+musa", "0.2.4"),
        ("2.7.1", "0.2.6+musa", "0.2.6"),
        ("2.9.0.post1", "0.2.8+musa", "0.2.8"),
        ("2.13.0.post1", "0.2.8+musa", "0.2.8"),
        ("2.13.0.post1+ea6d1ac", "0.2.8+musa", "0.2.8"),
    ],
)
def test_gate_accepts_audited_stacks(engine, stub_module, monkeypatch, stack):
    from dataclasses import replace

    from training_musa_adaptor._engine import compat

    torch_version, fa3, mate = stack
    versions = {
        "torch": torch_version,
        "torch-musa": torch_version,
        "flash-attn-3": fa3,
        "mate": mate,
    }
    monkeypatch.setattr(compat, "distribution_version", lambda name: versions[name])
    target = stub_module("flash256_gate_ok", sdpa=object())
    before, after = target.sdpa, object()
    factory = Mock(return_value=after)
    engine.register(
        [replace(patch.PATCHES[0], target="flash256_gate_ok:sdpa", replace=factory)]
    )
    engine.install()
    assert engine.report()["patches"][0]["status"] == "applied"
    assert target.sdpa is after
    factory.assert_called_once_with(before)
    engine.uninstall()
    assert target.sdpa is before


@pytest.fixture
def provider_runtime(stub_module, monkeypatch):
    from contextlib import nullcontext

    class Tensor:
        layout = "strided"
        is_nested = False
        ndim = 4
        device = SimpleNamespace(type="musa")
        dtype = "half"
        shape = (1, 8, 16, 256)
        requires_grad = False

        def stride(self, dim):
            return 1

        def numel(self):
            return 32768

        def to(self, dtype):
            return self

        def transpose(self, a, b):
            return self

    capture = {"active": False}
    flags = {"flash": True, "math": False, "efficient": False, "cudnn": False}
    grad = {"enabled": False}
    stub_module(
        "torch",
        Tensor=Tensor,
        nn=SimpleNamespace(Parameter=Tensor),
        strided="strided",
        float16="half",
        bfloat16="bf16",
        float32="float",
        backends=SimpleNamespace(
            cuda=SimpleNamespace(
                flash_sdp_enabled=lambda: flags["flash"],
                math_sdp_enabled=lambda: flags["math"],
                mem_efficient_sdp_enabled=lambda: flags["efficient"],
                cudnn_sdp_enabled=lambda: flags["cudnn"],
            )
        ),
        are_deterministic_algorithms_enabled=lambda: False,
        is_grad_enabled=lambda: grad["enabled"],
        is_autocast_enabled=lambda device: False,
        autocast=lambda *args, **kwargs: nullcontext(),
        musa=SimpleNamespace(is_current_stream_capturing=lambda: capture["active"]),
    )
    calls = []

    def flash_attn_func(q, k, v, *, softmax_scale, causal):
        calls.append((softmax_scale, causal))
        return q

    flash_attn_func.__module__ = "flash_attn_3.interface"
    module = stub_module("flash_attn_3.interface", flash_attn_func=flash_attn_func)
    stub_module("flash_attn_3", interface=module)
    monkeypatch.setattr(patch, "module_source_contains", lambda *args: True)
    original = Mock(return_value=object())
    return (
        patch.replace_sdpa(original),
        original,
        module,
        calls,
        Tensor(),
        capture,
        flags,
        grad,
    )


def test_provider_replacement_before_and_after_first_call(provider_runtime):
    wrapped, original, module, calls, tensor, _, _, _ = provider_runtime
    native = module.flash_attn_func
    module.flash_attn_func = Mock()
    assert wrapped(tensor, tensor, tensor) is original.return_value
    module.flash_attn_func.assert_not_called()
    module.flash_attn_func = native
    assert wrapped(tensor, tensor, tensor, scale=0.125) is tensor
    assert calls == [(0.125, False)]
    module.flash_attn_func = Mock()
    assert wrapped(tensor, tensor, tensor) is original.return_value
    module.flash_attn_func.assert_not_called()
    assert len(calls) == 1


def test_provider_error_is_not_retried(provider_runtime):
    wrapped, original, module, _, tensor, _, _, _ = provider_runtime
    error = RuntimeError("vendor JIT failure")
    calls = []

    def flash_attn_func(*args, **kwargs):
        calls.append(1)
        raise error

    flash_attn_func.__module__ = "flash_attn_3.interface"
    module.flash_attn_func = flash_attn_func
    with pytest.raises(RuntimeError) as caught:
        wrapped(tensor, tensor, tensor)
    assert caught.value is error and len(calls) == 1
    original.assert_not_called()


def test_first_capture_refuses_before_import(provider_runtime):
    wrapped, original, _, calls, tensor, capture, _, _ = provider_runtime
    capture["active"] = True
    with pytest.raises(RuntimeError, match="warmup"):
        wrapped(tensor, tensor, tensor)
    assert not calls
    original.assert_not_called()


@pytest.mark.parametrize(
    "version,expected",
    [
        ("2.13.0.post1+ea6d1ac", (2, 13)),
        ("2.13.0.post1", (2, 13)),
        ("2.9.0.post1", (2, 9)),
        ("2.7.1", (2, 7)),
        ("", None),
        ("unknown-release", None),
    ],
)
def test_release_line_parses_vendor_versions(stub_module, version, expected):
    stub_module("torch_musa", __version__=version)
    assert patch._torch_musa_release_line() == expected


def test_release_line_returns_none_without_torch_musa(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_musa", None)
    assert patch._torch_musa_release_line() is None


def test_release_line_returns_none_when_import_fails(tmp_path, monkeypatch):
    monkeypatch.delitem(sys.modules, "torch_musa", raising=False)
    (tmp_path / "torch_musa.py").write_text("raise RuntimeError('broken vendor build')")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert patch._torch_musa_release_line() is None


def test_default_context_rescue_dispatches_provider(provider_runtime, monkeypatch):
    wrapped, original, module, calls, tensor, _, flags, grad = provider_runtime
    flags.update(math=True, efficient=True, cudnn=True)
    grad["enabled"] = True
    tensor.requires_grad = True
    monkeypatch.setattr(patch, "_torch_musa_release_line", lambda: (2, 13))
    monkeypatch.setattr(
        "training_musa_adaptor.ops.attention._mate_024_requires_varlen",
        lambda: False,
    )
    assert wrapped(tensor, tensor, tensor, scale=0.125) is tensor
    assert calls == [(0.125, False)]
    original.assert_not_called()


@pytest.mark.parametrize("no_grad_mode", ["autograd_off", "leaf_off"])
def test_default_context_rescue_without_grad_delegates(
    provider_runtime, monkeypatch, no_grad_mode
):
    wrapped, original, module, calls, tensor, _, flags, grad = provider_runtime
    flags.update(math=True, efficient=True, cudnn=True)
    if no_grad_mode == "autograd_off":
        tensor.requires_grad = True
    else:
        grad["enabled"] = True
    monkeypatch.setattr(patch, "_torch_musa_release_line", lambda: (2, 13))
    assert wrapped(tensor, tensor, tensor) is original.return_value
    assert calls == []
    original.assert_called_once_with(
        tensor, tensor, tensor, None, 0.0, False, scale=None, enable_gqa=False
    )


def test_default_context_rescue_old_release_line_delegates(
    provider_runtime, monkeypatch
):
    wrapped, original, module, calls, tensor, _, flags, grad = provider_runtime
    flags.update(math=True, efficient=True, cudnn=True)
    grad["enabled"] = True
    tensor.requires_grad = True
    monkeypatch.setattr(patch, "_torch_musa_release_line", lambda: (2, 9))
    assert wrapped(tensor, tensor, tensor) is original.return_value
    assert calls == []


def test_default_context_rescue_with_flash_disabled_delegates(
    provider_runtime, monkeypatch
):
    wrapped, original, module, calls, tensor, _, flags, grad = provider_runtime
    flags.update(math=True, efficient=True, cudnn=True, flash=False)
    grad["enabled"] = True
    tensor.requires_grad = True
    monkeypatch.setattr(patch, "_torch_musa_release_line", lambda: (2, 13))
    assert wrapped(tensor, tensor, tensor) is original.return_value
    assert calls == []


def test_integral_gqa_without_flag_dispatches(provider_runtime):
    wrapped, original, module, calls, tensor, _, _, _ = provider_runtime
    kv = type(tensor)()
    kv.shape = (1, 2, 16, 256)
    assert wrapped(tensor, kv, kv, scale=0.125) is tensor
    assert calls == [(0.125, False)]
    original.assert_not_called()


def test_nonintegral_gqa_delegates(provider_runtime):
    wrapped, original, module, calls, tensor, _, _, _ = provider_runtime
    kv = type(tensor)()
    kv.shape = (1, 3, 16, 256)
    assert wrapped(tensor, kv, kv) is original.return_value
    assert calls == []
    original.assert_called_once_with(
        tensor, kv, kv, None, 0.0, False, scale=None, enable_gqa=False
    )


def _bool_mask(tensor):
    """Plain 4D bool mask, the object padding hands to SDPA.

    It has to be the stub ``torch.Tensor``: the patch checks ``type(mask) is
    torch.Tensor`` and ``dtype is torch.bool`` against that same stub.
    """
    mask = type(tensor)()
    mask.dtype = "bool"
    mask.shape = (1, 1, 16, 16)
    return mask


def _install_math_context(stub_module, seen):
    import sys
    from contextlib import contextmanager

    @contextmanager
    def sdpa_kernel(backends):
        seen.append(tuple(getattr(item, "name", item) for item in backends))
        yield {}

    attention = stub_module(
        "torch.nn.attention",
        SDPBackend=SimpleNamespace(MATH=SimpleNamespace(name="MATH")),
        sdpa_kernel=sdpa_kernel,
    )
    torch_module = sys.modules["torch"]
    nn = getattr(torch_module, "nn", SimpleNamespace())
    nn.attention = attention
    torch_module.nn = nn
    torch_module.bool = "bool"
    parent = sys.modules.get("torch.nn")
    if parent is None:
        parent = stub_module("torch.nn")
    parent.attention = attention


def test_masked_grad_call_uses_math_once(provider_runtime, stub_module, monkeypatch):
    wrapped, original, module, calls, tensor, _, flags, grad = provider_runtime
    flags.update(math=True, efficient=True, cudnn=True)
    grad["enabled"] = True
    tensor.requires_grad = True
    tensor.dtype = "bf16"
    monkeypatch.setattr(patch, "_torch_musa_release_line", lambda: (2, 13))
    seen = []
    _install_math_context(stub_module, seen)
    mask = _bool_mask(tensor)
    assert wrapped(tensor, tensor, tensor, mask, scale=0.125) is original.return_value
    assert seen == [("MATH",)]
    assert calls == []
    original.assert_called_once_with(
        tensor, tensor, tensor, mask, 0.0, False, scale=0.125, enable_gqa=False
    )


def test_masked_call_does_not_change_later_unmasked_dispatch(
    provider_runtime, stub_module, monkeypatch
):
    wrapped, original, module, calls, tensor, _, flags, grad = provider_runtime
    flags.update(math=True, efficient=True, cudnn=True)
    grad["enabled"] = True
    tensor.requires_grad = True
    tensor.dtype = "bf16"
    monkeypatch.setattr(patch, "_torch_musa_release_line", lambda: (2, 13))
    monkeypatch.setattr(
        "training_musa_adaptor.ops.attention._mate_024_requires_varlen",
        lambda: False,
    )
    seen = []
    _install_math_context(stub_module, seen)
    mask = _bool_mask(tensor)
    assert wrapped(tensor, tensor, tensor, mask) is original.return_value
    assert wrapped(tensor, tensor, tensor, scale=0.125) is tensor
    assert seen == [("MATH",)]
    assert calls == [(0.125, False)]


@pytest.mark.parametrize(
    "defect",
    ["no_grad", "old_line", "not_bool", "not_4d", "flash_off", "head128"],
)
def test_masked_call_outside_fault_delegates(
    provider_runtime, stub_module, monkeypatch, defect
):
    wrapped, original, module, calls, tensor, _, flags, grad = provider_runtime
    flags.update(math=True, efficient=True, cudnn=True)
    grad["enabled"] = True
    tensor.requires_grad = True
    tensor.dtype = "bf16"
    line = (2, 13)
    mask = _bool_mask(tensor)
    if defect == "no_grad":
        grad["enabled"] = False
    elif defect == "old_line":
        line = (2, 9)
    elif defect == "not_bool":
        mask.dtype = "long"
    elif defect == "not_4d":
        mask.ndim = 2
    elif defect == "flash_off":
        flags["flash"] = False
    elif defect == "head128":
        tensor.shape = (1, 8, 16, 128)
    monkeypatch.setattr(patch, "_torch_musa_release_line", lambda: line)
    seen = []
    _install_math_context(stub_module, seen)
    assert wrapped(tensor, tensor, tensor, mask) is original.return_value
    assert seen == []
    assert calls == []
    original.assert_called_once()
