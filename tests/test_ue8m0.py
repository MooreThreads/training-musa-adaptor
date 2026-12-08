"""Native overloads and unsupported paths must retain their original calls."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from training_musa_adaptor.patches.torch import ue8m0 as patch


@pytest.fixture
def runtime(stub_module):
    class Tensor:
        device = SimpleNamespace(type="musa")
        layout = "strided"
        is_nested = False
        requires_grad = False
        dtype = "fp32"

    return stub_module(
        "torch",
        Tensor=Tensor,
        nn=SimpleNamespace(Parameter=type("Parameter", (Tensor,), {})),
        float8_e8m0fnu=object(),
        float32="fp32",
        strided="strided",
        preserve_format=object(),
        memory_format=object,
        musa=SimpleNamespace(is_current_stream_capturing=lambda: True),
        _C=SimpleNamespace(_overlaps=lambda a, b: True),
    )


@pytest.mark.parametrize(
    "case",
    [
        "device",
        "other",
        "async",
        "duplicate",
        "grad",
        "cpu",
        "subclass",
        "unknown",
        "memory_format",
    ],
)
@pytest.mark.parametrize("decode", [False, True])
def test_to_delegates_without_cpu_transfer(runtime, case, decode):
    x = runtime.Tensor()
    dtype = runtime.float32 if decode else runtime.float8_e8m0fnu
    if decode:
        x.dtype = runtime.float8_e8m0fnu
    factory = patch.replace_to_fp32 if decode else patch.replace_to
    args, kwargs = (dtype,), {}
    if case == "device":
        args = ("musa", dtype)
    if case == "other":
        args = (runtime.Tensor(),)
    if case == "async":
        kwargs = {"non_blocking": True}
    if case == "duplicate":
        kwargs = {"dtype": dtype}
    if case == "grad":
        x.requires_grad = True
    if case == "cpu":
        x.device = SimpleNamespace(type="cpu")
    if case == "subclass":
        x = type("Subclass", (runtime.Tensor,), {})()
        if decode:
            x.dtype = runtime.float8_e8m0fnu
    if case == "memory_format":
        kwargs = {"memory_format": "invalid"}
    if case == "unknown":
        kwargs = {"unexpected": 1}
    original = Mock(return_value=object())
    assert factory(original)(x, *args, **kwargs) is original.return_value
    original.assert_called_once_with(x, *args, **kwargs)


@pytest.mark.parametrize("decode", [False, True])
def test_capture_rejected_before_conversion(runtime, decode):
    original = Mock()
    x = runtime.Tensor()
    dtype = runtime.float8_e8m0fnu
    factory = patch.replace_to
    if decode:
        x.dtype = dtype
        dtype = runtime.float32
        factory = patch.replace_to_fp32
    with pytest.raises(RuntimeError, match="requires eager"):
        factory(original)(x, dtype)
    original.assert_not_called()


def test_ordinary_fp32_conversion_is_fullgraph_traceable():
    import torch

    # When an earlier test in the same process loads torchada, torchada wraps
    # torch.Tensor.to before Dynamo scans get_tensor_method(), hiding
    # TensorBase.to from Dynamo's descriptor table. Exercise the wrapper via
    # ordinary tensor method dispatch (or a traceable lambda) so fullgraph
    # checks our wrapper's control flow independently of torchada's cache.
    wrapped = patch.replace_to_fp32(
        lambda self, *args, **kwargs: self.to(*args, **kwargs)
    )

    def convert(value):
        return wrapped(value, torch.float32) + 1

    value = torch.arange(4, dtype=torch.float16)
    compiled = torch.compile(convert, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(value), value.float() + 1)


def test_copy_alias_and_float_keyword_contract(runtime):
    original = Mock(return_value=object())
    src = runtime.Tensor()
    src.dtype = runtime.float8_e8m0fnu
    dest = runtime.Tensor()
    assert patch.replace_copy(original)(dest, src) is original.return_value
    original.assert_called_once_with(dest, src, non_blocking=False)
    original.reset_mock()
    with pytest.raises(TypeError):
        patch.replace_float(original)(dest, runtime.preserve_format)
    original.assert_not_called()


@pytest.mark.skip(
    reason="FP8 hardware validation is temporarily unsupported; see docs/testing.md#fp8-硬件测试"
)
@pytest.mark.musa
def test_real_dtype_decode_only(tmp_path):
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env, write_patch_config

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("ue8m0_decode_smoke.py"))],
        env=integration_env(
            {
                "TRAINING_MUSA_ADAPTOR_CONFIG": write_patch_config(
                    tmp_path, only=["torch.ops.ue8m0.to-fp32-conversion"]
                )
            }
        ),
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode == 77:
        pytest.skip("no MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"all_codes": 256' in result.stdout


@pytest.mark.parametrize(
    "package,version",
    [
        ("torch-musa", "2.7.0"),
        ("torch-musa", "2.10.0"),
    ],
)
@pytest.mark.parametrize(
    "patch_id",
    [
        "torch.ops.ue8m0.to-fp32-conversion",
        "torch.ops.ue8m0.contiguous-bytes",
        "torch.ops.ue8m0.stack-bytes",
        "torch.ops.ue8m0.cat-bytes",
    ],
)
def test_decode_version_rejection(
    engine, stub_module, monkeypatch, package, version, patch_id
):
    from dataclasses import replace

    from training_musa_adaptor._engine import compat

    versions = {"torch": "2.7.1", "torch-musa": "2.7.1"}
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", lambda name: versions[name])
    target = stub_module("ue8_decode_gate", to=object())
    before, factory = target.to, Mock()
    spec = next(p for p in patch.PATCHES if p.id == patch_id)
    engine.register([replace(spec, target="ue8_decode_gate:to", replace=factory)])
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "skipped" and "does not match" in record["detail"]
    assert target.to is before
    factory.assert_not_called()


def test_decode_transfer_error_is_not_retried(runtime, monkeypatch):
    monkeypatch.setattr(runtime.musa, "is_current_stream_capturing", lambda: False)
    runtime.uint8 = object()
    payload = object()
    runtime.Tensor.view = Mock(return_value=payload)
    source = runtime.Tensor()
    source.dtype = runtime.float8_e8m0fnu
    failure = RuntimeError("transport error")
    original = Mock(side_effect=failure)
    with pytest.raises(RuntimeError) as caught:
        patch.replace_to_fp32(original)(source, runtime.float32)
    assert caught.value is failure
    original.assert_called_once_with(payload, device="cpu")


@pytest.mark.parametrize(
    "case", ["cpu", "dtype", "grad", "subclass", "nested", "layout", "format"]
)
def test_contiguous_delegates(runtime, case):
    runtime.contiguous_format = object()
    x = runtime.Tensor()
    x.dtype = runtime.float8_e8m0fnu
    fmt = runtime.contiguous_format
    if case == "cpu":
        x.device = SimpleNamespace(type="cpu")
    elif case == "dtype":
        x.dtype = runtime.float32
    elif case == "grad":
        x.requires_grad = True
    elif case == "subclass":
        x = type("Subclass", (runtime.Tensor,), {})()
    elif case == "nested":
        x.is_nested = True
    elif case == "layout":
        x.layout = "sparse"
    elif case == "format":
        fmt = "invalid"
    original = Mock(return_value=object())
    assert (
        patch.replace_contiguous(original)(x, memory_format=fmt)
        is original.return_value
    )
    original.assert_called_once_with(x, memory_format=fmt)


def test_contiguous_identity_and_error(runtime):
    runtime.contiguous_format = object()
    runtime.uint8 = object()
    x = runtime.Tensor()
    x.dtype = runtime.float8_e8m0fnu
    payload = object()
    x.view = Mock(return_value=payload)
    original = Mock(return_value=payload)
    assert patch.replace_contiguous(original)(x) is x
    error = RuntimeError("copy failed")
    original.side_effect = error
    with pytest.raises(RuntimeError) as caught:
        patch.replace_contiguous(original)(x)
    assert caught.value is error
    assert original.call_count == 2


@pytest.mark.skip(
    reason="FP8 hardware validation is temporarily unsupported; see docs/testing.md#fp8-硬件测试"
)
@pytest.mark.musa
def test_real_ue8m0_contiguous(tmp_path):
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env, write_patch_config

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("ue8m0_contiguous_smoke.py"))],
        env=integration_env(
            {
                "TRAINING_MUSA_ADAPTOR_CONFIG": write_patch_config(
                    tmp_path, only=["torch.ops.ue8m0.contiguous-bytes"]
                )
            }
        ),
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode == 77:
        pytest.skip("no MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"graph_replay": true' in result.stdout


@pytest.mark.parametrize(
    "case", ["empty", "generator", "cpu", "dtype", "grad", "subclass", "out", "dim"]
)
def test_join_delegates(runtime, case):
    x = runtime.Tensor()
    x.dtype = runtime.float8_e8m0fnu
    inputs, dim, out = [x, x], 0, None
    if case == "empty":
        inputs = []
    elif case == "generator":
        inputs = iter(inputs)
    elif case == "cpu":
        x.device = SimpleNamespace(type="cpu")
    elif case == "dtype":
        x.dtype = runtime.float32
    elif case == "grad":
        x.requires_grad = True
    elif case == "subclass":
        inputs = [type("Subclass", (runtime.Tensor,), {})()]
    elif case == "out":
        out = x
    elif case == "dim":
        dim = "names"
    original = Mock(return_value=object())
    assert (
        patch.replace_join(original)(inputs, dim=dim, out=out) is original.return_value
    )
    original.assert_called_once_with(inputs, dim=dim, out=out)


@pytest.mark.parametrize("operation", ["cat", "stack"])
def test_join_native_aliases_and_errors(operation):
    import torch

    original = getattr(torch, operation)
    joined = patch.replace_join(original)
    inputs = [torch.arange(4).reshape(2, 2)] * 2
    out = torch.empty_like(original(inputs, dim=1))
    for args, kwargs in [
        ((inputs,), {"axis": 1}),
        ((), {"tensors": inputs, "axis": -1}),
        ((inputs,), {"axis": 1, "out": out}),
    ]:
        expected = original(*args, **kwargs)
        actual = joined(*args, **kwargs)
        torch.testing.assert_close(actual, expected)
        if "out" in kwargs:
            assert actual is out
    for args, kwargs in [
        ((inputs,), {"axis": 1, "dim": 0}),
        ((inputs, 0), {"axis": 1}),
        ((inputs,), {"tensors": inputs}),
        ((inputs, 0, out), {}),
        ((inputs,), {"unexpected": 1}),
        ((), {}),
    ]:
        with pytest.raises(TypeError) as expected:
            original(*args, **kwargs)
        with pytest.raises(TypeError) as actual:
            joined(*args, **kwargs)
        assert str(actual.value) == str(expected.value)


@pytest.mark.skip(
    reason="FP8 hardware validation is temporarily unsupported; see docs/testing.md#fp8-硬件测试"
)
@pytest.mark.musa
@pytest.mark.parametrize("autoload", ["0", "1"])
def test_real_ue8m0_join(autoload, tmp_path):
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env, write_patch_config

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("ue8m0_join_smoke.py"))],
        env=integration_env(
            {
                "TRAINING_MUSA_ADAPTOR_CONFIG": write_patch_config(
                    tmp_path,
                    only=["torch.ops.ue8m0.stack-bytes", "torch.ops.ue8m0.cat-bytes"],
                ),
                "TRAINING_MUSA_ADAPTOR_AUTOLOAD": autoload,
            }
        ),
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode == 77:
        pytest.skip("no MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"graph_replay": true' in result.stdout


def test_ue8m0_zero_in_place_and_delegation(runtime):
    runtime.uint8 = object()
    x = runtime.Tensor()
    x.dtype = runtime.float8_e8m0fnu
    payload = object()
    x.view = Mock(return_value=payload)
    original = Mock(return_value=payload)
    wrapped = patch.replace_zero_(original)
    assert wrapped(x) is x
    x.view.assert_called_once_with(runtime.uint8)
    original.assert_called_once_with(payload)
    # Non-MUSA and non-e8m0 tensors delegate unchanged.
    original.reset_mock()
    cpu = runtime.Tensor()
    cpu.device = SimpleNamespace(type="cpu")
    cpu.dtype = runtime.float8_e8m0fnu
    assert wrapped(cpu) is original.return_value
    original.assert_called_once_with(cpu)
    original.reset_mock()
    fp32 = runtime.Tensor()
    assert wrapped(fp32) is original.return_value
    original.assert_called_once_with(fp32)


def test_ue8m0_zeros_and_zeros_like_wrappers(runtime):
    class FakeDevice:
        def __init__(self, spec):
            self.type = spec.split(":")[0] if isinstance(spec, str) else spec.type

    runtime.uint8 = "uint8"
    runtime.device = FakeDevice
    runtime.get_default_device = lambda: FakeDevice("cpu")
    e8m0 = runtime.float8_e8m0fnu

    out_view = Mock()
    out_view.view = Mock(return_value="e8m0_tensor")
    orig_zeros = Mock(return_value=out_view)
    w_zeros = patch._wrap_ue8m0_zeros(orig_zeros)

    # MUSA / CUDA e8m0 swaps dtype to uint8 and views back.
    assert w_zeros((2, 3), device="musa", dtype=e8m0) == "e8m0_tensor"
    orig_zeros.assert_called_once_with((2, 3), device="musa", dtype="uint8")
    out_view.view.assert_called_once_with(e8m0)

    # CPU e8m0 delegates untouched.
    orig_zeros.reset_mock()
    w_zeros((2, 3), device="cpu", dtype=e8m0)
    orig_zeros.assert_called_once_with((2, 3), device="cpu", dtype=e8m0)

    # out= preserves caller identity and syncs resized shape/stride via uint8 view.
    orig_zeros.reset_mock()
    out_t = runtime.Tensor()
    out_t.dtype = e8m0
    out_t.shape = (0,)
    out_t.stride = Mock(return_value=(1,))
    out_t.storage_offset = Mock(return_value=0)
    out_t.set_ = Mock()
    out_u8 = SimpleNamespace(
        shape=(2, 3),
        stride=lambda: (3, 1),
        storage_offset=lambda: 0,
        untyped_storage=lambda: "u8_storage",
    )
    out_t.view = Mock(return_value=out_u8)
    orig_zeros.return_value = out_u8
    assert w_zeros((2, 3), device="musa", dtype=e8m0, out=out_t) is out_t
    orig_zeros.assert_called_once_with((2, 3), device="musa", dtype="uint8", out=out_u8)
    out_t.set_.assert_called_once_with("u8_storage", 0, (2, 3), (3, 1))

    # zeros_like on MUSA e8m0 views input as uint8 and restores e8m0.
    x = runtime.Tensor()
    x.device = FakeDevice("musa")
    x.dtype = e8m0
    x.view = Mock(return_value="x_u8")
    zl_ret = Mock()
    zl_ret.view = Mock(return_value="zl_e8m0")
    orig_zl = Mock(return_value=zl_ret)
    w_zl = patch._wrap_ue8m0_zeros_like(orig_zl)
    assert w_zl(x) == "zl_e8m0"
    orig_zl.assert_called_once_with(
        "x_u8",
        dtype="uint8",
        layout=None,
        device=None,
        requires_grad=False,
        memory_format=runtime.preserve_format,
        pin_memory=False,
    )
    zl_ret.view.assert_called_once_with(e8m0)

    # zeros_like with CPU override delegates untouched.
    orig_zl.reset_mock()
    w_zl(x, device="cpu")
    orig_zl.assert_called_once_with(
        x,
        dtype=None,
        layout=None,
        device="cpu",
        requires_grad=False,
        memory_format=runtime.preserve_format,
        pin_memory=False,
    )


def test_ue8m0_zeros_out_resizes_caller_tensor(monkeypatch):
    import torch

    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if e8m0 is None:
        pytest.skip("torch.float8_e8m0fnu unavailable")

    monkeypatch.setattr(patch, "_is_musa_target_device", lambda _t, dev: True)
    monkeypatch.setattr(
        patch,
        "_eligible",
        lambda _t, tensor: isinstance(tensor, torch.Tensor)
        and tensor.layout == torch.strided
        and not tensor.requires_grad,
    )
    wrapped = patch._wrap_ue8m0_zeros(torch.zeros)

    # Resizing an empty out= tensor must update the caller tensor's shape and stride.
    out = torch.empty((0,), dtype=e8m0)
    ret = wrapped((2, 3), dtype=e8m0, out=out)
    assert ret is out
    assert out.shape == (2, 3)
    assert out.stride() == (3, 1)
    assert torch.equal(out.view(torch.uint8), torch.zeros((2, 3), dtype=torch.uint8))

    # Already-shaped non-contiguous out= preserves its view layout in-place.
    backing = torch.full((4, 4), 7, dtype=torch.uint8).view(e8m0)
    sliced = backing[:, ::2]
    ret2 = wrapped((4, 2), dtype=e8m0, out=sliced)
    assert ret2 is sliced
    assert sliced.shape == (4, 2) and sliced.stride() == (4, 2)
    assert torch.equal(
        backing.view(torch.uint8)[:, ::2], torch.zeros((4, 2), dtype=torch.uint8)
    )
    assert torch.equal(
        backing.view(torch.uint8)[:, 1::2], torch.full((4, 2), 7, dtype=torch.uint8)
    )


def test_ue8m0_zeros_hook_install_and_undo(monkeypatch):
    import sys

    torch_mod = sys.modules["torch"]
    orig_zeros = torch_mod.zeros
    orig_zeros_like = torch_mod.zeros_like
    monkeypatch.setattr(patch, "musa_available", lambda: True)
    try:
        assert patch._install_ue8m0_zeros_factories() is None
        assert torch_mod.zeros is not orig_zeros
        assert torch_mod.zeros_like is not orig_zeros_like
        assert patch._install_ue8m0_zeros_factories() is False
        patch._uninstall_ue8m0_zeros_factories()
        assert torch_mod.zeros is orig_zeros
        assert torch_mod.zeros_like is orig_zeros_like
    finally:
        patch._uninstall_ue8m0_zeros_factories()


@pytest.mark.parametrize(
    "patch_id",
    [
        "torch.ops.ue8m0.zero_-bytes",
        "torch.ops.ue8m0.zeros-bytes",
        "torch.ops.ue8m0.zeros-bytes.megatron-late-boundary",
    ],
)
@pytest.mark.parametrize(
    "musa_version,allowed",
    [
        ("2.8.0", False),
        ("2.9.0.post1", True),
        ("2.13.0.post1+ea6d1ac", True),
        ("2.14.0rc1", False),
    ],
)
def test_ue8m0_zeros_gates(monkeypatch, patch_id, musa_version, allowed):
    from training_musa_adaptor._engine import compat

    spec = next(p for p in patch.PATCHES if p.id == patch_id)
    monkeypatch.setattr(compat, "distribution_version", lambda name: musa_version)
    blocked, _ = compat.check_version_gate(spec.version_gates[0])
    assert (not blocked) is allowed
