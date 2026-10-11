"""Native overloads and unsupported paths must retain their original calls."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from training_musa_adaptor.patches import torch_ue8m0 as patch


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
def test_to_delegates_without_cpu_transfer(runtime, case):
    x = runtime.Tensor()
    dtype = runtime.float8_e8m0fnu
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
    if case == "memory_format":
        kwargs = {"memory_format": "invalid"}
    if case == "unknown":
        kwargs = {"unexpected": 1}
    original = Mock(return_value=object())
    assert patch.replace_to(original)(x, *args, **kwargs) is original.return_value
    original.assert_called_once_with(x, *args, **kwargs)


def test_capture_rejected_before_conversion(runtime):
    original = Mock()
    with pytest.raises(RuntimeError, match="requires eager"):
        patch.replace_to(original)(runtime.Tensor(), runtime.float8_e8m0fnu)
    original.assert_not_called()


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
