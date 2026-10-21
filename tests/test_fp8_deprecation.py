"""The supported legacy FP8 declaration suppresses post-deadline notifications."""

import warnings

import pytest
import torch
from transformers.utils import deprecation

from training_musa_adaptor.patches.transformers import fp8_block as patch


@pytest.mark.parametrize(
    "version,warn",
    [("5.15.1", True), ("5.16.0", False), ("5.16.1", False), ("5.17.0", False)],
)
def test_upstream_decorator_version_policy(monkeypatch, version, warn):
    monkeypatch.setattr(deprecation, "__version__", version)

    @deprecation.deprecate_kwarg("output_dtype", version="v5.16")
    def function(output_dtype=None):
        return output_dtype

    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        assert function(output_dtype=torch.float32) is torch.float32
    assert bool([r for r in records if issubclass(r.category, FutureWarning)]) is warn


@pytest.mark.parametrize(
    "factory",
    [patch.replace_linear, patch.replace_static_linear, patch.replace_tensor_linear],
)
def test_supported_legacy_forwarding_and_removed_argument(monkeypatch, factory):
    monkeypatch.setattr(deprecation, "__version__", "5.16.1")

    def load_finegrained_fp8_kernel():
        return None

    load_finegrained_fp8_kernel.__module__ = "transformers.integrations.finegrained_fp8"

    @deprecation.deprecate_kwarg("output_dtype", version="v5.16")
    def legacy(
        input,
        weight,
        weight_scale_inv,
        block_size=None,
        bias=None,
        activation_scale=None,
        output_dtype=None,
    ):
        return input.dtype, bias, activation_scale

    namespace = legacy.__wrapped__.__globals__
    monkeypatch.setitem(
        namespace, "load_finegrained_fp8_kernel", load_finegrained_fp8_kernel
    )
    monkeypatch.setitem(namespace, "_FINEGRAINED_FP8", object())
    wrapped = factory(legacy)
    x = torch.ones(1, 2, dtype=torch.bfloat16)
    weight = torch.ones(2, 2)
    scale = torch.ones(1, 1)
    bias, activation = object(), object()
    for args, kwargs in (
        ((), {}),
        ((), {"output_dtype": None}),
        ((), {"output_dtype": torch.float32}),
        ((None, bias, activation, None), {}),
        ((None, bias, activation, torch.float32), {}),
    ):
        options = (
            {"bias": bias, "activation_scale": activation, **kwargs}
            if not args
            else kwargs
        )
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter("always")
            assert wrapped(x, weight, scale, *args, **options) == legacy(
                x, weight, scale, *args, **options
            )
        assert not [r for r in records if issubclass(r.category, FutureWarning)]
    for function in (legacy, wrapped):
        with pytest.raises(TypeError):
            function(x, weight, scale, unknown=True)
        with pytest.raises(TypeError):
            function(x, weight, scale, None, None, None, None, output_dtype=None)

    def modern(
        input,
        weight,
        weight_scale_inv,
        block_size=None,
        bias=None,
        activation_scale=None,
    ):
        return input.dtype, bias, activation_scale

    modern_wrapped = factory(modern)
    for function in (modern, modern_wrapped):
        with pytest.raises(TypeError):
            function(x, weight, scale, output_dtype=None)
        with pytest.raises(TypeError):
            function(x, weight, scale, None, None, None, None)
