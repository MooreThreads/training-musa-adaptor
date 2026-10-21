"""Real 5.16 FP8 provider/local routes keep output_dtype ignored and silent."""

import inspect
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch_musa  # noqa: F401
import transformers.integrations.finegrained_fp8 as fg

from training_musa_adaptor.patches.transformers import fp8_block


def call_forms(function, x, weight, scale, block, bias, activation):
    outputs = []
    for args, kwargs in (
        ((x, weight, scale, block, bias, activation), {}),
        ((x, weight, scale, block, bias, activation), {"output_dtype": None}),
        ((x, weight, scale, block, bias, activation), {"output_dtype": torch.float32}),
        ((x, weight, scale, block, bias, activation, torch.float32), {}),
    ):
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter("always")
            output = function(*args, **kwargs)
        assert not [
            r
            for r in records
            if issubclass(r.category, FutureWarning)
            and "output_dtype" in str(r.message)
        ]
        assert output.dtype == x.dtype
        outputs.append(output)
    for output in outputs[1:]:
        torch.testing.assert_close(output, outputs[0], rtol=0, atol=0)
    return outputs[0]


def main():
    assert "output_dtype" in inspect.signature(fg.finegrained_fp8_linear).parameters
    factories = (
        fp8_block.replace_linear,
        fp8_block.replace_static_linear,
        fp8_block.replace_tensor_linear,
    )
    calls = []

    def matmul(x, weight, scale, block, dtype, *, activation_scale=None):
        calls.append((dtype, activation_scale))
        return torch.full(
            (*x.shape[:-1], weight.shape[0]), 3.0, device=x.device, dtype=dtype
        )

    with patch.object(fg, "_FINEGRAINED_FP8", SimpleNamespace(matmul=matmul)):
        x = torch.ones(2, 8, dtype=torch.bfloat16)
        weight = torch.ones(16, 8).to(torch.float8_e4m3fn)
        scale = torch.ones(1, 1)
        bias = torch.ones(16, dtype=x.dtype)
        activation = torch.tensor(2.0)
        for fn in (
            fg.finegrained_fp8_linear,
            *(factory(fg.finegrained_fp8_linear) for factory in factories),
        ):
            out = call_forms(fn, x, weight, scale, None, bias, activation)
            torch.testing.assert_close(out, torch.full_like(out, 4))
        assert all(dtype == x.dtype and a is activation for dtype, a in calls)
    torch.manual_seed(37)
    x = torch.randn(2, 128, device="musa", dtype=torch.bfloat16)
    weight = torch.randn(16, 128, device="musa").to(torch.float8_e4m3fn)
    scale = torch.ones(1, 1, device="musa")
    bias = torch.randn(16, device="musa", dtype=x.dtype)
    for factory in factories:
        block = None if factory is fp8_block.replace_tensor_linear else [128, 128]
        activation = (
            torch.tensor(2.0, device="musa")
            if factory is fp8_block.replace_static_linear
            else None
        )
        assert fg._FINEGRAINED_FP8 is None
        call_forms(
            factory(fg.finegrained_fp8_linear),
            x,
            weight,
            scale,
            block,
            bias,
            activation,
        )
        assert fg._FINEGRAINED_FP8 is None
        print(
            factory.__name__,
            "local MUSA output dtype/value/warning contract PASS",
            flush=True,
        )
    print("native/provider override and four call forms PASS", flush=True)


if __name__ == "__main__":
    main()
