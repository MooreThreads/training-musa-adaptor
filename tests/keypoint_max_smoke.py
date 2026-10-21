"""Independent max values, indices and gradients for matching score layouts."""

import json

import torch
import torch_musa  # noqa: F401
from torch.overrides import _get_current_function_mode_stack

from training_musa_adaptor.patches.transformers.model_shapes import (
    replace_keypoint_matching_max_layout,
)

if not torch.musa.is_available():
    raise SystemExit(77)
torch.ones(1, device="musa")
native_max = torch.Tensor.max


def reduction(scores, dim, keepdim):
    return scores[:, 1:-1, 1:-1].max(dim=dim, keepdim=keepdim)


wrapped = replace_keypoint_matching_max_layout(reduction)
gen = torch.Generator().manual_seed(902)
checks = 0
for dtype in (torch.float32, torch.float16, torch.bfloat16):
    for batch, rows, cols in ((1, 19, 25), (1, 258, 258), (2, 19, 25)):
        data = torch.randn(batch, rows, cols, generator=gen).to(dtype)
        # Explicit ties check the first-index rule; a NaN checks native handling.
        data[:, 2:4, 2:4] = 20
        data[:, 5, 6] = float("nan")
        for dim, keepdim in ((1, False), (2, True), (-1, False), (-2, True)):
            cpu = data.clone().requires_grad_()
            musa = data.to("musa").requires_grad_()
            expected = reduction(cpu, dim, keepdim)
            actual = wrapped(musa, dim, keepdim)
            assert type(actual) is type(expected)
            torch.testing.assert_close(
                actual.values.cpu(), expected.values, rtol=0, atol=0, equal_nan=True
            )
            torch.testing.assert_close(
                actual.indices.cpu(), expected.indices, rtol=0, atol=0
            )
            expected.values.nan_to_num().sum().backward()
            actual.values.nan_to_num().sum().backward()
            torch.testing.assert_close(musa.grad.cpu(), cpu.grad, rtol=0, atol=0)
            checks += 1


# Every value tied: native max must choose the first logical index, even
# though the original score view has gaps between rows.
for dtype in (torch.float32, torch.float16, torch.bfloat16):
    for dim, keepdim in ((1, False), (2, True), (-1, False), (-2, True)):
        cpu = torch.ones(1, 19, 25, dtype=dtype, requires_grad=True)
        musa = cpu.detach().to("musa").requires_grad_()
        expected = reduction(cpu, dim, keepdim)
        actual = wrapped(musa, dim, keepdim)
        torch.testing.assert_close(actual.values.cpu(), expected.values, rtol=0, atol=0)
        torch.testing.assert_close(
            actual.indices.cpu(), expected.indices, rtol=0, atol=0
        )
        expected.values.sum().backward()
        actual.values.sum().backward()
        torch.testing.assert_close(musa.grad.cpu(), cpu.grad, rtol=0, atol=0)
        checks += 1


class SentinelError(Exception):
    pass


def failure(scores):
    assert _get_current_function_mode_stack()
    raise SentinelError("original error")


try:
    replace_keypoint_matching_max_layout(failure)(torch.ones(1, device="musa"))
except SentinelError as error:
    assert str(error) == "original error"
else:
    raise AssertionError("original exception was lost")
assert not _get_current_function_mode_stack()
assert torch.Tensor.max is native_max
print(json.dumps(dict(status="passed", reduction_gradient_checks=checks)), flush=True)
