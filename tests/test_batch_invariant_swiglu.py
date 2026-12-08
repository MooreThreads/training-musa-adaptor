"""Admission and call contracts for the two Core inference SwiGLU launches."""

from unittest.mock import Mock

import pytest

from training_musa_adaptor.patches.megatron import batch_invariant as patch


def test_passes_original_device_bounds_mask_and_launch_dimensions(monkeypatch):
    upstream = Mock()
    specialized = Mock()
    monkeypatch.setattr(patch, "_silu_launcher", lambda *args: specialized)
    monkeypatch.setattr(patch, "_eligible", lambda *_: True)
    x, perm, used, weights, bound = [object() for _ in range(5)]
    mapped = patch._mapped(upstream)
    bounded = patch._bounded(upstream)
    assert mapped(x, perm, used, weights, zero_padding=True) is specialized.return_value
    specialized.assert_called_once_with(x, perm, used, weights, True)
    specialized.reset_mock()
    assert bounded(x, weights, bound, 17, 2048) is specialized.return_value
    specialized.assert_called_once_with(x, weights, bound, 17, 2048)
    monkeypatch.setattr(patch, "_eligible", lambda *_: False)
    assert bounded(x, weights, bound) is upstream.return_value
    upstream.assert_called_once_with(x, weights, bound, None, 1024)


@pytest.mark.parametrize("dtype,expected", [("fp16", 2), ("bf16", 3), ("fp32", 3)])
def test_persistent_kernel_preserves_grid_operands_and_dtype_schedule(dtype, expected):
    from unittest.mock import MagicMock

    kernel = MagicMock()
    a, b, c, bias, grid = Mock(dtype=dtype), object(), object(), object(), object()
    operands = (a, b, c, bias, 96, 64, 96, 96, 1, 1, 96, 64, 1)
    settings = dict(
        NUM_SMS=96,
        A_LARGE=False,
        B_LARGE=True,
        C_LARGE=False,
        HAS_BIAS=True,
        BLOCK_SIZE_M=128,
        BLOCK_SIZE_N=256,
        BLOCK_SIZE_K=64,
        GROUP_SIZE_M=8,
        num_stages=3,
        num_warps=8,
    )
    result = patch._PersistentKernel(kernel, "fp16")[grid](*operands, **settings)
    kernel.__getitem__.assert_called_once_with(grid)
    launch = kernel.__getitem__.return_value
    launch.assert_called_once_with(*operands, **{**settings, "num_stages": expected})
    assert result is launch.return_value
    assert settings["num_stages"] == 3
