"""CPU transparency and contract boundaries of narrowly scoped MUSA repairs."""

from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from training_musa_adaptor.patches.torch import ops as patch


@pytest.mark.parametrize(
    "factory",
    [
        patch.replace_half_sdpa,
        patch.replace_sdpa_value_padding,
        patch.replace_flash_small_head,
    ],
)
def test_sdpa_cpu_signature_and_error_transparency(factory):
    q, k, v = [torch.randn(1, 2, 3, d) for d in [8, 8, 4]]
    original = Mock(return_value="sentinel")
    assert (
        factory(original)(q, k, v, None, 0.2, True, scale=0.1, enable_gqa=True)
        == "sentinel"
    )
    original.assert_called_once_with(
        q, k, v, None, 0.2, True, scale=0.1, enable_gqa=True
    )
    boom = ValueError("invalid mask")
    original.side_effect = boom
    with pytest.raises(ValueError) as caught:
        factory(original)(q, k, v)
    assert caught.value is boom


@pytest.mark.parametrize(
    "pad,mode,value",
    [((0, 2), "replicate", None), ((0, 0), "replicate", None), ((0, 2), "constant", 9)],
)
def test_pad_cpu_transparency(pad, mode, value):
    x = torch.tensor([[2**40, 2**40 + 1]])
    torch.testing.assert_close(
        patch.replace_long_pad(F.pad)(x, pad, mode, value),
        F.pad(x, pad, mode, value),
        rtol=0,
        atol=0,
    )


def test_half_mask_tensor_subclass_delegates():
    class Subclass(torch.Tensor):
        @property
        def device(self):
            from types import SimpleNamespace

            return SimpleNamespace(type="musa")

    q = torch.zeros(1, dtype=torch.float16).as_subclass(Subclass)
    mask = torch.ones(1, dtype=torch.bool)
    original = Mock(return_value="subclass")
    assert patch.replace_half_sdpa(original)(q, q, q, mask) == "subclass"
    original.assert_called_once_with(
        q, q, q, mask, 0.0, False, scale=None, enable_gqa=False
    )
