"""Non-MUSA calls and errors retain the native SDPA contract."""

import inspect
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.torch.ops import replace_sdpa_fp32_decode


def test_cpu_delegate_contract():
    original = Mock(return_value=object())
    wrapped = replace_sdpa_fp32_decode(original)
    q = torch.ones(1, 1, 1, 3)
    mask = torch.zeros(1, 1, 1, 1)
    assert (
        wrapped(q, q, q, mask, 0.1, False, scale=0.7, enable_gqa=True)
        is original.return_value
    )
    original.assert_called_once_with(
        q, q, q, mask, 0.1, False, scale=0.7, enable_gqa=True
    )
    original.side_effect = RuntimeError("native failure")
    with pytest.raises(RuntimeError, match="native failure"):
        wrapped(q, q, q, mask)
    assert original.call_count == 2
    with pytest.raises(TypeError):
        wrapped(q, q, q, unknown=True)
    signature = inspect.signature(wrapped, follow_wrapped=False)
    assert signature.parameters["scale"].kind is inspect.Parameter.KEYWORD_ONLY
    assert not any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()
    )
