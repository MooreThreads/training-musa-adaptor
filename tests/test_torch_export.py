from __future__ import annotations

import inspect

import pytest
import torch

from training_musa_adaptor.patches.torch import export as patch


def test_dynamic_hint_factory_is_bounded_and_preserves_native_dim():
    original = torch.export.Dim.DYNAMIC
    replacement = patch.replace_dynamic_dim_hint(original)
    assert replacement is not None
    dim = replacement(max=512)
    assert dim.min == 0
    assert dim.max == 512
    assert dim.__name__ == "_tma_dynamic"
    with pytest.raises(TypeError):
        replacement("bad")
    assert torch.export.Dim.DYNAMIC is original


def test_dynamic_hint_patch_signature_and_gate():
    spec = patch.PATCHES[0]
    assert spec.version_gates == (
        "torch >=2.7.1,<2.7.2",
        "torch_musa >=2.7.1,<2.7.2",
    )
    assert spec.target.endswith(":Dim.DYNAMIC")
    assert list(inspect.signature(patch.replace_dynamic_dim_hint).parameters) == [
        "original"
    ]
