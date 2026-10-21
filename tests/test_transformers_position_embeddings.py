"""Position constants: preserve upstream arithmetic, dtype and device scope."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches.transformers import position_embeddings as patch


def original(
    height,
    width,
    embed_dim=256,
    temperature=10000.0,
    cls_token=False,
    device=None,
    dtype=torch.float32,
):
    return (height, width, embed_dim, temperature, cls_token, device, dtype)


@pytest.mark.parametrize("device", [None, "cpu", torch.device("cpu"), "meta"])
def test_non_musa_preserves_arguments(device):
    spy = Mock(wraps=original)
    spy.__signature__ = __import__("inspect").signature(original)
    wrapped = patch.replace_position_embedding(spy)
    assert wrapped(2, 3, 8, 100.0, True, device, torch.float16) == original(
        2, 3, 8, 100.0, True, device, torch.float16
    )
    spy.assert_called_once_with(2, 3, 8, 100.0, True, device, torch.float16)


def test_original_error_propagates():
    def invalid(
        height,
        width,
        embed_dim=256,
        temperature=10000.0,
        cls_token=False,
        device=None,
        dtype=torch.float32,
    ):
        raise ValueError("bad dimensions")

    with pytest.raises(ValueError, match="bad dimensions"):
        patch.replace_position_embedding(invalid)(2, 3, device="cpu")


@pytest.mark.parametrize(
    "version, accepted",
    [
        ("5.8.1", False),
        ("5.9.0", True),
        ("5.16.1", True),
        ("5.17.0", True),
        ("5.18.0", True),
        ("5.19.0", True),
        ("5.20.0rc1", False),
        ("5.20.0", False),
    ],
)
def test_transformers_gate(version, accepted, monkeypatch):
    monkeypatch.setattr(_compat, "distribution_version", lambda _: version)
    assert _compat.check_version_gate(patch.PATCHES[0].version_gates[0])[0] is (
        not accepted
    )


@pytest.mark.parametrize(
    "version,accepted",
    [
        ("5.16.0", False),
        ("5.16.1", True),
        ("5.17.0", False),
    ],
)
def test_relation_buffer_patch_stops_at_the_in_place_copy(
    version, accepted, monkeypatch
):
    """5.17.0 copies into the existing buffer, so no device can change.

    Only the 5.16 line re-registers ``inv_freq`` (a fresh CPU tensor) while
    initializing a MUSA model; the wrapper must not be applied afterwards.
    """
    spec = next(
        item
        for item in patch.PATCHES
        if item.id == "transformers.pp_doclayout_v2.relation-buffer.device"
    )
    assert spec.version_gates == (
        "transformers >=5.16.1,<5.17",
        "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
    )
    monkeypatch.setattr(_compat, "distribution_version", lambda _: version)
    blocked, detail = _compat.check_version_gate(spec.version_gates[0])
    assert blocked is (not accepted), detail
