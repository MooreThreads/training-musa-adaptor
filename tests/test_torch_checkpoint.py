"""Checkpoint must see live initialization without touching global flags."""

from __future__ import annotations

from types import SimpleNamespace

from training_musa_adaptor.patches.torch import checkpoint as patch


def test_live_state_and_other_attributes_are_delegated(stub_module):
    state = [False]
    get_rng = object()
    musa = SimpleNamespace(
        _initialized=False, is_initialized=lambda: state[0], get_rng_state=get_rng
    )
    stub_module("torch", musa=musa)
    other = object()
    wrapped = patch.replace_checkpoint_device(
        lambda device="cuda": musa if device == "musa" else other
    )
    view = wrapped("musa")
    assert view._initialized is False
    state[0] = True
    assert view._initialized is True
    assert view.get_rng_state is get_rng
    assert musa._initialized is False
    for device in ["cpu", "cuda", "meta"]:
        assert wrapped(device) is other
    assert wrapped() is other


def test_factory_declines_when_vendor_api_absent(stub_module):
    stub_module("torch", musa=SimpleNamespace())
    assert patch.replace_checkpoint_device(lambda: None) is None


def test_third_party_device_module_identity_is_preserved(stub_module):
    stub_module("torch", musa=SimpleNamespace(is_initialized=lambda: True))
    external = object()
    assert patch.replace_checkpoint_device(lambda device: external)("musa") is external
