"""Contract tests for LF v1 checkpoint RNG on MUSA."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from training_musa_adaptor.patches.llamafactory import checkpoint_rng


def _helper(monkeypatch, device):
    helper = ModuleType("llamafactory.v1.accelerator.helper")
    helper.get_current_accelerator = lambda: SimpleNamespace(type=device)
    monkeypatch.setitem(sys.modules, helper.__name__, helper)


def _torch(monkeypatch):
    versions = {"llamafactory": "0.9.5", "torch-musa": "2.13.0+vendor"}
    monkeypatch.setattr(checkpoint_rng.compat, "distribution_version", versions.get)
    calls = []
    musa = SimpleNamespace(
        get_rng_state_all=lambda: calls.append(("get",)) or ["musa-state"],
        set_rng_state_all=lambda state: calls.append(("set", state)),
    )
    monkeypatch.setattr(torch, "musa", musa, raising=False)
    return calls


def test_musa_checkpoint_rng_capture_and_restore(monkeypatch):
    _helper(monkeypatch, "musa")
    calls = _torch(monkeypatch)
    original_get = lambda: "upstream-get"
    original_set = lambda state: ("upstream-set", state)
    get = checkpoint_rng.replace_get_accelerator_rng_state(original_get)
    set_state = checkpoint_rng.replace_set_accelerator_rng_state(original_set)
    assert get() == ["musa-state"]
    assert set_state(["next-state"]) is None
    assert set_state(None) is None
    assert calls == [("get",), ("set", ["next-state"])]


def test_non_musa_checkpoint_rng_delegates(monkeypatch):
    _torch(monkeypatch)
    _helper(monkeypatch, "cpu")
    original_get = lambda: "upstream-get"
    original_set = lambda state: ("upstream-set", state)
    get = checkpoint_rng.replace_get_accelerator_rng_state(original_get)
    set_state = checkpoint_rng.replace_set_accelerator_rng_state(original_set)
    assert get() == "upstream-get"
    assert set_state("state") == ("upstream-set", "state")


@pytest.mark.parametrize("missing", ["get_rng_state_all", "set_rng_state_all"])
def test_partial_rng_api_declines_both(monkeypatch, missing):
    _torch(monkeypatch)
    monkeypatch.delattr(torch.musa, missing)
    assert checkpoint_rng.replace_get_accelerator_rng_state(lambda: None) is None
    assert checkpoint_rng.replace_set_accelerator_rng_state(lambda state: None) is None
