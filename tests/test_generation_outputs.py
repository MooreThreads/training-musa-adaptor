"""Optional compiled outputs preserve native objects and call contracts."""

import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers.modeling_outputs import CausalLMOutputWithPast

from training_musa_adaptor.patches.transformers import generation_outputs as patch


def native_get(self, compile_config):
    return self._compiled_call


native_get.__module__ = "transformers.modeling_utils"
native_get.__qualname__ = "PreTrainedModel.get_compiled_call"


class Tensor:
    def __init__(self, device="musa"):
        self.device = SimpleNamespace(type=device)
        self.copies = 0

    def clone(self):
        self.copies += 1
        return Tensor(self.device.type)


def test_optional_fields_aliases_and_native_forwarding(monkeypatch):
    real = torch.zeros(2)
    outputs = CausalLMOutputWithPast(logits=real, past_key_values=object())
    value, cpu = Tensor(), Tensor("cpu")
    outputs.attentions = ((value, cpu), None)
    outputs.hidden_states = (value,)
    cache = outputs.past_key_values
    compiled = Mock(return_value=outputs)
    owner = SimpleNamespace(_compiled_call=compiled)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(Tensor=Tensor, is_grad_enabled=lambda: False),
    )
    wrapped = patch.replace_compiled_call(native_get)(owner, object())
    assert wrapped(17, input_ids=23) is outputs
    compiled.assert_called_once_with(17, input_ids=23)
    assert value.copies == 1 and cpu.copies == 0
    assert outputs.attentions[0][0] is outputs.hidden_states[0]
    assert outputs.attentions[0][0] is not value
    assert outputs.attentions[0][1] is cpu
    assert outputs.attentions[1] is None
    assert outputs.logits is real
    assert outputs.past_key_values is cache
    assert owner._compiled_call is compiled
    error = RuntimeError("native graph error")
    compiled.side_effect = error
    with pytest.raises(RuntimeError) as caught:
        wrapped()
    assert caught.value is error


@pytest.mark.parametrize("grad_enabled", [False, True])
def test_cpu_and_grad_calls_keep_output_identity(grad_enabled):
    value = torch.zeros(2)
    outputs = CausalLMOutputWithPast(logits=value, hidden_states=(value,))
    owner = SimpleNamespace(_compiled_call=lambda: outputs)
    wrapped = patch.replace_compiled_call(native_get)(owner, None)
    with torch.set_grad_enabled(grad_enabled):
        assert wrapped() is outputs
    assert outputs.logits is value and outputs.hidden_states[0] is value


def test_foreign_and_native_eager_exception():
    assert patch.replace_compiled_call(object()) is None
    assert patch.replace_compiled_call(lambda: None) is None

    def original(self, compile_config):
        if False:
            return self._compiled_call
        return self.eager

    original.__module__ = native_get.__module__
    original.__qualname__ = native_get.__qualname__
    owner = SimpleNamespace(eager=object())
    assert patch.replace_compiled_call(original)(owner, None) is owner.eager
    for value in (None, object()):
        owner = SimpleNamespace(_compiled_call=value)
        assert patch.replace_compiled_call(native_get)(owner, None) is value


@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("transformers", "5.16.0", False),
        ("transformers", "5.16.1", True),
        ("transformers", "5.19.0", True),
        ("transformers", "5.20.0", False),
        ("torch", "2.8.0", False),
        ("torch", "2.9.0.post1", True),
        ("torch", "2.9.1", False),
        ("torch-musa", "2.8.0", False),
        ("torch-musa", "2.9.0.post1", True),
        ("torch-musa", "2.9.1", False),
    ],
)
def test_version_gate(engine, stub_module, monkeypatch, package, version, allowed):
    from training_musa_adaptor._engine import compat

    versions = {
        "transformers": "5.16.1",
        "torch": "2.9.0.post1",
        "torch-musa": "2.9.0.post1",
    }
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    before, after = object(), object()
    target = stub_module("output_lifetime_gate", get=before)
    factory = Mock(return_value=after)
    engine.register(
        [replace(patch.PATCHES[0], target="output_lifetime_gate:get", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.get is after
        factory.assert_called_once_with(before)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.get is before
        factory.assert_not_called()


def test_grad_enabled_musa_subclasses_and_non_model_outputs(monkeypatch):
    outputs = CausalLMOutputWithPast()
    value = Tensor()

    class DerivedTensor(Tensor):
        pass

    derived = DerivedTensor()
    outputs.hidden_states = (value, derived)
    state = {"grad": True}
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(Tensor=Tensor, is_grad_enabled=lambda: state["grad"]),
    )
    owner = SimpleNamespace(_compiled_call=lambda: outputs)
    wrapped = patch.replace_compiled_call(native_get)(owner, None)
    assert wrapped() is outputs
    assert outputs.hidden_states == (value, derived)
    assert value.copies == derived.copies == 0
    state["grad"] = False
    assert wrapped() is outputs
    assert outputs.hidden_states[1] is derived and derived.copies == 0
    raw = (value,)
    owner._compiled_call = lambda: raw
    assert patch.replace_compiled_call(native_get)(owner, None)() is raw
