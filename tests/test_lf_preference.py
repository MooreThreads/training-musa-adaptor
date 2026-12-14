"""Contract tests for LF preference routing and exact signatures."""

import inspect
import sys
from types import SimpleNamespace

import pytest
import torch

from training_musa_adaptor.patches.llamafactory import preference


def test_routes_are_disjoint_and_scoped():
    assert {p.id for p in preference.PATCHES} == {
        "llamafactory.trl029.native-imports",
        "llamafactory.trl029.test-utils-value-head",
        "llamafactory.trl029.native-dpo",
        "llamafactory.trl024.native-ppo",
        "llamafactory.trl029.native-ppo",
    }
    assert preference.PATCHES[3].version_gates != preference.PATCHES[2].version_gates
    assert all(
        "llamafactory ==0.9.5" not in p.version_gates for p in preference.PATCHES
    )
    assert all(
        any(g.startswith("llamafactory") for g in p.version_gates)
        for p in preference.PATCHES
    )


def test_workflow_replacements_keep_lf_signatures(monkeypatch):
    monkeypatch.setattr(preference, "_supports_native", lambda **kwargs: True)
    monkeypatch.setattr(preference, "musa_available", lambda: True)
    original = lambda *args: args
    monkeypatch.setattr(
        preference.compat,
        "distribution_version",
        lambda name: {"trl": "0.29.1", "transformers": "5.16.1"}.get(name, "0.9.5"),
    )
    dpo = preference.replace_dpo_029(original)
    ppo = preference.replace_ppo_native(original)
    assert dpo.__wrapped__ is original and ppo.__wrapped__ is original
    assert list(inspect.signature(dpo, follow_wrapped=False).parameters) == [
        "model_args",
        "data_args",
        "training_args",
        "finetuning_args",
        "callbacks",
    ]
    assert list(inspect.signature(ppo, follow_wrapped=False).parameters) == [
        "model_args",
        "data_args",
        "training_args",
        "finetuning_args",
        "generating_args",
        "callbacks",
    ]


def test_ppo_replacement_is_lazy(monkeypatch):
    monkeypatch.setattr(preference, "_supports_native", lambda **kwargs: True)
    monkeypatch.setattr(preference, "musa_available", lambda: True)
    monkeypatch.setattr(
        preference.compat,
        "distribution_version",
        lambda name: {"trl": "0.29.1", "transformers": "5.16.1"}.get(name, "0.9.5"),
    )
    called = []
    monkeypatch.setitem(
        __import__("sys").modules,
        "training_musa_adaptor.integrations.llamafactory.ppo",
        SimpleNamespace(run_ppo=lambda *args: called.append(args)),
    )
    fn = preference.replace_ppo_native(None)
    fn(1, 2, 3, 4, 5, [6])
    assert called == [(1, 2, 3, 4, 5, [6])]


def test_lazy_exports_rollback_and_third_party_ownership(monkeypatch):
    import sys
    import types

    import pytest

    class Trl(types.ModuleType):
        fail = True

        def __setattr__(self, name, value):
            if name == "PPOConfig" and self.fail:
                raise RuntimeError("failed to publish native alias")
            super().__setattr__(name, value)

    trl = Trl("trl")
    ppo = SimpleNamespace(**{key: object() for key in preference._NATIVE_029_NAMES})
    monkeypatch.setitem(sys.modules, "trl", trl)
    monkeypatch.setitem(sys.modules, "trl.experimental", SimpleNamespace(ppo=ppo))
    monkeypatch.setattr(preference, "_supports_native", lambda **kwargs: True)
    monkeypatch.setattr(preference, "musa_available", lambda: True)
    monkeypatch.setattr(preference, "_NATIVE_029_EXPORTS", {})
    with pytest.raises(RuntimeError, match="failed to publish"):
        preference.expose_native_ppo_exports()
    assert not preference._NATIVE_029_EXPORTS and not hasattr(
        trl, "AutoModelForCausalLMWithValueHead"
    )
    trl.fail = False
    original = trl.PPOTrainer = object()
    assert preference.expose_native_ppo_exports()
    assert preference.expose_native_ppo_exports()
    third_party = trl.PPOConfig = object()
    preference.remove_native_ppo_exports()
    assert trl.PPOTrainer is original and trl.PPOConfig is third_party
    assert (
        not hasattr(trl, "AutoModelForCausalLMWithValueHead")
        and not preference._NATIVE_029_EXPORTS
    )


@pytest.mark.parametrize("cpu_flag", ["use_cpu", "no_cuda"])
def test_explicit_cpu_is_delegated_to_original(monkeypatch, cpu_flag):
    from unittest.mock import Mock

    from training_musa_adaptor.integrations.llamafactory import dpo, ppo

    monkeypatch.setattr(preference, "musa_available", lambda: True)
    args = (object(), object(), SimpleNamespace(**{cpu_flag: True}), object())
    for factory, module, name, extra in (
        (preference._replace_dpo_029, dpo, "run_dpo", ()),
        (preference._replace_ppo_native, ppo, "run_ppo", (object(),)),
    ):
        original, native = Mock(), Mock()
        monkeypatch.setattr(module, name, native)
        call = factory(original)
        callbacks = [object()]
        assert call(*args, *extra, callbacks=callbacks) is original.return_value
        original.assert_called_once_with(*args, *extra, callbacks)
        original.side_effect = RuntimeError("LF CPU failure")
        with pytest.raises(RuntimeError, match="LF CPU failure"):
            call(*args, *extra)
        native.assert_not_called()
        musa_args = (*args[:2], SimpleNamespace(use_cpu=False), args[3])
        assert call(*musa_args, *extra, callbacks=callbacks) is native.return_value
        native.assert_called_once_with(*musa_args, *extra, callbacks)


def test_uninstall_never_imports_a_missing_trl(monkeypatch):
    monkeypatch.setitem(sys.modules, "trl", None)
    monkeypatch.setattr(preference, "_NATIVE_029_EXPORTS", {})
    preference.remove_native_ppo_exports()
    preference._NATIVE_029_EXPORTS["PPOConfig"] = object()
    preference.remove_native_ppo_exports()
    assert not preference._NATIVE_029_EXPORTS


def test_preference_capability_not_post_release(monkeypatch):
    versions = {
        "llamafactory": "0.9.5",
        "torch-musa": "2.13.0+vendor",
        "transformers": "5.16.1",
        "trl": "0.29.1",
    }
    monkeypatch.setattr(preference.compat, "distribution_version", versions.get)
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    assert preference.replace_ppo_native(lambda: None) is not None
    assert preference.replace_dpo_029(lambda: None) is not None
    monkeypatch.setattr(torch.musa, "is_available", lambda: False)
    for factory, args in [
        (preference.replace_dpo_029, (1, 2, 3, 4)),
        (preference.replace_ppo_native, (1, 2, 3, 4, 5)),
    ]:
        assert factory(lambda *a: a)(*args) == (*args, None)
    assert not preference.expose_native_ppo_exports()


@pytest.mark.parametrize("version", ["0.24.0+vendor", "0.29.1+local"])
def test_ppo_loader_accepts_only_reviewed_public_versions(
    version, stub_module, monkeypatch
):
    from training_musa_adaptor.integrations.llamafactory import trl_api

    monkeypatch.setattr(trl_api, "version", lambda _: version)
    trainer = object()
    if version.startswith("0.24"):
        stub_module(
            "trl.models.modeling_value_head", AutoModelForCausalLMWithValueHead=object()
        )
        stub_module("trl.trainer.ppo_config", PPOConfig=object())
        stub_module("trl.trainer.ppo_trainer", PPOTrainer=trainer)
        stub_module("trl.trainer.utils", get_reward=object())
    else:
        stub_module(
            "trl.experimental.ppo",
            PPOTrainer=trainer,
            PPOConfig=object(),
            AutoModelForCausalLMWithValueHead=object(),
        )
        stub_module("trl.experimental.utils", get_reward=object())
    api = trl_api.native_ppo_api()
    assert api.trainer is trainer and api.version == version
    monkeypatch.setattr(trl_api, "version", lambda _: "0.29.1rc1+vendor")
    with pytest.raises(ValueError, match="Unsupported TRL"):
        trl_api.native_ppo_api()


def test_value_head_during_first_helper_import_only(monkeypatch):
    monkeypatch.setattr(preference, "_supports_native", lambda: True)
    monkeypatch.setattr(preference, "musa_available", lambda: True)
    upstream = object()
    wrapped = preference.replace_test_utils_lookup(lambda self, name: upstream)
    root = SimpleNamespace()
    key = "AutoModelForCausalLMWithValueHead"
    expected = object()
    monkeypatch.setitem(sys.modules, "trl", root)
    monkeypatch.setitem(
        sys.modules, "trl.experimental.ppo", SimpleNamespace(**{key: expected})
    )
    helper = SimpleNamespace(__spec__=SimpleNamespace(_initializing=True))
    monkeypatch.setitem(sys.modules, "llamafactory.train.test_utils", helper)
    assert wrapped(root, key) is expected and key not in vars(root)
    assert wrapped(root, "other") is upstream and wrapped(object(), key) is upstream
    root._objects = {key: object()}
    assert wrapped(root, key) is upstream
    root._objects.clear()
    helper.__spec__._initializing = False
    assert wrapped(root, key) is upstream
