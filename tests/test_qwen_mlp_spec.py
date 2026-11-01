"""Qwen loader retains its spec construction across the MLP builder change."""

import functools
import importlib
import inspect
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest

from training_musa_adaptor.patches.mcore_bridge import qwen_mlp_spec as patch


@dataclass
class MLPSubmodules:
    linear_fc1: object
    linear_fc2: object
    activation_func: object


class MLP:
    @classmethod
    def as_mlp_submodule(cls, config, *, submodules):
        return config, submodules


MLP.__module__ = MLPSubmodules.__module__ = "megatron.core.transformer.mlp"


def test_assignment_preserves_callable_and_other_keywords():
    before, after = object(), object()
    submodules = MLPSubmodules(before, object(), object())
    builder = functools.partial(MLP.as_mlp_submodule, submodules=submodules)
    original_func = builder.func
    fc2, activation = submodules.linear_fc2, submodules.activation_func
    patch._set_fc1(builder, after)
    assert builder.func is original_func
    assert builder.keywords["submodules"] is submodules
    assert submodules.linear_fc1 is after
    assert submodules.linear_fc2 is fc2 and submodules.activation_func is activation
    assert builder("configuration") == ("configuration", submodules)
    with pytest.raises(AttributeError):
        patch._set_fc1(functools.partial(lambda: None), after)


@pytest.mark.parametrize("copies", [0, 2])
def test_unknown_source_contract_declines(copies, fake_package, monkeypatch):
    body = "\n".join("    " + patch._ASSIGNMENT for _ in range(copies))
    name = fake_package(
        f"unknown_qwen_spec_{copies}",
        "def get_transformer_layer_spec(self, vp_stage=None):\n"
        + body
        + "\n    return self\n",
    )
    original = importlib.import_module(name).get_transformer_layer_spec
    original.__module__ = patch._OWNER
    monkeypatch.setattr(patch, "musa_available", lambda: True)
    monkeypatch.setattr(patch, "distribution_version", lambda _: "known")
    assert patch.replace_layer_spec(original) is None


@pytest.mark.integration
@pytest.mark.musa
def test_real_dense_mlp_builder():
    import os
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env

    if os.environ.get("TMA_RUN_INTEGRATION") != "1":
        pytest.skip(
            "set TMA_RUN_INTEGRATION=1 with the audited MUSA/mcore-bridge stack"
        )
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("qwen_mlp_builder_smoke.py"))],
        env=integration_env({"USE_MCORE_GDN": "0"}),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "QWEN_MLP_BUILDER_PASS" in result.stdout


def test_actual_declaration_and_native_construction(fake_package, monkeypatch):
    name = fake_package(
        "qwen_loader_stub",
        """
        from copy import deepcopy
        from typing import Optional
        TEColumnParallelLinear = "projection"
        class Loader:
            def get_transformer_layer_spec(self, vp_stage: Optional[int] = None):
                layer_spec = deepcopy(self.spec)
                if self.config.hf_model_type == 'qwen3_5':
                    layer_spec.submodules.mlp.submodules.linear_fc1 = TEColumnParallelLinear
                return layer_spec, vp_stage
    """,
    )
    module = importlib.import_module(name)
    original = module.Loader.get_transformer_layer_spec
    original.__module__ = patch._OWNER
    monkeypatch.setattr(patch, "musa_available", lambda: False)
    assert patch.replace_layer_spec(original) is None
    monkeypatch.setattr(patch, "musa_available", lambda: True)
    monkeypatch.setattr(patch, "distribution_version", lambda _: "known")
    wrapped = patch.replace_layer_spec(original)
    assert wrapped is not None
    assert wrapped.__globals__ is original.__globals__
    assert inspect.signature(wrapped, follow_wrapped=False) == inspect.signature(
        original, follow_wrapped=False
    )
    assert wrapped.__code__.co_argcount == 2
    assert (
        wrapped.__code__.co_flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS) == 0
    )
    submodules = MLPSubmodules("old", "fc2", "activation")
    builder = functools.partial(MLP.as_mlp_submodule, submodules=submodules)
    loader = module.Loader()
    loader.config = SimpleNamespace(hf_model_type="qwen3_5")
    loader.spec = SimpleNamespace(submodules=SimpleNamespace(mlp=builder))
    with pytest.raises(AttributeError):
        original(loader)
    result, stage = wrapped(loader, vp_stage=3)
    assert stage == 3
    assert result.submodules.mlp.keywords["submodules"].linear_fc1 == "projection"
    assert submodules.linear_fc1 == "old"  # original deepcopy is preserved
    with pytest.raises(TypeError):
        wrapped(loader, bad_keyword=True)
    # Old ModuleSpec-like input still follows the old attribute assignment.
    loader.spec.submodules.mlp = SimpleNamespace(submodules=submodules)
    assert wrapped(loader)[0].submodules.mlp.submodules.linear_fc1 == "projection"
    loader.config.hf_model_type = "qwen3_next"
    assert wrapped(loader)[0].submodules.mlp.submodules.linear_fc1 == "old"
    monkeypatch.setattr(patch, "distribution_version", lambda _: None)
    assert patch.replace_layer_spec(original) is None


@pytest.mark.parametrize(
    "bridge,core,allowed",
    [
        ("0.9.9", "0.18.0", False),
        ("1.0.0rc1", "0.18.0", False),
        ("1.0.0", "0.18.0", True),
        ("1.6.5+vendor", "0.19.2", True),
        ("1.7.0rc1", "0.19.2", False),
        ("1.7.0", "0.19.2", False),
        ("1.6.5", "0.17.0rc0", False),
        ("1.6.5", "0.18.0rc1", False),
        ("1.6.5", "0.20.0rc1", False),
        ("1.6.5", "0.20.0", False),
    ],
)
def test_gate_boundaries_and_binding(
    bridge, core, allowed, engine, stub_module, monkeypatch
):
    from training_musa_adaptor._engine import compat

    monkeypatch.setattr(
        compat,
        "distribution_version",
        {"mcore-bridge": bridge, "megatron-core": core}.get,
    )
    original = lambda self, vp_stage=None: None
    replacement = lambda self, vp_stage=None: None
    cls = type("Qwen3NextLoader", (), {"get_transformer_layer_spec": original})
    stub_module(patch._OWNER, Qwen3NextLoader=cls)
    calls = []

    def factory(current):
        calls.append(current)
        return replacement

    engine.register((replace(patch.PATCHES[0], replace=factory),))
    engine.install()
    row = engine.report()["patches"][0]
    if allowed:
        assert row["status"] == "applied" and calls == [original]
        assert cls.get_transformer_layer_spec is replacement
        engine.uninstall()
        assert cls.get_transformer_layer_spec is original
    else:
        assert row["status"] == "skipped" and "does not match" in row["detail"]
        assert not calls and cls.get_transformer_layer_spec is original
