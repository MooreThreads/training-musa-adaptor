from __future__ import annotations

import builtins

import pytest

from training_musa_adaptor.patches.megatron_bridge import modelopt_optional as patch


def test_scoped_import_does_not_import_modelopt_for_neutral_probe(monkeypatch):
    monkeypatch.setattr(patch, "_available", lambda: False)
    namespace = {"__builtins__": dict(vars(builtins))}
    namespace["__builtins__"]["__import__"] = patch._scoped_import
    exec(
        "from modelopt.torch.opt.plugins import is_quantized\nresult = is_quantized(object())",
        namespace,
        namespace,
    )
    assert namespace["result"] is False


def test_scoped_import_preserves_live_builtins(monkeypatch):
    import sys
    import types

    target = "training.checkpointing"
    module = types.ModuleType(patch._BRIDGE + target)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    original_import = builtins.__import__
    patch._install(target)
    namespace = module.__dict__["__builtins__"]
    patch._install(target)
    assert module.__dict__["__builtins__"] is namespace
    exec(
        "from modelopt.torch.opt.plugins import save_modelopt_state\n"
        "from typing import TypeVar\n"
        "class Checkpoint: pass\n"
        "T = TypeVar('T', bound=Checkpoint)\n"
        "def reader(): return open('tracker')",
        module.__dict__,
    )
    assert callable(module.save_modelopt_state)
    assert module.T.__bound__ is module.Checkpoint
    assert builtins.__import__ is original_import
    with monkeypatch.context() as changes:
        changes.setattr(builtins, "open", lambda path: path)
        assert module.reader() == "tracker"
        assert vars(namespace)["open"] is builtins.open
        assert vars(namespace)["len"] is len
        assert vars(namespace)["__import__"] is patch._scoped_import
    assert namespace["open"] is builtins.open


def test_modelopt_feature_fails_explicitly_when_missing(monkeypatch):
    monkeypatch.setattr(patch, "_available", lambda: False)
    with pytest.raises(
        ModuleNotFoundError, match="optional dependency nvidia-modelopt"
    ):
        patch._optional_call("modelopt.torch.quantization", "apply", (object(),), {})


@pytest.mark.parametrize("symbol", ["loss_func_kd", "create_kd_loss_function"])
def test_distillation_loss_import_defers_to_the_selected_bridge(monkeypatch, symbol):
    module = "megatron.bridge.training.post_training.distillation"
    monkeypatch.setattr(patch, "_available", lambda: False)
    loss = getattr(patch._scoped_import(module, fromlist=(symbol,)), symbol)
    assert loss.__name__ == symbol
    with pytest.raises(ModuleNotFoundError, match="nvidia-modelopt"):
        loss()
    monkeypatch.setattr(
        patch, "_resolve", lambda path, name: lambda **kw: (path, name, kw)
    )
    assert loss(mask=3) == (module, symbol, {"mask": 3})


def test_sharded_state_resolves_the_real_modelopt_state_manager(monkeypatch):
    manager = object()
    monkeypatch.setattr(patch, "_resolve", lambda module, name: manager)
    assert patch._LazyModule("modelopt.torch.opt").ModeloptStateManager is manager


def test_optionalize_pyproject_moves_base_requirement_preserving_constraint():
    source = """[project]
dependencies = [
    \"nvidia-modelopt==0.46.0rc1\",
    \"transformers>=5\",
]

[project.optional-dependencies]
recipes = [\"nemo-run\"]

[tool.uv.sources]
nvidia-modelopt = { index = \"nvidia\" }
"""
    out, requirement = patch.optionalize_pyproject(source)
    assert requirement == "nvidia-modelopt==0.46.0rc1"
    assert (
        '"nvidia-modelopt==0.46.0rc1"'
        not in out.split("[project.optional-dependencies]")[0]
    )
    assert 'modelopt = ["nvidia-modelopt==0.46.0rc1"]' in out
    assert 'nvidia-modelopt = { index = "nvidia" }' in out


def test_optionalize_pyproject_moves_bridge_uv_override_pin():
    source = """[project]
dependencies = [\"transformers>=5\"]

[tool.uv.override-dependencies]
    \"nvidia-modelopt>=0.42.0a0\",

[project.optional-dependencies]
recipes = []
"""
    out, requirement = patch.optionalize_pyproject(source)
    assert requirement == "nvidia-modelopt>=0.42.0a0"
    assert 'modelopt = ["nvidia-modelopt>=0.42.0a0"]' in out
