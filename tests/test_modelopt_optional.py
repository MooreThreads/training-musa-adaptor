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


def test_modelopt_feature_fails_explicitly_when_missing(monkeypatch):
    monkeypatch.setattr(patch, "_available", lambda: False)
    with pytest.raises(
        ModuleNotFoundError, match="optional dependency nvidia-modelopt"
    ):
        patch._optional_call("modelopt.torch.quantization", "apply", (object(),), {})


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
