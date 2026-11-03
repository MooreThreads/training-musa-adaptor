from __future__ import annotations

import builtins
import types

import pytest

from training_musa_adaptor.patches.megatron_bridge import modelopt_optional as patch


def test_scoped_import_does_not_import_modelopt_for_neutral_probe(monkeypatch):
    monkeypatch.setattr(patch, "_available", lambda: False)
    namespace = {"__builtins__": dict(vars(builtins))}
    namespace["__builtins__"]["__import__"] = patch._scoped_import
    exec("from modelopt.torch.opt.plugins import is_quantized\nresult = is_quantized(object())", namespace, namespace)
    assert namespace["result"] is False


def test_modelopt_feature_fails_explicitly_when_missing(monkeypatch):
    monkeypatch.setattr(patch, "_available", lambda: False)
    with pytest.raises(ModuleNotFoundError, match="optional dependency nvidia-modelopt"):
        patch._optional_call("modelopt.torch.quantization", "apply", (object(),), {})
