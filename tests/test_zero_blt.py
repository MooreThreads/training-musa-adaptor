"""BLT projection initialization gates and ownership."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches.transformers import zero_init as patch


@pytest.mark.parametrize(
    "patch_id",
    [
        "transformers.blt.zero3.initialize-child-projections",
    ],
)
@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("transformers", "5.16.0", False),
        ("transformers", "5.16.1rc1", False),
        ("transformers", "5.16.1", True),
        ("transformers", "5.16.1+vendor", True),
        ("transformers", "5.19.0", True),
        ("transformers", "5.20.0", False),
        ("deepspeed", "0.19.3", True),
        ("deepspeed", "0.19.3+3791c4da", True),
        ("deepspeed", "0.19.2", False),
        ("deepspeed", "0.20.0", False),
        ("torch-musa", "2.7.0", False),
        ("torch-musa", "2.7.2", False),
    ],
)
def test_gate(engine, stub_module, monkeypatch, package, version, allowed, patch_id):
    versions = {"transformers": "5.16.1", "torch-musa": "2.7.1", "deepspeed": "0.19.7"}
    versions[package] = version
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    target = stub_module("blt_projection_gate", value=object())
    old, new = target.value, object()
    factory = Mock(return_value=new)
    spec = next(p for p in patch.PATCHES if p.id == patch_id)
    engine.register(
        [replace(spec, target="blt_projection_gate:value", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.value is new
        factory.assert_called_once_with(old)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.value is old
        factory.assert_not_called()


def test_mllama_fallback_leaf_scope_outer_ownership_and_exception(
    stub_module, monkeypatch
):
    from contextlib import contextmanager
    from types import FunctionType, SimpleNamespace

    import torch

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )

    class MllamaTextMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(3, 5)
            self.fc2 = torch.nn.Linear(5, 3)
            self.unrelated = torch.nn.Linear(3, 3)

    module = MllamaTextMLP()
    for i, p in enumerate(module.parameters()):
        p.ds_id = i
    module.fc1.weight._ds_z3_gathered_param_context_depth = 1
    expected = [module.fc1.bias, module.fc2.weight, module.fc2.bias]
    events = []

    @contextmanager
    def gather(parameters, modifier_rank):
        assert [id(p) for p in parameters] == [id(p) for p in expected]
        assert modifier_rank == 0
        events.append("gather")
        try:
            yield
        finally:
            events.append("partition")

    stub_module("deepspeed", zero=SimpleNamespace(GatheredParameters=gather))

    def original(self, module):
        raise RuntimeError("original initializer failure")

    original = FunctionType(
        original.__code__,
        dict(
            original.__globals__,
            BltSelfAttention=type("Attention", (), {}),
            BltCrossAttention=type("Cross", (), {}),
            BltMLP=type("MLP", (), {}),
        ),
    )
    wrapped = patch.replace_blt_child_initializer(original)
    with pytest.raises(RuntimeError, match="original initializer failure"):
        wrapped(None, module)
    assert events == ["gather", "partition"]
    assert module.fc1.weight._ds_z3_gathered_param_context_depth == 1
    for p in module.parameters():
        del p.ds_id
    events.clear()
    with pytest.raises(RuntimeError, match="original initializer failure"):
        wrapped(None, module)
    assert not events
