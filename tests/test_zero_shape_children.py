"""Shape-dependent parent initialization gates and ownership."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from training_musa_adaptor import _compat
from training_musa_adaptor.patches.transformers import zero_init_shapes as patch


@pytest.mark.parametrize(
    "patch_id",
    [
        "transformers.t5gemma2.zero3.initialize-shape-children",
        "transformers.whisper.zero3.initialize-shape-children",
        "transformers.siglip2.zero3.initialize-shape-children",
        "transformers.unispeech-sat.zero3.initialize-audio-children",
        "transformers.wav2vec2.zero3.initialize-audio-children",
        "transformers.wav2vec2-conformer.zero3.initialize-audio-children",
    ],
)
@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("transformers", "5.16.0", False),
        ("transformers", "5.16.1rc1", False),
        ("transformers", "5.16.1", True),
        ("transformers", "5.16.1+vendor", True),
        ("transformers", "5.17.0", False),
        ("deepspeed", "0.19.6", False),
        ("deepspeed", "0.19.8", False),
        ("torch-musa", "2.7.0", False),
        ("torch-musa", "2.7.2", False),
    ],
)
def test_gate(engine, stub_module, monkeypatch, package, version, allowed, patch_id):
    versions = {"transformers": "5.16.1", "torch-musa": "2.7.1", "deepspeed": "0.19.7"}
    versions[package] = version
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    target = stub_module("shape_child_gate", value=object())
    old, new = target.value, object()
    factory = Mock(return_value=new)
    spec = next(p for p in patch.PATCHES if p.id == patch_id)
    engine.register([replace(spec, target="shape_child_gate:value", replace=factory)])
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.value is new
        factory.assert_called_once_with(old)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.value is old
        factory.assert_not_called()


def test_pooling_scope_outer_ownership_and_exception(stub_module, monkeypatch):
    from contextlib import contextmanager
    from types import FunctionType, SimpleNamespace

    import torch

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )

    class Pool(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.probe = torch.nn.Parameter(torch.ones(1, 1, 4))
            self.attention = torch.nn.MultiheadAttention(4, 2)
            self.unrelated = torch.nn.Linear(4, 4)

    module = Pool()
    for i, p in enumerate(module.parameters()):
        p.ds_id = i
    module.probe._ds_z3_gathered_param_context_depth = 1
    expected = [module.attention.in_proj_weight, module.attention.in_proj_bias]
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
        raise ValueError("original initialization error")

    original = FunctionType(
        original.__code__,
        dict(original.__globals__, Siglip2MultiheadAttentionPoolingHead=Pool),
    )
    wrapped = patch.replace_shape_child_initializer(original)
    with pytest.raises(ValueError, match="original initialization error"):
        wrapped(None, module)
    assert events == ["gather", "partition"]
    assert module.probe._ds_z3_gathered_param_context_depth == 1
    for p in module.parameters():
        del p.ds_id
    events.clear()
    with pytest.raises(ValueError, match="original initialization error"):
        wrapped(None, module)
    assert not events
    monkeypatch.setattr(torch.musa, "is_available", lambda: False)
    assert patch.replace_shape_child_initializer(original) is None


def test_audio_weight_property_is_only_read_inside_gather(stub_module, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    import torch

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    conv = torch.nn.utils.parametrizations.weight_norm(torch.nn.Conv1d(4, 4, 3), dim=2)
    conv.unrelated = torch.nn.Parameter(torch.ones(2))
    for i, p in enumerate(conv.parameters()):
        p.ds_id = i
    conv.bias._ds_z3_gathered_param_context_depth = 1
    originals = conv.parametrizations.weight
    expected = [originals.original0, originals.original1]
    events = []
    active = False
    native = originals[0].forward

    def guarded(*args):
        assert active, "computed weight was read before gather"
        events.append("weight")
        return native(*args)

    monkeypatch.setattr(originals[0], "forward", guarded)

    @contextmanager
    def gather(parameters, modifier_rank):
        nonlocal active
        assert [id(p) for p in parameters] == [id(p) for p in expected]
        assert modifier_rank == 0
        active = True
        events.append("gather")
        try:
            yield
        finally:
            active = False
            events.append("partition")

    stub_module("deepspeed", zero=SimpleNamespace(GatheredParameters=gather))

    def original(self, module):
        assert module.weight.shape == (4, 4, 3)
        raise ValueError("original error after weight access")

    wrapped = patch.replace_audio_initializer(original)
    with pytest.raises(ValueError, match="original error after weight access"):
        wrapped(None, conv)
    assert events == ["gather", "weight", "partition"] and not active
    assert conv.bias._ds_z3_gathered_param_context_depth == 1
