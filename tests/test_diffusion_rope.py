"""RoPE source rewrite preserves its surrounding native decorator closures."""

import ast
import functools
import hashlib
import inspect
import textwrap
from dataclasses import replace
from types import FunctionType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor._engine import compat
from training_musa_adaptor.patches.transformers import diffusion_rope as patch


def raw_forward(self, x, position_ids, layer_type):
    self.events.append("body")
    return x @ position_ids


def dynamic_wrapper(raw):
    @functools.wraps(raw)
    def wrapper(self, x, position_ids, layer_type):
        self.events.append("dynamic")
        return raw(self, x, position_ids, layer_type)

    result = FunctionType(
        wrapper.__code__,
        {**wrapper.__globals__, "__name__": "transformers.modeling_rope_utils"},
        wrapper.__name__,
        wrapper.__defaults__,
        wrapper.__closure__,
    )
    return functools.update_wrapper(result, raw)


def test_source_rewrite_and_decorators(monkeypatch):
    namespace = {
        **raw_forward.__globals__,
        "__name__": patch._MODEL,
        "DiffusionGemmaTextRotaryEmbedding": SimpleNamespace,
    }
    raw = FunctionType(raw_forward.__code__, namespace)
    original = torch.no_grad()(dynamic_wrapper(raw))
    digest = hashlib.sha256(
        ast.dump(ast.parse(textwrap.dedent(inspect.getsource(raw))).body[0]).encode()
    ).hexdigest()
    monkeypatch.setattr(patch, "_SOURCE_SHAS", {digest})
    fixed = patch.replace_rope(original)
    assert fixed is not None
    assert inspect.signature(fixed, follow_wrapped=False) == inspect.signature(original)
    rewritten = inspect.getclosurevars(fixed).nonlocals["wrapped"]
    base = rewritten.__wrapped__.__wrapped__
    assert base.__globals__ is raw.__globals__ and base.__code__ is not raw.__code__
    x = torch.tensor([[1.0], [2.0]], requires_grad=True)
    y = torch.tensor([[3.0, 4.0]], requires_grad=True)
    owner = SimpleNamespace(events=[])
    out = rewritten(owner, x, y, "default")
    assert not out.requires_grad
    torch.testing.assert_close(out, x.detach() * y.detach())
    assert owner.events == ["dynamic", "body"]
    calls = []

    class Special(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            calls.append(func.__name__)
            return super().__torch_function__(func, types, args, kwargs or {})

    special = x.detach().as_subclass(Special)
    rewritten(owner, special, y, "default")
    assert "matmul" in calls and "mul" not in calls
    owner.events.clear()
    torch.testing.assert_close(
        fixed(owner, x, y, "default"), original(owner, x, y, "default")
    )
    assert owner.events == ["dynamic", "body", "dynamic", "body"]
    with pytest.raises(TypeError):
        fixed(owner, x, y)
    # No function/closure or global in the original chain was replaced.
    assert original.__wrapped__.__wrapped__ is raw
    assert raw.__code__ is raw_forward.__code__
    assert patch.replace_rope(torch.no_grad()(original)) is None
    raw.__code__ = raw.__code__.replace(co_consts=(*raw.__code__.co_consts, "foreign"))
    assert patch.replace_rope(original) is None


def test_unknown_provider_declines():
    assert patch.replace_rope(raw_forward) is None
    assert patch.replace_rope(object()) is None


@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("transformers", "5.16.0", False),
        ("transformers", "5.16.1", True),
        ("transformers", "5.18.0", True),
        ("transformers", "5.19.0", False),
        ("torch", "2.8.0", False),
        ("torch", "2.9.0.post1", True),
        ("torch", "2.9.1", False),
        ("torch-musa", "2.8.0", False),
        ("torch-musa", "2.9.0.post1", True),
        ("torch-musa", "2.9.1", False),
    ],
)
def test_gates(engine, stub_module, monkeypatch, package, version, allowed):
    versions = {
        "transformers": "5.16.1",
        "torch": "2.9.0.post1",
        "torch-musa": "2.9.0.post1",
    }
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    before, after = object(), object()
    target = stub_module("rope_gate", forward=before)
    factory = Mock(return_value=after)
    engine.register(
        [replace(patch.PATCHES[0], target="rope_gate:forward", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.forward is after
        engine.uninstall()
        assert target.forward is before
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.forward is before
        factory.assert_not_called()
