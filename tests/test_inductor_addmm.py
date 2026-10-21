"""Bound the addmm rewrite repair and preserve compiler registry ownership."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.torch import inductor as patch


def make_match(device="musa", dtype=torch.float16, target=torch.float32, via_view=True):
    graph = torch.fx.Graph()
    inp = graph.placeholder("inp")
    x = graph.placeholder("x")
    w = graph.placeholder("w")
    output = graph.call_function(torch.ops.aten.addmm.default, (inp, x, w))
    output.meta["val"] = SimpleNamespace(
        device=SimpleNamespace(type=device), dtype=dtype
    )
    source = (
        graph.call_function(torch.ops.aten.view.default, (output, (2, 3)))
        if via_view
        else output
    )
    result = graph.call_function(
        torch.ops.prims.convert_element_type.default, (source, target)
    )
    graph.output(result)
    return SimpleNamespace(output_node=lambda: output)


@pytest.mark.parametrize(
    "device,dtype,target,allowed",
    [
        ("musa", torch.float16, torch.float32, False),
        ("musa", torch.bfloat16, torch.float32, False),
        ("cpu", torch.float16, torch.float32, True),
        ("musa", torch.float32, torch.float32, True),
        ("musa", torch.float16, torch.float16, True),
        ("musa", torch.float16, torch.float64, True),
    ],
)
def test_predicate_is_bounded(device, dtype, target, allowed):
    original = Mock(return_value=True)
    match = make_match(device, dtype, target)
    assert patch._protect_addmm_rounding(original)(match) is allowed
    original.assert_called_once_with(match)


def test_native_rejection_and_error_are_preserved():
    match = make_match()
    assert patch._protect_addmm_rounding(lambda m: False)(match) is False
    error = RuntimeError("native predicate")
    with pytest.raises(RuntimeError) as caught:
        patch._protect_addmm_rounding(Mock(side_effect=error))(match)
    assert caught.value is error
    match.output_node().meta.clear()
    assert patch._protect_addmm_rounding(lambda m: True)(match) is True


@pytest.fixture
def registration(stub_module, monkeypatch):
    class Entry:
        def __init__(self, pattern, extra_check, handler):
            self.pattern, self.extra_check, self.handler = pattern, extra_check, handler

    class Details:
        def __init__(self, gm, example_inputs, fx_kwargs, inputs_to_check):
            self.native = (gm, example_inputs, fx_kwargs, inputs_to_check)

    module = stub_module("torch._inductor.fx_passes.post_grad", __file__="<string>")
    exec(
        "def should_prefer_unfused_addmm(match): return True\ndef unfuse_bias_add_to_pointwise(match, mat1, mat2, *, inp): pass",
        vars(module),
    )
    stub_module("torch._inductor.pattern_matcher", GraphPatternEntry=Entry)
    stub_module("torch._inductor.codecache", FxGraphHashDetails=Details)
    monkeypatch.setattr(torch, "musa", SimpleNamespace(), raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(patch.compat, "module_source_contains", lambda *a: True)
    assert patch._owned is None
    yield module, Entry, Details
    patch._uninstall_addmm_rounding()


def test_registration_cache_namespace_and_undo(registration):
    module, Entry, Details = registration
    before, before_cache = Entry.__init__, Details.__init__
    assert patch._install_addmm_rounding() is True
    assert patch._install_addmm_rounding() is False
    check = module.should_prefer_unfused_addmm
    entry = Entry(None, check, module.unfuse_bias_add_to_pointwise)
    assert entry.extra_check is not check and entry.extra_check(make_match()) is False
    other = Entry(None, check, lambda: None)
    assert other.extra_check is check
    detail = Details(1, 2, 3, 4)
    assert detail.native == (1, 2, 3, 4)
    assert detail._tma_addmm_rounding_policy == "half-upcast-v1"
    patch._uninstall_addmm_rounding()
    assert entry.extra_check is check
    assert Entry.__init__ is before and Details.__init__ is before_cache


def test_later_foreign_owners_are_not_restored(registration):
    module, Entry, Details = registration
    patch._install_addmm_rounding()
    entry = Entry(
        None, module.should_prefer_unfused_addmm, module.unfuse_bias_add_to_pointwise
    )
    foreign = Mock()
    entry.extra_check = foreign
    Entry.__init__ = foreign
    Details.__init__ = foreign
    patch._uninstall_addmm_rounding()
    assert entry.extra_check is foreign
    assert Entry.__init__ is foreign and Details.__init__ is foreign


@pytest.mark.parametrize("source", [False, None])
def test_source_probe_declines(registration, monkeypatch, source):
    module, Entry, Details = registration
    before, before_cache = Entry.__init__, Details.__init__
    monkeypatch.setattr(patch.compat, "module_source_contains", lambda *a: source)
    assert patch._install_addmm_rounding() is False
    assert Entry.__init__ is before and Details.__init__ is before_cache


@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("torch", "2.8.0", False),
        ("torch", "2.9.0.post1", True),
        ("torch", "2.9.1", False),
        ("torch-musa", "2.8.0", False),
        ("torch-musa", "2.9.0.post1", True),
        ("torch-musa", "2.9.1", False),
    ],
)
def test_version_gate(engine, tmp_path, monkeypatch, package, version, allowed):
    import importlib
    import sys

    versions = {"torch": "2.9.0.post1", "torch-musa": "2.9.0.post1"}
    versions[package] = version
    monkeypatch.setattr(patch.compat, "distribution_version", versions.get)
    (tmp_path / "addmm_gate.py").write_text("executed = True\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    run = Mock(return_value=True)
    engine.register(
        [replace(patch.PATCHES[0], trigger="addmm_gate", run=run, undo=Mock())]
    )
    engine.install()
    try:
        importlib.import_module("addmm_gate")
    finally:
        sys.modules.pop("addmm_gate", None)
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied"
        run.assert_called_once_with()
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        run.assert_not_called()


def test_non_musa_backend_declines(registration, monkeypatch):
    module, Entry, Details = registration
    before, before_cache = Entry.__init__, Details.__init__
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    assert patch._install_addmm_rounding() is False
    assert Entry.__init__ is before and Details.__init__ is before_cache


def test_partial_install_failure_rolls_back_constructor(registration, stub_module):
    module, Entry, _ = registration
    before = Entry.__init__

    class RejectWrites(type):
        def __setattr__(cls, name, value):
            if name == "__init__":
                raise RuntimeError("cache constructor protected")
            super().__setattr__(name, value)

    class ProtectedCache(metaclass=RejectWrites):
        def __init__(self, gm, example_inputs, fx_kwargs, inputs_to_check):
            pass

    stub_module("torch._inductor.codecache", FxGraphHashDetails=ProtectedCache)
    with pytest.raises(RuntimeError, match="cache constructor protected"):
        patch._install_addmm_rounding()
    assert Entry.__init__ is before and patch._owned is None


def test_keyword_cast_and_unrelated_pointwise_paths():
    match = make_match(via_view=False)
    node = match.output_node()
    conversion = next(iter(node.users))
    conversion.target = torch.ops.aten._to_copy.default
    conversion.args = (node,)
    conversion.kwargs = {"dtype": torch.float32}
    check = patch._protect_addmm_rounding(lambda m: True)
    assert check(match) is False
    conversion.kwargs = {}
    assert check(match) is True
    conversion.target = torch.ops.aten.sin.default
    assert check(match) is True
