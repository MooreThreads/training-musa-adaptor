"""Validate the exact decode source repair and template ownership lifecycle."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import jinja2
import pytest
import torch

from training_musa_adaptor.patches.torch import flex_attention as patch

SOURCE = "\n".join(
    (
        "acc = tl.zeros([BLOCK_M, V_HEAD_DIM_ROUNDED], dtype=tl.float32)",
        "offs_vd = tl.arange(0, V_HEAD_DIM_ROUNDED)",
        "mask = (idx_m < Q_LEN) & (idx_d < V_HEAD_DIM)",
        "acc = acc.reshape(G, BLOCK_M_PER_HQ, V_HEAD_DIM)",
    )
)


def test_only_reshape_changes_and_unknown_source_declines():
    fixed = patch.corrected_source(SOURCE)
    assert fixed.replace(patch._FIXED, patch._BROKEN) == SOURCE
    assert patch.corrected_source(fixed) is None
    assert patch.corrected_source(SOURCE + "\n" + patch._BROKEN) is None
    assert (
        patch.corrected_source(SOURCE.replace("idx_d < V_HEAD_DIM", "idx_d < 16"))
        is None
    )


@pytest.fixture
def native_template(stub_module, monkeypatch):
    env = jinja2.Environment()

    class Template:
        all_templates = {}
        _template_from_string = staticmethod(env.from_string)

    owner = Template()
    owner.template = env.from_string(SOURCE)
    owner._cache_codegen_enabled_for_template = False
    Template.all_templates["flex_decoding"] = owner
    common = SimpleNamespace(
        load_template=lambda name: SOURCE if name == "flex_decode" else ""
    )
    stub_module(
        "torch._inductor.kernel.flex",
        common=common,
        flex_decoding=SimpleNamespace(flex_decoding_template=owner),
    )
    stub_module("torch._inductor.select_algorithm", TritonTemplate=Template)
    stub_module("torch._inductor.codegen.common", jinja2_env=lambda: env)
    monkeypatch.setattr(torch, "musa", object(), raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    return owner, Template, common


def test_factory_changes_no_owner_or_registry(native_template):
    owner, template, common = native_template
    original = owner.template
    result = patch.replace_decode_template(original)
    assert patch._FIXED in result.render()
    assert owner.template is original
    assert template.all_templates["flex_decoding"] is owner
    original.globals["third_party"] = object()
    assert patch.replace_decode_template(original) is None
    del original.globals["third_party"]
    foreign_filter = object()
    original.environment.filters["indent_except_first"] = foreign_filter
    assert patch.replace_decode_template(original) is not None
    assert original.environment.filters["indent_except_first"] is foreign_filter
    owner._cache_codegen_enabled_for_template = True
    assert patch.replace_decode_template(original) is None
    owner._cache_codegen_enabled_for_template = False
    owner.template = template._template_from_string("foreign")
    assert patch.replace_decode_template(owner.template) is None
    owner.template = jinja2.Environment().from_string(SOURCE)
    assert patch.replace_decode_template(owner.template) is None
    owner.template = original
    error = OSError("native template read failed")
    common.load_template = Mock(side_effect=error)
    with pytest.raises(OSError) as caught:
        patch.replace_decode_template(original)
    assert caught.value is error


@pytest.mark.parametrize("foreign_write", [False, True])
def test_nested_attribute_install_and_undo(
    engine, stub_module, monkeypatch, native_template, foreign_write
):
    from training_musa_adaptor._engine import compat

    owner, template, _ = native_template
    before = owner.template
    monkeypatch.setattr(compat, "distribution_version", lambda name: "2.9.0.post1")
    stub_module("flex_tail_owner", owner=owner)
    engine.register(
        [replace(patch.PATCHES[0], target="flex_tail_owner:owner.template")]
    )
    engine.install()
    assert engine.report()["patches"][0]["status"] == "applied"
    assert patch._FIXED in owner.template.render()
    assert template.all_templates["flex_decoding"] is owner
    after = object() if foreign_write else before
    if foreign_write:
        owner.template = after
    engine.uninstall()
    assert owner.template is after


@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("torch", "2.9.0rc1", False),
        ("torch", "2.9.0", True),
        ("torch", "2.8.0", False),
        ("torch", "2.9.0.post1", True),
        ("torch", "2.9.1", False),
        ("torch-musa", "2.9.0rc1", False),
        ("torch-musa", "2.9.0", True),
        ("torch-musa", "2.8.0", False),
        ("torch-musa", "2.9.0.post1", True),
        ("torch-musa", "2.9.1", False),
    ],
)
def test_gate(engine, stub_module, monkeypatch, package, version, allowed):
    from training_musa_adaptor._engine import compat

    versions = {"torch": "2.9.0.post1", "torch-musa": "2.9.0.post1"}
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    before, after = object(), object()
    target = stub_module("flex_tail_gate", template=before)
    factory = Mock(return_value=after)
    engine.register(
        [replace(patch.PATCHES[0], target="flex_tail_gate:template", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.template is after
        factory.assert_called_once_with(before)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.template is before
        factory.assert_not_called()
