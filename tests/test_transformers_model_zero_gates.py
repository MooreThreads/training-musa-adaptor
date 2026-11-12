"""Declared scope and dependency rejection for the model/ZeRO follow-up."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches.transformers import (
    model_initialization,
    model_shapes,
    moe_counts,
    zero_init,
)

NEW_ZERO_IDS = {
    "transformers.zero3.from-config.reuse-outer-init",
    "transformers.zero3.from-config.partitioner-boundary",
    "transformers.funnel.zero3.initialize-child-parameters",
    "transformers.t5gemma.zero3.initialize-child-parameters",
    "transformers.sew.zero3.initialize-nested-gather",
    "transformers.sew_d.zero3.initialize-nested-gather",
    "transformers.hubert.zero3.initialize-nested-gather",
    "transformers.patchtst.zero3.initialize-nested-gather",
}


def test_declared_pins_match_audited_deployment():
    extended = {
        "transformers.bamba.initialize.log-arange-promotion",
        "transformers.falcon_h1.initialize.log-arange-promotion",
        "transformers.jamba.initialize.log-arange-promotion",
        "transformers.nemotron_h.initialize.log-arange-promotion",
        "transformers.zamba2.initialize.log-arange-promotion",
        "transformers.jamba.construct.log-arange-promotion",
        "transformers.glpn.silog.integer-target",
        "transformers.ibert.quant.fixed-point-double-round",
        "transformers.ibert.quant.residual-gradient-slot",
        "transformers.oneformer.loss.double-exp",
        "transformers.moe.grouped-experts.deterministic-counts",
        "transformers.moe.grouped-experts.registry-binding",
    }
    for item in model_initialization.PATCHES + moe_counts.PATCHES:
        assert item.version_gates == (
            "transformers >=5.16.1,<5.20",
            (
                "torch_musa >=2.7.1,<2.9.1,!=2.8.*"
                if item.id in extended
                else "torch_musa >=2.7.1,<2.7.2"
            ),
        )
    selected = [item for item in zero_init.PATCHES if item.id in NEW_ZERO_IDS]
    assert len(selected) == 8
    for item in selected:
        assert item.version_gates == (
            "transformers >=5.16.1,<5.20",
            "deepspeed >=0.19.3,<0.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        )


@pytest.mark.parametrize(
    "package,value",
    [("transformers", "5.16.0"), ("torch-musa", "2.9.1"), ("deepspeed", "0.19.2")],
)
def test_new_zero_gate_rejects_without_factory_or_mutation(
    engine, stub_module, monkeypatch, package, value
):
    versions = {"transformers": "5.16.1", "torch-musa": "2.7.1", "deepspeed": "0.19.7"}
    versions[package] = value
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    original = object()
    target = stub_module("model_zero_gate_target", value=original)
    factory = Mock()
    item = next(
        p
        for p in zero_init.PATCHES
        if p.id == "transformers.zero3.from-config.reuse-outer-init"
    )
    engine.register(
        [replace(item, target="model_zero_gate_target:value", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "skipped" and "does not match" in record["detail"]
    factory.assert_not_called()
    assert target.value is original


def test_moe_registry_dependency_is_explicit_and_not_implicitly_enabled(
    engine, stub_module, monkeypatch
):
    versions = {"transformers": "5.16.1", "torch-musa": "2.7.1"}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    monkeypatch.setenv(
        "TRAINING_MUSA_ADAPTOR_ONLY",
        "transformers.moe.grouped-experts.registry-binding",
    )
    first, second = object(), object()
    target = stub_module("moe_dependency_target", first=first, second=second)
    factories = [Mock(), Mock()]
    engine.register(
        [
            replace(item, target=f"moe_dependency_target:{attr}", replace=factory)
            for item, attr, factory in zip(
                moe_counts.PATCHES, ("first", "second"), factories, strict=True
            )
        ]
    )
    engine.install()
    states = {r["id"]: r for r in engine.report()["patches"]}
    assert states[moe_counts.PATCHES[0].id]["status"] == "skipped"
    assert states[moe_counts.PATCHES[1].id]["status"] == "skipped"
    assert "requires" in states[moe_counts.PATCHES[1].id]["detail"]
    assert target.first is first and target.second is second
    for factory in factories:
        factory.assert_not_called()


@pytest.mark.parametrize(
    "patch_id",
    [
        "transformers.gemma4.ple.scalar-opmath",
        # 5.18.0 builds the Moshi mask itself; its own boundary test lives in
        # tests/test_moshi_mask.py.
        "transformers.bark.flash.cache-head-layout",
        "transformers.gemma3n.initialize.half-constant-buffers",
        "transformers.reformer.initialize.half-constant-buffers",
        "transformers.ibert.quant.fixed-point-double-round",
        "transformers.ibert.quant.residual-gradient-slot",
        "transformers.zaya.qk-norm.contiguous-operand",
        "transformers.qwen4-exp.qsa.cpu-scatter-indices",
        "transformers.qwen4-exp.eager.masked-rows",
        "transformers.patchtst.batchnorm.contiguous-input",
        "transformers.deepseek-v3.router.valid-topk-indices",
        "transformers.kimi-k25.position.weighted-bags",
        "transformers.eomt.sdpa.fp32-additive-mask",
        "transformers.oneformer.loss.double-exp",
        "transformers.oneformer.loss.contiguous-cross-entropy",
    ],
)
@pytest.mark.parametrize(
    "transformers_version,musa_version,allowed_exact,allowed_range,allowed_reviewed",
    [
        ("5.16.0", "2.7.1", False, False, False),
        ("5.16.1rc1", "2.7.1", False, False, False),
        ("5.16.1", "2.7.1", True, True, True),
        ("5.16.1+vendor", "2.7.1+vendor", True, True, True),
        ("5.17.0", "2.7.1", True, True, True),
        ("5.19.0", "2.7.1", True, True, True),
        ("5.20.0", "2.7.1", False, False, False),
        ("5.16.1", "2.7.0", False, False, False),
        ("5.16.1", "2.7.2", False, True, True),
        ("5.16.1", "2.8.0", False, True, False),
        ("5.16.1", "2.9.0.post1", False, True, True),
        ("5.16.1", "2.9.1", False, True, False),
        ("5.16.1", "2.10.0", False, False, False),
    ],
)
def test_double_fallback_gate_boundaries(
    engine,
    stub_module,
    monkeypatch,
    patch_id,
    transformers_version,
    musa_version,
    allowed_exact,
    allowed_range,
    allowed_reviewed,
):
    allowed = (
        allowed_range
        if patch_id
        in {
            "transformers.gemma4.ple.scalar-opmath",
            "transformers.moshi.eager.missing-causal-mask",
        }
        else allowed_exact
    )
    if patch_id in {
        "transformers.bark.flash.cache-head-layout",
        "transformers.ibert.quant.fixed-point-double-round",
        "transformers.ibert.quant.residual-gradient-slot",
        "transformers.qwen4-exp.eager.masked-rows",
        "transformers.oneformer.loss.double-exp",
    }:
        allowed = allowed_reviewed
    versions = {"transformers": transformers_version, "torch-musa": musa_version}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    original, replacement = object(), object()
    target = stub_module("double_fallback_target", value=original)
    factory = Mock(return_value=replacement)
    item = next(
        p
        for p in model_initialization.PATCHES + model_shapes.PATCHES
        if p.id == patch_id
    )
    engine.register(
        [replace(item, target="double_fallback_target:value", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied"
        factory.assert_called_once_with(original)
        assert target.value is replacement
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        factory.assert_not_called()
        assert target.value is original
