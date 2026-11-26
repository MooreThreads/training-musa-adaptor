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

# Gate families of the double-fallback round: the wide-window ids dropped
# their torch_musa clause in the 2026-11-12 gate-minimalism round, the rest
# keep the direct vendor pin.  The model_initialization members are pinned
# inside test_declared_pins_match_audited_deployment; the model_shapes
# members are listed here so the same test can pin them, too.
_WIDE_GATES = ("transformers >=5.16.1,<5.20",)
_PINNED_GATES = ("transformers >=5.16.1,<5.20", "torch_musa >=2.7.1,<2.7.2")
_SHAPES_WIDE = {
    "transformers.gemma4.ple.scalar-opmath",
    "transformers.bark.flash.cache-head-layout",
    "transformers.qwen4-exp.eager.masked-rows",
}
_SHAPES_PINNED = {
    "transformers.zaya.qk-norm.contiguous-operand",
    "transformers.qwen4-exp.qsa.cpu-scatter-indices",
    "transformers.patchtst.batchnorm.contiguous-input",
    "transformers.deepseek-v3.router.valid-topk-indices",
    "transformers.kimi-k25.position.weighted-bags",
    "transformers.eomt.sdpa.fp32-additive-mask",
}


def test_declared_pins_match_audited_deployment():
    # The audited wide-window ids dropped their torch_musa clause in the
    # 2026-11-12 gate-minimalism round (pure-Python fixes with no vendor-stack
    # contract); only the three narrow-window ids keep the direct musa pin.
    musa_pinned = {
        "transformers.gemma3n.initialize.half-constant-buffers",
        "transformers.reformer.initialize.half-constant-buffers",
        "transformers.oneformer.loss.contiguous-cross-entropy",
    }
    for item in model_initialization.PATCHES + moe_counts.PATCHES:
        expected = _PINNED_GATES if item.id in musa_pinned else _WIDE_GATES
        assert item.version_gates == expected
    # The model_shapes members of the same double-fallback round split across
    # the same two audited families.
    shapes = _SHAPES_WIDE | _SHAPES_PINNED
    selected_shapes = [item for item in model_shapes.PATCHES if item.id in shapes]
    assert len(selected_shapes) == 9
    for item in selected_shapes:
        expected = _WIDE_GATES if item.id in _SHAPES_WIDE else _PINNED_GATES
        assert item.version_gates == expected
    selected = [item for item in zero_init.PATCHES if item.id in NEW_ZERO_IDS]
    assert len(selected) == 8
    for item in selected:
        assert item.version_gates == (
            "transformers >=5.16.1,<5.20",
            "deepspeed >=0.19.3,<0.20",
        )


@pytest.mark.parametrize(
    "package,value",
    [("transformers", "5.16.0"), ("deepspeed", "0.19.2")],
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
    engine, stub_module, monkeypatch, tmp_path
):
    from tests.conftest import write_patch_config

    versions = {"transformers": "5.16.1", "torch-musa": "2.7.1"}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    monkeypatch.setenv(
        "TRAINING_MUSA_ADAPTOR_CONFIG",
        write_patch_config(
            tmp_path, only=["transformers.moe.grouped-experts.registry-binding"]
        ),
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
def test_double_fallback_applies_at_supported_versions(
    engine, stub_module, monkeypatch, patch_id
):
    # Family membership and gate declarations are pinned per id by
    # test_declared_pins_match_audited_deployment; this test proves each id
    # still resolves, registers and applies through the real engine.
    versions = {"transformers": "5.16.1", "torch-musa": "2.7.1"}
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
    assert record["status"] == "applied"
    factory.assert_called_once_with(original)
    assert target.value is replacement


@pytest.mark.parametrize(
    "patch_id,wide_window",
    [
        # One representative per audited family: every id's declaration is
        # pinned per id (test_declared_pins_match_audited_deployment) and its
        # apply path proven above, so the version matrix runs once per family
        # instead of once per patch.
        ("transformers.bark.flash.cache-head-layout", True),
        ("transformers.gemma3n.initialize.half-constant-buffers", False),
    ],
)
@pytest.mark.parametrize(
    "transformers_version,musa_version,allowed_pinned,allowed_wide",
    [
        ("5.16.0", "2.7.1", False, False),
        ("5.16.1rc1", "2.7.1", False, False),
        ("5.16.1", "2.7.1", True, True),
        ("5.16.1+vendor", "2.7.1+vendor", True, True),
        ("5.17.0", "2.7.1", True, True),
        ("5.19.0", "2.7.1", True, True),
        ("5.20.0", "2.7.1", False, False),
        ("5.16.1", "2.7.0", False, True),
        ("5.16.1", "2.7.2", False, True),
        ("5.16.1", "2.8.0", False, True),
        ("5.16.1", "2.9.0.post1", False, True),
        ("5.16.1", "2.9.1", False, True),
        ("5.16.1", "2.10.0", False, True),
    ],
)
def test_double_fallback_gate_boundaries(
    engine,
    stub_module,
    monkeypatch,
    patch_id,
    wide_window,
    transformers_version,
    musa_version,
    allowed_pinned,
    allowed_wide,
):
    # The wide-window representative dropped its torch_musa clause in the
    # 2026-11-12 gate-minimalism round, so every musa version is accepted and
    # only the transformers window decides; the pinned representative keeps
    # its direct ">=2.7.1,<2.7.2" vendor contract.
    allowed = allowed_wide if wide_window else allowed_pinned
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
