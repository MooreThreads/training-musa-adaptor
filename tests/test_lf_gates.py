"""LF release bounds, real factory decisions and companion ownership through Engine."""

import importlib
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor._engine import compat
from training_musa_adaptor.patches.llamafactory import (
    checkpoint_rng,
    cp,
    distribution,
    fp8,
    params,
    preference,
)


@pytest.fixture
def board(monkeypatch, stub_module):
    versions = {
        "llamafactory": "0.9.5",
        "torch-musa": "2.13.0+vendor",
        "transformers": "5.16.1",
        "trl": "0.29.1",
        "accelerate": "1.11.0",
    }
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    musa = SimpleNamespace(
        is_available=lambda: True, get_rng_state_all=Mock(), set_rng_state_all=Mock()
    )
    monkeypatch.setattr(torch, "musa", musa, raising=False)
    monkeypatch.setattr(
        torch.distributed, "is_mccl_available", lambda: True, raising=False
    )
    stub_module(
        "llamafactory.v1.accelerator.helper",
        get_current_accelerator=lambda: SimpleNamespace(type="musa"),
    )
    return versions


@pytest.mark.parametrize(
    "spec,package,version,expected",
    [
        (checkpoint_rng.PATCHES[0], "torch-musa", "2.12.0", "does not match"),
        (checkpoint_rng.PATCHES[0], "torch-musa", "2.13.0", "applied"),
        (checkpoint_rng.PATCHES[0], "torch-musa", "2.14.0", "does not match"),
        (cp.PATCHES[0], "llamafactory", "0.9.4", "does not match"),
        (cp.PATCHES[0], "llamafactory", "0.9.5+local", "applied"),
        (cp.PATCHES[0], "llamafactory", "0.9.6", "does not match"),
        (cp.PATCHES[1], "llamafactory", "0.9.4", "does not match"),
        (cp.PATCHES[1], "llamafactory", "0.9.5", "applied"),
        (cp.PATCHES[1], "llamafactory", "0.9.6", "does not match"),
        (distribution.PATCHES[0], "torch-musa", "2.12.0", "does not match"),
        (distribution.PATCHES[0], "torch-musa", "2.13.0+local", "applied"),
        (distribution.PATCHES[0], "torch-musa", "2.14.0", "does not match"),
        (distribution.PATCHES[2], "torch-musa", "2.12.0", "does not match"),
        (distribution.PATCHES[2], "torch-musa", "2.13.0+local", "applied"),
        (distribution.PATCHES[2], "torch-musa", "2.14.0", "does not match"),
        (distribution.PATCHES[1], "torch-musa", "2.13.0rc1", "does not match"),
        (distribution.PATCHES[1], "torch-musa", "2.13.0.post1+musa5.3.0", "applied"),
        (distribution.PATCHES[1], "torch-musa", "2.14.0", "does not match"),
        (fp8.PATCHES[0], "torch-musa", "2.12.0", "does not match"),
        (fp8.PATCHES[0], "torch-musa", "2.14.0", "does not match"),
        (cp.PATCHES[0], "torch-musa", "2.12.0", "does not match"),
        (cp.PATCHES[1], "torch-musa", "2.14.0", "does not match"),
        (params.PATCHES[0], "transformers", "5.15.1", "patch declined to run"),
        (params.PATCHES[0], "transformers", "5.16.0", "patch declined to run"),
        (params.PATCHES[0], "transformers", "5.16.1", "applied"),
        (params.PATCHES[0], "transformers", "5.17.0", "applied"),
        (params.PATCHES[0], "transformers", "5.18.0", "applied"),
        (params.PATCHES[0], "transformers", "5.19.0+vendor", "applied"),
        (params.PATCHES[0], "transformers", "5.19.1", "patch declined to run"),
        (params.PATCHES[0], "transformers", "5.20.0", "does not match"),
        (params.PATCHES[0], "transformers", "5.16.1+local", "applied"),
        (params.PATCHES[1], "transformers", "5.5.0", "does not match"),
        (params.PATCHES[1], "transformers", "5.6.0+local", "patch declined to run"),
        (params.PATCHES[1], "transformers", "5.16.1+local", "applied"),
        (params.PATCHES[1], "transformers", "5.19.0", "applied"),
        (params.PATCHES[1], "transformers", "5.16.1.post1", "patch declined to run"),
        (params.PATCHES[1], "transformers", "5.20.0", "does not match"),
        (fp8.PATCHES[0], "accelerate", "1.10.0", "does not match"),
        (fp8.PATCHES[0], "accelerate", "1.11.0+local", "applied"),
        (fp8.PATCHES[0], "accelerate", "1.11.1", "patch declined to run"),
        (fp8.PATCHES[0], "accelerate", "1.12.0", "does not match"),
        (fp8.PATCHES[3], "transformers", "5.5.0", "does not match"),
        (fp8.PATCHES[3], "transformers", "5.6.0+local", "patch declined to run"),
        (fp8.PATCHES[3], "transformers", "5.20.0", "does not match"),
        (fp8.PATCHES[2], "accelerate", "1.10.0", "does not match"),
        (fp8.PATCHES[2], "accelerate", "1.11.0", "applied"),
        (fp8.PATCHES[2], "accelerate", "1.12.0", "does not match"),
        (fp8.PATCHES[2], "transformers", "5.6.0", "patch declined to run"),
        (fp8.PATCHES[2], "transformers", "5.19.0", "applied"),
        (fp8.PATCHES[2], "transformers", "5.12.0", "patch declined to run"),
        (fp8.PATCHES[2], "transformers", "5.20.0", "does not match"),
        (preference.PATCHES[1], "transformers", "5.16.0", "does not match"),
        (preference.PATCHES[1], "transformers", "5.19.0", "applied"),
        (preference.PATCHES[1], "transformers", "5.20.0", "does not match"),
        (preference.PATCHES[1], "trl", "0.29.0", "does not match"),
        (preference.PATCHES[1], "trl", "0.29.1", "applied"),
        (preference.PATCHES[1], "trl", "0.29.1+local", "applied"),
        (preference.PATCHES[1], "trl", "0.29.1.post1", "patch declined to run"),
        (preference.PATCHES[1], "trl", "0.29.2", "patch declined to run"),
        (preference.PATCHES[1], "trl", "0.30.0", "does not match"),
    ],
    ids=lambda arg: getattr(arg, "id", None),
)
def test_attr_gate(
    engine, stub_module, monkeypatch, board, spec, package, version, expected
):
    if spec is params.PATCHES[1]:
        stub_module(
            "transformers", TrainingArguments=SimpleNamespace(__dataclass_fields__={})
        )
    if spec in (distribution.PATCHES[0], distribution.PATCHES[2]):
        from torch.distributed import fsdp

        monkeypatch.setattr(compat, "module_source_contains", lambda *a: True)
        monkeypatch.setattr(
            fsdp,
            "FSDPModule",
            SimpleNamespace(set_force_sum_reduction_for_comms=Mock()),
            raising=False,
        )
    board[package] = version
    original = lambda: None
    target = stub_module("lf_gate_target", fn=original)
    factory = Mock(wraps=spec.replace)
    engine.register([replace(spec, target="lf_gate_target:fn", replace=factory)])
    engine.install()
    (row,) = engine.report()["patches"]
    if expected == "applied":
        assert row["status"] == "applied" and target.fn.__wrapped__ is original
    else:
        assert row["status"] == "skipped" and expected in row["detail"]
        assert target.fn is original
    assert factory.call_count == int(expected != "does not match")
    engine.uninstall()
    assert target.fn is original


@pytest.mark.parametrize("disable", [False, True])
def test_peft_check_follows_patch_lifecycle(
    engine, stub_module, board, monkeypatch, disable
):
    spec = params.PATCHES[0]
    board["peft"] = "0.21.0"
    if disable:
        monkeypatch.setenv("TRAINING_MUSA_ADAPTOR_DISABLE", spec.id)
    requirement = "peft>=0.18.0,<=0.20.0"

    original = Mock()
    target = stub_module("lf_gate_target", check_version=original)
    engine.register([replace(spec, target="lf_gate_target:check_version")])
    engine.install()

    def assert_upstream_check():
        original.reset_mock()
        original.side_effect = ImportError("upstream PEFT check")
        with pytest.raises(ImportError, match="upstream PEFT check"):
            target.check_version(requirement, mandatory=True)
        original.assert_called_once_with(requirement, mandatory=True)

    if disable:
        assert target.check_version is original
    else:
        target.check_version(requirement, mandatory=True)
        original.assert_called_once_with("peft==0.21.0", mandatory=True)
        monkeypatch.setattr(params, "musa_available", lambda: False)
    assert_upstream_check()

    engine.uninstall()
    assert target.check_version is original
    monkeypatch.setattr(params, "musa_available", lambda: True)
    assert_upstream_check()


@pytest.mark.parametrize(
    "specs,prerequisite,consumer",
    [(checkpoint_rng.PATCHES, 0, 1), (fp8.PATCHES, 2, 1)],
)
@pytest.mark.parametrize("disable", [False, True])
def test_requires_pair(
    engine, stub_module, board, monkeypatch, specs, prerequisite, consumer, disable
):
    first, second = specs[prerequisite], specs[consumer]
    if disable:
        monkeypatch.setenv("TRAINING_MUSA_ADAPTOR_DISABLE", first.id)
    original = lambda: None
    module = stub_module("lf_pair", first=original, second=original)
    factory = Mock(wraps=second.replace)
    engine.register(
        [
            replace(first, target="lf_pair:first"),
            replace(second, target="lf_pair:second", replace=factory),
        ]
    )
    engine.install()
    rows = {x["id"]: x for x in engine.report()["patches"]}
    if disable:
        assert rows[second.id]["status"] == "skipped"
        assert "requires applied companion" in rows[second.id]["detail"]
        assert module.first is module.second is original
        factory.assert_not_called()
    else:
        assert engine.is_applied(first.id) and engine.is_applied(second.id)
        assert module.first.__wrapped__ is module.second.__wrapped__ is original
        factory.assert_called_once_with(original)


@pytest.mark.parametrize(
    "trl,tf,active",
    [
        ("0.23.0", "5.6.0", None),
        ("0.24.0", "5.6.0", 0),
        ("0.24.0+vendor", "5.6.0+local", 0),
        ("0.29.1+vendor", "5.16.1+local", 1),
        ("0.24.0.post1", "5.6.0", None),
        ("0.24.0", "5.16.1", 0),
        ("0.25.0", "5.6.0", None),
        ("0.29.1", "5.6.0", None),
        ("0.29.1", "5.16.1", 1),
        ("0.29.1", "5.17.0", 1),
        ("0.29.1", "5.18.0", 1),
        ("0.29.1", "5.19.0+local", 1),
        ("0.29.1", "5.18.0rc1", None),
        ("0.29.1", "5.20.0", None),
        ("0.24.0", "5.17.0", None),
        ("0.30.0", "5.16.1", None),
    ],
)
def test_ppo_variants_do_not_stack(engine, stub_module, board, trl, tf, active):
    board.update(trl=trl, transformers=tf)
    original = lambda: None
    target = stub_module("lf_ppo_gate", run=original)
    variants = [
        replace(p, target="lf_ppo_gate:run")
        for p in preference.PATCHES
        if p.id.endswith("native-ppo")
    ]
    engine.register(variants)
    engine.install()
    assert [p.id for p in variants if engine.is_applied(p.id)] == (
        [] if active is None else [variants[active].id]
    )
    if active is None:
        assert target.run is original
    else:
        assert target.run.__wrapped__ is original


@pytest.mark.parametrize(
    "version,applied",
    [("0.29.0", False), ("0.29.1", True), ("0.29.1+vendor", True), ("0.30.0", False)],
)
def test_alias_hook_on_real_import(
    engine, board, monkeypatch, stub_module, fake_package, version, applied
):
    board["trl"] = version
    trigger = fake_package(
        "lf_alias_test", "import trl\nseen = hasattr(trl, 'PPOTrainer')"
    )
    trl = stub_module("trl")
    stub_module(
        "trl.experimental",
        ppo=SimpleNamespace(**{n: object() for n in preference._NATIVE_029_NAMES}),
    )
    monkeypatch.setattr(preference, "_NATIVE_029_EXPORTS", {})
    patch = replace(preference.PATCHES[0], trigger=trigger)
    engine.register([patch])
    engine.install()
    assert importlib.import_module(trigger).seen is applied
    assert engine.is_applied(patch.id) is applied
    if not applied:
        assert "does not match" in engine.report()["patches"][0]["detail"]
    engine.uninstall()
    assert not hasattr(trl, "PPOTrainer")


@pytest.mark.parametrize("version", ["5.17.0", "5.18.0", "5.19.0"])
def test_unreviewed_trl_pair_declines_all_trainer_bridges(board, version):
    board.update(transformers=version, trl="0.24.0")
    for patch in (*params.PATCHES, *fp8.PATCHES, *preference.PATCHES[1:]):
        assert patch.replace(Mock()) is None


def test_attr_factories_never_probe_partial_backend(board, monkeypatch):
    musa = SimpleNamespace(
        is_available=Mock(side_effect=RuntimeError("partial backend"))
    )
    monkeypatch.setattr(torch, "musa", musa)
    for patch in (
        *params.PATCHES,
        *fp8.PATCHES,
        preference.PATCHES[1],
        preference.PATCHES[3],
    ):
        assert patch.replace(Mock()) is not None
    musa.is_available.assert_not_called()
    monkeypatch.setattr(torch, "musa", SimpleNamespace())
    original = Mock()
    wrapped = params.replace_parse_train_args(original)
    assert wrapped(["--warmup_ratio=.2"]) is original.return_value
    original.assert_called_once_with(["--warmup_ratio=.2"])
