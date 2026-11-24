"""Mamba's state companion is explicit, with bounded constructor ownership."""

from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches.transformers import zero_init_shapes as patch


@pytest.fixture(params=["mamba", "falcon-mamba"])
def specs(request):
    return tuple(
        p
        for p in patch.PATCHES
        if p.id.startswith(f"transformers.{request.param}.zero3.")
    )


def register_pair(engine, stub_module, specs):
    target = stub_module("mamba_targets", state=object(), parent=object())
    originals = [target.state, target.parent]
    replacements = [object(), object()]
    factories = [Mock(return_value=value) for value in replacements]
    engine.register(
        [
            replace(spec, target=f"mamba_targets:{name}", replace=factory)
            for spec, name, factory in zip(
                specs, ("state", "parent"), factories, strict=True
            )
        ]
    )
    return target, originals, replacements, factories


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
    ],
)
def test_pair_gates(engine, stub_module, monkeypatch, package, version, allowed, specs):
    versions = {"transformers": "5.16.1", "deepspeed": "0.19.7", "torch-musa": "2.7.1"}
    versions[package] = version
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    target, originals, replacements, factories = register_pair(
        engine, stub_module, specs
    )
    engine.install()
    for record, current, old, new, factory in zip(
        engine.report()["patches"],
        [target.state, target.parent],
        originals,
        replacements,
        factories,
        strict=True,
    ):
        if allowed:
            assert record["status"] == "applied" and current is new
            factory.assert_called_once_with(old)
        else:
            assert (
                record["status"] == "skipped" and "does not match" in record["detail"]
            )
            assert current is old
            factory.assert_not_called()


def test_parent_only_does_not_enable_companion(
    engine, stub_module, monkeypatch, specs, tmp_path
):
    from tests.conftest import write_patch_config

    versions = {"transformers": "5.16.1", "deepspeed": "0.19.7", "torch-musa": "2.7.1"}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    assert specs[1].requires == (specs[0].id,)
    monkeypatch.setenv(
        "TRAINING_MUSA_ADAPTOR_CONFIG", write_patch_config(tmp_path, only=[specs[1].id])
    )
    target, originals, _, factories = register_pair(engine, stub_module, specs)
    engine.install()
    assert target.state is originals[0] and target.parent is originals[1]
    for factory in factories:
        factory.assert_not_called()
    records = {r["id"]: r for r in engine.report()["patches"]}
    assert records[specs[1].id]["status"] == "skipped"
    assert "requires applied companion" in records[specs[1].id]["detail"]


def test_state_constructor_has_no_out_projection_and_cleans_up(
    stub_module, monkeypatch
):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    parameters = [SimpleNamespace(ds_id=i) for i in range(4)]
    parameters[0]._ds_z3_gathered_param_context_depth = 1
    mixer = SimpleNamespace(
        A_log=parameters[0],
        D=parameters[1],
        dt_proj=SimpleNamespace(weight=parameters[2], bias=parameters[3]),
    )
    events = []

    @contextmanager
    def gather(params, modifier_rank):
        assert params == parameters[1:] and modifier_rank == 0
        events.append("gather")
        try:
            yield
        finally:
            events.append("partition")

    stub_module("deepspeed", zero=SimpleNamespace(GatheredParameters=gather))
    error = ValueError("original state error")

    def original(self):
        assert self is mixer and not hasattr(self, "out_proj")
        raise error

    wrapped = patch.replace_mamba_state_initializer(original)
    with pytest.raises(ValueError) as caught:
        wrapped(mixer)
    assert caught.value is error and events == ["gather", "partition"]
    assert parameters[0]._ds_z3_gathered_param_context_depth == 1
    for p in parameters:
        del p.ds_id
    events.clear()
    with pytest.raises(ValueError) as caught:
        wrapped(mixer)
    assert caught.value is error and not events
