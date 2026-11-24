"""Mutable SDP probes must guard their values, including state changes."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from training_musa_adaptor._engine import compat
from training_musa_adaptor.patches.torch import dynamo


def test_sdp_tables_preserve_owners_and_reject_other_backends(monkeypatch):
    monkeypatch.setattr(torch, "musa", SimpleNamespace(), raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    probe = torch.backends.cuda.math_sdp_enabled
    existing = {probe: object(), object(): object()}
    copied = dynamo.replace_sdp_probe_table(existing)
    assert copied is not existing and len(copied) == len(existing) + 3
    assert all(copied[key] is value for key, value in existing.items())
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    assert dynamo.replace_sdp_probe_table(existing) is None


def test_native_reduction_rules_preserve_existing_entries_and_clear_caches(monkeypatch):
    from torch._dynamo import trace_rules

    monkeypatch.setattr(torch, "musa", SimpleNamespace(), raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    original = trace_rules.get_torch_obj_rule_map
    original.cache_clear()
    table = original()
    native = torch._C._VariableFunctions.where
    owned = object()
    monkeypatch.setitem(table, native, owned)
    wrapped = dynamo.replace_native_operator_rules(original)
    assert wrapped()[native] is owned
    assert wrapped() is not table
    wrapped.cache_clear()
    assert original.cache_info().currsize == wrapped.cache_info().currsize == 0


@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("torch-musa", "2.7.1", False),
        ("torch-musa", "2.8.0", False),
        ("torch-musa", "2.9.0.post1", True),
        ("torch-musa", "2.9.1", True),
    ],
)
@pytest.mark.parametrize("disable_guard", [False, True])
def test_sdp_gates_and_guard_dependency(
    engine, stub_module, monkeypatch, version, allowed, disable_guard, package
):
    monkeypatch.setattr(torch, "musa", SimpleNamespace(), raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    versions = {"torch": "2.9.0.post1", "torch-musa": "2.9.0.post1"}
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    target = stub_module("sdp_tables", guards={}, folded={})
    before = target.folded
    specs = [
        replace(p, target=f"sdp_tables:{name}")
        for p, name in zip(
            [p for p in dynamo.PATCHES if p.id.startswith("torch.dynamo.sdp-probe.")],
            ("guards", "folded"),
            strict=True,
        )
    ]
    if disable_guard:
        monkeypatch.setenv("TRAINING_MUSA_ADAPTOR_DISABLE", specs[0].id)
    engine.register(specs)
    engine.install()
    records = {r["id"]: r for r in engine.report()["patches"]}
    if allowed and not disable_guard:
        assert records[specs[1].id]["status"] == "applied"
        assert torch.backends.cuda.math_sdp_enabled in target.folded
    else:
        assert records[specs[1].id]["status"] == "skipped"
        detail = records[specs[1].id]["detail"]
        assert (
            ("requires applied companion(s)" in detail)
            if allowed
            else ("version gate" in detail)
        )
        assert target.folded is before


@pytest.mark.parametrize("name", ["math", "flash", "mem_efficient", "cudnn"])
def test_sdp_state_switch_recompiles(monkeypatch, name):
    from torch._dynamo.variables import torch as rules

    monkeypatch.setattr(torch, "musa", SimpleNamespace(), raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    for table in ("constant_fold_functions_need_guards", "constant_fold_functions"):
        monkeypatch.setattr(
            rules, table, dynamo.replace_sdp_probe_table(getattr(rules, table))
        )
    frames = []
    probe = getattr(torch.backends.cuda, f"{name}_sdp_enabled")
    setter = getattr(torch.backends.cuda, f"enable_{name}_sdp")

    def backend(graph, inputs):
        frames.append(graph)
        return graph.forward

    def forward(value):
        return value + 1 if probe() else value - 1

    compiled = torch.compile(forward, backend=backend, fullgraph=True)
    old = probe()
    value = torch.ones(2)
    try:
        for flag in (True, False, True):
            setter(flag)
            torch.testing.assert_close(compiled(value), value + (1 if flag else -1))
        assert len(frames) == 2
    finally:
        setter(old)


@pytest.mark.musa
def test_registered_wrappers_with_real_inductor(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env, write_patch_config

    ids = (
        "torch.tls.owned-reference.cuda-trees",
        "torch.tls.owned-reference.musa-trees",
        "torch.dynamo.native-reduction-bindings",
        "torch.ops.mean.double-tensor-cpu",
        "torch.ops.softmax.double-cpu",
        "torch.ops.where.double-cpu",
        "torch.ops.ue8m0.to-fp32-conversion",
        "torch.dynamo.sdp-probe.guards",
        "torch.dynamo.sdp-probe.constant-fold",
    )
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("torch_compile_wrappers_smoke.py")),
        ],
        env=integration_env(
            {"TRAINING_MUSA_ADAPTOR_CONFIG": write_patch_config(tmp_path, only=ids)}
        ),
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode == 77:
        pytest.skip("no visible MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "INDUCTOR:" in result.stdout


def test_autocast_fold_preserves_native_owner_and_rejects_cuda(monkeypatch):
    monkeypatch.setattr(torch, "musa", SimpleNamespace(), raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    native = torch._C.is_autocast_enabled
    owner = object()
    original = {native: owner, object(): object()}
    copied = dynamo.replace_native_autocast_fold(original)
    assert copied is not original and copied == original
    assert dynamo.replace_native_autocast_fold({}) == {native: None}
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    assert dynamo.replace_native_autocast_fold({}) is None


def test_musa_autocast_cache_details_preserve_native_fields_and_errors(monkeypatch):
    monkeypatch.setattr(torch, "musa", SimpleNamespace(), raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    state = {"enabled": True, "dtype": torch.bfloat16}
    monkeypatch.setattr(
        torch._C, "is_autocast_enabled", lambda device: state["enabled"]
    )
    monkeypatch.setattr(torch._C, "get_autocast_dtype", lambda device: state["dtype"])
    sentinel = object()

    def original(self, gm, example_inputs, aot_config, fx_config):
        self.original = (gm, example_inputs, aot_config, fx_config)
        return sentinel

    wrapped = dynamo.replace_musa_autocast_cache_details(original)
    before = SimpleNamespace()
    assert wrapped(before, 1, 2, 3, 4) is sentinel
    assert before.original == (1, 2, 3, 4)
    state["dtype"] = torch.float16
    after = SimpleNamespace()
    wrapped(after, 1, 2, 3, 4)
    assert before.musa_autocast_state != after.musa_autocast_state
    state["enabled"] = False
    wrapped(after, 1, 2, 3, 4)
    assert after.musa_autocast_state[:2] == (False, None)
    failure = RuntimeError("native cache failure")

    def broken(self, gm, example_inputs, aot_config, fx_config):
        raise failure

    with pytest.raises(RuntimeError) as caught:
        dynamo.replace_musa_autocast_cache_details(broken)(
            SimpleNamespace(), 1, 2, 3, 4
        )
    assert caught.value is failure
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    assert dynamo.replace_musa_autocast_cache_details(original) is None


@pytest.mark.parametrize(
    "patch_id",
    [
        "torch.dynamo.autocast.native-probe",
        "torch.aot-autograd.musa-autocast-cache-key",
        "torch.dynamo.native-contiguous-binding",
        "torch.dynamo.native-type-binding",
        "torch.dynamo.type-mode-public-binding",
        "torch.dynamo.sdpa.native-override",
    ],
)
@pytest.mark.parametrize(
    "torch_version,musa_version,allowed",
    [
        ("2.9.0.post1", "2.8.0", False),
        ("2.9.0.post1", "2.9.0.post1", True),
        ("2.9.0.post1", "2.9.1", True),
    ],
)
def test_autocast_compiler_gate(
    engine, stub_module, monkeypatch, patch_id, torch_version, musa_version, allowed
):
    from unittest.mock import Mock

    versions = {"torch": torch_version, "torch-musa": musa_version}
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    before, after = object(), object()
    target = stub_module("autocast_compiler_gate", value=before)
    factory = Mock(return_value=after)
    spec = next(p for p in dynamo.PATCHES if p.id == patch_id)
    engine.register(
        [replace(spec, target="autocast_compiler_gate:value", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.value is after
        factory.assert_called_once_with(before)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.value is before
        factory.assert_not_called()


@pytest.mark.parametrize("name", ["contiguous", "type"])
def test_native_method_set_preserves_entries_and_both_caches(monkeypatch, name):
    import functools

    monkeypatch.setattr(torch, "musa", SimpleNamespace(), raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    entry = object()

    @functools.lru_cache(None)
    def original():
        return frozenset((entry,))

    factory = getattr(dynamo, f"replace_native_{name}_methods")
    wrapped = factory(original)
    assert wrapped() == frozenset((entry, getattr(torch._C.TensorBase, name)))
    assert original() == frozenset((entry,))
    assert wrapped() is wrapped()
    wrapped.cache_clear()
    assert original.cache_info().currsize == wrapped.cache_info().currsize == 0
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    assert factory(original) is None


def test_sdpa_override_set_preserves_members_and_both_caches(monkeypatch):
    import functools

    monkeypatch.setattr(torch, "musa", SimpleNamespace(), raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    entry = object()

    @functools.lru_cache(None)
    def original():
        return {entry}

    wrapped = dynamo.replace_native_sdpa_overrides(original)
    assert wrapped() == {entry, torch._C._nn.scaled_dot_product_attention}
    assert original() == {entry}
    assert wrapped() is wrapped()
    wrapped.cache_clear()
    assert original.cache_info().currsize == wrapped.cache_info().currsize == 0
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    assert dynamo.replace_native_sdpa_overrides(original) is None


@pytest.mark.parametrize("foreign_write", [False, True])
def test_native_type_binding_chain_and_ownership(
    engine, stub_module, monkeypatch, foreign_write
):
    import functools

    monkeypatch.setattr(torch, "musa", SimpleNamespace(), raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(compat, "distribution_version", lambda name: "2.9.0.post1")
    entry = object()

    @functools.lru_cache(None)
    def original():
        return frozenset((entry,))

    target = stub_module("native_methods_owner", methods=original)
    ids = ("torch.dynamo.native-contiguous-binding", "torch.dynamo.native-type-binding")
    engine.register(
        [
            replace(
                next(p for p in dynamo.PATCHES if p.id == name),
                target="native_methods_owner:methods",
            )
            for name in ids
        ]
    )
    engine.install()
    assert all(record["status"] == "applied" for record in engine.report()["patches"])
    assert target.methods() == frozenset(
        (entry, torch._C.TensorBase.type, torch._C.TensorBase.contiguous)
    )
    assert original() == frozenset((entry,))
    target.methods.cache_clear()
    assert original.cache_info().currsize == 0
    foreign = object()
    if foreign_write:
        target.methods = foreign
    engine.uninstall()
    assert target.methods is (foreign if foreign_write else original)


def test_type_mode_dispatch_current_public_binding(monkeypatch):
    from unittest.mock import Mock

    from torch._dynamo.source import GlobalSource
    from torch._dynamo.variables import builder

    monkeypatch.setattr(torch, "musa", SimpleNamespace(), raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    native = torch._C.TensorBase.type
    public = lambda *args, **kwargs: None
    monkeypatch.setattr(torch.Tensor, "type", public)
    calls = []
    marker = object()

    def original(tx, fn, args, kwargs):
        if False:
            return tx.symbolic_torch_function_state.call_torch_function_mode()
        calls.append((tx, fn, args, kwargs))
        return marker

    original.__module__ = "torch._dynamo.variables.torch_function"
    original.__name__ = "dispatch_torch_function"
    wrapped = dynamo.replace_type_mode_dispatch(original)
    tx = SimpleNamespace(import_source=Mock(return_value=GlobalSource("torch")))
    fn = SimpleNamespace(value=native)
    args, kwargs = (object(),), {"non_blocking": object()}
    built = object()
    build = Mock(return_value=built)
    make_builder = Mock(return_value=build)
    monkeypatch.setattr(builder, "VariableBuilder", make_builder)
    assert wrapped(tx, fn, args, kwargs) is marker
    assert calls[-1] == (tx, built, args, kwargs)
    build.assert_called_once_with(public)
    tx.import_source.assert_called_once_with("torch")
    source = make_builder.call_args.args[1]
    assert source.member == "type" and source.base.member == "Tensor"
    other = SimpleNamespace(value=object())
    assert wrapped(tx, other, args, kwargs) is marker
    assert calls[-1] == (tx, other, args, kwargs)
    monkeypatch.setattr(torch.Tensor, "type", native)
    assert wrapped(tx, fn, args, kwargs) is marker
    assert calls[-1] == (tx, fn, args, kwargs)
    assert dynamo.replace_type_mode_dispatch(lambda: None) is None


@pytest.mark.parametrize("foreign_alias", [False, True])
def test_type_mode_dispatch_alias_ownership(
    engine, stub_module, monkeypatch, foreign_alias
):
    monkeypatch.setattr(torch, "musa", SimpleNamespace(), raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(compat, "distribution_version", lambda name: "2.9.0.post1")

    def original(tx, fn, args, kwargs):
        if False:
            return tx.symbolic_torch_function_state.call_torch_function_mode()
        return fn

    original.__module__ = "torch._dynamo.variables.torch_function"
    original.__name__ = "dispatch_torch_function"
    owner = stub_module("type_mode_owner", dispatch=original)
    alias = stub_module("type_mode_alias", dispatch=original)
    spec = next(
        p for p in dynamo.PATCHES if p.id == "torch.dynamo.type-mode-public-binding"
    )
    engine.register(
        [
            replace(
                spec,
                target="type_mode_owner:dispatch",
                rebind_prefixes=("type_mode_alias",),
            )
        ]
    )
    engine.install()
    assert engine.report()["patches"][0]["status"] == "applied"
    assert alias.dispatch is owner.dispatch and owner.dispatch is not original
    foreign = object()
    if foreign_alias:
        alias.dispatch = foreign
    engine.uninstall()
    assert owner.dispatch is original
    assert alias.dispatch is (foreign if foreign_alias else original)
