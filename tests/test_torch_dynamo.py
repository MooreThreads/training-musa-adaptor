"""Mutable SDP probes must guard their values, including state changes."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from training_musa_adaptor._engine import compat
from training_musa_adaptor.patches.torch import dynamo

# 工厂指纹桩：模块级名字使测试桩以全局查找引用，co_names 因此含
# _allowed_callable_ids（trace_rules.is_callable_allowed 指纹第三标记），
# 使 wrong_module/wrong_name 桩被工厂拒绝于 module/name 检查而非 body 检查。
_allowed_callable_ids: set = set()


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
    "package,version,guards_id,allowed",
    [
        ("torch-musa", "2.7.1", "torch.dynamo.sdp-probe.guards", False),
        ("torch-musa", "2.8.0", "torch.dynamo.sdp-probe.guards", False),
        ("torch-musa", "2.9.0.post1", "torch.dynamo.sdp-probe.guards", True),
        ("torch-musa", "2.9.1", "torch.dynamo.sdp-probe.guards", True),
        ("torch-musa", "2.13.0.post1", "torch.dynamo.sdp-probe.guards-213", True),
        # rc 排在下界 final 之前（PEP 440），保守拒绝；区内预发布才放行。
        ("torch-musa", "2.13.0rc1", "torch.dynamo.sdp-probe.guards-213", False),
        ("torch-musa", "2.13.1rc1", "torch.dynamo.sdp-probe.guards-213", True),
    ],
)
@pytest.mark.parametrize("disable_guard", [False, True])
def test_sdp_gates_and_guard_dependency(
    engine,
    stub_module,
    monkeypatch,
    version,
    allowed,
    disable_guard,
    package,
    guards_id,
):
    monkeypatch.setattr(torch, "musa", SimpleNamespace(), raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    torch_version = (
        "2.9.0.post1"
        if guards_id == "torch.dynamo.sdp-probe.guards"
        else "2.13.0.post1"
    )
    versions = {"torch": torch_version, "torch-musa": torch_version}
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    target = stub_module("sdp_tables", guards={}, folded={})
    before = target.folded
    pair = (guards_id, guards_id.replace("guards", "constant-fold"))
    specs = [
        replace(p, target=f"sdp_tables:{name}")
        for p, name in zip(
            [p for p in dynamo.PATCHES if p.id in pair],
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


_SDP_PAIR_TARGETS = {
    "torch.dynamo.sdp-probe.guards": "guards",
    "torch.dynamo.sdp-probe.constant-fold": "folded",
    "torch.dynamo.sdp-probe.guards-213": "guards",
    "torch.dynamo.sdp-probe.constant-fold-213": "folded",
}


@pytest.mark.parametrize("version", ["2.10.0", "2.12.0", "2.14.0"])
def test_sdp_variant_gap_versions_skip_both_lines(
    engine, stub_module, monkeypatch, version
):
    # 空洞：2.10-2.12 源码未获取、2.14 是未核实上界，两线变体都必须被
    # gate 拒绝且不触碰目标，不因元数据存在而误装。
    monkeypatch.setattr(torch, "musa", SimpleNamespace(), raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(
        compat, "distribution_version", {"torch": version, "torch-musa": version}.get
    )
    target = stub_module("sdp_tables", guards={}, folded={})
    before_guards, before_folded = target.guards, target.folded
    specs = [
        replace(p, target=f"sdp_tables:{_SDP_PAIR_TARGETS[p.id]}")
        for p in dynamo.PATCHES
        if p.id in _SDP_PAIR_TARGETS
    ]
    assert len(specs) == 4
    engine.register(specs)
    engine.install()
    records = {r["id"]: r for r in engine.report()["patches"]}
    assert set(records) == set(_SDP_PAIR_TARGETS)
    for record in records.values():
        assert record["status"] == "skipped"
        assert "version gate" in record["detail"]
    assert target.guards is before_guards
    assert target.folded is before_folded


def test_sdp_variant_overlap_213_applies_only_new_line(
    engine, stub_module, monkeypatch
):
    # 重叠点：2.13 上两线变体同时注册时，仅 -213 变体应用，2.9 变体被
    # gate 拒绝且目标只被 -213 工厂替换一次。
    monkeypatch.setattr(torch, "musa", SimpleNamespace(), raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    version = "2.13.0.post1"
    monkeypatch.setattr(
        compat, "distribution_version", {"torch": version, "torch-musa": version}.get
    )
    target = stub_module("sdp_tables", guards={}, folded={})
    specs = [
        replace(p, target=f"sdp_tables:{_SDP_PAIR_TARGETS[p.id]}")
        for p in dynamo.PATCHES
        if p.id in _SDP_PAIR_TARGETS
    ]
    assert len(specs) == 4
    engine.register(specs)
    engine.install()
    records = {r["id"]: r for r in engine.report()["patches"]}
    for pid in (
        "torch.dynamo.sdp-probe.guards",
        "torch.dynamo.sdp-probe.constant-fold",
    ):
        assert records[pid]["status"] == "skipped"
        assert "version gate" in records[pid]["detail"]
    for pid in (
        "torch.dynamo.sdp-probe.guards-213",
        "torch.dynamo.sdp-probe.constant-fold-213",
    ):
        assert records[pid]["status"] == "applied"
    assert torch.backends.cuda.math_sdp_enabled in target.guards
    assert torch.backends.cuda.math_sdp_enabled in target.folded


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

    # only 集随发行线分叉：2.13 线的 trace_rules 判定链由 allow-binding 变体
    # 接管、SDP 探针表由 sdp-probe 的 -213 变体接管；2.9 线的
    # native-reduction/ue8m0/owned-reference 判定 gate（>=2.9,<2.10 等）
    # 在 2.13 不命中。
    musa = compat.distribution_version("torch-musa") or ""
    if musa.startswith("2.13."):
        ids = (
            "torch.dynamo.double-wrapper-allow-binding",
            "torch.dynamo.sdp-probe.guards-213",
            "torch.dynamo.sdp-probe.constant-fold-213",
            "torch.dynamo.native-type-binding-213",
            "torch.dynamo.musa-device-ctx",
            "torch.compiler.musagraph-mark-step",
            "torch.ops.mean.double-tensor-cpu",
            "torch.ops.softmax.double-cpu",
            "torch.ops.where.double-cpu",
        )
    elif musa.startswith("2.9."):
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
    else:
        pytest.skip(f"smoke 补丁线未覆盖 torch_musa {musa!r}")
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
    if name == "contiguous":
        expected = frozenset((entry, torch._C.TensorBase.contiguous))
    else:
        expected = frozenset(
            (
                entry,
                torch._C.TensorBase.type,
                torch._C.TensorBase.zero_,
                torch._C.TensorBase.equal,
            )
        )
    assert wrapped() == expected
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
        (
            entry,
            torch._C.TensorBase.type,
            torch._C.TensorBase.zero_,
            torch._C.TensorBase.equal,
            torch._C.TensorBase.contiguous,
        )
    )
    assert original() == frozenset((entry,))
    target.methods.cache_clear()
    assert original.cache_info().currsize == 0
    foreign = object()
    if foreign_write:
        target.methods = foreign
    engine.uninstall()
    assert target.methods is (foreign if foreign_write else original)


@pytest.mark.parametrize("foreign_write", [False, True])
def test_native_type_binding_213_chain_and_ownership(
    engine, stub_module, monkeypatch, foreign_write
):
    import functools

    monkeypatch.setattr(torch, "musa", SimpleNamespace(), raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(compat, "distribution_version", lambda name: "2.13.0.post1")
    entry = object()

    @functools.lru_cache(None)
    def original():
        return frozenset((entry,))

    target = stub_module("native_methods_owner_213", methods=original)
    engine.register(
        [
            replace(
                next(
                    p
                    for p in dynamo.PATCHES
                    if p.id == "torch.dynamo.native-type-binding-213"
                ),
                target="native_methods_owner_213:methods",
            )
        ]
    )
    engine.install()
    assert all(record["status"] == "applied" for record in engine.report()["patches"])
    # 2.13 变体把 type/to/zero_/equal 四个裸 descriptor 一并并入方法集：
    # TMA _type / UE8M0 zero_ / FP8 equal wrapper 与 torchada wrapped_to 共用该集合。
    assert target.methods() == frozenset(
        (
            entry,
            torch._C.TensorBase.type,
            torch._C.TensorBase.to,
            torch._C.TensorBase.zero_,
            torch._C.TensorBase.equal,
        )
    )
    assert original() == frozenset((entry,))
    target.methods.cache_clear()
    assert original.cache_info().currsize == 0
    foreign = object()
    if foreign_write:
        target.methods = foreign
    engine.uninstall()
    assert target.methods is (foreign if foreign_write else original)


def test_native_type_binding_213_factory_rejections(monkeypatch):
    import functools

    from torch._dynamo import trace_rules

    monkeypatch.setattr(torch, "musa", SimpleNamespace(), raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)

    @functools.lru_cache(None)
    def original():
        return frozenset()

    assert dynamo.replace_native_type_methods_213(original) is not None
    # 无 cache_clear 的查找入口拒绝（双层缓存传播契约不可满足）。
    assert dynamo.replace_native_type_methods_213(lambda: frozenset()) is None
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    assert dynamo.replace_native_type_methods_213(original) is None
    monkeypatch.setattr(torch.version, "cuda", None)
    # 消费链探针：is_aten_op_or_tensor_method 缺失时拒绝接管。
    monkeypatch.delattr(trace_rules, "is_aten_op_or_tensor_method")
    assert dynamo.replace_native_type_methods_213(original) is None
    # torch.musa 缺失（非 MUSA 栈）拒绝。
    monkeypatch.delattr(torch, "musa")
    assert dynamo.replace_native_type_methods_213(original) is None


@pytest.mark.parametrize("foreign_write", [False, True])
def test_musa_device_ctx_map_copy_and_ownership(
    engine, stub_module, monkeypatch, foreign_write
):
    from torch._dynamo.variables.ctx_manager import GenericDeviceVariable

    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(compat, "distribution_version", lambda name: "2.13.0.post1")

    class FakeMUSADevice:
        pass

    def exchange(index):
        return 0

    def maybe_exchange(index):
        return 0

    def get_index(device, optional=False, allow_cpu=False):
        return 0

    monkeypatch.setattr(
        torch,
        "musa",
        SimpleNamespace(
            device=FakeMUSADevice,
            _exchange_device=exchange,
            _maybe_exchange_device=maybe_exchange,
            core=SimpleNamespace(
                device=SimpleNamespace(_get_musa_device_index=get_index)
            ),
        ),
        raising=False,
    )
    cuda_key = type("FakeCudaDevice", (), {})
    native_var = object()
    original = {cuda_key: native_var}
    target = stub_module("device_ctx_owner", ctx_map=original)
    engine.register(
        [
            replace(
                next(
                    p for p in dynamo.PATCHES if p.id == "torch.dynamo.musa-device-ctx"
                ),
                target="device_ctx_owner:ctx_map",
            )
        ]
    )
    engine.install()
    assert all(record["status"] == "applied" for record in engine.report()["patches"])
    installed = target.ctx_map
    # 拷贝语义：原 dict 不被改写，既有映射逐项保留。
    assert installed is not original
    assert original == {cuda_key: native_var}
    assert installed[cuda_key] is native_var
    variable = installed[FakeMUSADevice]
    assert issubclass(variable, GenericDeviceVariable)
    # staticmethod 剥出的底层函数即 torch_musa 原生句柄；
    # module_name/python_type 不经初始化即可回答归属。
    assert variable._exchange_fn is exchange
    assert variable._maybe_exchange_fn is maybe_exchange
    assert variable._get_device_index_fn is get_index
    probe = object.__new__(variable)
    assert probe.module_name() == "torch.musa"
    assert probe.python_type() is FakeMUSADevice
    foreign = {FakeMUSADevice: object()}
    if foreign_write:
        target.ctx_map = foreign
    engine.uninstall()
    assert target.ctx_map is (foreign if foreign_write else original)


def test_musa_device_ctx_factory_rejections(monkeypatch):
    from torch._dynamo.variables.ctx_manager import GenericDeviceVariable

    monkeypatch.setattr(torch, "musa", SimpleNamespace(), raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)

    class Device:
        pass

    def get_index(device, optional=False, allow_cpu=False):
        return 0

    def musa(
        exchange=lambda index: 0,
        maybe=lambda index: 0,
        index_fn=get_index,
        device=Device,
    ):
        monkeypatch.setattr(
            torch,
            "musa",
            SimpleNamespace(
                device=device,
                _exchange_device=exchange,
                _maybe_exchange_device=maybe,
                core=SimpleNamespace(
                    device=SimpleNamespace(_get_musa_device_index=index_fn)
                ),
            ),
            raising=False,
        )

    # 健全句柄接受空表：注册 GenericDeviceVariable 子类。
    musa()
    result = dynamo.replace_musa_device_context_map({})
    assert isinstance(result, dict)
    assert issubclass(result[Device], GenericDeviceVariable)
    # type 已注册（栈原生注册过 MUSA 设备上下文）时拒绝接管。
    assert dynamo.replace_musa_device_context_map({Device: object()}) is None
    # 句柄/签名/类型缺陷逐项拒绝。
    musa(exchange=None)
    assert dynamo.replace_musa_device_context_map({}) is None
    musa(maybe=None)
    assert dynamo.replace_musa_device_context_map({}) is None
    musa(index_fn=lambda device: 0)  # 签名缺 optional 参数
    assert dynamo.replace_musa_device_context_map({}) is None
    musa(device=object())  # device 非类型
    assert dynamo.replace_musa_device_context_map({}) is None
    # 非 dict 目标、CUDA 栈与 torch.musa 缺失拒绝。
    musa()
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    assert dynamo.replace_musa_device_context_map({}) is None
    assert dynamo.replace_musa_device_context_map(object()) is None
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.delattr(torch, "musa")
    assert dynamo.replace_musa_device_context_map({}) is None


@pytest.mark.parametrize("version", ["2.12.0", "2.13.0rc1", "2.14.0"])
def test_213_new_variant_gap_versions_skip(engine, stub_module, monkeypatch, version):
    import functools

    # 空洞：2.10-2.12 源码未获取、2.13.0rc1 排在下界 final 之前、2.14 是
    # 未核实上界——两个 2.13 新变体都必须被 gate 拒绝且不触碰目标。
    monkeypatch.setattr(torch, "musa", SimpleNamespace(), raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(
        compat,
        "distribution_version",
        {"torch": version, "torch-musa": version, "torch_musa": version}.get,
    )
    methods = functools.lru_cache(None)(lambda: frozenset((object(),)))
    target = stub_module("owner_213_gap", methods=methods)
    ctx_map = {object(): object()}
    owner_ctx = stub_module("owner_213_gap_ctx", ctx_map=ctx_map)
    specs = [
        replace(
            next(p for p in dynamo.PATCHES if p.id == pid),
            target=target,
        )
        for pid, target in (
            ("torch.dynamo.native-type-binding-213", "owner_213_gap:methods"),
            ("torch.dynamo.musa-device-ctx", "owner_213_gap_ctx:ctx_map"),
        )
    ]
    engine.register(specs)
    engine.install()
    records = {r["id"]: r for r in engine.report()["patches"]}
    assert set(records) == {
        "torch.dynamo.native-type-binding-213",
        "torch.dynamo.musa-device-ctx",
    }
    for record in records.values():
        assert record["status"] == "skipped"
        assert "version gate" in record["detail"]
    assert target.methods is methods
    assert owner_ctx.ctx_map is ctx_map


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


def test_double_wrapper_allow_identity_marker_and_passthrough(monkeypatch):
    from torch._dynamo import trace_rules

    monkeypatch.setattr(torch, "musa", SimpleNamespace(), raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    original = trace_rules.is_callable_allowed
    wrapped = dynamo.replace_double_builtin_allow(original)
    assert wrapped is not None and wrapped.__wrapped__ is original
    # §3.2：按实际声明核对签名，functools.wraps 元数据不能替代
    assert wrapped.__code__.co_argcount == original.__code__.co_argcount == 1
    assert wrapped.__code__.co_varnames[:1] == original.__code__.co_varnames[:1]
    assert wrapped.__code__.co_kwonlyargcount == 0

    class Fake:
        def __call__(self):
            return None

    for symbol in ("aten::where", "aten::softmax", "aten::mean"):
        marked = Fake()
        marked.__dict__["_tma_cpu_double_builtin"] = (marked, symbol)
        assert wrapped(marked) is True
    foreign = Fake()
    not_owned = Fake()
    not_owned.__dict__["_tma_cpu_double_builtin"] = (foreign, "aten::where")
    assert wrapped(not_owned) is False
    outside = Fake()
    outside.__dict__["_tma_cpu_double_builtin"] = (outside, "aten::add")
    assert wrapped(outside) is False
    triple = Fake()
    triple.__dict__["_tma_cpu_double_builtin"] = (triple, "aten::where", "extra")
    assert wrapped(triple) is False
    listed = Fake()
    listed.__dict__["_tma_cpu_double_builtin"] = [listed, "aten::where"]
    assert wrapped(listed) is False
    assert wrapped(Fake()) is False
    # 原生 builtin 与无 marker 对象透传原生判定
    assert wrapped(len) is False

    def wrong_module(obj):
        return id(obj) in _allowed_callable_ids

    wrong_module.__module__ = "torch._dynamo.variables.torch"
    wrong_module.__name__ = "is_callable_allowed"
    assert dynamo.replace_double_builtin_allow(wrong_module) is None

    def wrong_name(obj):
        return id(obj) in _allowed_callable_ids

    wrong_name.__module__ = "torch._dynamo.trace_rules"
    wrong_name.__name__ = "is_call_allowed"
    assert dynamo.replace_double_builtin_allow(wrong_name) is None

    def wrong_body(obj):
        return id(obj) in set()

    wrong_body.__module__ = "torch._dynamo.trace_rules"
    wrong_body.__name__ = "is_callable_allowed"
    assert dynamo.replace_double_builtin_allow(wrong_body) is None

    monkeypatch.setattr(torch.version, "cuda", "12.8")
    assert dynamo.replace_double_builtin_allow(original) is None


@pytest.mark.parametrize(
    "musa_version,allowed",
    [
        ("2.12.3", False),
        ("2.13.0.post1", True),
        ("2.13.1", True),
        ("2.14.0", False),
    ],
)
def test_double_wrapper_allow_gate(
    engine, stub_module, monkeypatch, musa_version, allowed
):
    from unittest.mock import Mock

    versions = {"torch": "2.13.0.post1", "torch-musa": musa_version}
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    before, after = object(), object()
    target = stub_module("double_allow_gate", value=before)
    factory = Mock(return_value=after)
    spec = next(
        p for p in dynamo.PATCHES if p.id == "torch.dynamo.double-wrapper-allow-binding"
    )
    engine.register([replace(spec, target="double_allow_gate:value", replace=factory)])
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.value is after
        factory.assert_called_once_with(before)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.value is before
        factory.assert_not_called()


def test_double_wrapper_allow_restores_fullgraph_tracing(monkeypatch):
    """安装 allow-binding 后判定链接受 double 桥 wrapper，编译数值不变。

    依据 torch/_dynamo/trace_rules.py 的 lookup_callable：is_callable_allowed
    （allow_in_graph 语义，第 2 层）命中时 wrapper 映射到 TorchInGraphFunctionVariable，
    builder 的 lookup_callable(value) is not None 分支进入，不再落入 "marked as
    skipped"。现场的 Unsupported 只在 torch_musa 在场的进程复现（GPU 训练进程，
    或 torch import 时 backend autoload 拉入 torch_musa 的子进程）；纯 CPU 单测
    进程（conftest 设 TORCH_DEVICE_BACKEND_AUTOLOAD=0）不触发 dynamo trace，
    wrapper 以 eager 直跑且数值正确。本测试验证判定链 fail→pass 与端到端数值；
    真实现场由 smoke 子进程与 GPU 验收覆盖。
    """
    from torch._dynamo import trace_rules
    from torch._dynamo.variables.torch import TorchInGraphFunctionVariable

    if not hasattr(trace_rules, "is_callable_allowed"):
        pytest.skip("torch._dynamo.trace_rules 缺 is_callable_allowed（2.13 前发行线）")
    # 桩提供 is_available=False：全量 pytest 进程中先行用例可能已导入 torch_musa，
    # torch._dynamo.reset 随之被 torch_musa 版替换，其 reset 会导入
    # musagraph_trees 并探测 torch.musa.is_available()；空 SimpleNamespace 会让
    # reset 本身抛 AttributeError（2026-12-04 全量门禁发现的桩契约缺口）。
    monkeypatch.setattr(
        torch,
        "musa",
        SimpleNamespace(is_available=lambda: False),
        raising=False,
    )
    monkeypatch.setattr(torch.version, "cuda", None)
    from training_musa_adaptor.patches.torch import double

    native_where = torch.where
    native_softmax = torch.softmax
    wrapper_where = double.replace_where(native_where)
    wrapper_softmax = double.replace_softmax(native_softmax)
    # native torch builtin 不在 allow_in_graph 注册集合（is_callable_allowed=False
    # 是预期）；其 trace 判定走大规则表路径，不经 lookup_callable 的五层。
    assert trace_rules.is_callable_allowed(native_softmax) is False
    native_marker = trace_rules.lookup_callable(native_softmax)

    # 故障的判定链形态：五层判定全 miss，double 桥 wrapper 没有 trace 规则。
    assert trace_rules.lookup_callable(wrapper_softmax) is None
    assert trace_rules.is_callable_allowed(wrapper_softmax) is False
    assert trace_rules.is_callable_allowed(wrapper_where) is False

    # 安装修复：wrap is_callable_allowed，wrapper 命中第 2 层 → 图内变量类。
    original_allowed = trace_rules.is_callable_allowed
    replacement = dynamo.replace_double_builtin_allow(original_allowed)
    assert replacement is not None
    monkeypatch.setattr(trace_rules, "is_callable_allowed", replacement)
    assert trace_rules.is_callable_allowed(wrapper_softmax) is True
    assert trace_rules.is_callable_allowed(wrapper_where) is True
    assert trace_rules.lookup_callable(wrapper_softmax) is TorchInGraphFunctionVariable
    assert trace_rules.lookup_callable(wrapper_where) is TorchInGraphFunctionVariable
    # 透传：native 判定不受 patch 影响，wrap 前后结果一致。
    assert trace_rules.is_callable_allowed(native_softmax) is False
    assert trace_rules.lookup_callable(native_softmax) is native_marker

    # 端到端：模拟 double 桥装载后的公共函数位，fullgraph 编译数值不变。
    monkeypatch.setattr(torch, "where", wrapper_where)
    monkeypatch.setattr(torch, "softmax", wrapper_softmax)
    torch._dynamo.reset()

    def fwd(condition, left, right, value):
        return torch.where(condition, left, right), torch.softmax(value, -1)

    condition = torch.tensor([True, False, True])
    left = torch.randn(3)
    right = torch.randn(3)
    value = torch.randn(4, 2)
    out_where, out_softmax = torch.compile(fwd, fullgraph=True, backend="eager")(
        condition, left, right, value
    )
    torch._dynamo.reset()
    assert torch.equal(out_where, native_where(condition, left, right))
    assert torch.allclose(out_softmax, native_softmax(value, -1))


@pytest.mark.parametrize(
    "musa_version,allowed",
    [
        ("2.8.0", False),
        ("2.9.0.post1", True),
        ("2.13.0.post1+ea6d1ac", True),
        ("2.14.0rc1", False),
        ("2.14.0", False),
    ],
)
def test_native_reduction_bindings_gate(
    engine, stub_module, monkeypatch, musa_version, allowed
):
    from unittest.mock import Mock

    versions = {"torch": musa_version, "torch-musa": musa_version}
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    before, after = object(), object()
    target = stub_module("dynamo_bindings_gate", value=before)
    factory = Mock(return_value=after)
    spec = next(
        p for p in dynamo.PATCHES if p.id == "torch.dynamo.native-reduction-bindings"
    )
    engine.register(
        [replace(spec, target="dynamo_bindings_gate:value", replace=factory)]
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
