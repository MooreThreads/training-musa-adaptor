# 契约要点: get_norm_dtype 在无 fp64 norm kernel 的设备上返回 fp32 (MUSA 加入
# DeepSpeed 自身的 MPS 先例); 非 MUSA (CUDA/CPU) 保持 torch.double; torch 在工厂内
# 导入; 门控 >=0.19.6,<0.20 (get_norm_dtype 0.19.6 sdist 引入, 0.19.3-0.19.5 与
# 0.17.2/0.18.9 无此函数; 安装的 MUSA fork 0.19.3+3791c4da 在归约内自行规避 fp64);
# stage3/stage_1_and_2 按值绑定该名字, 补丁在 zero.utils exec 边界先行生效。
"""DeepSpeed ZeRO grad-norm dtype patch tests."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches import PATCH_SUITES, SUITES
from training_musa_adaptor.patches import deepspeed as _deepspeed


def _wrapped_warmup(original):
    patch = next(
        p for p in _deepspeed.PATCHES if p.id == "deepspeed.lr-scheduler.zero-warmup"
    )
    return patch.replace(original)


def _wrapped_fp16(original):
    patch = next(
        p
        for p in _deepspeed.PATCHES
        if p.id == "deepspeed.accelerator.musa-fp16-capability"
    )
    return patch.replace(original)


def _wrapped(original):
    patch = next(
        p for p in _deepspeed.PATCHES if p.id == "deepspeed.zero.grad-norm.fp32"
    )
    return patch.replace(original)


def test_registration_and_suite():
    assert any(p.id == "deepspeed.zero.grad-norm.fp32" for p in _deepspeed.PATCHES)
    assert SUITES["deepspeed"] == (_deepspeed,)
    assert PATCH_SUITES["deepspeed.zero.grad-norm.fp32"] == "deepspeed"


@pytest.fixture
def zero_warmup_schedules(monkeypatch):
    import deepspeed.runtime.lr_schedules as schedules

    monkeypatch.setattr(
        torch,
        "musa",
        type("M", (), {"is_available": staticmethod(lambda: True)})(),
        raising=False,
    )
    monkeypatch.setattr(
        schedules.WarmupLR,
        "get_lr",
        _deepspeed.replace_zero_warmup_get_lr(schedules.WarmupLR.get_lr),
    )
    monkeypatch.setattr(
        schedules.WarmupLR, "__init__", _wrapped_warmup(schedules.WarmupLR.__init__)
    )
    return schedules


def _scheduler_optimizer(lrs=(0.5, 1.0)):
    return torch.optim.SGD(
        [{"params": [torch.nn.Parameter(torch.ones(()))], "lr": lr} for lr in lrs]
    )


@pytest.mark.parametrize("decay", [False, True])
@pytest.mark.parametrize("last", [-1, 2])
def test_zero_warmup_preserves_counter_groups_and_decay(
    zero_warmup_schedules, decay, last
):
    schedules = zero_warmup_schedules
    optimizer = _scheduler_optimizer((0.37, 0.73))
    cls = schedules.WarmupDecayLR if decay else schedules.WarmupLR
    extra = {"total_num_steps": 4} if decay else {}
    instance = cls(
        optimizer,
        warmup_min_lr=[0.1, 0.2],
        warmup_max_lr=[0.5, 1.0],
        warmup_num_steps=0,
        last_batch_iteration=last,
        **extra,
    )
    assert instance.warmup_num_steps == 0
    assert instance.last_batch_iteration == last
    assert instance.state_dict() == {"last_batch_iteration": last}
    expected_initial = [0.5, 1.0] if last == -1 else [0.37, 0.73]
    assert [group["lr"] for group in optimizer.param_groups] == expected_initial
    if last == -1:
        assert instance.get_lr() == [0.5, 1.0]
        assert instance.get_last_lr() == [0.5, 1.0]
    else:
        with pytest.raises(AssertionError, match="step"):
            instance.get_last_lr()
    for step in range(last + 1, 6):
        instance.step()
        gamma = max(0.0, (4 - step) / 4) if decay else 1.0
        expected = [0.1 + 0.4 * gamma, 0.2 + 0.8 * gamma]
        assert instance.last_batch_iteration == step
        assert instance.get_lr() == pytest.approx(expected)
        assert instance.get_last_lr() == pytest.approx(expected)
        assert [group["lr"] for group in optimizer.param_groups] == pytest.approx(
            expected
        )
    instance.step(2)
    assert instance.last_batch_iteration == 2
    assert instance.get_lr() == pytest.approx([0.3, 0.6] if decay else [0.5, 1.0])


def _warmup_lr_class(module):
    """The WarmupLR class the fixture handed us (patch module or DeepSpeed)."""
    return module.WarmupLR


def test_zero_warmup_keeps_default_per_group_max(zero_warmup_schedules):
    """Zero warmup keeps whatever per-group maximum the installed build defines.

    Upstream 0.19.6/0.19.7 default ``warmup_max_lr`` to the list of group LRs; the
    installed MUSA fork takes ``[...][0]`` (one scalar that ``_format_param``
    broadcasts), which is a fork-local behaviour the patch must not rewrite.
    """
    import inspect

    optimizer = _scheduler_optimizer()
    source = inspect.getsource(_warmup_lr_class(zero_warmup_schedules).__init__)
    single_default = "param_groups][0]" in source
    expected = [0.5, 0.5] if single_default else [0.5, 1.0]
    instance = zero_warmup_schedules.WarmupLR(optimizer, warmup_num_steps=0)
    assert instance.max_lrs == expected
    assert instance.get_lr() == expected
    instance.step()
    assert instance.last_batch_iteration == 0


@pytest.mark.parametrize("value", [-1, 0.0, False])
def test_invalid_warmup_still_rejected(zero_warmup_schedules, value):
    with pytest.raises(ValueError, match="positive integer"):
        zero_warmup_schedules.WarmupLR(_scheduler_optimizer(), warmup_num_steps=value)


def test_positive_warmup_sequence_is_native(zero_warmup_schedules):
    instance = zero_warmup_schedules.WarmupLR(
        _scheduler_optimizer(),
        warmup_min_lr=[0.1, 0.2],
        warmup_max_lr=[0.5, 1.0],
        warmup_num_steps=2,
        warmup_type="linear",
    )
    assert instance.get_lr() == [0.1, 0.2]
    assert instance.last_batch_iteration == -1
    for expected in ([0.1, 0.2], [0.3, 0.6], [0.5, 1.0]):
        instance.step()
        assert instance.get_lr() == pytest.approx(expected)


def test_positive_warmup_and_non_musa_delegate(monkeypatch):
    monkeypatch.delattr(torch, "musa", raising=False)
    original = Mock()
    wrapped = _wrapped_warmup(original)
    owner = object()
    wrapped(owner, object(), warmup_num_steps=3)
    original.assert_called_once()


@pytest.mark.parametrize(
    "device,cuda_available,expected",
    [
        ("musa:2", True, True),
        ("cuda:0", True, False),
        ("cpu", True, False),
        ("musa:2", False, False),
    ],
)
def test_fp16_capability_requires_selected_musa(
    stub_module, device, cuda_available, expected
):
    from types import SimpleNamespace

    stub_module(
        "torch",
        musa=SimpleNamespace(is_available=lambda: True),
        cuda=SimpleNamespace(is_available=lambda: cuda_available),
        device=lambda name: SimpleNamespace(type=name.split(":")[0]),
    )
    owner = SimpleNamespace(current_device_name=Mock(return_value=device))
    original = Mock(return_value=False, __name__="is_fp16_supported")
    wrapped = _wrapped_fp16(original)
    assert wrapped(owner) is expected
    if expected:
        original.assert_not_called()
    else:
        original.assert_called_once_with(owner)
    original.reset_mock()
    with pytest.raises(TypeError):
        wrapped(owner, "unexpected")
    original.assert_not_called()


def test_non_musa_fp16_capability_delegates(monkeypatch):
    monkeypatch.delattr(torch, "musa", raising=False)
    original = Mock(return_value=False, __name__="is_fp16_supported")
    owner = object()
    assert _wrapped_fp16(original)(owner) is False
    original.assert_called_once_with(owner)


def test_cuda_double_kept(monkeypatch):
    """On CUDA (no torch.musa) the original fp64 selection is untouched."""
    monkeypatch.delattr(torch, "musa", raising=False)
    original = Mock(return_value=torch.double, __name__="get_norm_dtype")
    assert _wrapped(original)() is torch.double
    original.assert_called_once_with()


def test_musa_double_becomes_float(monkeypatch):
    """The MUSA case: the dtype exists but the norm kernel does not."""
    monkeypatch.setattr(
        torch,
        "musa",
        type("M", (), {"is_available": staticmethod(lambda: True)})(),
        raising=False,
    )
    original = Mock(return_value=torch.double, __name__="get_norm_dtype")
    assert _wrapped(original)() is torch.float


def test_musa_float32_passthrough(monkeypatch):
    """A future DeepSpeed that already returns fp32 is not changed again."""
    monkeypatch.setattr(
        torch,
        "musa",
        type("M", (), {"is_available": staticmethod(lambda: True)})(),
        raising=False,
    )
    original = Mock(return_value=torch.float, __name__="get_norm_dtype")
    assert _wrapped(original)() is torch.float


def test_metadata_and_boundary_documented():
    patch = next(
        p for p in _deepspeed.PATCHES if p.id == "deepspeed.zero.grad-norm.fp32"
    )
    assert "stage3" in patch.strategy or "stage_1_and_2" in patch.strategy
    assert "torch" not in patch.strategy or "factory" in patch.strategy


@pytest.mark.parametrize(
    "installed,applies",
    [
        ("0.19.0", False),
        ("0.19.3+d9080f7f", False),
        ("0.19.5", False),  # get_norm_dtype first appears in the 0.19.6 sdist
        ("0.19.6", True),
        ("0.19.7", True),
        ("0.19.9", True),  # sdist-audited: get_norm_dtype byte-identical
        ("0.19.3+3791c4da", False),  # installed MUSA fork guards the reduction itself
        ("0.18.9", False),
        ("0.17.2", False),
        ("0.20.0", False),  # conservative verification boundary
    ],
)
def test_version_gate_bounds(monkeypatch, installed, applies):
    monkeypatch.setattr(_compat, "distribution_version", lambda name: installed)
    patch = next(
        p for p in _deepspeed.PATCHES if p.id == "deepspeed.zero.grad-norm.fp32"
    )
    blocked, _ = _compat.check_version_gate(patch.version_gates[0])
    assert blocked is not applies


@pytest.mark.parametrize("package,value", [("deepspeed", "0.20.0")])
def test_musa_fp16_gate_bounds(monkeypatch, package, value):
    versions = {"deepspeed": "0.19.7", "torch-musa": "2.7.1"}
    versions[package] = value
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    patch = next(
        p
        for p in _deepspeed.PATCHES
        if p.id == "deepspeed.accelerator.musa-fp16-capability"
    )
    assert any(_compat.check_version_gate(gate)[0] for gate in patch.version_gates)


@pytest.mark.parametrize(
    "package,value",
    [
        ("deepspeed", "0.19.2"),
        ("deepspeed", "0.20.0"),
    ],
)
def test_zero_warmup_gates_reject_before_factory(
    engine, stub_module, monkeypatch, package, value
):
    from dataclasses import replace

    versions = {"deepspeed": "0.19.7", "torch-musa": "2.7.1"}
    versions[package] = value
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    originals = [object(), object()]
    target = stub_module(
        "scheduler_gate_target", get_lr=originals[0], init=originals[1]
    )
    specs = [
        p
        for p in _deepspeed.PATCHES
        if p.id.startswith("deepspeed.lr-scheduler.zero-warmup")
    ]
    factories = [Mock(), Mock()]
    engine.register(
        [
            replace(p, target=f"scheduler_gate_target:{name}", replace=factory)
            for p, name, factory in zip(
                specs, ("get_lr", "init"), factories, strict=True
            )
        ]
    )
    engine.install()
    for record in engine.report()["patches"]:
        assert record["status"] == "skipped"
        assert "does not match" in record["detail"]
    for factory in factories:
        factory.assert_not_called()
    assert target.get_lr is originals[0] and target.init is originals[1]


def test_zero_warmup_requires_initial_lr_without_implicit_enable(
    engine, stub_module, monkeypatch, tmp_path
):
    from dataclasses import replace

    versions = {"deepspeed": "0.19.7", "torch-musa": "2.7.1"}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    from tests.conftest import write_patch_config

    monkeypatch.setenv(
        "TRAINING_MUSA_ADAPTOR_CONFIG",
        write_patch_config(tmp_path, only=["deepspeed.lr-scheduler.zero-warmup"]),
    )
    originals = [object(), object()]
    target = stub_module(
        "scheduler_gate_target", get_lr=originals[0], init=originals[1]
    )
    specs = [
        p
        for p in _deepspeed.PATCHES
        if p.id.startswith("deepspeed.lr-scheduler.zero-warmup")
    ]
    factories = [Mock(), Mock()]
    engine.register(
        [
            replace(p, target=f"scheduler_gate_target:{name}", replace=factory)
            for p, name, factory in zip(
                specs, ("get_lr", "init"), factories, strict=True
            )
        ]
    )
    engine.install()
    records = {r["id"]: r for r in engine.report()["patches"]}
    assert records[specs[0].id]["detail"] == "disabled by configuration"
    assert records[specs[1].id]["status"] == "skipped"
    assert "requires" in records[specs[1].id]["detail"]
    for factory in factories:
        factory.assert_not_called()
    assert target.get_lr is originals[0] and target.init is originals[1]


@pytest.mark.musa
def test_zero_warmup_new_process_checkpoint(tmp_path):
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import write_patch_config

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = Path(__file__).with_name("deepspeed_zero_warmup_smoke.py")
    env = dict(
        os.environ,
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        TRAINING_MUSA_ADAPTOR_CONFIG=write_patch_config(
            tmp_path,
            only=[
                "deepspeed.lr-scheduler.zero-warmup-initial-lr",
                "deepspeed.lr-scheduler.zero-warmup",
            ],
        ),
    )
    env["PYTHONPATH"] = (
        str(script.parents[1] / "src") + os.pathsep + env.get("PYTHONPATH", "")
    )
    for mode in ("reference", "save", "state", "constructor"):
        result = subprocess.run(
            [sys.executable, str(script), mode, str(tmp_path)],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode == 77 and mode == "reference":
            pytest.skip("no visible MUSA device")
        assert result.returncode == 0, result.stdout + result.stderr
        assert '"status": "passed"' in result.stdout


@pytest.mark.parametrize("source_probe", [False, None])
def test_fused_adam_factory_declines_unknown_provider(monkeypatch, source_probe):
    monkeypatch.setattr(_compat, "module_source_contains", lambda *args: source_probe)
    assert _deepspeed.replace_fused_adam_load(Mock()) is None


def test_fused_adam_non_musa_builder_delegates(stub_module, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(_compat, "module_source_contains", lambda *args: True)
    monkeypatch.setattr(
        _compat,
        "distribution_version",
        lambda name: {
            "torch": "2.9.0",
            "deepspeed": "0.19.9",
            "torch-musa": "2.9.0",
            "apex": "0.1",
        }[name],
    )
    stub_module("torch", musa=SimpleNamespace(is_available=lambda: False))
    original = Mock(return_value=object())
    owner = object()
    wrapped = _deepspeed.replace_fused_adam_load(original)
    assert wrapped(owner, verbose=True) is original.return_value
    original.assert_called_once_with(owner, verbose=True)


@pytest.mark.parametrize(
    "package,value",
    [
        ("deepspeed", "0.19.2"),
        ("deepspeed", "0.20.0"),
        ("apex", "0.2"),
    ],
)
def test_fused_adam_gate_boundaries(engine, stub_module, monkeypatch, package, value):
    from dataclasses import replace

    versions = {
        "torch": "2.7.1",
        "deepspeed": "0.19.7",
        "torch-musa": "2.7.1",
        "apex": "0.1",
    }
    versions[package] = value
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    target = stub_module("fused_adam_gate_target", load=object())
    original = target.load
    factory = Mock()
    spec = next(
        p for p in _deepspeed.PATCHES if p.id == "deepspeed.fused-adam.local-musa-apex"
    )
    engine.register(
        [replace(spec, target="fused_adam_gate_target:load", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "skipped"
    assert "does not match" in record["detail"] or "not installed" in record["detail"]
    factory.assert_not_called()
    assert target.load is original


@pytest.mark.parametrize(
    "ds,apex_version,accepted",
    [
        ("0.19.3", "0.1", True),
        ("0.19.3+d9080f7f", "0.1", True),  # vendor local build inside the 0.19.3 line
        ("0.19.3+3791c4da", "0.1", True),
        ("0.19.3.post1", "0.1", True),  # post release stays inside the line
        ("0.19.3rc1", "0.1", False),  # pre-release below the floor
        ("0.19.2", "0.1", False),
        ("0.19.4", "0.1", False),  # first release line without op_builder/musa/
        ("0.19.7", "0.1", False),
        ("0.19.9", "0.1", False),  # installed editable tree, musa/ absent
        ("0.20.0", "0.1", False),
        ("0.19.3", "0.2", False),  # apex clause rejects out-of-range provider
        # apex-absent is not a gate row: missing metadata defers to probes,
        # covered by test_fused_adam_missing_metadata_declines_before_source_probe.
    ],
)
@pytest.mark.parametrize(
    "patch_id",
    [
        "deepspeed.fused-adam.musa-builder-apex",
        "deepspeed.fused-adam.local-musa-apex.vendor-builder",
    ],
)
def test_musa_builder_gate_boundaries(
    engine, stub_module, monkeypatch, patch_id, ds, apex_version, accepted
):
    from dataclasses import replace

    versions = {
        "torch": "2.7.1",
        "deepspeed": ds,
        "torch-musa": "2.7.1",
        "apex": apex_version,
    }
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    spec = next(p for p in _deepspeed.PATCHES if p.id == patch_id)
    original = object()
    target = stub_module("musa_builder_gate_target", load=original)
    factory = Mock(return_value=object())
    engine.register(
        [replace(spec, target="musa_builder_gate_target:load", replace=factory)]
    )
    engine.install()
    if accepted:
        factory.assert_called_once_with(original)
        assert target.load is factory.return_value
    else:
        factory.assert_not_called()
        record = engine.report()["patches"][0]
        assert record["status"] == "skipped"
        assert (
            "does not match" in record["detail"] or "not installed" in record["detail"]
        )
        assert target.load is original


@pytest.mark.musa
def test_fused_adam_new_process_checkpoint(tmp_path):
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    if (
        importlib.util.find_spec("torch_musa") is None
        or importlib.util.find_spec("amp_C") is None
    ):
        pytest.skip("MUSA Apex stack unavailable")
    script = Path(__file__).with_name("deepspeed_fused_adam_smoke.py")
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="1")
    env["PYTHONPATH"] = (
        str(script.parents[1] / "src") + os.pathsep + env.get("PYTHONPATH", "")
    )
    for phase in ("full", "resume", "contracts"):
        result = subprocess.run(
            [sys.executable, str(script), phase, str(tmp_path)],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if result.returncode == 77 and phase == "full":
            pytest.skip("no visible MUSA device")
        assert result.returncode == 0, result.stdout + result.stderr
        assert '"status": "passed"' in result.stdout


@pytest.mark.parametrize("missing", ["torch", "deepspeed", "torch-musa", "apex"])
def test_fused_adam_missing_metadata_declines_before_source_probe(
    engine, stub_module, monkeypatch, missing
):
    from dataclasses import replace

    versions = {
        "torch": "2.7.1",
        "deepspeed": "0.19.7",
        "torch-musa": "2.7.1",
        "apex": "0.1",
    }
    versions[missing] = None
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    probe = Mock()
    monkeypatch.setattr(_compat, "module_source_contains", probe)
    original = object()
    target = stub_module("fused_metadata_target", load=original)
    spec = next(
        p for p in _deepspeed.PATCHES if p.id == "deepspeed.fused-adam.local-musa-apex"
    )
    engine.register([replace(spec, target="fused_metadata_target:load")])
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "skipped" and record["detail"] == "patch declined to run"
    assert target.load is original
    probe.assert_not_called()
