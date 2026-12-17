# 契约要点: get_norm_dtype 在无 fp64 norm kernel 的设备上返回 fp32 (MUSA 加入
# DeepSpeed 自身的 MPS 先例); 非 MUSA (CUDA/CPU) 保持 torch.double; torch 在工厂内
# 导入; 门控 >=0.19.6,<0.21 (get_norm_dtype 0.19.6 sdist 引入, 0.19.3-0.19.5 与
# 0.17.2/0.18.9 无此函数; 0.20.0-0.20.3 方法级 hash 逐版全同, 2026-12-15 五版本审计
# /tmp/tma-ds-0203-1215; 安装的 MUSA fork 0.19.3+3791c4da 在归约内自行规避 fp64);
# stage3/stage_1_and_2 按值绑定该名字, 补丁在 zero.utils exec 边界先行生效。
"""DeepSpeed ZeRO grad-norm dtype patch tests."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor._engine.errors import TrainingMusaAdaptorError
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
    modules = SUITES["deepspeed"]
    assert all(module.__package__ == _deepspeed.__name__ for module in modules)
    assert tuple(p for module in modules for p in module.PATCHES) == _deepspeed.PATCHES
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
        ("0.20.0", True),  # 0.20.x: get_norm_dtype method hash a568e354 all five tags
        ("0.20.1", True),
        ("0.20.2", True),
        ("0.20.3", True),  # 2026-12-15 five-version audit /tmp/tma-ds-0203-1215
        ("0.21.0", False),  # unverified future line: conservative boundary
    ],
)
def test_version_gate_bounds(monkeypatch, installed, applies):
    monkeypatch.setattr(_compat, "distribution_version", lambda name: installed)
    patch = next(
        p for p in _deepspeed.PATCHES if p.id == "deepspeed.zero.grad-norm.fp32"
    )
    blocked, _ = _compat.check_version_gate(patch.version_gates[0])
    assert blocked is not applies


@pytest.mark.parametrize("package,value", [("deepspeed", "0.21.0")])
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
        ("deepspeed", "0.21.0"),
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


def test_fused_adam_plain_musa_form_serves_amp_c(stub_module, monkeypatch):
    """Without the translation layer torch.cuda.is_available() stays False
    on a live MUSA stack: the selector must still serve the installed MUSA
    Apex kernel, because delegating would build_for_cpu DeepSpeed's fallback
    kernel and run it on MUSA tensors, silently zeroing fp16 multi-group
    moments."""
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
    stub_module(
        "torch",
        musa=SimpleNamespace(is_available=lambda: True),
        cuda=SimpleNamespace(is_available=lambda: False),
        no_grad=lambda: (lambda func: func),
    )
    kernel = Mock()
    stub_module("amp_C", multi_tensor_adam=kernel)
    original = Mock(return_value=object())
    wrapped = _deepspeed.replace_fused_adam_load(original)
    result = wrapped(Mock(), verbose=False)
    assert hasattr(result, "multi_tensor_adam")
    original.assert_not_called()
    kernel.assert_not_called()


@pytest.mark.parametrize(
    "package,value",
    [
        ("deepspeed", "0.19.2"),
        ("deepspeed", "0.21.0"),
        ("apex", "0.2"),
    ],
)
@pytest.mark.parametrize(
    "patch_id",
    [
        "deepspeed.fused-adam.local-musa-apex",
        "deepspeed.fused-adam.local-musa-apex.top-level-op-builder",
        "deepspeed.fused-adam.local-musa-apex.cpu-op-builder",
    ],
)
def test_fused_adam_gate_boundaries(
    engine, stub_module, monkeypatch, patch_id, package, value
):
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
    spec = next(p for p in _deepspeed.PATCHES if p.id == patch_id)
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


def test_fused_adam_builder_module_copies_bind_independently(
    engine, stub_module, monkeypatch
):
    """The builder source family loads as several module copies: the
    deepspeed.ops.op_builder symlink target, the top-level op_builder
    package, and the deepspeed.ops.op_builder.cpu copy that the CPU
    accelerator dispatch imports in the plain torch_musa form. The
    plain-form FusedAdam construction resolves the CPU copy's class, so
    every copy needs its own wrapper."""
    from dataclasses import replace

    versions = {
        "torch": "2.7.1",
        "deepspeed": "0.19.9",
        "torch-musa": "2.7.1",
        "apex": "0.1",
    }
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    monkeypatch.setattr(_compat, "module_source_contains", lambda *args: True)

    def deepside_load(self, verbose=False):
        return None

    def top_level_load(self, verbose=False):
        return None

    def cpu_copy_load(self, verbose=False):
        return None

    deepside = stub_module("deepside_op_builder_copy", load=deepside_load)
    top = stub_module("top_level_op_builder_copy", load=top_level_load)
    cpu_copy = stub_module("cpu_op_builder_copy", load=cpu_copy_load)
    specs = [
        replace(
            next(
                p
                for p in _deepspeed.PATCHES
                if p.id == "deepspeed.fused-adam.local-musa-apex"
            ),
            target="deepside_op_builder_copy:load",
        ),
        replace(
            next(
                p
                for p in _deepspeed.PATCHES
                if p.id == "deepspeed.fused-adam.local-musa-apex.top-level-op-builder"
            ),
            target="top_level_op_builder_copy:load",
        ),
        replace(
            next(
                p
                for p in _deepspeed.PATCHES
                if p.id == "deepspeed.fused-adam.local-musa-apex.cpu-op-builder"
            ),
            target="cpu_op_builder_copy:load",
        ),
    ]
    engine.register(specs)
    engine.install()
    records = {r["id"]: r["status"] for r in engine.report()["patches"]}
    assert records["deepspeed.fused-adam.local-musa-apex"] == "applied"
    assert (
        records["deepspeed.fused-adam.local-musa-apex.top-level-op-builder"]
        == "applied"
    )
    assert records["deepspeed.fused-adam.local-musa-apex.cpu-op-builder"] == "applied"
    # One source family, several module copies: each class object keeps its
    # own wrapper.
    assert deepside.load is not deepside_load
    assert top.load is not top_level_load
    assert cpu_copy.load is not cpu_copy_load
    assert deepside.load is not top.load
    assert deepside.load is not cpu_copy.load
    assert top.load is not cpu_copy.load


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


@pytest.mark.parametrize(
    "patch_id",
    [
        "deepspeed.fused-adam.local-musa-apex",
        "deepspeed.fused-adam.local-musa-apex.top-level-op-builder",
        "deepspeed.fused-adam.local-musa-apex.cpu-op-builder",
    ],
)
@pytest.mark.parametrize("missing", ["torch", "deepspeed", "torch-musa", "apex"])
def test_fused_adam_missing_metadata_declines_before_source_probe(
    engine, stub_module, monkeypatch, patch_id, missing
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
    spec = next(p for p in _deepspeed.PATCHES if p.id == patch_id)
    engine.register([replace(spec, target="fused_metadata_target:load")])
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "skipped" and record["detail"] == "patch declined to run"
    assert target.load is original
    probe.assert_not_called()


# ---------------------------------------------------------------------------
# deepspeed.accelerator.musa-on-accelerator


def _wrapped_on_accelerator(original):
    patch = next(
        p
        for p in _deepspeed.PATCHES
        if p.id == "deepspeed.accelerator.musa-on-accelerator"
    )
    return patch.replace(original)


def _wrapped_on_device(original):
    patch = next(
        p
        for p in _deepspeed.PATCHES
        if p.id == "deepspeed.on-device.torchada-constructor-binding"
    )
    return patch.replace(original)


@pytest.mark.parametrize(
    "device,expected,calls_original",
    [
        ("musa:0", True, False),
        ("musa:3", True, False),
        ("cuda:0", False, True),
        ("cuda:7", False, True),
        ("cpu", False, True),
        ("meta", False, True),
    ],
)
def test_on_accelerator_recognizes_musa_prefix(device, expected, calls_original):
    from types import SimpleNamespace

    # str(str-device) is the device string itself, exactly what the
    # upstream method derives from str(tensor.device).
    tensor = SimpleNamespace(device=device)
    owner = object()
    original = Mock(return_value=False, __name__="on_accelerator")
    wrapped = _wrapped_on_accelerator(original)
    assert wrapped(owner, tensor) is expected
    if calls_original:
        original.assert_called_once_with(owner, tensor)
    else:
        original.assert_not_called()


def test_on_accelerator_delegates_return_value_and_rejects_extra_args():
    from types import SimpleNamespace

    original = Mock(return_value=True, __name__="on_accelerator")
    wrapped = _wrapped_on_accelerator(original)
    # Non-MUSA inputs keep the original answer, not a hardcoded False.
    assert wrapped(object(), SimpleNamespace(device="cuda:0")) is True
    original.assert_called_once()
    with pytest.raises(TypeError):
        wrapped(object(), "tensor", "unexpected")
    original.assert_called_once()


def test_on_accelerator_applies_to_class_method(engine, stub_module, monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace

    monkeypatch.setattr(_compat, "distribution_version", lambda name: "0.19.9")

    class StubAccelerator:
        def on_accelerator(self, tensor):
            device_str = str(tensor.device)
            if device_str.startswith("cuda:"):
                return True
            return False

    stub_module("accel_apply_target", StubAccelerator=StubAccelerator)
    spec = next(
        p
        for p in _deepspeed.PATCHES
        if p.id == "deepspeed.accelerator.musa-on-accelerator"
    )
    engine.register(
        [replace(spec, target="accel_apply_target:StubAccelerator.on_accelerator")]
    )
    engine.install()
    assert engine.report()["patches"][0]["status"] == "applied"
    accel = StubAccelerator()
    assert accel.on_accelerator(SimpleNamespace(device="musa:0")) is True
    # Every non-MUSA input keeps the original class's own answer.
    assert accel.on_accelerator(SimpleNamespace(device="cuda:7")) is True
    assert accel.on_accelerator(SimpleNamespace(device="cpu")) is False


@pytest.mark.parametrize(
    "installed,applies",
    [
        ("0.19.2", False),
        ("0.19.3", True),
        ("0.19.3+d9080f7f", True),  # vendor local build inside the 0.19.3 line
        ("0.19.9", True),  # audited: on_accelerator byte-identical across tags
        ("0.20.0", True),  # 0.20.x: four targets method-hash identical across tags
        ("0.20.1", True),
        ("0.20.2", True),
        ("0.20.3", True),  # 2026-12-15 five-version audit /tmp/tma-ds-0203-1215
        ("0.21.0", False),  # unverified future line: conservative boundary
    ],
)
@pytest.mark.parametrize(
    "patch_id",
    [
        "deepspeed.accelerator.musa-on-accelerator",
        "deepspeed.on-device.torchada-constructor-binding",
        "deepspeed.accelerator.musa-visible-devices",
        "deepspeed.accelerator.musa-device-name",
    ],
)
def test_on_accelerator_and_on_device_gate_bounds(
    monkeypatch, installed, applies, patch_id
):
    monkeypatch.setattr(_compat, "distribution_version", lambda name: installed)
    patch = next(p for p in _deepspeed.PATCHES if p.id == patch_id)
    blocked, _ = _compat.check_version_gate(patch.version_gates[0])
    assert blocked is not applies


@pytest.mark.parametrize(
    "package,value",
    [
        ("deepspeed", "0.19.2"),
        ("deepspeed", "0.21.0"),
    ],
)
@pytest.mark.parametrize(
    "patch_id",
    [
        "deepspeed.accelerator.musa-on-accelerator",
        "deepspeed.on-device.torchada-constructor-binding",
        "deepspeed.accelerator.musa-visible-devices",
        "deepspeed.accelerator.musa-device-name",
    ],
)
def test_on_accelerator_and_on_device_gates_reject_before_factory(
    engine, stub_module, monkeypatch, package, value, patch_id
):
    from dataclasses import replace

    versions = {"deepspeed": "0.19.9"}
    versions[package] = value
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    original = object()
    target = stub_module("gate_reject_target", entry=original)
    spec = next(p for p in _deepspeed.PATCHES if p.id == patch_id)
    factory = Mock()
    engine.register([replace(spec, target="gate_reject_target:entry", replace=factory)])
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "skipped"
    assert "does not match" in record["detail"]
    factory.assert_not_called()
    assert target.entry is original


# ---------------------------------------------------------------------------
# deepspeed.on-device.torchada-constructor-binding


def test_on_device_captured_python_function_binds_on_instance_access():
    """The unpatched mechanism: a plain-function class attribute binds."""

    def captured(*args, **kwargs):
        return args

    class OnDevice:
        _orig_torch_empty = captured

    owner = OnDevice()
    bound = owner._orig_torch_empty
    assert getattr(bound, "__self__", None) is owner


def test_on_device_staticmethodizes_captured_python_functions():
    calls = []

    def original_enter(self):
        calls.append(self)
        fn = self._orig_torch_empty
        calls.append(getattr(fn, "__self__", None))
        return "entered"

    def make_captured(name):
        def fn(*args, **kwargs):
            return (name, args, kwargs)

        return fn

    captured = {
        name: make_captured(name)
        for name in (
            "_orig_torch_empty",
            "_orig_torch_zeros",
            "_orig_torch_ones",
            "_orig_torch_full",
        )
    }

    class OnDevice:
        _orig_torch_empty = captured["_orig_torch_empty"]
        _orig_torch_zeros = captured["_orig_torch_zeros"]
        _orig_torch_ones = captured["_orig_torch_ones"]
        _orig_torch_full = captured["_orig_torch_full"]
        __enter__ = _wrapped_on_device(original_enter)

    owner = OnDevice()
    assert owner.__enter__() == "entered"
    for name, fn in captured.items():
        assert isinstance(OnDevice.__dict__[name], staticmethod)
        assert OnDevice.__dict__[name].__func__ is fn
        # Instance access no longer yields a bound method.
        assert getattr(getattr(owner, name), "__self__", None) is None
    assert calls[0] is owner
    assert calls[1] is None  # inside the original __enter__: unbound already
    # Idempotent: a second enter does not rewrap or nest staticmethods.
    owner.__enter__()
    assert (
        OnDevice.__dict__["_orig_torch_empty"].__func__ is captured["_orig_torch_empty"]
    )


def test_on_device_builtin_capture_untouched():
    """Stock torch constructors are C builtins: no match, no rewrite."""

    builtin_sentinel = len

    calls = []

    def original_enter(self):
        calls.append(self)
        return "entered"

    class OnDevice:
        _orig_torch_empty = builtin_sentinel
        _orig_torch_zeros = builtin_sentinel
        _orig_torch_ones = builtin_sentinel
        _orig_torch_full = builtin_sentinel
        __enter__ = _wrapped_on_device(original_enter)

    owner = OnDevice()
    assert owner.__enter__() == "entered"
    for name in (
        "_orig_torch_empty",
        "_orig_torch_zeros",
        "_orig_torch_ones",
        "_orig_torch_full",
    ):
        assert OnDevice.__dict__[name] is builtin_sentinel
    assert calls == [owner]


def test_on_device_applies_to_class_method(engine, stub_module, monkeypatch):
    from dataclasses import replace

    monkeypatch.setattr(_compat, "distribution_version", lambda name: "0.19.9")

    def original_enter(self):
        fn = self._orig_torch_empty
        return ("entered", getattr(fn, "__self__", None))

    def make_captured(name):
        def fn(*args, **kwargs):
            return (name, args, kwargs)

        return fn

    class StubOnDevice:
        _orig_torch_empty = make_captured("empty")
        _orig_torch_zeros = make_captured("zeros")
        _orig_torch_ones = make_captured("ones")
        _orig_torch_full = make_captured("full")
        __enter__ = original_enter

    stub_module("on_device_apply_target", OnDevice=StubOnDevice)
    spec = next(
        p
        for p in _deepspeed.PATCHES
        if p.id == "deepspeed.on-device.torchada-constructor-binding"
    )
    engine.register([replace(spec, target="on_device_apply_target:OnDevice.__enter__")])
    engine.install()
    assert engine.report()["patches"][0]["status"] == "applied"
    owner = StubOnDevice()
    # The patched wrapper runs first (staticmethod repair), then delegates:
    # the original sees self and the captured constructor is already unbound.
    assert owner.__enter__() == ("entered", None)
    assert isinstance(StubOnDevice.__dict__["_orig_torch_empty"], staticmethod)


def test_accelerator_family_registration_counts():
    for patch_id in (
        "deepspeed.accelerator.musa-on-accelerator",
        "deepspeed.on-device.torchada-constructor-binding",
        "deepspeed.accelerator.musa-visible-devices",
        "deepspeed.accelerator.musa-device-name",
    ):
        patch = next(p for p in _deepspeed.PATCHES if p.id == patch_id)
        assert PATCH_SUITES[patch_id] == "deepspeed"
        assert patch.version_gates == ("deepspeed >=0.19.3,<0.21",)


# ---------------------------------------------------------------------------
# deepspeed.accelerator.musa-visible-devices


def _wrapped_visible_devices(original):
    patch = next(
        p
        for p in _deepspeed.PATCHES
        if p.id == "deepspeed.accelerator.musa-visible-devices"
    )
    return patch.replace(original)


@pytest.fixture
def musa_form_stack(monkeypatch):
    """MUSA-form stack for the factory probe: torch.musa bound, no real
    CUDA.  The factory gates on this import-stage shape only; the selector
    names never depend on device availability."""
    from types import SimpleNamespace

    musa = SimpleNamespace(is_available=lambda: True)
    monkeypatch.setattr(torch, "musa", musa, raising=False)
    monkeypatch.setattr(torch._C, "_has_cuda", False)
    return musa


def test_visible_devices_musa_first_and_fresh_list(musa_form_stack):
    original = Mock(
        return_value=["CUDA_VISIBLE_DEVICES"], __name__="visible_devices_envs"
    )
    wrapped = _wrapped_visible_devices(original)
    owner = object()
    names = wrapped(owner)
    assert names == ["MUSA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"]
    assert names is not original.return_value
    original.assert_called_once_with(owner)


def test_visible_devices_names_do_not_flip_on_unavailable_devices(monkeypatch):
    """Deliberate difference from the distributed twin probes: selector
    names are static, so a MUSA-form stack with no usable devices still
    reports both names -- launch must write the MUSA selector even when no
    device is up."""
    from types import SimpleNamespace

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: False), raising=False
    )
    monkeypatch.setattr(torch._C, "_has_cuda", False)
    original = Mock(
        return_value=["CUDA_VISIBLE_DEVICES"], __name__="visible_devices_envs"
    )
    assert _wrapped_visible_devices(original)(object()) == [
        "MUSA_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
    ]
    original.assert_called_once()


def test_visible_devices_factory_declines_without_musa(monkeypatch):
    monkeypatch.delattr(torch, "musa", raising=False)
    assert _wrapped_visible_devices(Mock()) is None


def test_visible_devices_factory_declines_on_real_cuda(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    monkeypatch.setattr(torch._C, "_has_cuda", True)
    assert _wrapped_visible_devices(Mock()) is None


def test_visible_devices_upstream_list_returned_verbatim(musa_form_stack):
    names = ["CUDA_VISIBLE_DEVICES", "MUSA_VISIBLE_DEVICES"]
    original = Mock(return_value=names, __name__="visible_devices_envs")
    wrapped = _wrapped_visible_devices(original)
    assert wrapped(object()) is names
    original.assert_called_once()


def test_visible_devices_double_wrap_idempotent(musa_form_stack):
    original = Mock(
        return_value=["CUDA_VISIBLE_DEVICES"], __name__="visible_devices_envs"
    )
    twice = _wrapped_visible_devices(_wrapped_visible_devices(original))
    assert twice(object()) == ["MUSA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"]
    assert original.call_count == 1


def test_visible_devices_rejects_extra_args_before_original(musa_form_stack):
    original = Mock(
        return_value=["CUDA_VISIBLE_DEVICES"], __name__="visible_devices_envs"
    )
    wrapped = _wrapped_visible_devices(original)
    with pytest.raises(TypeError):
        wrapped(object(), "unexpected")
    original.assert_not_called()


def test_visible_devices_partial_torch_musa_factory_installs(monkeypatch):
    """Factory-probe discipline: the automatic entry's already-imported
    sweep can observe torch.musa as a half-initialized module; the probe
    reads only the binding and torch._C, never a torch.musa attribute."""
    from types import ModuleType

    partial = ModuleType("torch_musa_partial")

    def _missing(name):
        raise AttributeError(f"partial torch_musa has no attribute {name!r}")

    partial.__getattr__ = _missing
    monkeypatch.setattr(torch, "musa", partial, raising=False)
    monkeypatch.setattr(torch._C, "_has_cuda", False)
    original = Mock(
        return_value=["CUDA_VISIBLE_DEVICES"], __name__="visible_devices_envs"
    )
    wrapped = _wrapped_visible_devices(original)
    assert wrapped is not None
    assert wrapped(object()) == ["MUSA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"]


def test_visible_devices_launch_propagation_contract(musa_form_stack):
    """launch.py:172-174 writes joined local ids to every listed name and
    then logs each: both consumers iterate the one patched list, so every
    name the accelerator reports is set on the worker env."""
    current_env = {"CUDA_VISIBLE_DEVICES": "0,1"}

    class StubAccelerator:
        def visible_devices_envs(self):
            return ["CUDA_VISIBLE_DEVICES"]

        def set_visible_devices_envs(self, env, local_accelerator_ids):
            for name in self.visible_devices_envs():
                env[name] = ",".join(map(str, local_accelerator_ids))

    StubAccelerator.visible_devices_envs = _wrapped_visible_devices(
        StubAccelerator.visible_devices_envs
    )
    StubAccelerator().set_visible_devices_envs(current_env, [4, 5])
    assert current_env == {
        "CUDA_VISIBLE_DEVICES": "4,5",
        "MUSA_VISIBLE_DEVICES": "4,5",
    }
    for name in StubAccelerator().visible_devices_envs():
        assert name in current_env


def test_visible_devices_applies_to_class_method(
    engine, stub_module, musa_form_stack, monkeypatch
):
    from dataclasses import replace

    monkeypatch.setattr(_compat, "distribution_version", lambda name: "0.19.9")

    class StubAccelerator:
        def visible_devices_envs(self):
            return ["CUDA_VISIBLE_DEVICES"]

    stub_module("visible_devices_apply_target", StubAccelerator=StubAccelerator)
    spec = next(
        p
        for p in _deepspeed.PATCHES
        if p.id == "deepspeed.accelerator.musa-visible-devices"
    )
    target = "visible_devices_apply_target:StubAccelerator.visible_devices_envs"
    engine.register([replace(spec, target=target)])
    engine.install()
    assert engine.report()["patches"][0]["status"] == "applied"
    assert StubAccelerator().visible_devices_envs() == [
        "MUSA_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
    ]


# ---------------------------------------------------------------------------
# deepspeed.accelerator.musa-device-name


def _wrapped_device_name(original):
    patch = next(
        p
        for p in _deepspeed.PATCHES
        if p.id == "deepspeed.accelerator.musa-device-name"
    )
    return patch.replace(original)


def test_device_name_musa_identity_mirrors_upstream_format(musa_form_stack):
    original = Mock(return_value="cuda", __name__="device_name")
    wrapped = _wrapped_device_name(original)
    owner = object()
    assert wrapped(owner) == "musa"
    assert wrapped(owner, 5) == "musa:5"
    assert wrapped(owner, 0) == "musa:0"


def test_device_name_keyword_form_matches_upstream(musa_form_stack):
    """Upstream declares (self, device_index=None): the keyword call form
    the upstream method accepts must keep working through the wrapper."""
    original = Mock(return_value="cuda", __name__="device_name")
    wrapped = _wrapped_device_name(original)
    assert wrapped(object(), device_index=3) == "musa:3"


def test_device_name_signature_matches_upstream_declaration(musa_form_stack):
    """inspect.signature follows __wrapped__, so read the wrapper's own
    code object: the parameter declaration must be exactly upstream's
    (self, device_index=None), never *args/**kwargs."""
    original = Mock(return_value="cuda", __name__="device_name")
    wrapped = _wrapped_device_name(original)
    params = wrapped.__code__.co_varnames[: wrapped.__code__.co_argcount]
    assert params == ("self", "device_index")
    assert wrapped.__defaults__ == (None,)


def test_device_name_factory_declines_without_musa(monkeypatch):
    monkeypatch.delattr(torch, "musa", raising=False)
    assert _wrapped_device_name(Mock()) is None


def test_device_name_factory_declines_on_real_cuda(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    monkeypatch.setattr(torch._C, "_has_cuda", True)
    assert _wrapped_device_name(Mock()) is None


def test_device_name_identity_stable_without_devices(monkeypatch):
    """Identity is static like the selector names: a MUSA-form stack with
    no usable devices still reports 'musa' -- device_name answers who the
    accelerator is, not whether a device is up."""
    from types import SimpleNamespace

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: False), raising=False
    )
    monkeypatch.setattr(torch._C, "_has_cuda", False)
    original = Mock(return_value="cuda", __name__="device_name")
    assert _wrapped_device_name(original)(object()) == "musa"


def test_device_name_rejects_extra_args_before_original(musa_form_stack):
    original = Mock(return_value="cuda", __name__="device_name")
    wrapped = _wrapped_device_name(original)
    with pytest.raises(TypeError):
        wrapped(object(), 1, 2)
    original.assert_not_called()


def test_device_name_double_wrap_idempotent(musa_form_stack):
    original = Mock(return_value="cuda", __name__="device_name")
    twice = _wrapped_device_name(_wrapped_device_name(original))
    assert twice(object()) == "musa"
    assert twice(object(), 7) == "musa:7"
    assert twice.__name__ == "device_name"


def test_device_name_partial_torch_musa_factory_installs(monkeypatch):
    """Factory-probe discipline: the already-imported sweep can observe
    torch.musa as a half-initialized module; the probe reads only the
    binding and torch._C, never a torch.musa attribute."""
    from types import ModuleType

    partial = ModuleType("torch_musa_partial")

    def _missing(name):
        raise AttributeError(f"partial torch_musa has no attribute {name!r}")

    partial.__getattr__ = _missing
    monkeypatch.setattr(torch, "musa", partial, raising=False)
    monkeypatch.setattr(torch._C, "_has_cuda", False)
    original = Mock(return_value="cuda", __name__="device_name")
    wrapped = _wrapped_device_name(original)
    assert wrapped is not None
    assert wrapped(object()) == "musa"
    assert wrapped(object(), 2) == "musa:2"


def test_device_name_does_not_consult_upstream_identity(musa_form_stack):
    """Unlike the selector-name wrapper (which reads upstream's list), the
    identity wrapper never calls the 'cuda'-returning original: the answer
    comes from the stack form, and upstream's spelling is exactly the
    defect being repaired."""
    original = Mock(return_value="cuda", __name__="device_name")
    wrapped = _wrapped_device_name(original)
    assert wrapped(object()) == "musa"
    assert wrapped(object(), 1) == "musa:1"
    original.assert_not_called()


def test_device_name_flatten_assertion_contract(musa_form_stack):
    """test_stage2_flatten_on_gpu.py:433-435 derives the expected
    flat-buffer device type from device_name() and compares it to
    flat.device.type: on a MUSA-form stack the bridge produces 'musa'
    tensors, so the patched identity must equal the tensor device type the
    creation side (.to('musa')) actually yields."""
    from types import SimpleNamespace

    class StubAccelerator:
        def device_name(self, device_index=None):
            if device_index is None:
                return "cuda"
            return f"cuda:{device_index}"

    StubAccelerator.device_name = _wrapped_device_name(StubAccelerator.device_name)
    device_type = StubAccelerator().device_name()
    flat = SimpleNamespace(device=SimpleNamespace(type="musa"))
    assert (
        flat.device.type == device_type
    ), f"Flat buffer 0 must be on {device_type}, got {flat.device}"
    # Indexed answers keep the creation-side "<type>:<index>" spelling; the
    # plain test process never imports torch_musa, so torch.device cannot
    # parse "musa:3" here and the format itself is the wrapper's contract.
    indexed = StubAccelerator().device_name(3)
    assert indexed == f"{device_type}:3"


def test_device_name_applies_to_class_method(
    engine, stub_module, musa_form_stack, monkeypatch
):
    from dataclasses import replace

    monkeypatch.setattr(_compat, "distribution_version", lambda name: "0.19.9")

    class StubAccelerator:
        def device_name(self, device_index=None):
            if device_index is None:
                return "cuda"
            return f"cuda:{device_index}"

    stub_module("device_name_apply_target", StubAccelerator=StubAccelerator)
    spec = next(
        p
        for p in _deepspeed.PATCHES
        if p.id == "deepspeed.accelerator.musa-device-name"
    )
    target = "device_name_apply_target:StubAccelerator.device_name"
    engine.register([replace(spec, target=target)])
    engine.install()
    assert engine.report()["patches"][0]["status"] == "applied"
    assert StubAccelerator().device_name() == "musa"
    assert StubAccelerator().device_name(2) == "musa:2"


@pytest.fixture
def musa_form_stack_fork_loaded(monkeypatch):
    """torchada registers the 'musa' runtime module during its first
    import, so the fork must be imported while torch.musa still holds its
    real binding; after the swap the factory probes see the SimpleNamespace
    form and the wrapper's first fork-routed call hits the sys.modules
    cache instead of re-running the registration."""
    import importlib
    from types import SimpleNamespace

    importlib.import_module("torchada")

    musa = SimpleNamespace(is_available=lambda: True)
    monkeypatch.setattr(torch, "musa", musa, raising=False)
    monkeypatch.setattr(torch._C, "_has_cuda", False)
    return musa


def _jit_patch(patch_id):
    return next(p for p in _deepspeed.PATCHES if p.id == patch_id)


STOCK_LOAD_PARAMS = [
    "name",
    "sources",
    "extra_cflags",
    "extra_cuda_cflags",
    "extra_sycl_cflags",
    "extra_ldflags",
    "extra_include_paths",
    "build_directory",
    "verbose",
    "with_cuda",
    "with_sycl",
    "is_python_module",
    "is_standalone",
    "keep_intermediates",
]

FORWARDED_PARAMS = [
    p for p in STOCK_LOAD_PARAMS if p not in ("extra_sycl_cflags", "with_sycl")
]


def _record_stock_load(result="stock-result"):
    calls = []

    def load(
        name,
        sources,
        extra_cflags=None,
        extra_cuda_cflags=None,
        extra_sycl_cflags=None,
        extra_ldflags=None,
        extra_include_paths=None,
        build_directory=None,
        verbose=False,
        with_cuda=None,
        with_sycl=None,
        is_python_module=True,
        is_standalone=False,
        keep_intermediates=True,
    ):
        calls.append(dict(locals()))
        calls[-1].pop("calls")
        calls[-1].pop("result")
        return result

    return load, calls


def _record_fork_load(result="fork-result"):
    calls = []

    def load(
        name,
        sources,
        extra_cflags=None,
        extra_cuda_cflags=None,
        extra_ldflags=None,
        extra_include_paths=None,
        build_directory=None,
        verbose=False,
        with_cuda=None,
        is_python_module=True,
        is_standalone=False,
        keep_intermediates=True,
    ):
        calls.append(dict(locals()))
        calls[-1].pop("calls")
        calls[-1].pop("result")
        return result

    return load, calls


def test_musa_extension_load_factory_applies_while_torch_importing(
    monkeypatch, musa_form_stack
):
    """The deferred-import design must apply at the torch body import
    boundary (trigger="import"): the engine has no retry that would
    re-run a factory that declined there, so a wrapper is returned even
    while torch.__spec__._initializing is still True."""
    import torch.utils.cpp_extension as ce

    monkeypatch.setattr(torch.__spec__, "_initializing", True)
    wrapped = _jit_patch("deepspeed.jit.musa-extension-loader").replace(ce.load)
    assert wrapped is not None
    assert wrapped is not ce.load


def test_musa_extension_load_factory_declines_without_musa(monkeypatch):
    import torch.utils.cpp_extension as ce

    monkeypatch.delattr(torch, "musa", raising=False)
    assert _jit_patch("deepspeed.jit.musa-extension-loader").replace(ce.load) is None


def test_musa_extension_load_factory_declines_without_fork(
    monkeypatch, musa_form_stack
):
    import importlib.util

    import torch.utils.cpp_extension as ce

    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name, *args, **kwargs):
        if name == "torchada":
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    assert _jit_patch("deepspeed.jit.musa-extension-loader").replace(ce.load) is None


def test_musa_extension_load_stock_route_defers_fork_import(
    monkeypatch, musa_form_stack
):
    """Stock-routed calls never touch the fork: any torchada import while
    serving the stock route (factory probe or wrapper body) fails the
    test outright."""
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torchada" or name.startswith("torchada."):
            raise AssertionError(f"unexpected torchada import: {name!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    stock_load, stock_calls = _record_stock_load()
    wrapped = _jit_patch("deepspeed.jit.musa-extension-loader").replace(stock_load)
    assert wrapped is not None
    assert wrapped(name="cpuop", sources=["op.cpp"], with_cuda=False) == "stock-result"
    assert len(stock_calls) == 1
    assert stock_calls[0]["with_cuda"] is False


def test_musa_extension_load_factory_declines_on_stock_signature_drift(
    musa_form_stack_fork_loaded,
):
    def stunted_load(name, sources):
        raise AssertionError

    assert (
        _jit_patch("deepspeed.jit.musa-extension-loader").replace(stunted_load) is None
    )


def test_musa_extension_load_fork_signature_drift_raises_on_first_call(
    monkeypatch, musa_form_stack_fork_loaded
):
    """A fork loader that stops accepting the forwarded names fails the
    first bridged call loudly (TrainingMusaAdaptorError) instead of the
    factory silently declining or the call silently falling back to
    stock."""
    from torchada.utils import cpp_extension as fork_ce

    def stunted_load(name, sources):
        raise AssertionError

    monkeypatch.setattr(fork_ce, "load", stunted_load)
    stock_load, stock_calls = _record_stock_load()
    wrapped = _jit_patch("deepspeed.jit.musa-extension-loader").replace(stock_load)
    assert wrapped is not None
    with pytest.raises(TrainingMusaAdaptorError):
        wrapped(name="op", sources=["a.cu"], with_cuda=True)
    assert stock_calls == []


def test_musa_extension_load_signature_matches_stock(musa_form_stack_fork_loaded):
    import inspect

    import torch.utils.cpp_extension as ce

    wrapped = _jit_patch("deepspeed.jit.musa-extension-loader").replace(ce.load)
    assert wrapped is not None
    assert wrapped is not ce.load
    params = [
        p.name
        for p in inspect.signature(wrapped, follow_wrapped=False).parameters.values()
    ]
    assert params == STOCK_LOAD_PARAMS


def test_musa_extension_load_forwards_cuda_false_to_stock(
    monkeypatch, musa_form_stack_fork_loaded
):
    from torchada.utils import cpp_extension as fork_ce

    fork_load, fork_calls = _record_fork_load()
    monkeypatch.setattr(fork_ce, "load", fork_load)
    stock_load, stock_calls = _record_stock_load()
    wrapped = _jit_patch("deepspeed.jit.musa-extension-loader").replace(stock_load)
    assert (
        wrapped(
            name="op",
            sources=["a.cu"],
            extra_cflags=["-g"],
            with_cuda=False,
            keep_intermediates=False,
        )
        == "stock-result"
    )
    assert fork_calls == []
    assert len(stock_calls) == 1
    assert stock_calls[0] == {
        "name": "op",
        "sources": ["a.cu"],
        "extra_cflags": ["-g"],
        "extra_cuda_cflags": None,
        "extra_sycl_cflags": None,
        "extra_ldflags": None,
        "extra_include_paths": None,
        "build_directory": None,
        "verbose": False,
        "with_cuda": False,
        "with_sycl": None,
        "is_python_module": True,
        "is_standalone": False,
        "keep_intermediates": False,
    }


def test_musa_extension_load_forwards_sycl_requests_to_stock(
    monkeypatch, musa_form_stack_fork_loaded
):
    from torchada.utils import cpp_extension as fork_ce

    fork_load, fork_calls = _record_fork_load()
    monkeypatch.setattr(fork_ce, "load", fork_load)
    stock_load, stock_calls = _record_stock_load()
    wrapped = _jit_patch("deepspeed.jit.musa-extension-loader").replace(stock_load)
    wrapped(name="op", sources=["a.cpp"], with_sycl=True)
    wrapped(name="op", sources=["a.cpp"], extra_sycl_cflags=["-fsycl"])
    assert fork_calls == []
    assert len(stock_calls) == 2
    assert stock_calls[0]["with_sycl"] is True
    assert stock_calls[1]["extra_sycl_cflags"] == ["-fsycl"]


def test_musa_extension_load_forwards_musa_form_to_fork(
    monkeypatch, musa_form_stack_fork_loaded
):
    from torchada.utils import cpp_extension as fork_ce

    fork_load, fork_calls = _record_fork_load()
    monkeypatch.setattr(fork_ce, "load", fork_load)
    stock_load, stock_calls = _record_stock_load()
    wrapped = _jit_patch("deepspeed.jit.musa-extension-loader").replace(stock_load)
    assert (
        wrapped(
            name="op",
            sources=["a.cu"],
            extra_cuda_cflags=["-O3"],
            build_directory="/tmp/build",
            verbose=True,
            with_cuda=True,
            is_standalone=True,
            keep_intermediates=False,
        )
        == "fork-result"
    )
    assert stock_calls == []
    assert len(fork_calls) == 1
    assert list(fork_calls[0]) == FORWARDED_PARAMS
    assert fork_calls[0]["keep_intermediates"] is False
    assert fork_calls[0]["is_standalone"] is True
    assert fork_calls[0]["with_cuda"] is True


def test_musa_extension_load_forwards_pure_cpp_to_stock(
    monkeypatch, musa_form_stack_fork_loaded
):
    from torchada.utils import cpp_extension as fork_ce

    fork_load, fork_calls = _record_fork_load()
    monkeypatch.setattr(fork_ce, "load", fork_load)
    stock_load, stock_calls = _record_stock_load()
    wrapped = _jit_patch("deepspeed.jit.musa-extension-loader").replace(stock_load)
    sources = ["ops/csrc/adam/cpu_adam.cpp", "ops/csrc/adam/cpu_adam_impl.cpp"]
    assert (
        wrapped(name="cpu_adam", sources=sources, extra_cflags=["-fopenmp"])
        == "stock-result"
    )
    assert fork_calls == []
    assert len(stock_calls) == 1
    assert stock_calls[0] == {
        "name": "cpu_adam",
        "sources": sources,
        "extra_cflags": ["-fopenmp"],
        "extra_cuda_cflags": None,
        "extra_sycl_cflags": None,
        "extra_ldflags": None,
        "extra_include_paths": None,
        "build_directory": None,
        "verbose": False,
        "with_cuda": None,
        "with_sycl": None,
        "is_python_module": True,
        "is_standalone": False,
        "keep_intermediates": True,
    }


def _nvcc_original(result="stock-nvcc-flags"):
    def nvcc_args(self):
        return result

    nvcc_args.__qualname__ = "CUDAOpBuilder.nvcc_args"
    return nvcc_args


def _musa_builder_self(archs=()):
    self = Mock()
    self.build_for_cpu = False
    self.is_rocm_pytorch.return_value = False
    self.compute_capability_args.return_value = list(archs)
    return self


def test_musa_nvcc_args_declines_without_musa(monkeypatch):
    monkeypatch.delattr(torch, "musa", raising=False)
    assert _jit_patch("deepspeed.jit.musa-nvcc-args").replace(_nvcc_original()) is None


def test_musa_nvcc_args_declines_on_foreign_qualname(musa_form_stack):
    original = _nvcc_original()
    original.__qualname__ = "SomeOther.nvcc_args"
    assert _jit_patch("deepspeed.jit.musa-nvcc-args").replace(original) is None


def test_musa_nvcc_args_declines_on_signature_drift(musa_form_stack):
    def original(self, extra):
        raise AssertionError

    original.__qualname__ = "CUDAOpBuilder.nvcc_args"
    assert _jit_patch("deepspeed.jit.musa-nvcc-args").replace(original) is None


def test_musa_nvcc_args_build_for_cpu_delegates(musa_form_stack):
    original = _nvcc_original()
    wrapped = _jit_patch("deepspeed.jit.musa-nvcc-args").replace(original)
    self = _musa_builder_self()
    self.build_for_cpu = True
    assert wrapped(self) == "stock-nvcc-flags"
    self.compute_capability_args.assert_not_called()


def test_musa_nvcc_args_rocm_delegates(musa_form_stack):
    original = _nvcc_original()
    wrapped = _jit_patch("deepspeed.jit.musa-nvcc-args").replace(original)
    self = _musa_builder_self()
    self.is_rocm_pytorch.return_value = True
    assert wrapped(self) == "stock-nvcc-flags"
    self.compute_capability_args.assert_not_called()


def test_musa_nvcc_args_flag_shape_without_cuda_probe(musa_form_stack, monkeypatch):
    monkeypatch.delenv("DS_NVCC_THREADS", raising=False)
    monkeypatch.delenv("DS_DEBUG_CUDA_BUILD", raising=False)
    wrapped = _jit_patch("deepspeed.jit.musa-nvcc-args").replace(_nvcc_original())
    args = wrapped(_musa_builder_self(archs=["arch=compute_31"]))
    assert "-O3" in args
    assert "--use_fast_math" in args
    assert "-U__CUDA_NO_HALF_OPERATORS__" in args
    assert "-U__CUDA_NO_HALF_CONVERSIONS__" in args
    assert "-U__CUDA_NO_HALF2_OPERATORS__" in args
    assert not any(a.startswith("--threads=") for a in args)
    assert args[-1] == "arch=compute_31"
    major, minor = torch.__version__.split(".")[:2]
    expected_std = "-std=c++20" if (int(major), int(minor)) >= (2, 12) else "-std=c++17"
    assert expected_std in args


def test_musa_nvcc_args_ignores_ds_nvcc_threads(monkeypatch, musa_form_stack):
    """DS_NVCC_THREADS fed the stock nvcc-only --threads=N flag, which mcc
    (clang-14 family) rejects; the replacement leaves thread-count decisions
    to the compiler driver."""
    monkeypatch.setenv("DS_NVCC_THREADS", "3")
    wrapped = _jit_patch("deepspeed.jit.musa-nvcc-args").replace(_nvcc_original())
    args = wrapped(_musa_builder_self())
    assert not any(a.startswith("--threads=") for a in args)


def test_musa_nvcc_args_debug_build_flag(musa_form_stack, monkeypatch):
    wrapped = _jit_patch("deepspeed.jit.musa-nvcc-args").replace(_nvcc_original())
    monkeypatch.setenv("DS_DEBUG_CUDA_BUILD", "1")
    assert "--ptxas-options=-v" in wrapped(_musa_builder_self())
    monkeypatch.setenv("DS_DEBUG_CUDA_BUILD", "0")
    assert "--ptxas-options=-v" not in wrapped(_musa_builder_self())


def test_musa_nvcc_args_wraps_metadata(musa_form_stack):
    import inspect

    original = _nvcc_original()
    wrapped = _jit_patch("deepspeed.jit.musa-nvcc-args").replace(original)
    assert wrapped is not None
    assert wrapped.__name__ == "nvcc_args"
    params = [
        p.name
        for p in inspect.signature(wrapped, follow_wrapped=False).parameters.values()
    ]
    assert params == ["self"]


def _cc_original():
    seen = []

    def compute_capability_args(self, cross_compile_archs=None):
        seen.append(cross_compile_archs)
        return "stock-arch-flags"

    compute_capability_args.__qualname__ = "CUDAOpBuilder.compute_capability_args"
    return compute_capability_args, seen


def test_musa_compute_capability_args_declines_without_musa(monkeypatch):
    monkeypatch.delattr(torch, "musa", raising=False)
    original, _ = _cc_original()
    assert (
        _jit_patch("deepspeed.jit.musa-compute-capability-args").replace(original)
        is None
    )


def test_musa_compute_capability_args_declines_on_foreign_qualname(musa_form_stack):
    original, _ = _cc_original()
    original.__qualname__ = "SomeOther.compute_capability_args"
    assert (
        _jit_patch("deepspeed.jit.musa-compute-capability-args").replace(original)
        is None
    )


def test_musa_compute_capability_args_declines_on_signature_drift(musa_form_stack):
    def original(self, cross_compile=None):
        raise AssertionError

    original.__qualname__ = "CUDAOpBuilder.compute_capability_args"
    assert (
        _jit_patch("deepspeed.jit.musa-compute-capability-args").replace(original)
        is None
    )


def test_musa_compute_capability_args_build_for_cpu_delegates(musa_form_stack):
    original, seen = _cc_original()
    wrapped = _jit_patch("deepspeed.jit.musa-compute-capability-args").replace(original)
    self = Mock()
    self.build_for_cpu = True
    assert wrapped(self, ["8.0;8.6"]) == "stock-arch-flags"
    assert seen == [["8.0;8.6"]]


def test_musa_compute_capability_args_rocm_delegates(musa_form_stack):
    original, seen = _cc_original()
    wrapped = _jit_patch("deepspeed.jit.musa-compute-capability-args").replace(original)
    self = Mock()
    self.build_for_cpu = False
    self.is_rocm_pytorch.return_value = True
    assert wrapped(self, ["9.0"]) == "stock-arch-flags"
    assert seen == [["9.0"]]


def test_musa_compute_capability_args_musa_returns_empty_without_probes(
    musa_form_stack,
):
    """The stock three-source probe plus RaggedUtilsBuilder's cc[0] >= 6
    filter prunes MUSA cc (3, 1) to an empty list and raises; the
    replacement answers [] without touching any device probe, including
    when the caller supplies cross_compile_archs explicitly."""
    original, seen = _cc_original()
    wrapped = _jit_patch("deepspeed.jit.musa-compute-capability-args").replace(original)
    self = Mock()
    self.build_for_cpu = False
    self.is_rocm_pytorch.return_value = False
    assert wrapped(self) == []
    assert wrapped(self, cross_compile_archs=["8.0;8.6"]) == []
    assert seen == []
    assert {call[0] for call in self.method_calls} == {"is_rocm_pytorch"}


def _cc_v2_original(result="stock-arch-flags"):
    def compute_capability_args(self):
        return result

    compute_capability_args.__qualname__ = "CUDAOpBuilder.compute_capability_args"
    return compute_capability_args


def _mismatch_original():
    def assert_no_cuda_mismatch():
        return False

    assert_no_cuda_mismatch.__qualname__ = "assert_no_cuda_mismatch"
    return assert_no_cuda_mismatch


@pytest.mark.parametrize(
    "patch_id,original",
    [
        ("deepspeed.jit.musa-extension-loader", lambda: _record_stock_load()[0]),
        ("deepspeed.jit.musa-nvcc-args", _nvcc_original),
        ("deepspeed.jit.musa-compute-capability-args", lambda: _cc_original()[0]),
        ("deepspeed.jit.musa-nvcc-args-v2", _nvcc_original),
        ("deepspeed.jit.musa-compute-capability-args-v2", _cc_v2_original),
        ("deepspeed.jit.musa-cuda-mismatch-bypass", _mismatch_original),
    ],
)
def test_jit_keeps_native_cuda_toolchain_with_musa_binding(
    patch_id, original, musa_form_stack, monkeypatch
):
    monkeypatch.setattr(torch._C, "_has_cuda", True)
    assert _jit_patch(patch_id).replace(original()) is None


@pytest.mark.parametrize(
    "patch_id,qualified_name",
    [
        ("deepspeed.jit.musa-nvcc-args-v2", "CUDAOpBuilder.nvcc_args"),
        (
            "deepspeed.jit.musa-compute-capability-args-v2",
            "CUDAOpBuilder.compute_capability_args",
        ),
    ],
)
@pytest.mark.parametrize("original", [lambda *, self: None, lambda self=None: None])
def test_musa_jit_v2_refuses_incompatible_self(
    patch_id, qualified_name, original, musa_form_stack, monkeypatch
):
    monkeypatch.setattr(original, "__qualname__", qualified_name)
    assert _jit_patch(patch_id).replace(original) is None


def test_musa_nvcc_args_v2_declines_without_musa(monkeypatch):
    monkeypatch.delattr(torch, "musa", raising=False)
    assert (
        _jit_patch("deepspeed.jit.musa-nvcc-args-v2").replace(_nvcc_original()) is None
    )


def test_musa_nvcc_args_v2_declines_on_foreign_qualname(musa_form_stack):
    original = _nvcc_original()
    original.__qualname__ = "SomeOther.nvcc_args"
    assert _jit_patch("deepspeed.jit.musa-nvcc-args-v2").replace(original) is None


def test_musa_nvcc_args_v2_declines_on_signature_drift(musa_form_stack):
    def original(self, extra):
        raise AssertionError

    original.__qualname__ = "CUDAOpBuilder.nvcc_args"
    assert _jit_patch("deepspeed.jit.musa-nvcc-args-v2").replace(original) is None


def test_musa_nvcc_args_v2_no_build_for_cpu_branch(musa_form_stack):
    """The 0.20.1+ contract removed build_for_cpu; unlike the v1 wrapper,
    a truthy attribute on the stub must not short-circuit into the stock
    path because nothing on this contract reads it anymore."""
    wrapped = _jit_patch("deepspeed.jit.musa-nvcc-args-v2").replace(_nvcc_original())
    self = _musa_builder_self(archs=["arch=compute_31"])
    self.build_for_cpu = True
    args = wrapped(self)
    assert args[-1] == "arch=compute_31"
    self.compute_capability_args.assert_called_once_with()


def test_musa_nvcc_args_v2_rocm_delegates(musa_form_stack):
    original = _nvcc_original()
    wrapped = _jit_patch("deepspeed.jit.musa-nvcc-args-v2").replace(original)
    self = _musa_builder_self()
    self.is_rocm_pytorch.return_value = True
    assert wrapped(self) == "stock-nvcc-flags"
    self.compute_capability_args.assert_not_called()


def test_musa_nvcc_args_v2_flag_shape_without_cuda_probe(musa_form_stack, monkeypatch):
    monkeypatch.delenv("DS_NVCC_THREADS", raising=False)
    monkeypatch.delenv("DS_DEBUG_CUDA_BUILD", raising=False)
    wrapped = _jit_patch("deepspeed.jit.musa-nvcc-args-v2").replace(_nvcc_original())
    self = _musa_builder_self(archs=["arch=compute_31"])
    args = wrapped(self)
    assert "-O3" in args
    assert "--use_fast_math" in args
    assert "-U__CUDA_NO_HALF_OPERATORS__" in args
    assert "-U__CUDA_NO_HALF_CONVERSIONS__" in args
    assert "-U__CUDA_NO_HALF2_OPERATORS__" in args
    assert not any(a.startswith("--threads=") for a in args)
    assert args[-1] == "arch=compute_31"
    self.compute_capability_args.assert_called_once_with()
    major, minor = torch.__version__.split(".")[:2]
    expected_std = "-std=c++20" if (int(major), int(minor)) >= (2, 12) else "-std=c++17"
    assert expected_std in args


def test_musa_nvcc_args_v2_ignores_ds_nvcc_threads(monkeypatch, musa_form_stack):
    """DS_NVCC_THREADS fed the stock nvcc-only --threads=N flag, which mcc
    (clang-14 family) rejects; the replacement leaves thread-count
    decisions to the compiler driver."""
    monkeypatch.setenv("DS_NVCC_THREADS", "3")
    wrapped = _jit_patch("deepspeed.jit.musa-nvcc-args-v2").replace(_nvcc_original())
    args = wrapped(_musa_builder_self())
    assert not any(a.startswith("--threads=") for a in args)


def test_musa_nvcc_args_v2_debug_build_flag(musa_form_stack, monkeypatch):
    wrapped = _jit_patch("deepspeed.jit.musa-nvcc-args-v2").replace(_nvcc_original())
    monkeypatch.setenv("DS_DEBUG_CUDA_BUILD", "1")
    assert "--ptxas-options=-v" in wrapped(_musa_builder_self())
    monkeypatch.setenv("DS_DEBUG_CUDA_BUILD", "0")
    assert "--ptxas-options=-v" not in wrapped(_musa_builder_self())


def test_musa_nvcc_args_v2_wraps_metadata(musa_form_stack):
    import inspect

    original = _nvcc_original()
    wrapped = _jit_patch("deepspeed.jit.musa-nvcc-args-v2").replace(original)
    assert wrapped is not None
    assert wrapped.__name__ == "nvcc_args"
    params = [
        p.name
        for p in inspect.signature(wrapped, follow_wrapped=False).parameters.values()
    ]
    assert params == ["self"]


def test_musa_compute_capability_args_v2_declines_without_musa(monkeypatch):
    monkeypatch.delattr(torch, "musa", raising=False)
    assert (
        _jit_patch("deepspeed.jit.musa-compute-capability-args-v2").replace(
            _cc_v2_original()
        )
        is None
    )


def test_musa_compute_capability_args_v2_declines_on_foreign_qualname(musa_form_stack):
    original = _cc_v2_original()
    original.__qualname__ = "SomeOther.compute_capability_args"
    assert (
        _jit_patch("deepspeed.jit.musa-compute-capability-args-v2").replace(original)
        is None
    )


def test_musa_compute_capability_args_v2_declines_on_old_contract_signature(
    musa_form_stack,
):
    """0.19.9 and 0.20.0 still carry the cross_compile_archs parameter;
    the v2 factory must refuse that tree so only the v1 family fits it."""
    original, _ = _cc_original()
    assert (
        _jit_patch("deepspeed.jit.musa-compute-capability-args-v2").replace(original)
        is None
    )


def test_musa_compute_capability_args_v2_declines_on_signature_drift(musa_form_stack):
    def original(self, extra):
        raise AssertionError

    original.__qualname__ = "CUDAOpBuilder.compute_capability_args"
    assert (
        _jit_patch("deepspeed.jit.musa-compute-capability-args-v2").replace(original)
        is None
    )


def test_musa_compute_capability_args_v2_rocm_delegates(musa_form_stack):
    original = _cc_v2_original(result="stock-arch-flags")
    wrapped = _jit_patch("deepspeed.jit.musa-compute-capability-args-v2").replace(
        original
    )
    self = Mock()
    self.is_rocm_pytorch.return_value = True
    assert wrapped(self) == "stock-arch-flags"


def test_musa_compute_capability_args_v2_musa_returns_empty_without_probes(
    musa_form_stack,
):
    """The 0.20.1+ body keeps the whole probe chain and the cc[0] >= 6
    filter still prunes MUSA cc (3, 1) to an empty list and raises; the
    v2 replacement answers [] under the new (self) signature without
    touching any device probe."""
    wrapped = _jit_patch("deepspeed.jit.musa-compute-capability-args-v2").replace(
        _cc_v2_original()
    )
    self = Mock()
    self.is_rocm_pytorch.return_value = False
    assert wrapped(self) == []
    assert {call[0] for call in self.method_calls} == {"is_rocm_pytorch"}


def test_musa_cuda_mismatch_bypass_declines_without_musa(monkeypatch):
    monkeypatch.delattr(torch, "musa", raising=False)
    assert (
        _jit_patch("deepspeed.jit.musa-cuda-mismatch-bypass").replace(
            _mismatch_original()
        )
        is None
    )


def test_musa_cuda_mismatch_bypass_declines_on_foreign_qualname(musa_form_stack):
    original = _mismatch_original()
    original.__qualname__ = "SomeOther.assert_no_cuda_mismatch"
    assert (
        _jit_patch("deepspeed.jit.musa-cuda-mismatch-bypass").replace(original) is None
    )


def test_musa_cuda_mismatch_bypass_declines_on_old_contract_signature(
    musa_form_stack,
):
    """0.19.9 still passes the builder name (name=""); the bypass only
    fits the 0.20.1+ no-argument module-level assert site."""

    def original(name=""):
        raise AssertionError

    original.__qualname__ = "assert_no_cuda_mismatch"
    assert (
        _jit_patch("deepspeed.jit.musa-cuda-mismatch-bypass").replace(original) is None
    )


def test_musa_cuda_mismatch_bypass_returns_stock_success_value(musa_form_stack):
    import inspect

    original = _mismatch_original()
    wrapped = _jit_patch("deepspeed.jit.musa-cuda-mismatch-bypass").replace(original)
    assert wrapped is not None
    assert wrapped() is True
    assert wrapped.__name__ == "assert_no_cuda_mismatch"
    assert list(inspect.signature(wrapped, follow_wrapped=False).parameters) == []


def _run_ds_ignore_probe(preset):
    import os
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import os;"
        "import training_musa_adaptor.patches.deepspeed;"
        "print(os.environ.get('DS_IGNORE_CUDA_DETECTION'))"
    )
    env = dict(os.environ)
    env.pop("DS_IGNORE_CUDA_DETECTION", None)
    if preset is not None:
        env["DS_IGNORE_CUDA_DETECTION"] = preset
    env["PYTHONPATH"] = (
        str(Path(__file__).resolve().parents[1] / "src")
        + os.pathsep
        + env.get("PYTHONPATH", "")
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_ds_ignore_cuda_detection_defaults_on_for_deepspeed_module():
    result = _run_ds_ignore_probe(preset=None)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip().endswith("1")


def test_ds_ignore_cuda_detection_respects_explicit_value():
    result = _run_ds_ignore_probe(preset="0")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip().endswith("0")


@pytest.mark.parametrize(
    "value,applies",
    [
        ("0.19.2", False),
        ("0.19.3", True),
        ("0.19.3+3791c4da", True),
        ("0.19.9", True),
        ("0.20.0", False),
        ("0.20.1", False),  # v1 hands the 0.20.1+ tree to the -v2 family
    ],
)
def test_musa_jit_gate_bounds(monkeypatch, value, applies):
    monkeypatch.setattr(
        _compat,
        "distribution_version",
        lambda name: value if name == "deepspeed" else "2.13.0.post1",
    )
    patch = _jit_patch("deepspeed.jit.musa-nvcc-args")
    blocked, _ = _compat.check_version_gate(patch.version_gates[0])
    assert blocked is not applies


@pytest.mark.parametrize(
    "value,applies",
    [
        ("0.19.9", False),  # the v1 family owns the old contract
        ("0.20.0", False),  # documented gap: nvcc_args drift, unexecuted
        ("0.20.1", True),
        ("0.20.3", True),
        ("0.21.0", False),  # unverified future line: conservative boundary
    ],
)
@pytest.mark.parametrize(
    "patch_id",
    [
        "deepspeed.jit.musa-nvcc-args-v2",
        "deepspeed.jit.musa-nvcc-args-v2.top-level-op-builder",
        "deepspeed.jit.musa-compute-capability-args-v2",
        "deepspeed.jit.musa-compute-capability-args-v2.top-level-op-builder",
        "deepspeed.jit.musa-cuda-mismatch-bypass",
        "deepspeed.jit.musa-cuda-mismatch-bypass.top-level-op-builder",
    ],
)
def test_musa_jit_v2_gate_bounds(monkeypatch, value, applies, patch_id):
    monkeypatch.setattr(
        _compat,
        "distribution_version",
        lambda name: value if name == "deepspeed" else "2.13.0.post1",
    )
    patch = _jit_patch(patch_id)
    blocked, _ = _compat.check_version_gate(patch.version_gates[0])
    assert blocked is not applies


def test_musa_jit_patch_registration_metadata():
    """The loader bridge targets a torch module and carries no deepspeed
    clause (its contract is enforced by the factory's signature probes);
    the four v1 builder-side entries share the >=0.19.3,<0.20 family gate
    and the six v2 entries the >=0.20.1,<0.21 one, each pairing the
    top-level/deepspeed.ops module instances with one factory."""
    loader = _jit_patch("deepspeed.jit.musa-extension-loader")
    assert not loader.version_gates
    base_nvcc = _jit_patch("deepspeed.jit.musa-nvcc-args")
    top_nvcc = _jit_patch("deepspeed.jit.musa-nvcc-args.top-level-op-builder")
    base_cc = _jit_patch("deepspeed.jit.musa-compute-capability-args")
    top_cc = _jit_patch(
        "deepspeed.jit.musa-compute-capability-args.top-level-op-builder"
    )
    for patch in (base_nvcc, top_nvcc, base_cc, top_cc):
        assert patch.version_gates == ("deepspeed >=0.19.3,<0.20",)
    assert base_nvcc.target != top_nvcc.target
    assert base_nvcc.replace is top_nvcc.replace
    assert base_cc.target != top_cc.target
    assert base_cc.replace is top_cc.replace
    v2_nvcc = _jit_patch("deepspeed.jit.musa-nvcc-args-v2")
    v2_top_nvcc = _jit_patch("deepspeed.jit.musa-nvcc-args-v2.top-level-op-builder")
    v2_cc = _jit_patch("deepspeed.jit.musa-compute-capability-args-v2")
    v2_top_cc = _jit_patch(
        "deepspeed.jit.musa-compute-capability-args-v2.top-level-op-builder"
    )
    v2_bypass = _jit_patch("deepspeed.jit.musa-cuda-mismatch-bypass")
    v2_top_bypass = _jit_patch(
        "deepspeed.jit.musa-cuda-mismatch-bypass.top-level-op-builder"
    )
    for patch in (
        v2_nvcc,
        v2_top_nvcc,
        v2_cc,
        v2_top_cc,
        v2_bypass,
        v2_top_bypass,
    ):
        assert patch.version_gates == ("deepspeed >=0.20.1,<0.21",)
    assert v2_nvcc.target != v2_top_nvcc.target
    assert v2_nvcc.replace is v2_top_nvcc.replace
    assert v2_cc.target != v2_top_cc.target
    assert v2_cc.replace is v2_top_cc.replace
    assert v2_bypass.target != v2_top_bypass.target
    assert v2_bypass.replace is v2_top_bypass.replace
    assert v2_nvcc.replace is not base_nvcc.replace
    assert v2_bypass.target != v2_nvcc.target
    assert v2_bypass.target != v2_cc.target


@pytest.mark.parametrize(
    "patch_id,version,applies",
    [
        ("deepspeed.inference-v2.musa-blas-linear", "0.19.2", False),
        ("deepspeed.inference-v2.musa-blas-linear", "0.19.3rc1", False),
        ("deepspeed.inference-v2.musa-blas-linear", "0.19.3+vendor", True),
        ("deepspeed.inference-v2.musa-blas-linear", "0.19.9", True),
        ("deepspeed.inference-v2.musa-blas-linear", "0.20.0", True),
        ("deepspeed.inference-v2.musa-blas-linear", "0.20.3", True),
        ("deepspeed.inference-v2.musa-blas-linear", "0.21.0", False),
        ("deepspeed.zero.musa-quant-reduce-fallback", "0.19.2", False),
        ("deepspeed.zero.musa-quant-reduce-fallback", "0.19.3rc1", False),
        ("deepspeed.zero.musa-quant-reduce-fallback", "0.19.3+vendor", True),
        ("deepspeed.zero.musa-quant-reduce-fallback", "0.19.9", True),
        ("deepspeed.zero.musa-quant-reduce-fallback", "0.20.0", True),
        ("deepspeed.zero.musa-quant-reduce-fallback", "0.20.3", True),
        ("deepspeed.zero.musa-quant-reduce-fallback", "0.21.0", False),
        ("deepspeed.fp16.musa-initial-gradient-device", "0.19.2", False),
        ("deepspeed.fp16.musa-initial-gradient-device", "0.19.3rc1", False),
        ("deepspeed.fp16.musa-initial-gradient-device", "0.19.3+vendor", True),
        ("deepspeed.fp16.musa-initial-gradient-device", "0.19.9", True),
        ("deepspeed.fp16.musa-initial-gradient-device", "0.20.0", False),
        ("deepspeed.fp16.musa-initial-gradient-device", "0.21.0", False),
    ],
)
def test_ds_runtime_repair_gate(
    engine, stub_module, monkeypatch, patch_id, version, applies
):
    from dataclasses import replace

    patch = next(p for p in _deepspeed.PATCHES if p.id == patch_id)
    monkeypatch.setattr(_compat, "distribution_version", lambda name: version)
    expected_gates = {
        "deepspeed.inference-v2.musa-blas-linear": ("deepspeed >=0.19.3,<0.21",),
        "deepspeed.zero.musa-quant-reduce-fallback": ("deepspeed >=0.19.3,<0.21",),
        "deepspeed.fp16.musa-initial-gradient-device": ("deepspeed >=0.19.3,<0.20",),
    }
    assert patch.version_gates == expected_gates[patch_id]
    original = object()
    target = stub_module("ds_candidate_gate", operation=original)
    factory = Mock()
    engine.register(
        [replace(patch, target="ds_candidate_gate:operation", replace=factory)]
    )
    engine.install()
    (record,) = engine.report()["patches"]
    if applies:
        factory.assert_called_once_with(original)
        assert record["status"] == "applied"
        assert target.operation is factory.return_value
    else:
        factory.assert_not_called()
        assert record["status"] == "skipped"
        assert "does not match" in record["detail"]
        assert target.operation is original


@pytest.mark.parametrize(
    "factory",
    [
        _deepspeed.replace_blas_lib_linear,
        _deepspeed.replace_quant_reduce_fallback,
        _deepspeed.replace_unfused_initial_gradients,
    ],
)
def test_ds_runtime_repair_declines_foreign_target(monkeypatch, factory):
    monkeypatch.setattr(torch, "musa", object(), raising=False)

    class Foreign:
        pass

    assert factory(Foreign) is None
    monkeypatch.delattr(torch, "musa")
    assert factory(Foreign) is None
