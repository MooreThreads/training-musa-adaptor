"""Selection boundaries for the DeepSpeed campaign follow-up patches."""

import importlib
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from training_musa_adaptor._engine import AttrPatch, compat
from training_musa_adaptor.patches import deepspeed


@pytest.mark.parametrize(
    "patch_id,package,lower,upper",
    [
        (
            "deepspeed.func.musa-batched-threshold-backward",
            "torch-musa",
            "2.13",
            "2.14",
        ),
        ("deepspeed.tensor-factory.pickle-name", "torchada", "0.1.112", "0.1.122"),
        ("deepspeed.accelerator.explicit-musa", "deepspeed", "0.19.3", "0.21"),
        ("deepspeed.accelerator.supported-musa", "deepspeed", "0.19.3", "0.21"),
    ],
)
def test_campaign_gate(
    engine, fake_package, monkeypatch, patch_id, package, lower, upper
):
    patch = next(p for p in deepspeed.PATCHES if p.id == patch_id)
    assert patch.version_gates[0].split()[0].replace("_", "-") == package
    for version, blocked in (
        (lower + "rc1", True),
        (lower + "+vendor", False),
        (upper, True),
    ):
        monkeypatch.setattr(compat, "distribution_version", Mock(return_value=version))
        assert compat.check_version_gate(patch.version_gates[0])[0] == blocked

    # A rejected gate must take effect before resolving the attribute or
    # invoking any registration code. Exercise both declaration types.
    factory = Mock()
    module_name = fake_package("ds_followup_outside_gate", "executed = True")
    if isinstance(patch, AttrPatch):
        target = replace(
            patch, target=module_name + ":absent", replace=factory, requires=()
        )
    else:
        target = replace(patch, trigger=module_name, run=factory)
    engine.register([target])
    engine.install()
    module = importlib.import_module(module_name)
    (record,) = engine.report()["patches"]
    assert record["status"] == "skipped" and "does not match" in record["detail"]
    factory.assert_not_called()
    assert not hasattr(module, "absent")


@pytest.mark.parametrize(
    "version,blocked",
    [
        ("0.1.111", True),
        ("0.1.120", False),
        ("0.1.121", False),
        ("0.1.121+musa", False),
        ("0.1.121.post1", False),
        ("0.1.122rc1", True),
    ],
)
def test_tensor_pickle_gate(monkeypatch, version, blocked):
    patch = next(
        p for p in deepspeed.PATCHES if p.id == "deepspeed.tensor-factory.pickle-name"
    )
    monkeypatch.setattr(compat, "distribution_version", lambda _: version)
    assert compat.check_version_gate(patch.version_gates[0])[0] is blocked


@pytest.mark.parametrize(
    "patch_id",
    [
        "deepspeed.accelerator.explicit-musa",
        "deepspeed.accelerator.supported-musa",
        "deepspeed.accelerator.musa-fp16-capability",
        "deepspeed.lr-scheduler.zero-warmup",
        "deepspeed.lr-scheduler.zero-warmup-initial-lr",
        "deepspeed.fused-adam.local-musa-apex",
        "deepspeed.fused-adam.local-musa-apex.top-level-op-builder",
        "deepspeed.fused-adam.local-musa-apex.cpu-op-builder",
    ],
)
def test_0203_accepts_accelerator_scheduler_and_adam(monkeypatch, patch_id):
    versions = {"deepspeed": "0.20.3+vendor", "apex": "0.1"}
    monkeypatch.setattr(compat, "distribution_version", versions.__getitem__)
    spec = next(p for p in deepspeed.PATCHES if p.id == patch_id)
    for gate in spec.version_gates:
        blocked, reason = compat.check_version_gate(gate)
        assert not blocked, reason


def test_supported_list_requires_selector(engine, stub_module, monkeypatch):
    selector, predicate = (
        next(p for p in deepspeed.PATCHES if p.id == name)
        for name in (
            "deepspeed.accelerator.explicit-musa",
            "deepspeed.accelerator.supported-musa",
        )
    )
    original = ["cuda", "cpu"]
    target = stub_module(
        "ds_identity", get_accelerator=Mock(), SUPPORTED_ACCELERATOR_LIST=original
    )
    monkeypatch.setattr(compat, "distribution_version", lambda name: "0.19.9")
    engine.register(
        [
            replace(
                selector, target="ds_identity:get_accelerator", replace=lambda f: None
            ),
            replace(predicate, target="ds_identity:SUPPORTED_ACCELERATOR_LIST"),
        ]
    )
    engine.install()
    record = next(p for p in engine.report()["patches"] if p["id"] == predicate.id)
    assert record["status"] == "skipped" and selector.id in record["detail"]
    assert target.SUPPORTED_ACCELERATOR_LIST is original
    assert deepspeed.include_musa_accelerator(original) == ["cuda", "cpu", "musa"]
    assert original == ["cuda", "cpu"]


def test_foreign_tensor_wrapper_declines(stub_module):
    def unrelated():
        pass

    stub_module("torch", tensor=unrelated)
    stub_module("torchada._patch", _wrap_factory_function=lambda f: f)
    assert deepspeed.repair_tensor_pickle_name() is False


def test_missing_musa_dispatch_declines(stub_module):
    stub_module("torch", _C=SimpleNamespace(_dispatch_dump=lambda op: ""))
    assert deepspeed.install_batched_threshold() is False


@pytest.mark.musa
def test_deepspeed_followup_hardware():
    import os
    import signal
    import subprocess
    import sys
    from contextlib import suppress
    from importlib import metadata
    from pathlib import Path

    from packaging.specifiers import SpecifierSet

    for package, spec in (
        ("torch-musa", ">=2.13,<2.14"),
        ("deepspeed", ">=0.19.3,<0.21"),
        ("torchada", ">=0.1.112,<0.1.122"),
    ):
        try:
            version = metadata.version(package)
        except metadata.PackageNotFoundError:
            pytest.skip(f"{package} missing")
        if version not in SpecifierSet(spec):
            pytest.skip(f"{package} {version} outside acceptance range")
    script = Path(__file__).with_name("deepspeed_followup_smoke.py")
    env = dict(
        os.environ,
        TORCH_DEVICE_BACKEND_AUTOLOAD="1",
        TRAINING_MUSA_ADAPTOR_AUTOLOAD="1",
        DS_ACCELERATOR="musa",
    )
    # The smoke starts its own workers. On timeout, reap the entire group.
    with subprocess.Popen(
        [sys.executable, str(script)], env=env, start_new_session=True
    ) as proc:
        try:
            rc = proc.wait(timeout=480)
        finally:
            if proc.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
    if rc == 77:
        pytest.skip("no visible MUSA device")
    assert rc == 0, f"{script.name} failed with exit code {rc}; see worker output"
