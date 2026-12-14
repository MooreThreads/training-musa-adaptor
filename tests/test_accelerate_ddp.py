"""DDP policy before construction; never infer intent from handler defaults."""

import importlib
import inspect
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.accelerate import ddp as patch


def test_explicit_and_caller_values_preserved_before_capability_check(monkeypatch):
    check = Mock(
        side_effect=AssertionError("must not inspect device for explicit values")
    )
    monkeypatch.setattr(patch, "_musa_full_ddp", check)
    for options, caller in [
        ({"gradient_as_bucket_view": False}, {}),
        ({"gradient_as_bucket_view": True}, {}),
        ({}, {"kwargs_handlers": []}),
        ({}, {"kwargs_handlers": None}),
        ({}, {"fsdp_plugin": object()}),
        ({}, {"deepspeed_plugin": object()}),
        ({}, {"parallelism_config": object()}),
    ]:
        constructor = Mock(return_value=object())
        result = patch.make_handler(object(), constructor, options, caller)
        assert result is constructor.return_value
        constructor.assert_called_once_with(**options)
    check.assert_not_called()


def test_default_injection_and_errors(monkeypatch):
    monkeypatch.setattr(patch, "_musa_full_ddp", lambda _: True)
    options = {"find_unused_parameters": True}
    constructor = Mock(return_value=object())
    patch.make_handler(object(), constructor, options, {})
    constructor.assert_called_once_with(
        find_unused_parameters=True, gradient_as_bucket_view=True
    )
    assert options == {"find_unused_parameters": True}
    failure = RuntimeError("constructor failure")
    constructor = Mock(side_effect=failure)
    with pytest.raises(RuntimeError) as caught:
        patch.make_handler(object(), constructor, options, {})
    assert caught.value is failure and constructor.call_count == 1


def test_cpu_unknown_and_non_ddp_not_eligible():
    args = SimpleNamespace(
        parallel_mode=SimpleNamespace(value="distributed"), world_size=2
    )
    for model in (
        None,
        torch.nn.Linear(4, 4),
        torch.nn.Identity(),
        SimpleNamespace(parameters=lambda: iter([])),
    ):
        assert not patch._musa_full_ddp(SimpleNamespace(args=args, model=model))


@pytest.mark.parametrize(
    "source",
    [
        "def _build_accelerator_args(self, **kwargs):\n    return {}\n",
        "def _build_accelerator_args(self, **kwargs):\n    return DistributedDataParallelKwargs(gradient_as_bucket_view=False)\n",
        "def _build_accelerator_args(self, **kwargs):\n    a = DistributedDataParallelKwargs(**ddp_kwargs)\n    return DistributedDataParallelKwargs(**ddp_kwargs)\n",
    ],
)
def test_unknown_constructor_contract_declines(source, fake_package, monkeypatch):
    module_name = fake_package("unknown_ddp_constructor", source)
    original = importlib.import_module(module_name)._build_accelerator_args
    original.__module__ = "transformers.trainer"
    monkeypatch.setattr(patch, "distribution_version", lambda _: "known")
    assert patch.replace_build_accelerator_args(original) is None


def test_metadata_contract_and_rewritten_actual_signature(fake_package, monkeypatch):
    name = fake_package(
        "trainer_ddp_contract",
        """
        from typing import Any
        def DistributedDataParallelKwargs(**kwargs):
            return kwargs
        def _build_accelerator_args(self, **kwargs) -> dict[str, Any]:
            ddp_kwargs = dict(self.options)
            args = dict(kwargs)
            args["kwargs_handlers"] = [DistributedDataParallelKwargs(**ddp_kwargs)]
            self.calls += 1
            return args
    """,
    )
    module = importlib.import_module(name)
    original = module._build_accelerator_args
    original.__module__ = "transformers.trainer"
    monkeypatch.setattr(patch, "distribution_version", lambda _: "known")
    monkeypatch.setattr(patch, "_musa_full_ddp", lambda _: True)
    modified = patch.replace_build_accelerator_args(original)
    assert modified is not None
    assert inspect.signature(modified, follow_wrapped=False) == inspect.signature(
        original, follow_wrapped=False
    )
    assert (
        modified.__code__.co_argcount == 1
        and modified.__code__.co_flags & inspect.CO_VARKEYWORDS
    )
    assert modified.__globals__ is original.__globals__
    trainer = SimpleNamespace(options={}, calls=0)
    assert modified(trainer)["kwargs_handlers"] == [{"gradient_as_bucket_view": True}]
    trainer.options = {"gradient_as_bucket_view": False}
    assert modified(trainer)["kwargs_handlers"] == [{"gradient_as_bucket_view": False}]
    trainer.options = {}
    # Upstream replaces this input; the patch preserves that behavior exactly.
    assert modified(trainer, kwargs_handlers=["custom"])["kwargs_handlers"] == [{}]
    with pytest.raises(TypeError):
        modified(trainer, 1)
    assert trainer.calls == 3
    from training_musa_adaptor.patches.llamafactory import fp8

    monkeypatch.setattr(fp8, "_board", lambda: True)
    trainer.args = SimpleNamespace(fp8=False)
    both = fp8.replace_constructor_arguments(modified)
    assert both(trainer)["kwargs_handlers"] == [{"gradient_as_bucket_view": True}]
    assert both(trainer, kwargs_handlers=["custom"])["kwargs_handlers"] == [{}]
    trainer.options = {"gradient_as_bucket_view": False}
    assert both(trainer)["kwargs_handlers"] == [{"gradient_as_bucket_view": False}]
    assert (
        patch.replace_build_accelerator_args(
            fp8.replace_constructor_arguments(original)
        )
        is None
    )
    for missing in ("transformers", "accelerate", "torch-musa"):
        monkeypatch.setattr(
            patch,
            "distribution_version",
            lambda name, missing=missing: None if name == missing else "known",
        )
        assert patch.replace_build_accelerator_args(original) is None


@pytest.mark.parametrize(
    "hf,acc,musa,allowed",
    [
        ("5.2.0", "1.12.0", "2.9.0", False),
        ("5.3.0rc1", "1.12.0", "2.9.0", False),
        ("5.3.0", "1.1.0", "2.9.0", True),
        ("5.16.1+vendor", "1.12.0", "2.9.0.post1", True),
        ("5.17.0", "1.12.0", "2.9.0", True),
        ("5.18.0rc1", "1.12.0", "2.9.0", False),
        ("5.18.0", "1.12.0", "2.9.0", False),
        ("5.16.1", "1.0.1", "2.9.0", False),
        ("5.16.1", "1.13.0", "2.9.0", True),
        ("5.16.1", "1.15.0", "2.9.0", True),
        ("5.16.1", "1.16.0", "2.9.0", True),
        ("5.16.1", "1.17.0", "2.9.0", False),
        ("5.16.1", "1.12.0", "2.9.1", True),
    ],
)
def test_gate_binding(hf, acc, musa, allowed, engine, stub_module, monkeypatch):
    from training_musa_adaptor._engine import compat

    monkeypatch.setattr(
        compat,
        "distribution_version",
        {"transformers": hf, "accelerate": acc, "torch-musa": musa}.get,
    )
    original = Mock()
    cls = type("Trainer", (), {"_build_accelerator_args": original})
    stub_module("transformers.trainer", Trainer=cls)
    factory = Mock(return_value=object())
    engine.register((replace(patch.PATCHES[0], replace=factory),))
    engine.install()
    row = engine.report()["patches"][0]
    if allowed:
        assert row["status"] == "applied"
        factory.assert_called_once_with(original)
        engine.uninstall()
    else:
        assert row["status"] == "skipped" and "does not match" in row["detail"]
        factory.assert_not_called()
    assert cls._build_accelerator_args is original


@pytest.mark.integration
@pytest.mark.musa
@pytest.mark.parametrize("world", [2, 8])
def test_real_bucket_views_updates_and_new_process_resume(world, tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env

    if os.environ.get("TMA_RUN_INTEGRATION") != "1":
        pytest.skip("set TMA_RUN_INTEGRATION=1 with 2/8 MUSA devices")
    env = integration_env(
        {"TORCH_DEVICE_BACKEND_AUTOLOAD": "0", "TRAINING_MUSA_ADAPTOR_AUTOLOAD": "0"}
    )
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={world}",
        str(Path(__file__).with_name("accelerate_ddp_musa_smoke.py")),
    ]
    for label, extra in (
        ("enabled", []),
        ("baseline", ["--baseline"]),
        ("resumed", ["--resume", str(tmp_path / "enabled")]),
        ("baseline-resumed", ["--baseline", "--resume", str(tmp_path / "baseline")]),
    ):
        result = subprocess.run(
            command + ["--output", str(tmp_path / label)] + extra,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stdout.count('"status": "ACCELERATE_DDP_PASS"') == world
    for rank in range(world):
        expected = torch.load(
            tmp_path / "enabled" / f"final-{rank}.pt",
            map_location="cpu",
            weights_only=False,
        )
        for label in ("baseline",):
            actual = torch.load(
                tmp_path / label / f"final-{rank}.pt",
                map_location="cpu",
                weights_only=False,
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        resumed = torch.load(
            tmp_path / "resumed" / f"final-{rank}.pt",
            map_location="cpu",
            weights_only=False,
        )
        native_resumed = torch.load(
            tmp_path / "baseline-resumed" / f"final-{rank}.pt",
            map_location="cpu",
            weights_only=False,
        )
        # Native MCCL/DDP eight-rank resume itself differs slightly from an
        # uninterrupted run (measured with this patch disabled). Preserve the
        # native restart contract exactly, instead of requiring this patch to
        # fix native restart rounding (its precise kernel/collective cause is
        # not established). RNG must still match
        # the uninterrupted execution exactly.
        torch.testing.assert_close(resumed, native_resumed, rtol=0, atol=0)
        for key in ("cpu_rng", "musa_rng", "scheduler"):
            torch.testing.assert_close(resumed[key], expected[key], rtol=0, atol=0)
        if world == 2:
            torch.testing.assert_close(resumed, expected, rtol=0, atol=0)
