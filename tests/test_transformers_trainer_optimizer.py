"""Trainer optimizer selection preserves explicit providers and CPU offload."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.transformers import trainer_optimizer as patch


@pytest.mark.parametrize("descriptor", [False, True])
def test_musa_fused_selection_preserves_parameters(stub_module, descriptor):
    provider = object()
    stub_module("torch_musa.optim", FusedAdamW=provider)
    kwargs = {"fused": True, "lr": 0.01, "betas": (0.9, 0.99), "eps": 1e-8}
    original = Mock(return_value=(torch.optim.AdamW, kwargs))
    wrapped = patch.replace_optimizer_selection(
        staticmethod(original) if descriptor else original
    )
    if descriptor:
        assert isinstance(wrapped, staticmethod)
        wrapped = wrapped.__func__
    args = SimpleNamespace(
        optim="adamw_torch_fused",
        device=SimpleNamespace(type="musa"),
        deepspeed={"zero_optimization": {"offload_optimizer": None}},
    )
    model = object()
    selected, parameters = wrapped(args, model)
    assert selected is provider
    assert parameters == {k: v for k, v in kwargs.items() if k != "fused"}
    assert kwargs["fused"] is True
    original.assert_called_once_with(args, model=model)


@pytest.mark.parametrize(
    "case",
    [
        "cpu",
        "unfused",
        "custom",
        "offload",
        "nvme",
        "capture",
        "differentiable",
        "unknown",
        "tensor_beta",
        "invalid_betas",
    ],
)
def test_unadapted_requests_retain_original_result(case):
    args = SimpleNamespace(
        optim="adamw_torch_fused", device=SimpleNamespace(type="musa")
    )
    cls = torch.optim.AdamW
    kwargs = {"fused": True, "lr": 0.01}
    if case == "cpu":
        args.device = torch.device("cpu")
    elif case == "unfused":
        args.optim = "adamw_torch"
        kwargs.pop("fused")
    elif case == "custom":
        cls = object()
    elif case in ("offload", "nvme"):
        args.hf_deepspeed_config = SimpleNamespace(
            config={
                "zero_optimization": {
                    "offload_optimizer": {
                        "device": "cpu" if case == "offload" else "nvme"
                    }
                }
            }
        )
    elif case == "capture":
        kwargs["capturable"] = True
    elif case == "differentiable":
        kwargs["differentiable"] = True
    elif case == "unknown":
        kwargs["foreach"] = False
    elif case == "tensor_beta":
        kwargs["betas"] = (torch.tensor(0.9), 0.999)
    elif case == "invalid_betas":
        kwargs["betas"] = (0.9,)
    result = (cls, kwargs)
    assert (
        patch.replace_optimizer_selection(lambda args, model=None: result)(args)
        is result
    )


def test_selector_failure_is_not_retried():
    failure = RuntimeError("selector failure")
    original = Mock(side_effect=failure)
    with pytest.raises(RuntimeError) as caught:
        patch.replace_optimizer_selection(original)(object())
    assert caught.value is failure
    assert original.call_count == 1


@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("transformers", "5.16.0", False),
        ("transformers", "5.16.1", True),
        ("transformers", "5.19.0", True),
        ("transformers", "5.20.0", False),
        ("torch", "2.8.0", False),
        ("torch", "2.9.0.post1", True),
        ("torch", "2.9.1", False),
        ("torch-musa", "2.7.1", False),
        ("torch-musa", "2.9.0.post1", True),
        ("torch-musa", "2.9.1", False),
    ],
)
def test_selection_gates(engine, stub_module, monkeypatch, package, version, allowed):
    from training_musa_adaptor._engine import compat

    versions = {
        "transformers": "5.16.1",
        "torch": "2.9.0.post1",
        "torch-musa": "2.9.0.post1",
    }
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    before, after = object(), object()
    target = stub_module("trainer_optimizer_gate", selection=before)
    factory = Mock(return_value=after)
    engine.register(
        [
            replace(
                patch.PATCHES[0],
                target="trainer_optimizer_gate:selection",
                replace=factory,
            )
        ]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.selection is after
        factory.assert_called_once_with(before)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.selection is before
        factory.assert_not_called()


@pytest.mark.musa
def test_updates_and_fresh_process_resume(tmp_path):
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env
    from training_musa_adaptor._engine import compat

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    for gate in patch.PATCHES[0].version_gates:
        blocked, reason = compat.check_version_gate(gate)
        if blocked:
            pytest.skip(reason)
    checkpoint = tmp_path / "optimizer.pt"
    script = Path(__file__).with_name("trainer_adamw_smoke.py")
    for mode, location in (("save", "cpu"), ("resume", "cpu"), ("resume", "musa")):
        result = subprocess.run(
            [
                sys.executable,
                str(script),
                mode,
                str(checkpoint),
                "--map-location",
                location,
            ],
            env=integration_env(),
            capture_output=True,
            text=True,
            timeout=180,
        )
        if result.returncode == 77:
            pytest.skip("no MUSA device")
        assert result.returncode == 0, result.stdout + result.stderr
        assert f"ADAMW {mode.upper()}:" in result.stdout
