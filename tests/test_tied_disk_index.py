"""Disk aliases must describe real tied parameters and real safe-file metadata."""

import types
from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from tests.conftest import integration_env
from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches.transformers import model_loading as patch


@pytest.fixture
def setup_index(monkeypatch):
    monkeypatch.setattr(
        torch, "musa", types.SimpleNamespace(is_available=lambda: True), raising=False
    )
    monkeypatch.setattr(torch.version, "cuda", None)
    model = torch.nn.Module()
    model.embed = torch.nn.Embedding(4, 3)
    model.head = torch.nn.Linear(3, 4, bias=False)
    model.head.weight = model.embed.weight
    model.all_tied_weights_keys = {"head.weight": "embed.weight"}
    mapping = {"embed": "disk", "head": "disk", "other": 0}
    index = {
        "embed.weight": {
            "safetensors_file": "canonical.safetensors",
            "weight_name": "embed.weight",
            "dtype": "float32",
        }
    }
    calls = []

    def original(
        model, hf_quantizer, device_map, offload_folder, offload_index, offload_buffers
    ):
        calls.append(
            (
                model,
                hf_quantizer,
                device_map,
                offload_folder,
                offload_index,
                offload_buffers,
            )
        )
        return offload_index

    original = types.FunctionType(
        original.__code__,
        dict(
            original.__globals__,
            get_device=lambda mapping, name: mapping.get(
                name, mapping.get(name.split(".")[0])
            ),
        ),
        closure=original.__closure__,
    )
    return types.SimpleNamespace(
        original=original,
        model=model,
        mapping=mapping,
        index=index,
        call=patch.replace_tied_disk_index(original),
        calls=calls,
    )


def test_missing_alias_reuses_source_without_mutating_inputs(setup_index):
    s = setup_index
    params = list(s.model.parameters())
    result = s.call(s.model, None, s.mapping, "folder", s.index, False)
    assert result is not s.index and result["head.weight"] == s.index["embed.weight"]
    assert result["head.weight"] is not s.index["embed.weight"]
    assert list(s.index) == ["embed.weight"]
    assert s.calls == [(s.model, None, s.mapping, "folder", result, False)]
    assert (
        list(s.model.parameters()) == params
        and s.model.head.weight is s.model.embed.weight
    )
    assert s.mapping == {"embed": "disk", "head": "disk", "other": 0}


@pytest.mark.parametrize(
    "case",
    [
        "cpu_only",
        "existing",
        "untied",
        "source_missing",
        "raw_memmap",
        "target_cpu",
        "source_cpu",
        "quantized",
        "missing_parameter",
    ],
)
def test_unproven_aliases_keep_original_index(setup_index, case):
    s = setup_index
    quantizer = None
    if case == "cpu_only":
        s.mapping["other"] = "cpu"
    elif case == "existing":
        s.index["head.weight"] = {
            "safetensors_file": "owned.safetensors",
            "weight_name": "custom",
        }
    elif case == "untied":
        s.model.head.weight = torch.nn.Parameter(s.model.embed.weight.detach().clone())
    elif case == "source_missing":
        s.index = {"unrelated": {}}
    elif case == "raw_memmap":
        s.index["embed.weight"] = {"dtype": "float32", "shape": [4, 3]}
    elif case == "target_cpu":
        s.mapping["head"] = "cpu"
    elif case == "source_cpu":
        s.mapping["embed"] = "cpu"
    elif case == "quantized":
        quantizer = object()
    elif case == "missing_parameter":
        s.model.all_tied_weights_keys = {"absent.weight": "embed.weight"}
        s.mapping["absent"] = "disk"
    assert (
        s.call(
            model=s.model,
            hf_quantizer=quantizer,
            device_map=s.mapping,
            offload_folder="folder",
            offload_index=s.index,
            offload_buffers=True,
        )
        is s.index
    )
    assert len(s.calls) == 1


@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("transformers", "5.16.0", False),
        ("transformers", "5.16.1rc1", False),
        ("transformers", "5.16.1", True),
        ("transformers", "5.16.1+vendor", True),
        ("transformers", "5.17.0", True),
        ("transformers", "5.19.0", True),
        ("transformers", "5.20.0", False),
        ("accelerate", "1.11.0", False),
        ("accelerate", "1.13.0", True),
        ("accelerate", "1.14.0", True),
        ("accelerate", "1.15.0", True),
        ("accelerate", "1.16.0", False),
        ("torch-musa", "2.7.2", True),
        ("torch-musa", "2.8.0", False),
        ("torch-musa", "2.9.0.post1", True),
        ("torch-musa", "2.9.1", False),
        ("torch-musa", "2.10.0", False),
    ],
)
def test_tied_index_gate(engine, stub_module, monkeypatch, package, version, allowed):
    versions = {"transformers": "5.16.1", "accelerate": "1.12.0", "torch-musa": "2.7.1"}
    versions[package] = version
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    target = stub_module("tied_index_gate", dispatch=object())
    old, new = target.dispatch, object()
    factory = Mock(return_value=new)
    spec = next(
        p for p in patch.PATCHES if p.id == "transformers.loading.tied-disk-index"
    )
    engine.register([replace(spec, target="tied_index_gate:dispatch", replace=factory)])
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.dispatch is new
        factory.assert_called_once_with(old)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.dispatch is old
        factory.assert_not_called()


@pytest.mark.musa
def test_real_single_file_alias_loading():
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = Path(__file__).with_name("tied_disk_index_smoke.py")
    env = integration_env()
    result = subprocess.run(
        [sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode == 77:
        pytest.skip("no visible MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"status": "passed"' in result.stdout


@pytest.mark.parametrize("reason", ["unavailable", "cuda_build"])
def test_factory_rejects_other_execution_stacks(setup_index, monkeypatch, reason):
    if reason == "unavailable":
        monkeypatch.setattr(torch.musa, "is_available", lambda: False)
    else:
        monkeypatch.setattr(torch.version, "cuda", "12.0")
    assert patch.replace_tied_disk_index(setup_index.original) is None
