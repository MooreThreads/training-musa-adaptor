"""Raw FP8 payload transport, metadata ownership and native I/O errors."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.transformers import fp8_offload as patch


@pytest.fixture
def io():
    from accelerate.utils.offload import load_offloaded_weight, offload_weight

    return patch.replace_writer(inspect_original(offload_weight)), patch.replace_reader(
        inspect_original(load_offloaded_weight)
    )


def inspect_original(function):
    import inspect

    return inspect.unwrap(function)


@pytest.mark.parametrize("name", patch._NAMES)
@pytest.mark.parametrize("layout", ["matrix", "transpose", "slice", "scalar"])
def test_all_payload_bits_and_layouts(io, tmp_path, name, layout):
    write, read = io
    dtype = getattr(torch, name, None)
    if dtype is None:
        original = Mock(return_value=object())
        info = {"dtype": name, "shape": [1]}
        assert patch.replace_reader(original)("file", info) is original.return_value
        original.assert_called_once_with("file", info)
        return
    payload = torch.arange(256, dtype=torch.int16).to(torch.uint8).reshape(16, 16)
    if layout == "transpose":
        payload = payload.t()
    elif layout == "slice":
        payload = payload[:, ::2]
    elif layout == "scalar":
        payload = payload[7, 15]
    value = payload.view(dtype)
    before = payload.clone()
    index = {"other": {"dtype": "float32", "shape": [1]}}
    assert write(value, "weight", tmp_path, index=index) is index
    assert index["weight"] == {"dtype": name, "shape": list(value.shape)}
    info = dict(index["weight"])
    restored = read(tmp_path / "weight.dat", info)
    assert restored.dtype == dtype and restored.shape == value.shape
    assert torch.equal(restored.view(torch.uint8), payload)
    assert torch.equal(payload, before)
    assert info == index["weight"]
    assert index["other"] == {"dtype": "float32", "shape": [1]}
    assert (
        tmp_path / "weight.dat"
    ).read_bytes() == payload.contiguous().numpy().tobytes()


def test_none_index_and_native_dtype(io, tmp_path):
    write, read = io
    value = torch.tensor([1.0, 2.0]).to(torch.float8_e4m3fn)
    assert write(value, "raw", tmp_path) is None
    restored = read(tmp_path / "raw.dat", {"dtype": "float8_e4m3fn", "shape": [2]})
    assert torch.equal(restored.view(torch.uint8), value.view(torch.uint8))
    value = torch.tensor([1.0, -2.0], dtype=torch.bfloat16)
    index = write(value, "bf16", tmp_path, index={})
    assert index["bf16"]["dtype"] == "bfloat16"
    torch.testing.assert_close(
        read(tmp_path / "bf16.dat", index["bf16"]), value, rtol=0, atol=0
    )


def test_writer_failure_does_not_publish_wrong_dtype(tmp_path):
    failure = OSError("storage failure")
    original = Mock(side_effect=failure)
    write = patch.replace_writer(original)
    index = {"existing": {}}
    with pytest.raises(OSError) as caught:
        write(torch.zeros(2).to(torch.float8_e4m3fn), "weight", tmp_path, index=index)
    assert caught.value is failure
    original.assert_called_once()
    assert index == {"existing": {}}


def test_unsupported_inputs_delegate_unchanged(tmp_path):
    marker = object()
    original = Mock(return_value=marker)
    write = patch.replace_writer(original)
    for value in (
        torch.ones(2),
        torch.empty(0).to(torch.float8_e4m3fn),
        torch.ones(2).to(torch.float8_e4m3fn).requires_grad_(),
    ):
        assert write(value, "weight", tmp_path) is marker
        original.assert_called_with(value, "weight", tmp_path, index=None)
    read = patch.replace_reader(original)
    info = {"dtype": [("field", "float32")], "shape": [1]}
    assert read("file", info) is marker
    original.assert_called_with("file", info)


def test_missing_file_preserves_error(io, tmp_path):
    _, read = io
    with pytest.raises(FileNotFoundError):
        read(tmp_path / "missing.dat", {"dtype": "float8_e4m3fn", "shape": [4]})


def test_writer_requires_reader(engine, stub_module, monkeypatch):
    from training_musa_adaptor._engine import compat

    versions = {"accelerate": "1.12.0", "torch": "2.7.1", "torch-musa": "2.7.1"}
    monkeypatch.setattr(compat, "distribution_version", lambda name: versions[name])
    target = stub_module("fp8_io_target", read=object(), write=object())
    before = target.write
    factory = Mock()
    engine.register(
        [
            replace(
                patch.PATCHES[0],
                target="fp8_io_target:read",
                replace=lambda original: None,
            ),
            replace(patch.PATCHES[1], target="fp8_io_target:write", replace=factory),
        ]
    )
    engine.install()
    assert target.write is before
    records = {r["id"]: r for r in engine.report()["patches"]}
    assert records[patch.PATCHES[1].id]["status"] == "skipped"
    assert "requires applied companion" in records[patch.PATCHES[1].id]["detail"]
    factory.assert_not_called()


@pytest.mark.parametrize(
    "package,version",
    [
        ("accelerate", "1.11.0"),
        ("accelerate", "1.15.0"),
        ("torch", "2.8.0"),
        ("torch-musa", "2.8.0"),
    ],
)
def test_gate_refuses_both_io_patches(
    engine, stub_module, monkeypatch, package, version
):
    from training_musa_adaptor._engine import compat

    versions = {"accelerate": "1.12.0", "torch": "2.7.1", "torch-musa": "2.7.1"}
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", lambda name: versions[name])
    target = stub_module("fp8_io_gate", read=object(), write=object())
    before = (target.read, target.write)
    factory = Mock()
    engine.register(
        [
            replace(patch.PATCHES[0], target="fp8_io_gate:read", replace=factory),
            replace(patch.PATCHES[1], target="fp8_io_gate:write", replace=factory),
        ]
    )
    engine.install()
    assert all(r["status"] == "skipped" for r in engine.report()["patches"])
    assert (target.read, target.write) == before
    factory.assert_not_called()


@pytest.mark.parametrize("version", ["1.12.0", "1.13.0", "1.14.0"])
def test_gate_applies_both_io_patches(engine, stub_module, monkeypatch, version):
    from training_musa_adaptor._engine import compat

    versions = {"accelerate": version, "torch": "2.7.1", "torch-musa": "2.7.1"}
    monkeypatch.setattr(compat, "distribution_version", lambda name: versions[name])
    target = stub_module("fp8_io_gate_ok", read=object(), write=object())
    old = (target.read, target.write)
    new = (object(), object())
    factory = Mock(side_effect=list(new))
    engine.register(
        [
            replace(patch.PATCHES[0], target="fp8_io_gate_ok:read", replace=factory),
            replace(patch.PATCHES[1], target="fp8_io_gate_ok:write", replace=factory),
        ]
    )
    engine.install()
    records = engine.report()["patches"]
    assert [r["status"] for r in records] == ["applied", "applied"]
    assert (target.read, target.write) == new
    assert [call.args[0] for call in factory.call_args_list] == list(old)


@pytest.mark.skip(
    reason="FP8 hardware validation is temporarily unsupported; see docs/testing.md#fp8-硬件测试"
)
@pytest.mark.musa
def test_real_dat_offload_and_late_aliases():
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("fp8_offload_smoke.py"))],
        env=integration_env({"TRAINING_MUSA_ADAPTOR_AUTOLOAD": "0"}),
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode == 77:
        pytest.skip("no MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"output_exact": true' in result.stdout
