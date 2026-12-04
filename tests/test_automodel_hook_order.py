"""Test the native AutoModel and Transformers device hooks in fresh processes."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from training_musa_adaptor._engine.compat import check_version_gate
from training_musa_adaptor.backends.automodel_support import VERSION_GATES

AUTOMODEL = "automodel.import-boundary.device-compat"
TRANSFORMERS = "torch.cuda.compat-layer.transformers"


def check_hook_order(first, config_path):
    import torch
    import torch_musa  # noqa: F401

    import training_musa_adaptor as tma
    from training_musa_adaptor.backends import torch_cuda

    assert torch.musa.is_available()
    assert "nemo_automodel" not in sys.modules and "transformers" not in sys.modules
    tma.install(config_path=config_path)
    try:
        importlib.import_module(first)
        owner = torch_cuda.availability_owner()
        probe = torch.cuda.is_available
        if first == "nemo_automodel":
            assert owner == "torchada"
            importlib.import_module("transformers")
            expected = {AUTOMODEL: "applied", TRANSFORMERS: "skipped"}
        else:
            assert owner == "tma"
            with pytest.raises(RuntimeError, match="CUDA availability owner conflict"):
                importlib.import_module("nemo_automodel")
            expected = {TRANSFORMERS: "applied", AUTOMODEL: "failed"}
        assert torch_cuda.availability_owner() == owner
        assert torch.cuda.is_available is probe
        rows = {row["id"]: row for row in tma.report()["patches"]}
        for key, status in expected.items():
            assert rows[key]["status"] == status, rows[key]
        if first == "nemo_automodel":
            assert rows[TRANSFORMERS]["detail"] == "hook declined to run"
    finally:
        tma.uninstall()
    assert torch_cuda.availability_owner() is None
    assert not torch_cuda.is_applied()


@pytest.mark.musa
@pytest.mark.integration
@pytest.mark.parametrize("first", ["nemo_automodel", "transformers"])
def test_native_hook_order(first, tmp_path):
    for gate in VERSION_GATES:
        blocked, detail = check_version_gate(gate)
        if blocked:
            pytest.skip(detail)
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_musa")
    if not torch.musa.is_available():
        pytest.skip("requires a visible MUSA device")
    for package in ("torchada", "nemo_automodel", "transformers"):
        if importlib.util.find_spec(package) is None:
            pytest.skip(f"requires {package}")
    config = tmp_path / "selection.toml"
    config.write_text(f'[patches]\nonly = ["{AUTOMODEL}", "{TRANSFORMERS}"]\n')
    env = dict(
        os.environ,
        TRAINING_MUSA_ADAPTOR_AUTOLOAD="0",
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        TORCHADA_FORCE_CUDA_AVAILABLE="0",
        TORCHADA_DISABLE_OP_OVERRIDE_multinomial="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    result = subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve()), first, str(config)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    check_hook_order(*sys.argv[1:])
