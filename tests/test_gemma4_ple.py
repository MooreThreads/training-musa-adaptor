"""PLE scalar repair is scoped, preserving ordinary CPU arithmetic and API identity."""

from types import SimpleNamespace

import pytest
import torch

from training_musa_adaptor.patches.transformers import model_shapes as patch


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cpu_project_delegates_and_keeps_public_ops(dtype):
    calls = []

    def original(self, inputs_embeds, per_layer_inputs=None):
        calls.append((self, inputs_embeds, per_layer_inputs))
        return inputs_embeds

    model = SimpleNamespace(hidden_size_per_layer_input=16)
    value, extra = torch.ones(2, 3, 4, dtype=dtype), object()
    multiply = torch.mul
    wrapped = patch.replace_gemma4_ple_scalar_opmath(original)
    assert wrapped(model, value, extra) is value
    assert calls == [(model, value, extra)]
    assert torch.mul is multiply


@pytest.mark.musa
def test_real_ple_scalars_and_gradients(tmp_path):
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import write_patch_config

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = Path(__file__).with_name("gemma4_ple_smoke.py")
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    env["TRAINING_MUSA_ADAPTOR_CONFIG"] = write_patch_config(
        tmp_path, only=["torch.musa-graph.relaxed-capture-allocation"]
    )
    env["PYTHONPATH"] = (
        str(script.parents[1] / "src") + os.pathsep + env.get("PYTHONPATH", "")
    )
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
    assert "SCALARS:" in result.stdout
    assert result.stdout.count('"status": "passed"') == 2
