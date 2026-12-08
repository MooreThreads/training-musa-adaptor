"""Minimal ms-swift/Qwen series MUSA training contracts."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def _musa_env() -> dict[str, str]:
    env = {
        k: v for k, v in os.environ.items() if not k.startswith("TRAINING_MUSA_ADAPTOR")
    }
    env.update(
        {
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "1",
            "TRAINING_MUSA_ADAPTOR_AUTOLOAD": "1",
            "PYTHONPATH": os.pathsep.join(
                [
                    str(ROOT / "src"),
                    str(ROOT.parent / "ms-swift"),
                    env.get("PYTHONPATH", ""),
                ]
            ),
        }
    )
    return env


@pytest.mark.musa
def test_ms_swift_megatron_qwen_import_hard_binding():
    """Without torchada activation fails loudly; with it the import path works."""
    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = """
import sys
import torch
import torch_musa
if not torch.musa.is_available():
    sys.exit(77)
from training_musa_adaptor.backends import torch_cuda

# No torchada: the hard binding fails loudly with install guidance and
# leaves no half-patched state behind.
sys.modules["torchada"] = None
try:
    torch_cuda.apply()
except Exception as exc:
    assert type(exc).__name__ == "MusaUnavailable", repr(exc)
    assert "torchada" in str(exc), str(exc)
else:
    raise AssertionError("masked torchada must fail loudly, not fall back")
assert not torch_cuda.is_applied()

# With torchada the megatron qwen import path runs under the adapter.
del sys.modules["torchada"]
torch_cuda.apply()
import swift.megatron  # noqa: F401
from swift.model.models.qwen import Qwen3_5Loader, Qwen3VLLoader  # noqa: F401
from swift.sequence_parallel.zigzag_ring_attn import get_half_lse
assert torch_cuda.is_applied()
assert isinstance(get_half_lse, torch.jit.ScriptFunction)
assert "aten::empty" in str(get_half_lse.graph)
print("MS_SWIFT_QWEN_IMPORT_OK")
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=_musa_env(),
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode == 77:
        pytest.skip("no visible MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "MS_SWIFT_QWEN_IMPORT_OK" in result.stdout.splitlines()


@pytest.mark.musa
def test_qwen35_and_qwen3_vl_tiny_training_steps():
    """Dense/MoE text and vision blocks complete a bf16 forward/backward."""
    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = """
import sys
import torch
import torch_musa
if not torch.musa.is_available():
    sys.exit(77)
from training_musa_adaptor.backends import torch_cuda
torch_cuda.apply()
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig, Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel, Qwen3_5VisionModel
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextModel
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig, Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel, Qwen3VLVisionModel
from transformers.models.qwen3_vl_moe.configuration_qwen3_vl_moe import Qwen3VLMoeTextConfig
from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeTextModel

def run(model, ids):
    model = model.to(device="musa", dtype=torch.bfloat16)
    output = model(input_ids=ids)
    assert torch.isfinite(output.last_hidden_state).all(), type(model).__name__
    output.last_hidden_state.float().mean().backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients), type(model).__name__

ids = torch.randint(0, 128, (1, 8), device="musa")
run(Qwen3_5TextModel(Qwen3_5TextConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2, layer_types=["full_attention", "linear_attention"], max_position_embeddings=128)), ids)
run(Qwen3_5MoeTextModel(Qwen3_5MoeTextConfig(vocab_size=128, hidden_size=64, moe_intermediate_size=32, shared_expert_intermediate_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2, num_experts=4, num_experts_per_tok=2, layer_types=["full_attention", "linear_attention"], max_position_embeddings=128)), ids)
run(Qwen3VLTextModel(Qwen3VLTextConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=128)), ids)
run(Qwen3VLMoeTextModel(Qwen3VLMoeTextConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_experts=4, num_experts_per_tok=2, max_position_embeddings=128)), ids)

grid = torch.tensor([[2, 2, 2]], device="musa")
pixels = torch.randn(8, 3 * 2 * 2 * 2, device="musa", dtype=torch.bfloat16)
for cls, cfg in ((Qwen3_5VisionModel, Qwen3_5VisionConfig), (Qwen3VLVisionModel, Qwen3VLVisionConfig)):
    vision = cls(cfg(depth=2, hidden_size=64, intermediate_size=128, num_heads=4, patch_size=2, temporal_patch_size=2, out_hidden_size=64, num_position_embeddings=64)).to(device="musa", dtype=torch.bfloat16)
    output = vision(pixels, grid_thw=grid).last_hidden_state
    assert torch.isfinite(output).all(), cls.__name__
    output.float().mean().backward()
    gradients = [p.grad for p in vision.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients), cls.__name__
print("QWEN_TINY_TRAINING_OK")
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=_musa_env(),
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode == 77:
        pytest.skip("no visible MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "QWEN_TINY_TRAINING_OK" in result.stdout


@pytest.mark.musa
def test_ms_swift_sft_import_with_torchada():
    """The real Trainer entry compiles the ring-attention helper on MUSA."""
    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = """
import torch
from swift.pipelines import sft_main
import torchada
from swift.sequence_parallel.zigzag_ring_attn import get_half_lse
assert torchada.is_patched()
assert isinstance(get_half_lse, torch.jit.ScriptFunction)
assert "aten::empty" in str(get_half_lse.graph)
lse = torch.arange(24, device="musa", dtype=torch.float32).reshape(2, 12).requires_grad_()
cu = torch.tensor([0, 4, 12], device="musa", dtype=torch.int32)
for front, selected in [(True, [0, 1, 4, 5, 6, 7]), (False, [2, 3, 8, 9, 10, 11])]:
    indices = torch.tensor(selected, device="musa")
    out = get_half_lse(lse, cu, front=front)
    torch.testing.assert_close(out, lse.index_select(1, indices), rtol=0, atol=0)
    gradient, = torch.autograd.grad(out.sum(), lse)
    expected = torch.zeros_like(lse)
    expected[:, indices] = 1
    torch.testing.assert_close(gradient, expected, rtol=0, atol=0)
assert torch.empty(1, device="cuda").device.type == "musa"
print("MS_SWIFT_SFT_TORCHSCRIPT_OK")
"""
    env = _musa_env()
    env.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        cwd=ROOT / "examples/ms_swift",
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "MS_SWIFT_SFT_TORCHSCRIPT_OK" in result.stdout
