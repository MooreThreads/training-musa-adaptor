"""Qwen ViT keeps ordinary cos/sin calls and passes raw angles only locally."""

from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.transformers import vision_rope as patch


def test_cpu_positions_and_attention_preserve_original():
    angles = torch.randn(7, 8)
    positions = patch.make_positions(angles)
    assert type(positions) is tuple
    torch.testing.assert_close(positions[0], angles.cos())
    torch.testing.assert_close(positions[1], angles.sin())
    q, k = torch.randn(7, 2, 8), torch.randn(7, 2, 8)
    original = Mock(return_value=(q, k))
    assert patch.apply_rope(q, k, positions, original) == (q, k)
    original.assert_called_once_with(q, k, *positions)


def test_unknown_source_declined():
    def forward(self, hidden_states, grid_thw, **kwargs):
        return hidden_states

    assert patch.replace_positions(forward) is None
    assert patch.replace_attention(forward) is None


@pytest.mark.parametrize(
    "version,allowed",
    [
        ("5.15.1", False),
        ("5.16.0rc1", False),
        ("5.16.0", True),
        ("5.16.1+vendor", True),
        ("5.17.0rc1", False),
        ("5.17.0", False),
    ],
)
def test_gate_and_dependency(version, allowed, engine, stub_module, monkeypatch):
    from dataclasses import replace

    from training_musa_adaptor._engine import compat

    monkeypatch.setattr(
        compat,
        "distribution_version",
        {
            "transformers": version,
            "torch-musa": "2.9.0.post1",
        }.get,
    )
    attention, positions = patch.PATCHES[:2]
    calls = []
    native = lambda: None
    replacement = lambda: None
    cls_attention = type("Qwen3VLVisionAttention", (), {"forward": native})
    cls_model = type("Qwen3VLVisionModel", (), {"forward": native})
    stub_module(
        "transformers.models.qwen3_vl.modeling_qwen3_vl",
        Qwen3VLVisionAttention=cls_attention,
        Qwen3VLVisionModel=cls_model,
    )

    def factory(original):
        calls.append(original)
        return replacement

    engine.register(
        (replace(attention, replace=factory), replace(positions, replace=factory))
    )
    engine.install()
    rows = engine.report()["patches"]
    if allowed:
        assert [r["status"] for r in rows] == ["applied", "applied"]
        assert len(calls) == 2
        assert cls_model.forward is replacement
        engine.uninstall()
        assert cls_model.forward is native and cls_attention.forward is native
    else:
        assert not calls
        assert cls_model.forward is native and cls_attention.forward is native
        assert all(r["status"] == "skipped" for r in rows)
        assert "does not match" in rows[0]["detail"]


@pytest.mark.integration
@pytest.mark.musa
def test_real_qwen_vision_rope():
    import os
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env

    if os.environ.get("TMA_RUN_INTEGRATION") != "1":
        pytest.skip("set TMA_RUN_INTEGRATION=1 with one MUSA device")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("vision_rope_smoke.py"))],
        env=integration_env(),
        text=True,
        capture_output=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "VISION_ROPE_PASS" in result.stdout
