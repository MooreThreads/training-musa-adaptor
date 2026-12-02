from types import SimpleNamespace

import pytest
import torch
from torch import nn

from training_musa_adaptor.patches.transformers import qwen_vl_patch_embed as patch


def test_registered_targets_cover_dense_and_moe_vision_towers():
    ids = {item.id for item in patch.PATCHES}
    assert ids == {
        "transformers.qwen3-vl.vision.patch-embed.linear",
        "transformers.qwen3-vl-moe.vision.patch-embed.linear",
        "transformers.qwen3_5.vision.patch-embed.linear",
        "transformers.qwen3_5-moe.vision.patch-embed.linear",
    }


def test_foreign_conv_forward_keeps_ownership(monkeypatch):
    module = SimpleNamespace(
        proj=nn.Conv3d(3, 8, kernel_size=2, stride=2),
        in_channels=3,
        temporal_patch_size=2,
        patch_size=2,
        embed_dim=8,
    )
    assert patch._eligible_projection(module)
    marker = object()

    def foreign(self, x):
        return marker

    foreign.__module__ = "swift.model.utils"
    monkeypatch.setattr(nn.Conv3d, "forward", foreign)
    assert not patch._eligible_projection(module)
    assert module.proj(torch.ones(1, 3, 2, 2, 2)) is marker


def test_cpu_and_non_window_paths_keep_original(monkeypatch):
    monkeypatch.setattr(patch, "distribution_version", lambda _: "known")
    module = SimpleNamespace(
        proj=nn.Conv3d(3, 8, kernel_size=(2, 2, 2), stride=(2, 2, 2)),
        in_channels=3,
        temporal_patch_size=2,
        patch_size=2,
        embed_dim=8,
    )
    calls = []

    def original(self, hidden_states):
        calls.append(hidden_states)
        return hidden_states

    original.__module__ = "transformers.models.qwen3_5.modeling_qwen3_5"

    wrapped = patch.replace_patch_embed_forward(original)
    x = torch.randn(4, 3 * 2 * 2 * 2)
    assert wrapped(module, x) is x
    assert calls == [x]

    module.proj = nn.Conv3d(3, 8, kernel_size=2, stride=1)
    assert wrapped(module, x) is x
    assert len(calls) == 2


def test_factory_declines_unknown_owner_or_missing_metadata(monkeypatch):
    monkeypatch.setattr(patch, "distribution_version", lambda _: "known")

    def unrelated(self, hidden_states):
        return hidden_states

    assert patch.replace_patch_embed_forward(unrelated) is None

    def missing(self, hidden_states):
        return hidden_states

    missing.__module__ = "transformers.models.qwen3_5.modeling_qwen3_5"
    monkeypatch.setattr(patch, "distribution_version", lambda _: None)
    assert patch.replace_patch_embed_forward(missing) is None


def test_factory_declines_changed_signature(monkeypatch):
    monkeypatch.setattr(patch, "distribution_version", lambda _: "known")

    def changed(self, hidden_states, *, cache=None):
        return hidden_states

    changed.__module__ = "transformers.models.qwen3_5.modeling_qwen3_5"
    assert patch.replace_patch_embed_forward(changed) is None


@pytest.mark.parametrize(
    "hf_version,musa_version,allowed",
    [
        # Only transformers is gated; the vendor stack is not part of this
        # patch's contract. musa_version is
        # kept as an axis because the factory path below still consults it.
        # The gate is >=5.16.0,<5.20 over the v5.16.1..v5.19.0 text-equal
        # audit, and this table is the mechanical recalculation under that
        # bound: the
        # interior prerelease 5.17.0rc1 now passes per the engine's
        # documented vendor-rc policy, while the floor's own rc and the
        # bound's own rc still stay out (PEP 440 >=V / <V). <5.20 is a
        # conservative re-check bound (5.20+ sources unaudited).
        ("5.15.1", "2.9.0", False),
        ("5.16.0rc1", "2.9.0", False),
        ("5.16.0", "2.9.0", True),
        ("5.16.1+vendor", "2.9.0.post1", True),
        ("5.17.0rc1", "2.9.0", True),
        ("5.17.0", "2.9.0", True),
        ("5.19.0", "2.9.0", True),
        ("5.19.0+vendor", "2.9.0.post1", True),
        ("5.20.0rc1", "2.9.0", False),
        ("5.20.0", "2.9.0", False),
        ("5.16.1", "2.9.1", True),
        ("5.16.1", None, False),
    ],
)
def test_gates_and_ownership(
    hf_version, musa_version, allowed, engine, stub_module, monkeypatch
):
    from dataclasses import replace

    from training_musa_adaptor._engine import compat

    monkeypatch.setattr(
        compat,
        "distribution_version",
        {"transformers": hf_version, "torch-musa": musa_version}.get,
    )
    calls = []

    def original(self, hidden_states):
        return hidden_states

    original.__module__ = "transformers.models.qwen3_vl.modeling_qwen3_vl"
    monkeypatch.setattr(
        patch,
        "distribution_version",
        {"transformers": hf_version, "torch-musa": musa_version}.get,
    )

    def replacement(self, hidden_states):
        return hidden_states

    def factory(current):
        calls.append(current)
        if musa_version is None:
            return patch.replace_patch_embed_forward(current)
        return replacement

    classes = []
    for item in patch.PATCHES:
        module_name, attribute = item.target.split(":")
        class_name = attribute.split(".")[0]
        cls = type(class_name, (), {"forward": original})
        stub_module(module_name, **{class_name: cls})
        classes.append(cls)
    engine.register(tuple(replace(item, replace=factory) for item in patch.PATCHES))
    engine.install()
    rows = engine.report()["patches"]
    assert len(rows) == 4
    if allowed:
        assert all(row["status"] == "applied" for row in rows)
        assert calls == [original] * 4
        engine.install()
        assert calls == [original] * 4
        assert all(cls.forward is replacement for cls in classes)
        third_party = lambda self, hidden_states: hidden_states
        classes[0].forward = third_party
        engine.uninstall()
        assert classes[0].forward is third_party
        assert all(cls.forward is original for cls in classes[1:])
    else:
        # The engine delegates absent metadata to the factory. This patch
        # declines there; a known out-of-range version never calls it.
        assert calls == ([original] * 4 if musa_version is None else [])
        assert all(row["status"] == "skipped" for row in rows)
        expected_reason = (
            "patch declined to run" if musa_version is None else "does not match"
        )
        assert all(expected_reason in row["detail"] for row in rows)
        assert all(cls.forward is original for cls in classes)


@pytest.mark.integration
@pytest.mark.musa
def test_real_qwen_patch_projection():
    import os
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env

    if os.environ.get("TMA_RUN_INTEGRATION") != "1":
        pytest.skip("set TMA_RUN_INTEGRATION=1 with one MUSA device")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("qwen_vl_patch_embed_smoke.py"))],
        env=integration_env(
            {
                "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
                "TRAINING_MUSA_ADAPTOR_AUTOLOAD": "0",
            }
        ),
        text=True,
        capture_output=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PATCH_EMBED_PASS" in result.stdout
