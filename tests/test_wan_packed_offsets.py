"""Wan packed offsets must describe the actual CPU lengths passed to the device."""

import inspect
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor._engine import compat
from training_musa_adaptor.patches.megatron_bridge import wan


@pytest.mark.parametrize(
    ("video_pad", "text_pad", "device", "layout"),
    [
        (0, 0, "musa", "thd"),
        (1, 0, "musa", "thd"),
        (0, 1, "musa", "thd"),
        (0, 0, "cpu", "thd"),
        (0, 0, "musa", "sbhd"),
    ],
)
def test_wan_offsets(monkeypatch, video_pad, text_pad, device, layout):
    monkeypatch.setattr(wan, "musa_available", lambda: True)
    monkeypatch.setattr(wan, "module_source_contains", lambda *args: True)
    video = torch.tensor([8, 15])
    text = torch.tensor([16, 7])
    batch = dict(
        seq_len_q=video,
        seq_len_q_padded=video + torch.tensor([video_pad, 0]),
        seq_len_kv=text,
        seq_len_kv_padded=text + torch.tensor([text_pad, 0]),
    )
    batches = iter([batch, "next batch"])

    def original(qkv_format, dataloader_iter):
        assert next(dataloader_iter) is batch

        def offsets(name):
            return torch.cat((torch.zeros(1, dtype=torch.long), batch[name].cumsum(0)))

        def packed(kv):
            return SimpleNamespace(
                cu_seqlens_q=offsets("seq_len_q"),
                cu_seqlens_q_padded=offsets("seq_len_q_padded"),
                cu_seqlens_kv=offsets(kv),
                cu_seqlens_kv_padded=offsets(kv + "_padded"),
            )

        return dict(
            video_latents=SimpleNamespace(device=SimpleNamespace(type=device)),
            packed_seq_params={
                "self_attention": packed("seq_len_q"),
                "cross_attention": packed("seq_len_kv"),
            },
        )

    wrapped = wan.PATCHES[0].replace(original)
    assert inspect.signature(wrapped, follow_wrapped=False) == inspect.signature(
        original
    )
    result = wrapped(layout, batches)["packed_seq_params"]
    assert next(batches) == "next batch"
    for label, kv_pad in [("self_attention", video_pad), ("cross_attention", text_pad)]:
        p = result[label]
        applicable = device == "musa" and layout == "thd"
        assert (p.cu_seqlens_q_padded is p.cu_seqlens_q) == (
            applicable and not video_pad
        )
        assert (p.cu_seqlens_kv_padded is p.cu_seqlens_kv) == (
            applicable and not kv_pad
        )
        assert p.cu_seqlens_q_padded.tolist() == [0, 8 + video_pad, 23 + video_pad]
        expected = (
            [0, 8 + video_pad, 23 + video_pad]
            if label == "self_attention"
            else [0, 16 + text_pad, 23 + text_pad]
        )
        assert p.cu_seqlens_kv_padded.tolist() == expected


def test_wan_factory_and_failure(monkeypatch):
    patch = wan.PATCHES[0]
    monkeypatch.setattr(wan, "musa_available", lambda: False)
    assert patch.replace(None) is None
    monkeypatch.setattr(wan, "musa_available", lambda: True)
    monkeypatch.setattr(wan, "module_source_contains", lambda *args: False)
    assert patch.replace(None) is None
    monkeypatch.setattr(wan, "module_source_contains", lambda *args: True)

    def broken(qkv_format, dataloader_iter):
        raise ValueError("invalid batch")

    with pytest.raises(ValueError, match="invalid batch"):
        patch.replace(broken)("thd", iter([{}]))


@pytest.mark.parametrize(
    ("bridge", "te", "applied"),
    [
        ("0.3.1", "2.20.2", False),
        ("0.4.0rc1", "2.20.2", False),
        ("0.4.0", "2.20.2", True),
        ("0.7.1+vendor", "2.20.2+vendor", True),
        ("0.8.0", "2.20.2", False),
        ("0.7.1", "2.13", False),
        ("0.7.1", "2.20.1", False),
        ("0.7.1", "2.21", False),
    ],
)
def test_wan_gates(engine, fake_package, monkeypatch, bridge, te, applied):
    import importlib

    name = fake_package("wan_gate_stub", "def f(): return 1")
    mod = importlib.import_module(name)
    original = mod.f
    factory = Mock(return_value=lambda: 2)
    patch = replace(wan.PATCHES[0], target=f"{name}:f", replace=factory)
    versions = {
        "megatron-bridge": bridge,
        "transformer_engine": te,
        "transformer-engine": te,
    }
    monkeypatch.setattr(compat, "distribution_version", versions.__getitem__)
    engine.register([patch])
    engine.install()
    record = engine.report()["patches"][0]
    if applied:
        assert record["status"] == "applied"
        assert mod.f() == 2
        factory.assert_called_once_with(original)
    else:
        assert record["status"] == "skipped"
        assert bridge in record["detail"] or te in record["detail"]
        factory.assert_not_called()
        assert mod.f is original
