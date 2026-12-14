"""Behavioral checks for the two LF v1 distributed entry points."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.llamafactory import distribution
from training_musa_adaptor.patches.transformers import fa2_optional_sink


@pytest.mark.parametrize(
    "device,expected", [("musa", "mccl"), ("cuda", "nccl"), ("cpu", "gloo")]
)
def test_process_group_respects_selected_device(monkeypatch, device, expected):
    monkeypatch.setattr(distribution, "_reviewed", lambda: True)
    monkeypatch.setattr(
        torch.distributed, "is_mccl_available", lambda: True, raising=False
    )
    helper = ModuleType("llamafactory.v1.accelerator.helper")
    helper.get_current_accelerator = lambda: SimpleNamespace(type=device)
    monkeypatch.setitem(sys.modules, helper.__name__, helper)
    original = Mock(return_value=expected)
    assert distribution.replace_group_backend(original)() == expected
    assert original.call_count == int(device != "musa")


@pytest.mark.parametrize("build", ["2.13.0.post1+musa5.3.0", "2.13.0+vendor"])
def test_vendor_local_suffix_and_missing_metadata(monkeypatch, build):
    versions = {"llamafactory": "0.9.5", "torch-musa": build}
    monkeypatch.setattr(distribution.compat, "distribution_version", versions.get)
    assert distribution._reviewed()
    del versions["torch-musa"]
    assert not distribution._reviewed()
    assert distribution.replace_norm_warmup(Mock()) is None


def test_only_musa_fsdp_shards_change_when_all_axes_use_mccl(monkeypatch):
    import torch.distributed
    import torch.distributed.fsdp as fsdp

    events = []

    class Shard:
        def set_force_sum_reduction_for_comms(self, value):
            events.append(("sum", value))

    mesh = SimpleNamespace(device_type="musa", get_all_groups=lambda: ["mccl", "mccl"])
    monkeypatch.setattr(distribution, "_reviewed", lambda: True)
    monkeypatch.setattr(fsdp, "FSDPModule", Shard)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group: group)
    trainer = SimpleNamespace(fsdp_mesh=mesh)
    model = SimpleNamespace(modules=lambda: [object(), Shard()])
    warm = distribution.replace_norm_warmup(lambda self, model: events.append("warm"))
    warm(trainer, model)
    assert events == [("sum", True), "warm"]
    mesh.get_all_groups = lambda: ["mccl", "gloo"]
    warm(trainer, model)
    mesh.device_type = "cpu"
    warm(trainer, model)
    assert events[2:] == ["warm", "warm"]


def test_optional_sink_keeps_real_bias_and_delegates_original_validation(monkeypatch):
    monkeypatch.setattr(
        fa2_optional_sink.compat, "distribution_version", lambda _: "5.6.0"
    )
    monkeypatch.setattr(
        fa2_optional_sink.compat, "module_source_contains", lambda *a: True
    )

    def upstream(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout,
        scaling,
        sliding_window,
        softcap,
        is_causal,
        s_aux,
        **kw,
    ):
        return s_aux.to(query.dtype), kw

    wrapped = fa2_optional_sink.replace_flash_forward(upstream)
    q = SimpleNamespace(device=SimpleNamespace(type="musa"), dtype="bf16")
    assert wrapped(None, q, None, None, None, example=123) == (None, {"example": 123})
    bias = SimpleNamespace(to=lambda dtype: dtype)
    assert wrapped(None, q, None, None, None, s_aux=bias) == ("bf16", {})
    q.device.type = "cpu"
    with pytest.raises(AttributeError):
        wrapped(None, q, None, None, None)
    monkeypatch.setattr(
        fa2_optional_sink.compat, "module_source_contains", lambda *a: False
    )
    assert fa2_optional_sink.replace_flash_forward(upstream) is None


def test_cp_norm_is_reported_once_after_optimizer_and_preserves_other_callbacks(
    monkeypatch,
):
    from torch.distributed import fsdp

    fake = type(
        "Shard",
        (),
        {
            "parameters": lambda self: iter(
                [SimpleNamespace(device=SimpleNamespace(type="musa"))]
            )
        },
    )
    monkeypatch.setattr(fsdp, "FSDPModule", fake)
    monkeypatch.setattr(distribution, "_reviewed", lambda: True)
    monkeypatch.setattr(
        distribution.compat, "module_source_contains", lambda *args: True
    )
    state = SimpleNamespace(grad_norm=4.0)
    cfg = SimpleNamespace(dist_config=dict(name="fsdp2", cp_size=4))
    handler = SimpleNamespace(trainer=SimpleNamespace(model=fake()))
    captured = []
    wrap = distribution.replace_grad_norm_report(
        lambda self, event, args, state, **kw: captured.append(
            (event, state.grad_norm, kw)
        )
    )
    wrap(handler, "on_step_begin", cfg, state)
    wrap(handler, "on_step_end", cfg, state)
    original = {"loss": 3.0, "grad_norm": 4.0}
    wrap(handler, "on_log", cfg, state, logs=original)
    assert captured == [
        ("on_step_begin", 4.0, {}),
        ("on_step_end", 2.0, {}),
        ("on_log", 2.0, {"logs": {"loss": 3.0, "grad_norm": 2.0}}),
    ]
    wrap(handler, "on_log", cfg, state, logs=None)
    assert captured[-1] == ("on_log", 2.0, {"logs": None})
    assert original["grad_norm"] == 4.0
    wrap(handler, "on_step_end", cfg, state)
    assert state.grad_norm == 2.0
    state.grad_norm = None
    wrap(handler, "on_step_end", cfg, state)
    wrap(handler, "on_log", cfg, state, logs=original)
    assert captured[-1][2]["logs"] is original
    state.global_step = 2
    state.grad_norm = 6.0
    shard = SimpleNamespace(
        device=SimpleNamespace(type="cpu"),
        device_mesh=SimpleNamespace(device_type="musa"),
    )
    handler.trainer.model.parameters = lambda: iter([shard])
    wrap(handler, "on_step_end", cfg, state)
    assert state.grad_norm == 3.0
    wrap(handler, "on_log", cfg, state, logs=original)
    assert captured[-1][2]["logs"] is original
    state.grad_norm = 2.0
    cfg.dist_config["mp_replicate_size"] = 2
    wrap(handler, "on_step_end", cfg, state)
    assert state.grad_norm == 2.0


def test_declines_missing_mccl_and_force_sum(monkeypatch):
    import torch.distributed.fsdp as fsdp

    monkeypatch.setattr(distribution, "_reviewed", lambda: True)
    monkeypatch.setattr(
        torch.distributed, "is_mccl_available", lambda: False, raising=False
    )
    monkeypatch.setattr(fsdp, "FSDPModule", object)
    assert distribution.replace_group_backend(Mock()) is None
    assert distribution.replace_norm_warmup(Mock()) is None
