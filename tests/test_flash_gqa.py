"""Native MATE selection preserves dense GQA and unsupported-call contracts."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches import flash_attn as patch


def fake_call(stub_module, monkeypatch):
    class Tensor:
        layout = "strided"
        ndim = 4

        def __init__(self, data, device="musa", dtype="bf16"):
            self.data = data
            self.shape = data.shape
            self.device = SimpleNamespace(type=device)
            self.dtype = dtype

    width = 256
    source = [Tensor(torch.full((1, 3, h, width), 1.0)) for h in (8, 2, 2)]
    source[1].data[:, :, 1].fill_(2)
    source[2].data[:, :, 0].fill_(3)
    source[2].data[:, :, 1].fill_(4)
    stub_module(
        "torch", Tensor=Tensor, strided="strided", bfloat16="bf16", float16="fp16"
    )
    monkeypatch.setattr(patch, "module_source_contains", lambda *args: True)
    monkeypatch.setattr(patch, "distribution_version", lambda _: "0.2.4")
    original = Mock(return_value=object())
    original.mate_backend = Mock(return_value=object())
    stub_module("mate.mha_interface", flash_attn_varlen_func=original.mate_backend)
    return source, original, patch.replace_dense_gqa(original)


def test_128_uses_original_sdk_without_conversion(stub_module, monkeypatch):
    source, original, fixed = fake_call(stub_module, monkeypatch)
    for tensor in source:
        tensor.shape = (*tensor.shape[:-1], 128)
    fixed(*source)
    assert original.call_args.args == tuple(source)
    original.mate_backend.assert_not_called()


@pytest.mark.parametrize("window", [(-1, -1), (-1, 0)])
def test_native_mate_preserves_heads_and_semantics(stub_module, monkeypatch, window):
    (q, k, v), original, fixed = fake_call(stub_module, monkeypatch)
    assert (
        fixed(
            q,
            k,
            v,
            causal=True,
            window_size=window,
            softmax_scale=0.2,
            deterministic=True,
        )
        is original.mate_backend.return_value
    )
    original.assert_not_called()
    assert original.mate_backend.call_args.args == (q, k, v)
    assert k.shape[2] == v.shape[2] == 2
    assert original.mate_backend.call_args.kwargs == dict(
        softmax_scale=0.2, causal=True, window_size=(-1, -1), deterministic=True
    )


@pytest.mark.parametrize(
    "change", ["cpu", "fp32", "equal", "dropout", "window", "softcap", "bias", "aux"]
)
def test_unsupported_calls_preserve_original_tensor_identity(
    stub_module, monkeypatch, change
):
    source, original, fixed = fake_call(stub_module, monkeypatch)
    kwargs = {}
    if change == "cpu":
        for t in source:
            t.device = SimpleNamespace(type="cpu")
    elif change == "fp32":
        for t in source:
            t.dtype = "fp32"
    elif change == "equal":
        source[0] = source[1]
    else:
        kwargs = {
            "dropout": {"dropout_p": 0.1},
            "window": {"window_size": (32, 0)},
            "softcap": {"softcap": 4},
            "bias": {"alibi_slopes": object()},
            "aux": {"return_attn_probs": True},
        }[change]
    fixed(*source, **kwargs)
    assert all(a is b for a, b in zip(original.call_args.args, source, strict=True))
    original.assert_called_once()
    original.mate_backend.assert_not_called()


def test_original_error_is_not_retried(stub_module, monkeypatch):
    source, original, fixed = fake_call(stub_module, monkeypatch)
    original.mate_backend.side_effect = RuntimeError("native kernel failed")
    with pytest.raises(RuntimeError, match="native kernel failed"):
        fixed(*source)
    original.assert_not_called()
    original.mate_backend.assert_called_once()
    original.side_effect = RuntimeError("unsupported native path failed")
    with pytest.raises(RuntimeError, match="unsupported native path failed"):
        fixed(*source, dropout_p=0.2)
    original.assert_called_once()
    with pytest.raises(TypeError):
        fixed(*source, unknown=True)


def test_unknown_vendor_source_declines(monkeypatch):
    monkeypatch.setattr(patch, "distribution_version", lambda _: "0.2.4")
    monkeypatch.setattr(patch, "module_source_contains", lambda *args: None)
    assert patch.replace_dense_gqa(object()) is None


def test_missing_mate_metadata_declines(monkeypatch):
    monkeypatch.setattr(patch, "distribution_version", lambda _: None)
    assert patch.replace_dense_gqa(object()) is None


def test_unknown_mate_source_declines(monkeypatch):
    monkeypatch.setattr(patch, "distribution_version", lambda _: "0.2.4")
    monkeypatch.setattr(
        patch,
        "module_source_contains",
        lambda module, *args: module != "mate.mha_interface",
    )
    assert patch.replace_dense_gqa(object()) is None


@pytest.mark.parametrize("mate_version", ["0.2.3", "0.2.4rc1", "0.2.5", "0.2.6"])
def test_dense_mate_gate_rejects_unaudited_runtime(
    engine, stub_module, monkeypatch, mate_version
):
    from training_musa_adaptor._engine import compat

    versions = {
        "flash-attn": "2.8.3.post1",
        "torch": "2.9.0.post1",
        "torch-musa": "2.9.0.post1",
        "mate": mate_version,
    }
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    old = object()
    module = stub_module("dense_mate_gate", func=old)
    factory = Mock(return_value=object())
    engine.register(
        [
            replace(
                patch.PATCHES[0],
                target="dense_mate_gate:func",
                replace=factory,
                rebind_prefixes=(),
            )
        ]
    )
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "skipped" and "does not match" in record["detail"]
    assert module.func is old
    factory.assert_not_called()


@pytest.mark.parametrize(
    "version,allowed",
    [("2.7.4.post1", False), ("2.8.3", False), ("2.8.3.post1", True), ("2.8.4", False)],
)
@pytest.mark.parametrize("patch_index", (0, 1))
def test_gate(engine, stub_module, monkeypatch, version, allowed, patch_index):
    from training_musa_adaptor._engine import compat

    versions = {
        "flash-attn": version,
        "torch": "2.9.0.post1",
        "torch-musa": "2.9.0.post1",
        "mate": "0.2.4",
    }
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    old = object()
    module = stub_module("flash_gqa_gate", func=old)
    factory = Mock(return_value=object())
    engine.register(
        [
            replace(
                patch.PATCHES[patch_index],
                target="flash_gqa_gate:func",
                replace=factory,
                rebind_prefixes=(),
            )
        ]
    )
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == ("applied" if allowed else "skipped")
    if not allowed:
        assert "does not match" in record["detail"] and module.func is old
        factory.assert_not_called()
    engine.uninstall()
    assert module.func is old


@pytest.mark.parametrize(
    "change", [None, "cpu", "noncausal", "window", "dropout", "aux", "dim"]
)
def test_varlen_window_normalizes_only_equivalent_native_mate_calls(
    stub_module, monkeypatch, change
):
    source, original, _ = fake_call(stub_module, monkeypatch)
    for tensor in source:
        tensor.ndim = 3
        tensor.shape = (3, 8, 128 if change == "dim" else 256)
        if change == "cpu":
            tensor.device = SimpleNamespace(type="cpu")
    monkeypatch.setattr(patch, "distribution_version", lambda _: "0.2.4")
    fixed = patch.replace_causal_varlen_window(original)
    options = dict(
        causal=change != "noncausal",
        window_size=(32, 0) if change == "window" else (-1, 0),
        dropout_p=0.1 if change == "dropout" else 0.0,
        return_attn_probs=change == "aux",
        deterministic=True,
        softmax_scale=0.25,
    )
    cu = object()
    assert fixed(*source, cu, cu, 3, 3, **options) is original.return_value
    assert original.call_args.args == (*source, cu, cu, 3, 3)
    expected = dict(options, softcap=0.0, alibi_slopes=None, block_table=None)
    if change is None:
        expected["window_size"] = (-1, -1)
    assert original.call_args.kwargs == expected
    original.side_effect = RuntimeError("native MATE failed")
    with pytest.raises(RuntimeError, match="native MATE failed"):
        fixed(*source, cu, cu, 3, 3, **options)
    assert original.call_count == 2
    with pytest.raises(TypeError):
        fixed(*source, cu, cu, 3, 3, unknown=True)


def test_varlen_window_unknown_metadata_declines(monkeypatch):
    monkeypatch.setattr(patch, "distribution_version", lambda _: None)
    assert patch.replace_causal_varlen_window(object()) is None
