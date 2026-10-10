# 契约要点: 仅 rebind modeling_flash_attention_utils 按值绑定的 FA2 探针；
# 能力校验 = 三个可调用符号 + flash_attn.bert_padding 的 pad/unpad；
# 仅目标模块缺失 → False；内部依赖缺失及其余 import 异常
# (ABI/坏依赖/初始化) 原样传播；FA3 不 rebind（musa 构建带完整 API，显式
# flash_attention_3 请求经原探针/加载分支直接可用）；保留
# _dynamo_marked_constant；门控 transformers >=5.16,<5.17（已核实的发布线）。
"""FA2 integration-probe capability-check patch tests."""

from __future__ import annotations

import sys
import types
from unittest.mock import Mock

import pytest

from training_musa_adaptor.patches import PATCH_SUITES, SUITES
from training_musa_adaptor.patches.transformers import flash_attention_probes as _probes

FA2_ID = "transformers.flash-attn-2.probe.rebind-integration"
_API = ("flash_attn_func", "flash_attn_varlen_func", "flash_attn_with_kvcache")
_PADDING = ("pad_input", "unpad_input")


def _wrapped():
    patch = next(p for p in _probes.PATCHES if p.id == FA2_ID)
    return patch.replace


def _fake_module(with_api: bool) -> types.ModuleType:
    mod = types.ModuleType("flash_attn_fake")
    if with_api:
        for name in _API:
            setattr(mod, name, Mock())
    return mod


def test_registration_and_suite():
    from training_musa_adaptor.patches.transformers import (
        audio_quantization,
        dtensor_compat,
        flash_attention_loader,
        hub_kernels,
        local_flash_attention,
        mimo_flash_attention,
        model_initialization,
        model_loading,
        model_shapes,
        moe_counts,
        position_embeddings,
        resize_embeddings,
        rms_norm,
        zero_init,
        zero_init_shapes,
    )

    assert [p.id for p in _probes.PATCHES] == [FA2_ID]
    assert SUITES["transformers"] == (
        _probes,
        flash_attention_loader,
        hub_kernels,
        local_flash_attention,
        mimo_flash_attention,
        model_initialization,
        model_loading,
        model_shapes,
        moe_counts,
        position_embeddings,
        resize_embeddings,
        dtensor_compat,
        zero_init,
        zero_init_shapes,
        audio_quantization,
        rms_norm,
    )
    assert PATCH_SUITES[FA2_ID] == "transformers"
    # R5: FA3 must NOT be rebound (the MUSA FA3 build serves explicit requests)
    assert not any("flash-attn-3" in p.id for p in _probes.PATCHES)


def test_original_false_passes_through(monkeypatch):
    original = Mock(return_value=False, __name__="probe")
    wrapped = _wrapped()(original)
    monkeypatch.setitem(sys.modules, "flash_attn", _fake_module(True))
    assert wrapped() is False
    original.assert_called_once_with(kernels_fallback_ok=False)


def test_true_with_missing_api_reports_false(monkeypatch):
    """The broken MUSA package: version probe True, API absent -> False."""
    original = Mock(return_value=True, __name__="probe")
    wrapped = _wrapped()(original)
    monkeypatch.setitem(sys.modules, "flash_attn", _fake_module(False))
    assert wrapped() is False
    # kernels-fallback style calls still delegate with their arguments
    wrapped(kernels_fallback_ok=True)
    assert original.call_args.kwargs == {"kernels_fallback_ok": True}


def test_true_with_full_api_stays_true(monkeypatch):
    """A real FA2 with API and padding helpers stays available."""
    original = Mock(return_value=True, __name__="probe")
    wrapped = _wrapped()(original)
    monkeypatch.setitem(sys.modules, "flash_attn", _fake_module(True))
    padding = types.ModuleType("flash_attn.bert_padding")
    for name in _PADDING:
        setattr(padding, name, Mock())
    monkeypatch.setitem(sys.modules, "flash_attn.bert_padding", padding)
    assert wrapped() is True


def test_non_callable_symbols_report_false(monkeypatch):
    """The loader calls the symbols: a non-callable attribute is a gap."""
    original = Mock(return_value=True, __name__="probe")
    wrapped = _wrapped()(original)
    mod = _fake_module(True)
    mod.flash_attn_func = 123  # not callable
    monkeypatch.setitem(sys.modules, "flash_attn", mod)
    assert wrapped() is False


@pytest.mark.parametrize("target", ["flash_attn", "flash_attn.bert_padding"])
@pytest.mark.parametrize("failure", ["absent", "dependency", "abi", "initialization"])
def test_import_failures_preserve_their_cause(monkeypatch, target, failure):
    import importlib

    error = {
        "absent": ModuleNotFoundError("target absent", name=target),
        "dependency": ModuleNotFoundError("dependency absent", name="einops"),
        "abi": OSError("undefined symbol"),
        "initialization": RuntimeError("initialization failed"),
    }[failure]
    module = _fake_module(True)

    def import_module(name):
        if name == target:
            raise error
        assert name == "flash_attn"
        return module

    monkeypatch.setattr(importlib, "import_module", import_module)
    wrapped = _wrapped()(lambda kernels_fallback_ok=False: True)
    if failure == "absent":
        assert wrapped() is False
    else:
        with pytest.raises(type(error)) as caught:
            wrapped()
        assert caught.value is error


def test_compile_constant_marker_preserved():
    """dynamo inlines the probe's result; the wrapper keeps the marker."""
    original = Mock(return_value=True, __name__="probe")
    original._dynamo_marked_constant = True
    wrapped = _wrapped()(original)
    assert getattr(wrapped, "_dynamo_marked_constant", None) is True


def test_version_gate_boundaries():
    from training_musa_adaptor import _compat

    patch = next(p for p in _probes.PATCHES if p.id == FA2_ID)
    assert patch.version_gates == ("transformers >=5.16,<5.17",)
    distribution, specifier = _compat.parse_version_gate(patch.version_gates[0])
    spec = _compat._specifier_set(distribution, specifier)
    assert spec.contains("5.16.1")
    assert not spec.contains("5.17.0")  # future line: unverified
    assert not spec.contains("4.56.0")
