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

from training_musa_adaptor.patches import PATCH_SUITES, PATCHES, SUITES
from training_musa_adaptor.patches.transformers import flash_attention_probes as _probes

NATIVE_ID = "transformers.flash-attn-2.probe.native-musa"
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
    assert [p.id for p in _probes.PATCHES] == [NATIVE_ID, NATIVE_ID + "-public", FA2_ID]
    assert _probes.PATCHES[0] in PATCHES
    assert _probes in SUITES["transformers"]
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
    from training_musa_adaptor._engine import compat as _compat

    patch = next(p for p in _probes.PATCHES if p.id == FA2_ID)
    assert patch.version_gates == ("transformers >=5.16,<5.20",)
    distribution, specifier = _compat.parse_version_gate(patch.version_gates[0])
    spec = _compat._specifier_set(distribution, specifier)
    assert spec.contains("5.16.1")
    assert spec.contains("5.17.0") and spec.contains("5.19.0")
    assert not spec.contains("5.20.0")  # future line: unverified
    assert not spec.contains("4.56.0")


@pytest.mark.parametrize(
    "musa,cuda,mlu,present,distribution,version,expected,delegated",
    [
        (True, False, False, True, "flash_attn", "2.8.3.post1", True, False),
        (True, False, False, True, "flash-attn", "2.3.3", True, False),
        (True, False, False, True, "flash-attn", "2.3.2", False, False),
        (True, False, False, True, "flash-attn", "invalid", False, False),
        (True, False, False, True, "flash-attn-4", "4.0", False, True),
        (True, False, False, False, "flash-attn", "2.8.3", False, True),
        (False, False, False, True, "flash-attn", "2.8.3", False, True),
        (True, True, False, True, "flash-attn", "2.8.3", False, True),
        (True, False, True, True, "flash-attn", "2.8.3", False, True),
    ],
)
def test_native_musa_package_contract(
    monkeypatch, musa, cuda, mlu, present, distribution, version, expected, delegated
):
    probes = types.ModuleType("transformers.utils.import_utils")
    probes.is_torch_musa_available = lambda: musa
    probes.is_torch_cuda_available = lambda: cuda
    probes.is_torch_mlu_available = lambda: mlu
    probes._is_package_available = Mock(return_value=(present, version))
    probes.PACKAGE_DISTRIBUTION_MAPPING = {"flash_attn": [distribution]}
    monkeypatch.setitem(sys.modules, probes.__name__, probes)
    original = Mock(return_value=False)
    original._tma_native_musa_fa2 = False
    wrapped = _probes.replace_musa_availability(original)
    assert wrapped() is expected
    assert wrapped() is expected
    assert _probes.replace_musa_availability(wrapped) is wrapped
    assert wrapped._dynamo_marked_constant is True
    if delegated:
        original.assert_called_once_with(kernels_fallback_ok=False)
        original.return_value = True
        assert wrapped(kernels_fallback_ok=True) is True
        original.assert_called_with(kernels_fallback_ok=True)
        error = RuntimeError("original probe failed")
        original.side_effect = error
        wrapped.cache_clear()
        with pytest.raises(RuntimeError) as caught:
            wrapped()
        assert caught.value is error
    else:
        original.assert_not_called()
        probes._is_package_available.assert_called_once_with(
            "flash_attn", return_version=True
        )
    with pytest.raises(TypeError):
        wrapped(unexpected=True)


@pytest.mark.parametrize(
    "version,allowed",
    [
        ("5.15.1", False),
        ("5.16.0", True),
        ("5.16.1", True),
        ("5.17.0", True),
        ("5.18.0", False),
        ("5.19.0", False),
    ],
)
@pytest.mark.parametrize("patch_id", [NATIVE_ID, NATIVE_ID + "-public"])
def test_native_musa_gate(version, allowed, patch_id):
    from training_musa_adaptor._engine import compat

    patch = next(p for p in _probes.PATCHES if p.id == patch_id)
    assert patch.version_gates == ("transformers >=5.16,<5.18",)
    distribution, specifier = compat.parse_version_gate(patch.version_gates[0])
    assert compat._specifier_set(distribution, specifier).contains(version) is allowed


@pytest.mark.parametrize(
    "imports",
    [
        "import training_musa_adaptor as tma; tma.install()",
        "import torch",
        "import transformers.utils; import training_musa_adaptor as tma; tma.install()",
    ],
)
@pytest.mark.musa
def test_native_musa_real_import_order(imports, tmp_path):
    import importlib.metadata
    import subprocess

    from packaging.version import Version

    from tests.conftest import integration_env, write_patch_config

    hf = Version(importlib.metadata.version("transformers"))
    if not Version("5.16") <= hf < Version("5.18"):
        pytest.skip("native MUSA backport only applies to HF 5.16/5.17")
    pytest.importorskip("torch_musa")
    import torch

    if not torch.musa.is_available():
        pytest.skip("requires available MUSA device")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            imports + """
from transformers.utils import is_flash_attn_2_available
from transformers.utils import import_utils
assert import_utils.is_flash_attn_2_available() is True
available, installed = import_utils._is_package_available('flash_attn', return_version=True)
from packaging.version import Version
assert available and Version(installed) >= Version('2.3.3')
assert is_flash_attn_2_available() is True
print(True)
""",
        ],
        env=integration_env(
            {
                "TRAINING_MUSA_ADAPTOR_CONFIG": write_patch_config(
                    tmp_path, only=[NATIVE_ID, NATIVE_ID + "-public"]
                )
            }
        ),
        text=True,
        capture_output=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip().splitlines()[-1] == "True"
