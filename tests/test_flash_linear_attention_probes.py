# 要点: native-musa 只改设备判断；fla>=0.2.2 才报 True；CUDA/XPU/MLU 透传原探针。
"""FLA native-MUSA package-probe tests."""

from __future__ import annotations

import sys
import types
from unittest.mock import Mock

import pytest

from training_musa_adaptor.patches import PATCH_SUITES, PATCHES, SUITES
from training_musa_adaptor.patches.transformers import (
    flash_linear_attention_probes as _probes,
)

NATIVE_ID = "transformers.flash-linear-attn.probe.native-musa"


def test_registration_and_suite():
    assert [p.id for p in _probes.PATCHES] == [NATIVE_ID, NATIVE_ID + "-public"]
    assert _probes.PATCHES[0] in PATCHES
    assert _probes in SUITES["transformers"]
    assert PATCH_SUITES[NATIVE_ID] == "transformers"


@pytest.mark.parametrize(
    "musa,cuda,xpu,mlu,present,version,expected,delegated",
    [
        (True, False, False, False, True, "0.5.0", True, False),
        (True, False, False, False, True, "0.2.2", True, False),
        (True, False, False, False, True, "0.2.1", False, False),
        (True, False, False, False, True, "invalid", False, False),
        (True, False, False, False, False, "0.5.0", False, False),
        (False, False, False, False, True, "0.5.0", False, True),
        (True, True, False, False, True, "0.5.0", False, True),
        (True, False, True, False, True, "0.5.0", False, True),
        (True, False, False, True, True, "0.5.0", False, True),
    ],
)
def test_native_musa_package_contract(
    monkeypatch, musa, cuda, xpu, mlu, present, version, expected, delegated
):
    probes = types.ModuleType("transformers.utils.import_utils")
    probes.is_torch_musa_available = lambda: musa
    probes.is_torch_cuda_available = lambda: cuda
    probes.is_torch_xpu_available = lambda: xpu
    probes.is_torch_mlu_available = lambda: mlu
    probes._is_package_available = Mock(return_value=(present, version))
    monkeypatch.setitem(sys.modules, probes.__name__, probes)
    original = Mock(return_value=False)
    original._tma_native_musa_fla = False
    wrapped = _probes.replace_musa_fla_availability(original)
    assert wrapped() is expected
    assert wrapped() is expected
    assert _probes.replace_musa_fla_availability(wrapped) is wrapped
    assert wrapped._dynamo_marked_constant is True
    if delegated:
        original.assert_called_once_with()
        original.return_value = True
        wrapped.cache_clear()
        assert wrapped() is True
        error = RuntimeError("original probe failed")
        original.side_effect = error
        wrapped.cache_clear()
        with pytest.raises(RuntimeError) as caught:
            wrapped()
        assert caught.value is error
    else:
        original.assert_not_called()
        probes._is_package_available.assert_called_once_with("fla", return_version=True)
    with pytest.raises(TypeError):
        wrapped(unexpected=True)


@pytest.mark.parametrize(
    "version,allowed",
    [
        ("5.15.1", False),
        ("5.16.0", True),
        ("5.16.1", True),
        ("5.17.0", True),
        ("5.18.0", True),
        ("5.19.0", True),
        ("5.20.0", True),
        ("5.21.0", True),
        ("5.22.0", False),
    ],
)
@pytest.mark.parametrize("patch_id", [NATIVE_ID, NATIVE_ID + "-public"])
def test_native_musa_gate(version, allowed, patch_id):
    from training_musa_adaptor._engine import compat

    patch = next(p for p in _probes.PATCHES if p.id == patch_id)
    assert patch.version_gates == ("transformers >=5.16,<5.22",)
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
def test_native_musa_real_import_order(imports):
    import importlib.metadata
    import subprocess

    from packaging.version import Version

    from tests.conftest import integration_env

    try:
        hf = Version(importlib.metadata.version("transformers"))
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("transformers not installed")
    if not Version("5.16") <= hf < Version("5.22"):
        pytest.skip("native MUSA FLA probe applies to HF 5.16-5.21")
    pytest.importorskip("torch_musa")
    import torch

    if not torch.musa.is_available():
        pytest.skip("requires available MUSA device")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            imports
            + """
from packaging.version import Version
from transformers.utils import is_flash_linear_attention_available
from transformers.utils import import_utils
available, installed = import_utils._is_package_available('fla', return_version=True)
expected = bool(available) and Version(installed) >= Version('0.2.2')
assert import_utils.is_flash_linear_attention_available() is expected
assert is_flash_linear_attention_available() is expected
assert getattr(import_utils.is_flash_linear_attention_available, '_tma_native_musa_fla', False) is True
print(expected)
""",
        ],
        env=integration_env(
            {
                "TRAINING_MUSA_ADAPTOR_AUTOLOAD": "1",
                "TRAINING_MUSA_ADAPTOR_ONLY": NATIVE_ID + "," + NATIVE_ID + "-public",
            }
        ),
        text=True,
        capture_output=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip().splitlines()[-1] in {"True", "False"}
