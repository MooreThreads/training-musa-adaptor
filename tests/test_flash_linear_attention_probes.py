# 要点: MUSA 上按 fla>=0.2.2 开放闸门；非 MUSA 透传原探针。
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
    assert [p.id for p in _probes.PATCHES] == [NATIVE_ID]
    assert _probes.PATCHES[0] in PATCHES
    assert _probes in SUITES["transformers"]
    assert PATCH_SUITES[NATIVE_ID] == "transformers"


@pytest.mark.parametrize(
    "musa,present,version,expected,delegated",
    [
        (True, True, "0.5.0", True, False),
        (True, True, "0.2.2", True, False),
        (True, True, "0.2.1", False, False),
        (True, True, "invalid", False, False),
        (True, False, "0.5.0", False, False),
        (False, True, "0.5.0", False, True),
    ],
)
def test_native_musa_package_contract(
    monkeypatch, musa, present, version, expected, delegated
):
    probes = types.ModuleType("transformers.utils.import_utils")
    probes.is_torch_musa_available = lambda: musa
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
    ],
)
def test_native_musa_gate(version, allowed):
    from training_musa_adaptor._engine import compat

    patch = _probes.PATCHES[0]
    assert patch.version_gates == ("transformers >=5.16",)
    distribution, specifier = compat.parse_version_gate(patch.version_gates[0])
    assert compat._specifier_set(distribution, specifier).contains(version) is allowed


def _require_musa_transformers():
    import importlib.metadata

    from packaging.version import Version

    try:
        hf = Version(importlib.metadata.version("transformers"))
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("transformers not installed")
    if hf < Version("5.16"):
        pytest.skip("native MUSA FLA probe applies to HF >=5.16")
    pytest.importorskip("torch_musa")
    import torch

    if not torch.musa.is_available():
        pytest.skip("requires available MUSA device")


def _fla_env(tmp_path, extra=None):
    from tests.conftest import integration_env

    dummy = tmp_path / "dummy_fla"
    dummy.mkdir()
    (dummy / "fla.py").write_text('__version__ = "0.5.0"\n')
    metadata = dummy / "fla-0.5.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: fla\nVersion: 0.5.0\n"
    )
    env = integration_env(extra)
    env["FLA_DUMMY"] = str(dummy)
    return env


def _probe(code, env):
    import subprocess

    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        text=True,
        capture_output=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout.strip().splitlines()


_CALL = """
import os, sys
sys.path.insert(0, os.environ['FLA_DUMMY'])
from transformers.utils import is_flash_linear_attention_available
from transformers.utils import import_utils
pkg = import_utils._is_package_available('fla', return_version=True)
assert pkg[0] is True and pkg[1] is not None, pkg
print(is_flash_linear_attention_available())
print(is_flash_linear_attention_available())
print(import_utils.is_flash_linear_attention_available())
print(getattr(import_utils.is_flash_linear_attention_available, '_tma_native_musa_fla', False))
"""


@pytest.mark.musa
def test_unpatched_gate_stays_closed_when_fla_present(tmp_path):
    _require_musa_transformers()
    lines = _probe(
        _CALL,
        _fla_env(
            tmp_path,
            {
                "TRAINING_MUSA_ADAPTOR_AUTOLOAD": "0",
            },
        ),
    )
    assert lines[-4:] == ["False", "False", "False", "False"]


@pytest.mark.parametrize(
    "imports",
    [
        "import training_musa_adaptor as tma; tma.install()",
        "import torch",
    ],
)
@pytest.mark.musa
def test_patched_gate_opens_when_fla_present(tmp_path, imports):
    from tests.conftest import write_patch_config

    _require_musa_transformers()
    lines = _probe(
        imports + _CALL,
        _fla_env(
            tmp_path,
            {
                "TRAINING_MUSA_ADAPTOR_AUTOLOAD": "1",
                "TRAINING_MUSA_ADAPTOR_CONFIG": write_patch_config(
                    tmp_path, only=[NATIVE_ID]
                ),
            },
        ),
    )
    assert lines[-4:] == ["True", "True", "True", "True"]
