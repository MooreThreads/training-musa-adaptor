"""Offline SiTU / attention-residual Triton routing gates on a synthetic checkout."""

import importlib.util
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from training_musa_adaptor.backends import automodel_support as _support
from training_musa_adaptor.patches.automodel import situ_triton as _situ

MODULE = _situ.MODULE
_LOGGER = "training_musa_adaptor.patches.automodel.situ_triton"

SITU_SOURCE = """from __future__ import annotations

import torch

_SITU_TRITON_ENABLED = False
_SITU_FAST_MATH = False
_ATTN_RES_TRITON_ENABLED = False
_HAVE_SITU_TRITON = True
_ATTN_RES_MAX_ENTRIES = 4
_ATTN_RES_MAX_HIDDEN = 32


def _enable_situ_triton(fast_math: bool = False) -> None:
    global _SITU_TRITON_ENABLED, _SITU_FAST_MATH
    if _SITU_TRITON_ENABLED:
        _SITU_FAST_MATH = _SITU_FAST_MATH or bool(fast_math)
        return
    if not (_HAVE_SITU_TRITON and torch.cuda.is_available()):
        return
    _SITU_TRITON_ENABLED = True
    _SITU_FAST_MATH = bool(fast_math)


def _enable_attn_res_triton() -> None:
    global _ATTN_RES_TRITON_ENABLED
    if _ATTN_RES_TRITON_ENABLED:
        return
    if not (_HAVE_SITU_TRITON and torch.cuda.is_available()):
        return
    _ATTN_RES_TRITON_ENABLED = True


def _situ_triton_applies(
    gate_up2: torch.Tensor, routing_weights2: torch.Tensor | None
) -> bool:
    if not _SITU_TRITON_ENABLED or not gate_up2.is_cuda or gate_up2.shape[0] == 0:
        return False
    if gate_up2.shape[-1] < 2 or gate_up2.shape[-1] % 2:
        return False
    if routing_weights2 is not None and (
        routing_weights2.dim() != 2 or routing_weights2.shape[-1] != 1
    ):
        return False
    return True


def _attn_res_triton_applies(
    prefix_sum: torch.Tensor, block_residual: torch.Tensor
) -> bool:
    if (
        not _ATTN_RES_TRITON_ENABLED
        or not prefix_sum.is_cuda
        or not block_residual.is_cuda
    ):
        return False
    if (
        prefix_sum.dim() != 2
        or block_residual.dim() != 3
        or prefix_sum.shape[0] == 0
    ):
        return False
    if (
        block_residual.shape[0] != prefix_sum.shape[0]
        or block_residual.shape[2] != prefix_sum.shape[1]
    ):
        return False
    if (
        block_residual.shape[1] > _ATTN_RES_MAX_ENTRIES
        or prefix_sum.shape[1] > _ATTN_RES_MAX_HIDDEN
    ):
        return False
    return True
"""

TEST_ROOT_HOOK = "test.situ_triton.root"

_ACTIVATION_CODE = f"""
def activate_test():
    support.activate(support.at_root_boundary())

root_hook = HookPatch(
    id="{TEST_ROOT_HOOK}",
    trigger="nemo_automodel",
    run=activate_test,
    undo=support.clear,
)
from training_musa_adaptor.patches.automodel import install
install(external_patches=[root_hook])
"""

_TARGETS = (
    ("_enable_situ_triton", "replace_enable_situ_triton"),
    ("_situ_triton_applies", "replace_situ_applies"),
    ("_enable_attn_res_triton", "replace_enable_attn_res_triton"),
    ("_attn_res_triton_applies", "replace_attn_res_applies"),
)

_FAKE_TENSOR = """
class FakeTensor:
    def __init__(self, device_type, shape):
        self.device = SimpleNamespace(type=device_type)
        self.shape = torch.Size(shape)
        self.is_cuda = device_type == "cuda"

    def dim(self):
        return len(self.shape)
"""


class _FakeTensor:
    def __init__(self, device_type, shape):
        self.device = SimpleNamespace(type=device_type)
        self.shape = torch.Size(shape)
        self.is_cuda = device_type == "cuda"

    def dim(self):
        return len(self.shape)


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "checkout"
    package = root / "nemo_automodel"
    situ_dir = package / "components" / "models" / "kimi_k3"
    situ_dir.mkdir(parents=True)
    package.joinpath("__init__.py").write_text("def example(): return 7\n")
    for parent in (package / "components", package / "components" / "models", situ_dir):
        parent.joinpath("__init__.py").write_text("")
    situ_py = situ_dir / "situ.py"
    situ_py.write_text(SITU_SOURCE)
    return root, situ_py


def run_process(root, code, *, extra_env=None):
    """Run the full-chain subprocess with a hidden MUSA device.

    With ``MUSA_VISIBLE_DEVICES`` empty the support probe still loads the
    real torch_musa runtime but reports no visible device, so the device
    hook declines quietly while the import boundary triggers the automodel
    patch installation.
    """
    environment = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        TRAINING_MUSA_ADAPTOR_AUTOLOAD="0",
        MUSA_VISIBLE_DEVICES="",
        PYTHONPATH=os.pathsep.join(
            [str(root), str(Path(__file__).resolve().parents[1] / "src")]
        ),
    )
    if extra_env:
        environment.update(extra_env)
    return subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=environment,
        cwd=root,
        capture_output=True,
        text=True,
    )


def _config_path(root):
    from tests.conftest import write_patch_config

    return write_patch_config(
        root,
        only=[
            _support.ROOT_HOOK,
            _situ.SITU_ENABLE_ID,
            _situ.SITU_APPLIES_ID,
            _situ.ATTN_RES_ENABLE_ID,
            _situ.ATTN_RES_APPLIES_ID,
            TEST_ROOT_HOOK,
        ],
    )


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _install_synthetic(monkeypatch, root, situ_py):
    model = _load_module(MODULE, situ_py)
    root_module = _load_module(
        "nemo_automodel", root / "nemo_automodel" / "__init__.py"
    )
    monkeypatch.setitem(sys.modules, MODULE, model)
    monkeypatch.setitem(sys.modules, "nemo_automodel", root_module)
    monkeypatch.setattr(_situ, "_WARNED", set())
    _support.activate(root)
    return model


def _param_names(func):
    code = func.__code__
    return code.co_varnames[: code.co_argcount]


def test_factory_wraps_targets(checkout, monkeypatch):
    root, situ_py = checkout
    model = _install_synthetic(monkeypatch, root, situ_py)
    try:
        for attr, factory_name in _TARGETS:
            original = getattr(model, attr)
            factory = getattr(_situ, factory_name)
            wrapper = factory(original)
            assert wrapper is not None
            assert hasattr(wrapper, _situ.APPLIED_MARKER)
            assert wrapper.__name__ == attr
            assert _param_names(wrapper) == _param_names(original)
    finally:
        _support.clear()


def test_full_chain_applies_and_routes(checkout):
    root, _ = checkout
    code = f"""
from types import SimpleNamespace

import training_musa_adaptor as tma
from training_musa_adaptor._engine import HookPatch
from training_musa_adaptor.backends import automodel_support as support
from training_musa_adaptor.patches.automodel import situ_triton as situ

{_ACTIVATION_CODE}
import torch
import nemo_automodel.components.models.kimi_k3.situ as situ_mod

for name in (
    "_enable_situ_triton",
    "_situ_triton_applies",
    "_enable_attn_res_triton",
    "_attn_res_triton_applies",
):
    assert hasattr(getattr(situ_mod, name), situ.APPLIED_MARKER), name
for patch_id in (
    situ.SITU_ENABLE_ID,
    situ.SITU_APPLIES_ID,
    situ.ATTN_RES_ENABLE_ID,
    situ.ATTN_RES_APPLIES_ID,
):
    assert tma.is_applied(patch_id), patch_id
{_FAKE_TENSOR}

situ_mod._enable_situ_triton()
assert situ_mod._SITU_TRITON_ENABLED is True
assert situ_mod._SITU_FAST_MATH is False
situ_mod._enable_situ_triton(fast_math=True)
assert situ_mod._SITU_FAST_MATH is False

assert situ_mod._situ_triton_applies(FakeTensor("musa", (4, 6)), None) is True
assert situ_mod._situ_triton_applies(FakeTensor("cuda", (4, 6)), None) is True
assert situ_mod._situ_triton_applies(torch.zeros(4, 6), None) is False

situ_mod._enable_attn_res_triton()
assert situ_mod._ATTN_RES_TRITON_ENABLED is True
assert situ_mod._attn_res_triton_applies(
    FakeTensor("musa", (3, 32)), FakeTensor("musa", (3, 2, 32))
) is True
assert situ_mod._attn_res_triton_applies(
    FakeTensor("cuda", (3, 32)), FakeTensor("cuda", (3, 2, 32))
) is True
assert situ_mod._attn_res_triton_applies(
    torch.zeros(3, 32), torch.zeros(3, 2, 32)
) is False
"""
    config = _config_path(root)
    proc = run_process(root, code, extra_env={"TRAINING_MUSA_ADAPTOR_CONFIG": config})
    assert proc.returncode == 0, proc.stderr


def test_arming_fast_math_and_predicates(checkout, monkeypatch, caplog):
    root, situ_py = checkout
    model = _install_synthetic(monkeypatch, root, situ_py)
    originals = {attr: getattr(model, attr) for attr, _ in _TARGETS}
    try:
        for attr, factory_name in _TARGETS:
            wrapper = getattr(_situ, factory_name)(originals[attr])
            setattr(model, attr, wrapper)

        model._enable_situ_triton()
        assert model._SITU_TRITON_ENABLED is True
        assert model._SITU_FAST_MATH is False

        with caplog.at_level(logging.WARNING, logger=_LOGGER):
            model._enable_situ_triton(fast_math=True)
            model._enable_situ_triton(fast_math=True)
        assert model._SITU_FAST_MATH is False
        messages = [record.getMessage() for record in caplog.records]
        assert len(messages) == 1
        assert "triton_fast_math" in messages[0]
        assert "cannot compile on MUSA" in messages[0]

        model._enable_attn_res_triton()
        assert model._ATTN_RES_TRITON_ENABLED is True

        musa_gate = _FakeTensor("musa", (4, 6))
        assert model._situ_triton_applies(musa_gate, None) is True
        assert model._situ_triton_applies(_FakeTensor("cuda", (4, 6)), None) is True
        assert (
            model._situ_triton_applies(torch.zeros(4, 6), None)
            is originals["_situ_triton_applies"](torch.zeros(4, 6), None)
            is False
        )
        assert model._situ_triton_applies(_FakeTensor("musa", (4, 5)), None) is False
        assert model._situ_triton_applies(_FakeTensor("musa", (0, 6)), None) is False
        weights_ok = _FakeTensor("musa", (4, 1))
        assert model._situ_triton_applies(musa_gate, weights_ok) is True
        assert model._situ_triton_applies(musa_gate, _FakeTensor("musa", (4,))) is False
        assert (
            model._situ_triton_applies(musa_gate, _FakeTensor("musa", (4, 2))) is False
        )

        prefix, block = _FakeTensor("musa", (3, 32)), _FakeTensor("musa", (3, 2, 32))
        assert model._attn_res_triton_applies(prefix, block) is True
        assert (
            model._attn_res_triton_applies(_FakeTensor("cuda", (3, 32)), block) is True
        )
        cpu_prefix = torch.zeros(3, 32)
        assert (
            model._attn_res_triton_applies(cpu_prefix, block)
            is originals["_attn_res_triton_applies"](cpu_prefix, block)
            is False
        )
        assert (
            model._attn_res_triton_applies(prefix, _FakeTensor("musa", (2, 2, 32)))
            is False
        )
        assert (
            model._attn_res_triton_applies(prefix, _FakeTensor("musa", (3, 2, 31)))
            is False
        )
        assert (
            model._attn_res_triton_applies(prefix, _FakeTensor("musa", (3, 5, 32)))
            is False
        )
        assert model._attn_res_triton_applies(_FakeTensor("musa", (3, 33)), block) is (
            False
        )
        assert (
            model._attn_res_triton_applies(_FakeTensor("musa", (3, 32, 4)), block)
            is False
        )
        assert (
            model._attn_res_triton_applies(prefix, _FakeTensor("musa", (3, 2))) is False
        )
        assert model._attn_res_triton_applies(_FakeTensor("musa", (0, 32)), block) is (
            False
        )

        model._SITU_TRITON_ENABLED = False
        model._ATTN_RES_TRITON_ENABLED = False
        assert model._situ_triton_applies(musa_gate, None) is False
        assert model._attn_res_triton_applies(prefix, block) is False

        model._HAVE_SITU_TRITON = False
        model._enable_situ_triton()
        model._enable_attn_res_triton()
        assert model._SITU_TRITON_ENABLED is False
        assert model._ATTN_RES_TRITON_ENABLED is False
    finally:
        _support.clear()
