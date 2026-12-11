"""Offline KDA TileLang routing contracts on a synthetic AutoModel checkout."""

import importlib.util
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from training_musa_adaptor.backends import automodel_support as _support
from training_musa_adaptor.patches.automodel import kda_tilelang as _kda

MODULE = _kda.MODULE
_LOGGER = "training_musa_adaptor.patches.automodel.kda_tilelang"

MODEL_SOURCE = """import torch


class KimiKDAFp32Params:
    def __init__(self, head_dim=128):
        self.A_log = torch.zeros(1)
        self.dt_bias = torch.zeros(1)

    def forward(self, g, head_dim, lower_bound, use_fused_gate=True):
        return g + self.A_log + self.dt_bias + lower_bound

    def __call__(self, g, head_dim, lower_bound, use_fused_gate=True):
        return self.forward(g, head_dim, lower_bound, use_fused_gate)


def chunk_kda(
    q,
    k,
    v,
    g,
    beta,
    scale=None,
    initial_state=None,
    output_final_state=False,
    cu_seqlens=None,
    use_qk_l2norm_in_kernel=False,
    safe_gate=False,
    transpose_state_layout=True,
    disable_recompute=False,
    cp_context=None,
    **kwargs,
):
    return q, None
"""

OPS_SOURCE = """def is_backend_available(name):
    return name == "tilelang"


class _REGISTRY:
    @staticmethod
    def resolve(name):
        return "backend:" + name


def kimi_delta_attention(
    q,
    k,
    v,
    g,
    beta,
    A_log=None,
    dt_bias=None,
    scale=None,
    lower_bound=None,
    cu_seqlens=None,
):
    return (q, None)
"""

TEST_ROOT_HOOK = "test.kda.root"

_ACTIVATION_CODE = f"""
import torch, types
torch.musa = types.SimpleNamespace(is_available=lambda: False)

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


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "checkout"
    package = root / "nemo_automodel"
    model_dir = package / "components" / "models" / "kimi_k3"
    model_dir.mkdir(parents=True)
    package.joinpath("__init__.py").write_text("def example(): return 7\n")
    for parent in (
        package / "components",
        package / "components" / "models",
        model_dir,
    ):
        parent.joinpath("__init__.py").write_text("")
    model_py = model_dir / "model.py"
    model_py.write_text(MODEL_SOURCE)
    ops_root = tmp_path / "ops_root"
    attention = ops_root / "torch_musa_op_extension" / "attention"
    attention.mkdir(parents=True)
    ops_root.joinpath("torch_musa_op_extension", "__init__.py").write_text("")
    attention.joinpath("__init__.py").write_text("")
    attention.joinpath("kimi_delta_attention.py").write_text(OPS_SOURCE)
    return root, model_py, ops_root


def run_process(root, code, *, extra_path=(), extra_env=None):
    environment = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        TRAINING_MUSA_ADAPTOR_AUTOLOAD="0",
        PYTHONPATH=os.pathsep.join(
            [
                *(str(path) for path in extra_path),
                str(root),
                str(Path(__file__).resolve().parents[1] / "src"),
            ]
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
            _kda.GATE_STASH_ID,
            _kda.CHUNK_ID,
            TEST_ROOT_HOOK,
        ],
    )


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _install_synthetic(monkeypatch, root, model_py):
    model = _load_module(MODULE, model_py)
    root_module = _load_module(
        "nemo_automodel", root / "nemo_automodel" / "__init__.py"
    )
    monkeypatch.setitem(sys.modules, MODULE, model)
    monkeypatch.setitem(sys.modules, "nemo_automodel", root_module)
    _support.activate(root)
    return model


def test_full_routing_applies_stash_and_chunk(checkout):
    root, _, ops_root = checkout
    code = f"""
import training_musa_adaptor as tma
from training_musa_adaptor._engine import HookPatch
from training_musa_adaptor.backends import automodel_support as support
from training_musa_adaptor.patches.automodel import kda_tilelang as kda

{_ACTIVATION_CODE}
import nemo_automodel.components.models.kimi_k3.model as model

import torch
assert hasattr(model.KimiKDAFp32Params.forward, kda.STASH_MARKER)
assert hasattr(model.chunk_kda, kda.STASH_MARKER)
assert tma.is_applied(kda.GATE_STASH_ID)
assert tma.is_applied(kda.CHUNK_ID)

params = model.KimiKDAFp32Params()
g = torch.randn(2, 3, 4, 128)
out = params(g, 128, -3.0)
stash = kda._STASH.get()
assert stash is not None
assert stash.g_raw is g
assert stash.a_log is not params.A_log
assert torch.equal(stash.a_log, params.A_log)
assert torch.equal(stash.dt_bias, params.dt_bias)
expected = g + params.A_log + params.dt_bias + (-3.0)
assert torch.equal(out, expected)

q = torch.randn(2, 6, 4, 128)
k = torch.randn_like(q)
v = torch.randn_like(q)
gate = torch.randn_like(q)
beta = torch.rand(2, 6, 4)
got, got_state = model.chunk_kda(
    q, k, v, gate, beta, use_qk_l2norm_in_kernel=True, safe_gate=True
)
from training_musa_adaptor.ops.kda_basic import chunk_kda as basic_chunk
ref, ref_state = basic_chunk(
    q=q, k=k, v=v, g=gate, beta=beta,
    use_qk_l2norm_in_kernel=True, safe_gate=True,
)
assert torch.equal(got, ref)
assert got_state is None and ref_state is None
"""
    config = _config_path(root)
    proc = run_process(
        root,
        code,
        extra_path=[ops_root],
        extra_env={"TRAINING_MUSA_ADAPTOR_CONFIG": config},
    )
    assert proc.returncode == 0, proc.stderr


def test_missing_operator_raises_loud_on_import(checkout):
    root, _, _ = checkout
    code = f"""
import sys
sys.modules["torch_musa_op_extension"] = None
from training_musa_adaptor import TrainingMusaAdaptorError
from training_musa_adaptor._engine import HookPatch
from training_musa_adaptor.backends import automodel_support as support
from training_musa_adaptor.patches.automodel import kda_tilelang as kda

{_ACTIVATION_CODE}
try:
    import nemo_automodel.components.models.kimi_k3.model
except TrainingMusaAdaptorError as error:
    cause = error.__cause__
    assert isinstance(cause, ImportError), repr(cause)
    assert "torch_musa_op_extension" in str(cause), str(cause)
else:
    raise AssertionError("import succeeded without the operator package")
"""
    proc = run_process(root, code)
    assert proc.returncode == 0, proc.stderr


def test_chunk_fallback_parity_and_once_warning(checkout, monkeypatch, caplog):
    from training_musa_adaptor.ops.kda_basic import chunk_kda as basic_chunk

    root, model_py, ops_root = checkout
    _install_synthetic(monkeypatch, root, model_py)
    monkeypatch.setattr(_kda, "_KDA_MODULE", None)
    monkeypatch.setattr(_kda, "_WARNED", set())
    monkeypatch.syspath_prepend(str(ops_root))
    try:
        wrapper = _kda.replace_chunk_kda(None)
        assert wrapper is not None
        q = torch.randn(2, 6, 4, 128)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        gate = torch.randn_like(q)
        beta = torch.rand(2, 6, 4)
        reference, reference_state = basic_chunk(
            q=q,
            k=k,
            v=v,
            g=gate,
            beta=beta,
            use_qk_l2norm_in_kernel=True,
            safe_gate=True,
        )
        with caplog.at_level(logging.WARNING, logger=_LOGGER):
            got, got_state = wrapper(
                q,
                k,
                v,
                gate,
                beta,
                use_qk_l2norm_in_kernel=True,
                safe_gate=True,
            )
            assert torch.equal(got, reference)
            assert got_state is None and reference_state is None
            stash = _kda._StashedGate(
                g_raw=gate,
                a_log=torch.zeros(1),
                dt_bias=torch.zeros(1),
                lower_bound=-3.0,
            )
            _kda._STASH.set(stash)
            got, _ = wrapper(
                q,
                k,
                v,
                gate,
                beta,
                use_qk_l2norm_in_kernel=True,
                safe_gate=True,
            )
            assert torch.equal(got, reference)
            assert _kda._STASH.get() is None
            got, _ = wrapper(
                q,
                k,
                v,
                gate,
                beta,
                use_qk_l2norm_in_kernel=True,
                safe_gate=True,
            )
            assert torch.equal(got, reference)
        messages = [record.getMessage() for record in caplog.records]
        assert len(messages) == 2
        assert "no stashed gate" in messages[0]
        assert "not a musa device" in messages[1]
    finally:
        _support.clear()
        _kda._STASH.set(None)
        for module_name in (
            "torch_musa_op_extension",
            "torch_musa_op_extension.attention",
            "torch_musa_op_extension.attention.kimi_delta_attention",
        ):
            sys.modules.pop(module_name, None)
