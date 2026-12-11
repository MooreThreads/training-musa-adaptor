"""Offline fused-MoE routing contracts on a synthetic AutoModel checkout."""

import importlib.util
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from training_musa_adaptor.backends import automodel_support as _support
from training_musa_adaptor.patches.automodel import moe_fused as _moe

MODULE = _moe.MODULE
_LOGGER = "training_musa_adaptor.patches.automodel.moe_fused"

EXPERTS_SOURCE = """import functools
from types import SimpleNamespace

import torch


def _situ_grouped(gate_up, beta, linear_beta):
    inter = gate_up.shape[-1] // 2
    g = gate_up[..., :inter].float()
    u0 = gate_up[..., inter:].float()
    tg = torch.tanh(g / beta)
    a = beta * tg * torch.sigmoid(g)
    u = u0 if linear_beta is None else linear_beta * torch.tanh(u0 / linear_beta)
    return (a * u).to(gate_up.dtype)


class GroupedExperts:
    def __init__(
        self,
        n_local=3,
        hidden=8,
        inter=12,
        apply_after=True,
        gated=True,
        beta=0.7,
        linear_beta=None,
    ):
        self.n_local = n_local
        self.hidden = hidden
        self.inter = inter
        self.config = SimpleNamespace(apply_router_weight_after_down=apply_after)
        self.is_gated = gated
        self.expert_activation_grouped = functools.partial(
            _situ_grouped, beta=beta, linear_beta=linear_beta
        )

    def _forward_loop(
        self,
        x,
        weights,
        indices,
        token_mask,
        gate_and_up_projs,
        down_projs,
        gate_up_proj_bias,
        down_proj_bias,
        n_local_experts,
        experts_start_idx,
        experts_end_idx,
        post_expert_output,
    ):
        n_tokens, top_k = weights.shape
        out = torch.zeros(n_tokens, top_k, x.shape[1], dtype=x.dtype)
        for e in range(n_local_experts):
            pair = (indices - experts_start_idx == e) & token_mask.unsqueeze(-1)
            if not pair.any():
                continue
            sel = pair.nonzero(as_tuple=False)
            t_idx, k_idx = sel[:, 0], sel[:, 1]
            xi = x.index_select(0, t_idx).float()
            gu = xi @ gate_and_up_projs[e].float().t()
            act = self.expert_activation_grouped(gu).float()
            oi = act @ down_projs[e].float().t()
            out[t_idx, k_idx] = oi.to(x.dtype)
        if self.config.apply_router_weight_after_down:
            out = out.float() * weights.unsqueeze(-1)
        return out
"""

TEST_ROOT_HOOK = "test.moe_fused.root"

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

N_LOCAL, START, HIDDEN, INTER, TOP_K, N_TOKENS = 3, 2, 8, 12, 2, 6


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "checkout"
    package = root / "nemo_automodel"
    moe_dir = package / "components" / "moe"
    moe_dir.mkdir(parents=True)
    package.joinpath("__init__.py").write_text("def example(): return 7\n")
    for parent in (package / "components", moe_dir):
        parent.joinpath("__init__.py").write_text("")
    experts_py = moe_dir / "experts.py"
    experts_py.write_text(EXPERTS_SOURCE)
    return root, experts_py


def run_process(root, code, *, extra_env=None):
    """Run the full-chain subprocess with a hidden MUSA device.

    With ``MUSA_VISIBLE_DEVICES`` empty the support probe still loads the
    real torch_musa runtime but reports no visible device, so the device
    hook declines quietly while the fused-MoE factory imports torchada
    against the registered backend module.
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
    # MATE resolves a build target when torchada imports it, even for the CPU fallback.
    environment.setdefault("MATE_MUSA_ARCH_LIST", "3.1")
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
        root, only=[_support.ROOT_HOOK, _moe.MOE_ID, TEST_ROOT_HOOK]
    )


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _install_synthetic(monkeypatch, root, experts_py):
    model = _load_module(MODULE, experts_py)
    root_module = _load_module(
        "nemo_automodel", root / "nemo_automodel" / "__init__.py"
    )
    monkeypatch.setitem(sys.modules, MODULE, model)
    monkeypatch.setitem(sys.modules, "nemo_automodel", root_module)
    monkeypatch.setattr(_moe, "_WARNED", set())
    _support.activate(root)
    return model


def _call_args():
    torch.manual_seed(11)
    x = torch.randn(N_TOKENS, HIDDEN, dtype=torch.bfloat16)
    weights = torch.rand(N_TOKENS, TOP_K, dtype=torch.float32)
    indices = torch.randint(
        START, START + N_LOCAL + 2, (N_TOKENS, TOP_K), dtype=torch.int64
    )
    token_mask = torch.tensor([True, True, True, True, False, True], dtype=torch.bool)
    w1 = torch.randn(N_LOCAL, 2 * INTER, HIDDEN, dtype=torch.bfloat16)
    w2 = torch.randn(N_LOCAL, HIDDEN, INTER, dtype=torch.bfloat16)
    return (
        x,
        weights,
        indices,
        token_mask,
        w1,
        w2,
        None,
        None,
        N_LOCAL,
        START,
        START + N_LOCAL,
        None,
    )


def test_factory_wraps_target(checkout, monkeypatch):
    root, experts_py = checkout
    model = _install_synthetic(monkeypatch, root, experts_py)
    original = model.GroupedExperts._forward_loop
    try:
        wrapper = _moe.replace_forward_loop(original)
        assert wrapper is not None
        assert hasattr(wrapper, _moe.APPLIED_MARKER)
        assert wrapper.__name__ == "_forward_loop"
    finally:
        _support.clear()


def test_full_routing_applies_wrapper(checkout):
    root, _ = checkout
    code = f"""
import training_musa_adaptor as tma
from training_musa_adaptor._engine import HookPatch
from training_musa_adaptor.backends import automodel_support as support
from training_musa_adaptor.patches.automodel import moe_fused as moe

{_ACTIVATION_CODE}
import nemo_automodel.components.moe.experts as experts

import torch
assert hasattr(experts.GroupedExperts._forward_loop, moe.APPLIED_MARKER)
assert tma.is_applied(moe.MOE_ID)

torch.manual_seed(11)
expert = experts.GroupedExperts()
x = torch.randn({N_TOKENS}, {HIDDEN}, dtype=torch.bfloat16)
weights = torch.rand({N_TOKENS}, {TOP_K}, dtype=torch.float32)
indices = torch.randint(
    {START}, {START} + {N_LOCAL} + 2, ({N_TOKENS}, {TOP_K}), dtype=torch.int64
)
token_mask = torch.tensor([True, True, True, True, False, True], dtype=torch.bool)
w1 = torch.randn({N_LOCAL}, 2 * {INTER}, {HIDDEN}, dtype=torch.bfloat16)
w2 = torch.randn({N_LOCAL}, {HIDDEN}, {INTER}, dtype=torch.bfloat16)
args = (
    x, weights, indices, token_mask, w1, w2, None, None,
    {N_LOCAL}, {START}, {START} + {N_LOCAL}, None,
)
reference = experts.GroupedExperts._forward_loop.__wrapped__(expert, *args)
got = expert._forward_loop(*args)
assert torch.equal(got, reference)
assert got.dtype == reference.dtype
"""
    config = _config_path(root)
    proc = run_process(root, code, extra_env={"TRAINING_MUSA_ADAPTOR_CONFIG": config})
    assert proc.returncode == 0, proc.stderr


def test_fallback_parity_and_once_warning(checkout, monkeypatch, caplog):
    root, experts_py = checkout
    model = _install_synthetic(monkeypatch, root, experts_py)
    original = model.GroupedExperts._forward_loop
    try:
        wrapper = _moe.replace_forward_loop(original)
        expert = model.GroupedExperts()
        args = _call_args()
        reference = original(expert, *args)
        with caplog.at_level(logging.WARNING, logger=_LOGGER):
            got = wrapper(expert, *args)
            got_again = wrapper(expert, *args)
        assert torch.equal(got, reference)
        assert torch.equal(got_again, reference)
        messages = [record.getMessage() for record in caplog.records]
        assert len(messages) == 1
        assert "not a MUSA device" in messages[0]
        assert "falling back to the reference loop" in messages[0]
    finally:
        _support.clear()


def test_profile_rejections_fall_back(checkout, monkeypatch, caplog):
    root, experts_py = checkout
    model = _install_synthetic(monkeypatch, root, experts_py)
    original = model.GroupedExperts._forward_loop
    try:
        wrapper = _moe.replace_forward_loop(original)
        after_false = model.GroupedExperts(apply_after=False)
        gated_false = model.GroupedExperts(gated=False)
        args = _call_args()
        with caplog.at_level(logging.WARNING, logger=_LOGGER):
            got_after = wrapper(after_false, *args)
            got_gated = wrapper(gated_false, *args)
        assert torch.equal(got_after, original(after_false, *args))
        assert torch.equal(got_gated, original(gated_false, *args))
        messages = [record.getMessage() for record in caplog.records]
        assert len(messages) == 2
        assert "apply_router_weight_after_down=True only" in messages[0]
        assert "gated experts only" in messages[1]
    finally:
        _support.clear()
