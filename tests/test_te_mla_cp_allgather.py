"""Unit tests for TE 2.13 heterogeneous MLA CP all_gather adaptor patches."""

from __future__ import annotations

import inspect
import sys
import textwrap
import types

import pytest

from training_musa_adaptor._engine import Engine
from training_musa_adaptor.patches import transformer_engine as te_patches

_CP_MODULE = (
    "transformer_engine.pytorch.attention.dot_product_attention.context_parallel"
)
_PATCH_IDS = (
    "te.cp.mla-allgather-forward",
    "te.cp.mla-allgather-backward",
    "te.cp.mla-allgather-allow",
)

_FAKE_CP_SOURCE = textwrap.dedent(
    """
    import torch

    class AttnFuncWithCPAndKVAllGather(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v):
            out = torch.empty_like(q)
            ctx.save_for_backward(q, k, v)
            return out

        @staticmethod
        def backward(ctx, dout, *_args):
            cp_size = 4
            q, k, v = ctx.saved_tensors
            dout = dout.view(q.shape)
            dq = torch.empty_like(q)
            dk = torch.zeros((k.shape[0] * cp_size, *k.shape[1:]), dtype=k.dtype, device=k.device)
            dv = torch.zeros_like(dk)
            return dq, dk, dv

    def attn_forward_func_with_cp(q, k, v, cp_comm_type="all_gather"):
        enable_mla = k.shape[-1] != v.shape[-1]
        assert not enable_mla or cp_comm_type in [
            "p2p",
            "a2a+p2p",
        ], f"Context parallelism does not support MLA with {cp_comm_type=}!"
        return AttnFuncWithCPAndKVAllGather.apply(q, k, v)
    """
)

_FIXED_CP_SOURCE = textwrap.dedent(
    """
    import torch

    class AttnFuncWithCPAndKVAllGather(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v):
            out = torch.empty((*q.shape[:-1], v.shape[-1]), dtype=q.dtype, device=q.device)
            return out

        @staticmethod
        def backward(ctx, dout, *_args):
            cp_size = 4
            q, k, v = ctx.saved_tensors
            dout = dout.view((*q.shape[:-1], v.shape[-1]))
            dk = torch.zeros((k.shape[0] * cp_size, *k.shape[1:]), dtype=k.dtype, device=k.device)
            dv = torch.zeros((v.shape[0] * cp_size, *v.shape[1:]), dtype=v.dtype, device=v.device)
            return torch.empty_like(q), dk, dv

    def attn_forward_func_with_cp(q, k, v, cp_comm_type="all_gather"):
        enable_mla = k.shape[-1] != v.shape[-1]
        assert not enable_mla or cp_comm_type in [
            "p2p",
            "a2a+p2p",
            "all_gather",
        ], f"Context parallelism does not support MLA with {cp_comm_type=}!"
        return AttnFuncWithCPAndKVAllGather.apply(q, k, v)
    """
)


def _load_fake_cp_module(tmp_path, source: str, module_name: str):
    path = tmp_path / "context_parallel.py"
    path.write_text(source)
    mod = types.ModuleType(module_name)
    mod.__file__ = str(path)
    mod.__dict__["__name__"] = module_name
    exec(compile(source, str(path), "exec"), mod.__dict__)
    return mod


def test_mla_cp_allgather_patches_registered_and_gated():
    by_id = {p.id: p for p in te_patches.PATCHES}
    for pid in _PATCH_IDS:
        assert pid in by_id
        patch = by_id[pid]
        assert "transformer-engine>=2.13,<2.14" in patch.version_gates
        assert "torch_musa>=2.9.0,<2.10.0" in patch.version_gates
    assert by_id["te.cp.mla-allgather-allow"].rebind_prefixes == (
        "transformer_engine.pytorch.attention.dot_product_attention",
    )


def test_mla_cp_allgather_rewrites_and_executes_heterogeneous_shapes(tmp_path):
    torch = pytest.importorskip("torch")
    mod = _load_fake_cp_module(tmp_path, _FAKE_CP_SOURCE, _CP_MODULE)

    q = torch.randn(4, 2, 192, requires_grad=True)
    k = torch.randn(4, 2, 192, requires_grad=True)
    v = torch.randn(4, 2, 128, requires_grad=True)

    # Before patching: heterogeneous MLA with all_gather raises AssertionError.
    with pytest.raises(AssertionError, match="does not support MLA"):
        mod.attn_forward_func_with_cp(q, k, v, cp_comm_type="all_gather")

    fwd_orig = mod.AttnFuncWithCPAndKVAllGather.__dict__["forward"].__func__
    bwd_orig = mod.AttnFuncWithCPAndKVAllGather.__dict__["backward"].__func__
    fn_orig = mod.attn_forward_func_with_cp

    fwd_new = te_patches.replace_te_cp_mla_allgather_forward(fwd_orig)
    bwd_new = te_patches.replace_te_cp_mla_allgather_backward(bwd_orig)
    fn_new = te_patches.replace_te_cp_mla_allgather_allow(fn_orig)

    assert fwd_new is not None
    assert bwd_new is not None
    assert fn_new is not None
    assert inspect.signature(fwd_new, follow_wrapped=False) == inspect.signature(
        fwd_orig, follow_wrapped=False
    )
    assert inspect.signature(bwd_new, follow_wrapped=False) == inspect.signature(
        bwd_orig, follow_wrapped=False
    )
    assert inspect.signature(fn_new, follow_wrapped=False) == inspect.signature(
        fn_orig, follow_wrapped=False
    )

    mod.AttnFuncWithCPAndKVAllGather.forward = staticmethod(fwd_new)
    mod.AttnFuncWithCPAndKVAllGather.backward = staticmethod(bwd_new)
    mod.attn_forward_func_with_cp = fn_new

    # Non-supported comm type still raises original assertion.
    with pytest.raises(AssertionError, match="does not support MLA"):
        mod.attn_forward_func_with_cp(q, k, v, cp_comm_type="a2a")

    out = mod.attn_forward_func_with_cp(q, k, v, cp_comm_type="all_gather")
    assert tuple(out.shape) == (4, 2, 128)

    class _Ctx:
        saved_tensors = (q.detach(), k.detach(), v.detach())

    dq, dk, dv = mod.AttnFuncWithCPAndKVAllGather.backward(
        _Ctx(), torch.randn(4, 2, 128)
    )
    assert tuple(dq.shape) == (4, 2, 192)
    assert tuple(dk.shape) == (16, 2, 192)
    assert tuple(dv.shape) == (16, 2, 128)


def test_mla_cp_allgather_declines_already_fixed_source(tmp_path):
    pytest.importorskip("torch")
    mod = _load_fake_cp_module(tmp_path, _FIXED_CP_SOURCE, _CP_MODULE)
    fwd_orig = mod.AttnFuncWithCPAndKVAllGather.__dict__["forward"].__func__
    bwd_orig = mod.AttnFuncWithCPAndKVAllGather.__dict__["backward"].__func__
    fn_orig = mod.attn_forward_func_with_cp

    assert te_patches.replace_te_cp_mla_allgather_forward(fwd_orig) is None
    assert te_patches.replace_te_cp_mla_allgather_backward(bwd_orig) is None
    assert te_patches.replace_te_cp_mla_allgather_allow(fn_orig) is None


def test_mla_cp_allgather_engine_rebind_and_undo(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    cp_mod = _load_fake_cp_module(tmp_path, _FAKE_CP_SOURCE, _CP_MODULE)
    backends_name = "transformer_engine.pytorch.attention.dot_product_attention.backends"
    backends_mod = types.ModuleType(backends_name)
    backends_mod.attn_forward_func_with_cp = cp_mod.attn_forward_func_with_cp

    orig_fwd = inspect.getattr_static(cp_mod.AttnFuncWithCPAndKVAllGather, "forward")
    orig_bwd = inspect.getattr_static(cp_mod.AttnFuncWithCPAndKVAllGather, "backward")
    orig_fn = cp_mod.attn_forward_func_with_cp

    monkeypatch.setitem(sys.modules, _CP_MODULE, cp_mod)
    monkeypatch.setitem(sys.modules, backends_name, backends_mod)

    selected = [p for p in te_patches.PATCHES if p.id in _PATCH_IDS]
    engine = Engine()
    engine.register(selected)
    engine.install()
    try:
        for pid in _PATCH_IDS:
            assert engine.is_applied(pid), f"{pid} not applied: {engine.status()}"
        # Rebind worked on backends.py direct import.
        assert backends_mod.attn_forward_func_with_cp is cp_mod.attn_forward_func_with_cp
        assert backends_mod.attn_forward_func_with_cp is not orig_fn
        assert inspect.getattr_static(cp_mod.AttnFuncWithCPAndKVAllGather, "forward") is not orig_fwd
        assert inspect.getattr_static(cp_mod.AttnFuncWithCPAndKVAllGather, "backward") is not orig_bwd
    finally:
        engine.uninstall()

    assert backends_mod.attn_forward_func_with_cp is orig_fn
    assert cp_mod.attn_forward_func_with_cp is orig_fn
    assert inspect.getattr_static(cp_mod.AttnFuncWithCPAndKVAllGather, "forward") is orig_fwd
    assert inspect.getattr_static(cp_mod.AttnFuncWithCPAndKVAllGather, "backward") is orig_bwd
