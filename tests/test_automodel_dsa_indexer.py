"""Offline DSA indexer MP31 dispatch contracts on a synthetic AutoModel checkout."""

import importlib.util
import inspect
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from training_musa_adaptor.backends import automodel_support as _support  # noqa: E402
from training_musa_adaptor.patches.automodel import (  # noqa: E402
    dsa_indexer_tilelang as _mp,
)

MODULE = _mp.MODULE
_LOGGER = "training_musa_adaptor.patches.automodel.dsa_indexer_tilelang"

MODEL_SOURCE = '''"""Synthetic kimi_k3 model module: the audited indexer selection loop."""
import torch


class KimiDSAIndexer(torch.nn.Module):
    """Mirror of the NeMo indexer projections and chunked per-head select."""

    _query_chunk_size = 2048

    def __init__(self, heads=32, head_dim=128, topk=512, q_in=512, hidden=512):
        super().__init__()
        self.num_heads = heads
        self.head_dim = head_dim
        self.index_topk = topk
        self.score_scale = (head_dim * heads) ** -0.5
        self.wq_b = torch.nn.Linear(
            q_in, heads * head_dim, bias=False, dtype=torch.bfloat16
        )
        self.weights_proj = torch.nn.Linear(
            hidden, heads, bias=False, dtype=torch.bfloat16
        )
        self.requires_grad_(False)

    def select(self, hidden_states, query_input, index_keys, allowed):
        """Keep the top index_topk keys of the allowed relation."""
        if index_keys.shape[1] <= self.index_topk:
            return allowed
        batch, query_length = query_input.shape[:2]
        queries = self.wq_b(query_input).view(
            batch, query_length, self.num_heads, self.head_dim
        )
        weights = self.weights_proj(hidden_states).float() * self.score_scale
        keys = index_keys.float().transpose(1, 2)
        scores = torch.zeros(
            batch,
            query_length,
            index_keys.shape[1],
            dtype=torch.float32,
            device=query_input.device,
        )
        for start in range(0, query_length, self._query_chunk_size):
            end = min(start + self._query_chunk_size, query_length)
            chunk = scores[:, start:end]
            for head in range(self.num_heads):
                logits = torch.bmm(queries[:, start:end, head].float(), keys)
                chunk.addcmul_(logits.relu_(), weights[:, start:end, head, None])
            chunk.masked_fill_(~allowed[:, start:end], float("-inf"))
        topk = scores.topk(self.index_topk, dim=-1)
        selected = torch.zeros_like(allowed)
        selected.scatter_(2, topk.indices, topk.values.isfinite())
        return selected
'''

TEST_ROOT_HOOK = "test.dsa_indexer.root"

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

LENGTH, HEADS, HEAD_DIM, TOPK, Q_IN, HIDDEN = 256, 32, 128, 64, 512, 512


def _make_checkout(base):
    package = base / "nemo_automodel"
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
    return base, model_py


@pytest.fixture
def checkout(tmp_path):
    return _make_checkout(tmp_path / "checkout")


def run_process(root, code, *, extra_env=None):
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
        root, only=[_support.ROOT_HOOK, _mp.SELECT_ID, TEST_ROOT_HOOK]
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
    monkeypatch.setattr(_mp, "_WARNED", set())
    _support.activate(root)
    return model


def _doc_causal_allowed(length, blocks=4):
    position = torch.arange(length)
    doc = position * blocks // length
    return (position[None, :] <= position[:, None]) & (doc[:, None] == doc[None, :])


def _operands(seed=7, length=LENGTH):
    torch.manual_seed(seed)
    hidden = torch.randn(1, length, HIDDEN, dtype=torch.bfloat16)
    query_input = torch.randn(1, length, Q_IN, dtype=torch.bfloat16)
    keys = torch.randn(1, length, HEAD_DIM, dtype=torch.bfloat16)
    allowed = _doc_causal_allowed(length)[None]
    return hidden, query_input, keys, allowed


def _make_kernel_stub(recorded):
    """Contract-faithful stand-in for the MP31 indexer_forward_wrapper."""

    def _kernel(
        q,
        k,
        w,
        *,
        ratio,
        qhead_per_kv_head,
        m_block_size,
        n_block_size,
        q_stage,
        kv_stage,
        sm_scale,
    ):
        recorded.append(
            dict(
                q=tuple(q.shape),
                q_dtype=q.dtype,
                k=tuple(k.shape),
                k_dtype=k.dtype,
                w=tuple(w.shape),
                w_dtype=w.dtype,
                ratio=ratio,
                qhead_per_kv_head=qhead_per_kv_head,
                m_block_size=m_block_size,
                n_block_size=n_block_size,
                q_stage=q_stage,
                kv_stage=kv_stage,
                sm_scale=sm_scale,
            )
        )
        assert ratio == 1
        assert q.dtype is torch.bfloat16
        assert k.dtype is torch.bfloat16
        assert w.dtype is torch.float32
        assert tuple(k.shape)[2] == 1
        keys = k.squeeze(2)
        logits = torch.einsum("bqhd,bkd->bqhk", q.float(), keys.float())
        scores = (logits.relu() * w[..., None]).sum(2) * sm_scale
        q_pos = torch.arange(q.shape[1])
        k_pos = torch.arange(k.shape[1])
        causal = k_pos[None, :] <= q_pos[:, None]
        return {"scores": scores.masked_fill(~causal, float("-inf"))}

    return _kernel


def test_factory_wraps_target(checkout, monkeypatch):
    pytest.importorskip("mudnn.deepseek_sparse_attention.indexer_forward.api_mp31")
    root, model_py = checkout
    model = _install_synthetic(monkeypatch, root, model_py)
    original = model.KimiDSAIndexer.select
    try:
        wrapper = _mp.replace_select(original)
        assert wrapper is not None
        assert wrapper is not original
        assert list(inspect.signature(wrapper).parameters) == [
            "self",
            "hidden_states",
            "query_input",
            "index_keys",
            "allowed",
        ]
        raw = inspect.unwrap(wrapper)
        assert raw.__code__ is not inspect.unwrap(original).__code__
        assert raw.__code__.co_name == "select"
        assert list(raw.__code__.co_varnames[: raw.__code__.co_argcount]) == [
            "self",
            "hidden_states",
            "query_input",
            "index_keys",
            "allowed",
        ]
        assert _mp._WRAPPER is not None
        assert "mudnn" in _mp._WRAPPER.__module__
    finally:
        _support.clear()


def test_factory_requires_active_boundary(checkout, monkeypatch):
    root, model_py = checkout
    model = _load_module(MODULE, model_py)
    monkeypatch.setitem(sys.modules, MODULE, model)
    monkeypatch.setattr(_support, "visible_musa", lambda: False)
    assert _mp.replace_select(model.KimiDSAIndexer.select) is None


def test_select_early_out_returns_allowed_verbatim(checkout, monkeypatch):
    monkeypatch.setattr(_mp, "load_mudnn_indexer", lambda: _make_kernel_stub([]))
    root, model_py = checkout
    model = _install_synthetic(monkeypatch, root, model_py)
    try:
        wrapper = _mp.replace_select(model.KimiDSAIndexer.select)
        indexer = model.KimiDSAIndexer(topk=LENGTH)
        keys = torch.randn(1, LENGTH, HEAD_DIM, dtype=torch.bfloat16)
        allowed = torch.ones(1, LENGTH, LENGTH, dtype=torch.bool)
        out = wrapper(indexer, keys, keys, keys, allowed)
        assert out is allowed
    finally:
        _support.clear()


def test_select_off_device_falls_back_to_original(checkout, monkeypatch, caplog):
    monkeypatch.setattr(_mp, "load_mudnn_indexer", lambda: _make_kernel_stub([]))
    root, model_py = checkout
    model = _install_synthetic(monkeypatch, root, model_py)
    original = model.KimiDSAIndexer.select
    try:
        wrapper = _mp.replace_select(original)
        indexer = model.KimiDSAIndexer(topk=TOPK)
        hidden, query_input, keys, allowed = _operands()
        with caplog.at_level(logging.WARNING, logger=_LOGGER):
            got = wrapper(indexer, hidden, query_input, keys, allowed)
            wrapper(indexer, hidden, query_input, keys, allowed)
        reference = original(indexer, hidden, query_input, keys, allowed)
        assert torch.equal(got, reference)
        messages = [record.getMessage() for record in caplog.records]
        assert len(messages) == 1
        assert "not a musa device" in messages[0]
    finally:
        _support.clear()


def test_mp31_select_matches_reference(checkout, monkeypatch):
    root, model_py = checkout
    model = _install_synthetic(monkeypatch, root, model_py)
    try:
        indexer = model.KimiDSAIndexer(topk=TOPK)
        hidden, query_input, keys, allowed = _operands()
        recorded = []
        stub = _make_kernel_stub(recorded)
        got = _mp._mp31_select(indexer, hidden, query_input, keys, allowed, stub)
        reference = model.KimiDSAIndexer.select(
            indexer, hidden, query_input, keys, allowed
        )

        assert len(recorded) == 1
        call = recorded[0]
        assert call["q"] == (1, LENGTH, HEADS, HEAD_DIM)
        assert call["q_dtype"] is torch.bfloat16
        assert call["k"] == (1, LENGTH, 1, HEAD_DIM)
        assert call["k_dtype"] is torch.bfloat16
        assert call["w"] == (1, LENGTH, HEADS)
        assert call["w_dtype"] is torch.float32
        assert call["ratio"] == 1
        assert call["qhead_per_kv_head"] == HEADS
        assert call["m_block_size"] == 128
        assert call["n_block_size"] == 256
        assert call["q_stage"] == 2
        assert call["kv_stage"] == 4
        assert call["sm_scale"] == 1.0

        assert got.dtype is torch.bool
        assert got.shape == allowed.shape
        assert not bool((got & ~allowed).any().item()), "selection left allowed"
        assert not bool(got.triu(1).any().item()), "selection left the causal window"
        counts = got.sum(-1)
        assert torch.equal(counts, allowed.sum(-1).clamp(max=indexer.index_topk))
        overlap = (got & reference).sum(-1).float() / counts.clamp(min=1).float()
        assert float(overlap.mean().item()) >= 0.995
        assert float(overlap.min().item()) >= 0.95
    finally:
        _support.clear()


def test_mp31_select_operator_error_propagates(checkout, monkeypatch):
    root, model_py = checkout
    model = _install_synthetic(monkeypatch, root, model_py)
    try:
        indexer = model.KimiDSAIndexer()
        hidden, query_input, keys, allowed = _operands()

        def _refuse(*args, **kwargs):
            raise ValueError("stride contract violated")

        with pytest.raises(ValueError, match="stride contract violated"):
            _mp._mp31_select(indexer, hidden, query_input, keys, allowed, _refuse)
    finally:
        _support.clear()


def test_full_routing_applies_wrapper(checkout):
    pytest.importorskip("mudnn.deepseek_sparse_attention.indexer_forward.api_mp31")
    root, _ = checkout
    code = f"""
import training_musa_adaptor as tma
from training_musa_adaptor._engine import HookPatch
from training_musa_adaptor.backends import automodel_support as support
from training_musa_adaptor.patches.automodel import dsa_indexer_tilelang as dsa

{_ACTIVATION_CODE}
import nemo_automodel.components.models.kimi_k3.model as model

import torch
assert tma.is_applied(dsa.SELECT_ID)
assert dsa._WRAPPER is not None
assert "mudnn" in dsa._WRAPPER.__module__

import importlib.util
spec = importlib.util.spec_from_file_location("pristine_kimi_model", model.__file__)
pristine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pristine)

torch.manual_seed(7)
indexer = model.KimiDSAIndexer(topk={TOPK})
hidden = torch.randn(1, {LENGTH}, {HIDDEN}, dtype=torch.bfloat16)
query_input = torch.randn(1, {LENGTH}, {Q_IN}, dtype=torch.bfloat16)
keys = torch.randn(1, {LENGTH}, {HEAD_DIM}, dtype=torch.bfloat16)
position = torch.arange({LENGTH})
doc = position * 4 // {LENGTH}
allowed = (
    (position[None, :] <= position[:, None]) & (doc[:, None] == doc[None, :])
)[None]
got = indexer.select(hidden, query_input, keys, allowed)
baseline = pristine.KimiDSAIndexer.select(indexer, hidden, query_input, keys, allowed)
assert torch.equal(got, baseline)
"""
    config = _config_path(root)
    proc = run_process(root, code, extra_env={"TRAINING_MUSA_ADAPTOR_CONFIG": config})
    assert proc.returncode == 0, proc.stderr
