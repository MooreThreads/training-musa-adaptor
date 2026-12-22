"""Offline zero-sync MoE dispatch contracts on a synthetic AutoModel checkout."""

import functools
import importlib.util
import inspect
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from training_musa_adaptor.backends import automodel_support as _support
from training_musa_adaptor.patches.automodel import moe_permute_zerosync as _mp

MODULE = _mp.MODULE
_LOGGER = "training_musa_adaptor.patches.automodel.moe_permute_zerosync"

EXPERTS_SOURCE = """from types import SimpleNamespace

import torch


def _situ_grouped(gate_up, probs):
    inter = gate_up.shape[-1] // 2
    g = gate_up[..., :inter].float()
    u = gate_up[..., inter:].float()
    return (torch.nn.functional.silu(g) * u * probs.float()).to(gate_up.dtype)


def _grouped_mm(a, b, offs):
    pieces = []
    bounds = [0] + list(offs.tolist())
    for e in range(len(bounds) - 1):
        lo, hi = bounds[e], bounds[e + 1]
        pieces.append((a[lo:hi].float() @ b[e].float()).to(a.dtype))
    out = torch.cat(pieces, dim=0)
    if out.shape[0] < a.shape[0]:
        pad = torch.full(
            (a.shape[0] - out.shape[0], b.shape[2]),
            float("nan"),
            dtype=a.dtype,
        )
        out = torch.cat((out, pad), dim=0)
    return out


def select_grouped_mm(use_mxfp8):
    return _grouped_mm


def _apply_router_weight_fp32(value, probs, out_dtype):
    return (value.float() * probs).to(out_dtype)


def _apply_bias(value, bias, tokens_per_expert, permuted_probs=None, reuse_input=False):
    if bias is None:
        return value
    flat = value.reshape(-1, value.shape[-1]).float()
    counts = tokens_per_expert.to(torch.long)
    expanded = torch.repeat_interleave(bias.float(), counts, dim=0)
    if permuted_probs is not None:
        expanded = expanded * permuted_probs.float()
    return (flat + expanded).to(value.dtype).view(value.shape)


def _torch_mm_experts_fwd(
    hidden_states,
    gate_and_up_projs,
    down_projs,
    tokens_per_expert,
    permuted_probs,
    activation_fn,
    use_mxfp8=False,
    defer_down_proj=False,
):
    offs = tokens_per_expert.cumsum(dim=0).to(torch.int32)
    grouped_mm = select_grouped_mm(use_mxfp8)
    output1 = grouped_mm(hidden_states, gate_and_up_projs, offs)
    output1 = activation_fn(output1, permuted_probs)
    output2 = grouped_mm(output1, down_projs, offs)
    return output2


def _permute_tokens_for_grouped_mm(
    indices,
    weights,
    token_mask,
    n_local_experts,
    experts_start_idx,
    *,
    return_slot_ids=False,
):
    num_tokens, topk = indices.shape
    experts_end_idx = experts_start_idx + n_local_experts
    indices = indices.masked_fill(~token_mask.unsqueeze(-1), -1)
    flat_indices = indices.view(-1)
    flat_weights = weights.float().view(-1)
    token_ids = (
        torch.arange(num_tokens, device=indices.device)
        .unsqueeze(1)
        .expand(-1, topk)
        .reshape(-1)
    )
    local_mask = (flat_indices >= experts_start_idx) & (flat_indices < experts_end_idx)
    local_expert_ids = flat_indices[local_mask] - experts_start_idx
    local_token_ids = token_ids[local_mask]
    local_weights = flat_weights[local_mask]
    sort_order = local_expert_ids.argsort(stable=True)
    sorted_expert_ids = local_expert_ids[sort_order]
    sorted_token_ids = local_token_ids[sort_order]
    sorted_weights = local_weights[sort_order]
    tokens_per_expert = torch.bincount(sorted_expert_ids, minlength=n_local_experts)
    offs = tokens_per_expert.cumsum(dim=0).to(torch.int32)
    if return_slot_ids:
        sorted_slot_ids = local_mask.nonzero(as_tuple=True)[0][sort_order]
        return sorted_token_ids, sorted_slot_ids, sorted_weights, tokens_per_expert, offs
    return sorted_token_ids, sorted_weights, tokens_per_expert, offs


class GroupedExperts:
    def __init__(self, apply_after=True, expert_bias=False, use_mxfp8=False):
        self.config = SimpleNamespace(apply_router_weight_after_down=apply_after)
        self.expert_bias = expert_bias
        self.use_mxfp8 = use_mxfp8
        self.expert_activation_grouped = _situ_grouped

    def _forward_grouped_mm(
        self,
        x,
        token_mask,
        weights,
        indices,
        gate_and_up_projs,
        down_projs,
        gate_up_proj_bias,
        down_proj_bias,
        n_local_experts,
        experts_start_idx,
        post_expert_output,
    ):
        (
            sorted_token_ids,
            sorted_slot_ids,
            sorted_weights,
            tokens_per_expert,
            offs,
        ) = _permute_tokens_for_grouped_mm(
            indices,
            weights,
            token_mask,
            n_local_experts,
            experts_start_idx,
            return_slot_ids=True,
        )
        output_shape = (
            (x.shape[0], weights.shape[1], x.shape[1])
            if self.config.apply_router_weight_after_down
            else x.shape
        )
        y = torch.zeros(output_shape, dtype=torch.float32, device=x.device)
        if sorted_token_ids.numel() > 0:
            permuted_x = x[sorted_token_ids]
            permuted_probs = sorted_weights.unsqueeze(-1)
            activation_probs = (
                torch.ones_like(permuted_probs)
                if self.config.apply_router_weight_after_down
                else permuted_probs
            )
            if self.expert_bias:
                grouped_mm = select_grouped_mm(self.use_mxfp8)
                output1 = grouped_mm(permuted_x, gate_and_up_projs, offs)
                output1 = _apply_bias(output1, gate_up_proj_bias, tokens_per_expert)
                output1 = self.expert_activation_grouped(output1, activation_probs)
                output2 = grouped_mm(output1, down_projs, offs)
                output2 = _apply_bias(
                    output2,
                    down_proj_bias,
                    tokens_per_expert,
                    None if self.config.apply_router_weight_after_down else permuted_probs,
                )
            else:
                output2 = _torch_mm_experts_fwd(
                    permuted_x,
                    gate_and_up_projs,
                    down_projs,
                    tokens_per_expert,
                    activation_probs,
                    self.expert_activation_grouped,
                    use_mxfp8=self.use_mxfp8,
                )
            if post_expert_output is not None:
                output2 = post_expert_output(output2)
            if self.config.apply_router_weight_after_down:
                output2 = _apply_router_weight_fp32(output2, permuted_probs, torch.float32)
                scatter_ids = sorted_slot_ids.unsqueeze(1).expand_as(output2)
                y.view(-1, x.size(1)).scatter_add_(0, scatter_ids, output2.float())
            else:
                scatter_ids = sorted_token_ids.unsqueeze(1).expand_as(output2)
                y.scatter_add_(0, scatter_ids, output2.float())
        else:
            output1 = torch.matmul(x[0] * 0, gate_and_up_projs[0])
            output1_ = self.expert_activation_grouped(
                output1, weights[0, 0, None].unsqueeze(0)
            )
            output2 = torch.matmul(output1_, down_projs[0])
            if post_expert_output is not None:
                output2 = post_expert_output(output2)
            if self.config.apply_router_weight_after_down:
                y[0, 0] += output2[0]
            else:
                y[0] += output2[0]
        return y
"""

PER_EXPERT_VARIANT = """


_grouped_mm_11 = GroupedExperts._forward_grouped_mm

per_expert_calls = []


def _apply_per_expert_output(fn, values, counts):
    return fn(values, counts)


def _forward_grouped_mm_12(
    self,
    x,
    token_mask,
    weights,
    indices,
    gate_and_up_projs,
    down_projs,
    gate_up_proj_bias,
    down_proj_bias,
    n_local_experts,
    experts_start_idx,
    post_expert_output,
    per_expert_output,
):
    per_expert_calls.append(per_expert_output)
    if per_expert_output is not None:
        per_expert_output(x, None)
    return _grouped_mm_11(
        self,
        x,
        token_mask,
        weights,
        indices,
        gate_and_up_projs,
        down_projs,
        gate_up_proj_bias,
        down_proj_bias,
        n_local_experts,
        experts_start_idx,
        post_expert_output,
    )


_forward_grouped_mm_12.__name__ = "_forward_grouped_mm"
_forward_grouped_mm_12.__qualname__ = "GroupedExperts._forward_grouped_mm"
GroupedExperts._forward_grouped_mm = _forward_grouped_mm_12
"""

EXPERTS_SOURCE_12 = EXPERTS_SOURCE + PER_EXPERT_VARIANT

TEST_ROOT_HOOK = "test.moe_permute_zerosync.root"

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


def _make_checkout(base, source):
    package = base / "nemo_automodel"
    moe_dir = package / "components" / "moe"
    moe_dir.mkdir(parents=True)
    package.joinpath("__init__.py").write_text("def example(): return 7\n")
    for parent in (package / "components", moe_dir):
        parent.joinpath("__init__.py").write_text("")
    experts_py = moe_dir / "experts.py"
    experts_py.write_text(source)
    for package_name, version in (
        ("nemo_automodel", "0.8.0"),
        ("torch_musa", "2.13.0"),
    ):
        metadata = base / f"{package_name}-{version}.dist-info"
        metadata.mkdir()
        (metadata / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {package_name}\nVersion: {version}\n"
        )
    return base, experts_py


@pytest.fixture
def checkout(tmp_path):
    return _make_checkout(tmp_path / "checkout", EXPERTS_SOURCE)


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


def _config_path(root, selection):
    from tests.conftest import write_patch_config

    return write_patch_config(
        root, only=[_support.ROOT_HOOK, *selection, TEST_ROOT_HOOK]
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
    # Exercise accelerator dispatch with the CPU reference GEMMs below.
    monkeypatch.setattr(_mp, "_is_musa", lambda x: True)
    monkeypatch.setattr(_mp, "_WARNED", set())
    _support.activate(root)
    return model


def _dispatch_args(seed, scenario):
    torch.manual_seed(seed)
    if scenario == "empty_batch":
        x = torch.randn(0, HIDDEN, dtype=torch.bfloat16)
        token_mask = torch.zeros(0, dtype=torch.bool)
        weights = torch.rand(0, TOP_K, dtype=torch.float32)
        indices = torch.randint(
            START, START + N_LOCAL + 2, (0, TOP_K), dtype=torch.int64
        )
    else:
        x = torch.randn(N_TOKENS, HIDDEN, dtype=torch.bfloat16)
        weights = torch.rand(N_TOKENS, TOP_K, dtype=torch.float32)
        indices = torch.randint(
            START, START + N_LOCAL + 2, (N_TOKENS, TOP_K), dtype=torch.int64
        )
        if scenario == "dense":
            token_mask = torch.ones(N_TOKENS, dtype=torch.bool)
        elif scenario == "empty_valid":
            token_mask = torch.zeros(N_TOKENS, dtype=torch.bool)
        else:
            token_mask = torch.tensor(
                [True, True, True, True, False, True], dtype=torch.bool
            )
    w1 = torch.randn(N_LOCAL, HIDDEN, 2 * INTER, dtype=torch.bfloat16)
    w2 = torch.randn(N_LOCAL, INTER, HIDDEN, dtype=torch.bfloat16)
    return x, token_mask, weights, indices, w1, w2


def _run_dispatch(fn, expert, seed, scenario, *, post=None, extra=()):
    x, token_mask, weights, indices, w1, w2 = _dispatch_args(seed, scenario)
    leaves = (x, weights, w1, w2)
    for leaf in leaves:
        leaf.requires_grad_(True)
    out = fn(
        expert,
        x,
        token_mask,
        weights,
        indices,
        w1,
        w2,
        None,
        None,
        N_LOCAL,
        START,
        post,
        *extra,
    )
    out.sum().backward()
    return out, tuple(leaf.grad for leaf in leaves)


def test_factory_wraps_target(checkout, monkeypatch):
    root, experts_py = checkout
    model = _install_synthetic(monkeypatch, root, experts_py)
    original = model.GroupedExperts._forward_grouped_mm
    try:
        wrapper = _mp.replace_torch_grouped(original)
        assert wrapper is not None
        assert wrapper.__name__ == "_forward_grouped_mm"
        assert wrapper.__wrapped__ is original
        assert inspect.signature(wrapper, follow_wrapped=False) == inspect.signature(
            original
        )

        @functools.wraps(wrapper)
        def foreign(*args, **kwargs):
            return wrapper(*args, **kwargs)

        with pytest.raises(RuntimeError, match="unexpected decorator"):
            _mp.replace_torch_grouped(foreign)
    finally:
        _support.clear()


@pytest.mark.parametrize(
    "source", [EXPERTS_SOURCE, EXPERTS_SOURCE_12], ids=["11", "12"]
)
@pytest.mark.parametrize("enabled", [True, False])
def test_full_routing_applies_wrapper(tmp_path, source, enabled):
    root, _ = _make_checkout(tmp_path / "checkout", source)
    code = f"""
import training_musa_adaptor as tma
from training_musa_adaptor._engine import HookPatch
from training_musa_adaptor.backends import automodel_support as support
{_ACTIVATION_CODE}
import nemo_automodel.components.moe.experts as experts

import torch
import inspect
method = experts.GroupedExperts._forward_grouped_mm
upstream = inspect.unwrap(method)
from training_musa_adaptor.patches import PATCHES
assert [p.id for p in PATCHES if getattr(p, "target", None) == {_mp.TARGET!r}] == [{_mp.MOE_ID!r}]
assert tma.is_applied({_mp.MOE_ID!r}) == {enabled!r}
if {enabled!r}:
    assert method.__wrapped__ is upstream
else:
    record = next(r for r in tma.report()["patches"] if r["id"] == {_mp.MOE_ID!r})
    assert (record["status"], record["detail"]) == ("skipped", "disabled by configuration")
    assert method is upstream
assert inspect.signature(method, follow_wrapped=False) == inspect.signature(upstream)

torch.manual_seed(11)
expert = experts.GroupedExperts()
x = torch.randn({N_TOKENS}, {HIDDEN}, dtype=torch.bfloat16)
weights = torch.rand({N_TOKENS}, {TOP_K}, dtype=torch.float32)
indices = torch.randint(
    {START}, {START} + {N_LOCAL} + 2, ({N_TOKENS}, {TOP_K}), dtype=torch.int64
)
token_mask = torch.tensor([True, True, True, True, False, True], dtype=torch.bool)
w1 = torch.randn({N_LOCAL}, {HIDDEN}, 2 * {INTER}, dtype=torch.bfloat16)
w2 = torch.randn({N_LOCAL}, {INTER}, {HIDDEN}, dtype=torch.bfloat16)
args = (
    x, token_mask, weights, indices, w1, w2, None, None,
    {N_LOCAL}, {START}, None,
)
if {source == EXPERTS_SOURCE_12}:
    args += (None,)
reference = upstream(expert, *args)
# All CPU calls must take the upstream route, including eligible dense profiles.
def unexpected_sort(*args, **kwargs):
    raise AssertionError("zero-sync permutation reached for a CPU input")
torch.searchsorted = unexpected_sort
got = expert._forward_grouped_mm(*args)
assert torch.equal(got, reference)
assert not torch.isnan(got).any()
tma.uninstall()
assert experts.GroupedExperts._forward_grouped_mm is upstream
"""
    config = _config_path(root, [_mp.MOE_ID] if enabled else [])
    proc = run_process(root, code, extra_env={"TRAINING_MUSA_ADAPTOR_CONFIG": config})
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    "after_down, scenario",
    [
        (True, "dense"),
        (True, "mixed"),
        (True, "empty_valid"),
        (False, "dense"),
        (False, "mixed"),
        (False, "empty_valid"),
    ],
)
def test_dispatch_parity(checkout, monkeypatch, after_down, scenario):
    root, experts_py = checkout
    model = _install_synthetic(monkeypatch, root, experts_py)
    original = model.GroupedExperts._forward_grouped_mm
    try:
        wrapper = _mp.replace_torch_grouped(original)
        expert = model.GroupedExperts(apply_after=after_down)
        ref_out, ref_grads = _run_dispatch(original, expert, 11, scenario)
        got_out, got_grads = _run_dispatch(wrapper, expert, 11, scenario)
        assert not torch.isnan(got_out).any()
        assert torch.equal(got_out, ref_out)
        for got, ref in zip(got_grads, ref_grads, strict=True):
            assert torch.equal(got, ref)
    finally:
        _support.clear()


def test_post_expert_output_parity(checkout, monkeypatch):
    root, experts_py = checkout
    model = _install_synthetic(monkeypatch, root, experts_py)
    original = model.GroupedExperts._forward_grouped_mm

    # A row-wise callback may draw RNG once per routed row.
    def post(tensor):
        return tensor * torch.rand_like(tensor)

    try:
        wrapper = _mp.replace_torch_grouped(original)
        expert = model.GroupedExperts(apply_after=True)
        ref_out, ref_grads = _run_dispatch(original, expert, 11, "mixed", post=post)
        ref_rng = torch.get_rng_state()
        got_out, got_grads = _run_dispatch(wrapper, expert, 11, "mixed", post=post)
        assert torch.equal(ref_rng, torch.get_rng_state())
        assert torch.equal(got_out, ref_out)
        for got, ref in zip(got_grads, ref_grads, strict=True):
            assert torch.equal(got, ref)
    finally:
        _support.clear()


@pytest.mark.parametrize("scenario", ["mixed", "empty_valid"])
def test_combined_nonempty_input_skips_upstream_permute(
    checkout, monkeypatch, scenario
):
    root, experts_py = checkout
    model = _install_synthetic(monkeypatch, root, experts_py)
    original = model.GroupedExperts._forward_grouped_mm

    def _bomb(*args, **kwargs):
        raise AssertionError("module-level permute must not run")

    try:
        wrapper = _mp.replace_torch_grouped(original)
        expert = model.GroupedExperts(apply_after=True)
        ref_out, ref_grads = _run_dispatch(original, expert, 11, scenario)
        model._permute_tokens_for_grouped_mm = _bomb
        got_out, got_grads = _run_dispatch(wrapper, expert, 11, scenario)
        assert torch.equal(got_out, ref_out)
        for got, ref in zip(got_grads, ref_grads, strict=True):
            assert torch.equal(got, ref)
    finally:
        _support.clear()


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        ({"expert_bias": True}, "expert_bias is enabled"),
        ({"use_mxfp8": True}, "mxfp8 grouped GEMMs are not covered"),
    ],
)
def test_decline_reasons(checkout, monkeypatch, caplog, kwargs, reason):
    root, experts_py = checkout
    model = _install_synthetic(monkeypatch, root, experts_py)
    original = model.GroupedExperts._forward_grouped_mm
    try:
        wrapper = _mp.replace_torch_grouped(original)
        expert = model.GroupedExperts(**kwargs)
        with caplog.at_level(logging.WARNING, logger=_LOGGER):
            got_out, _ = _run_dispatch(wrapper, expert, 11, "mixed")
            _run_dispatch(wrapper, expert, 11, "mixed")
        ref_out, _ = _run_dispatch(original, expert, 11, "mixed")
        assert torch.equal(got_out, ref_out)
        messages = [record.getMessage() for record in caplog.records]
        assert messages == [f"{_mp.MOE_ID}: running the original dispatch: {reason}"]
    finally:
        _support.clear()


def test_decline_projection_biases(checkout, monkeypatch, caplog):
    root, experts_py = checkout
    model = _install_synthetic(monkeypatch, root, experts_py)
    original = model.GroupedExperts._forward_grouped_mm
    try:
        wrapper = _mp.replace_torch_grouped(original)
        expert = model.GroupedExperts()
        x, token_mask, weights, indices, w1, w2 = _dispatch_args(11, "mixed")
        gate_bias = torch.randn(N_LOCAL, 2 * INTER, dtype=torch.bfloat16)
        down_bias = torch.randn(N_LOCAL, HIDDEN, dtype=torch.bfloat16)
        args = (
            x,
            token_mask,
            weights,
            indices,
            w1,
            w2,
            gate_bias,
            down_bias,
            N_LOCAL,
            START,
            None,
        )
        with caplog.at_level(logging.WARNING, logger=_LOGGER):
            got = wrapper(expert, *args)
        ref = original(expert, *args)
        assert torch.equal(got, ref)
        messages = [record.getMessage() for record in caplog.records]
        assert messages == [
            f"{_mp.MOE_ID}: running the original dispatch: projection biases are set"
        ]
    finally:
        _support.clear()


def test_legacy_signature_rejects_per_expert_callback(checkout, monkeypatch):
    root, experts_py = checkout
    model = _install_synthetic(monkeypatch, root, experts_py)
    original = model.GroupedExperts._forward_grouped_mm
    try:
        wrapper = _mp.replace_torch_grouped(original)
        with pytest.raises(TypeError, match="per_expert_output"):
            wrapper(model.GroupedExperts(), *([None] * 11), per_expert_output=None)
    finally:
        _support.clear()


def test_per_expert_signature_variant(tmp_path, monkeypatch, caplog):
    root, experts_py = _make_checkout(tmp_path / "checkout12", EXPERTS_SOURCE_12)
    model = _install_synthetic(monkeypatch, root, experts_py)
    original = model.GroupedExperts._forward_grouped_mm
    cb_calls = []

    def _per_expert(tensor, counts):
        cb_calls.append(tuple(tensor.shape))
        return tensor

    try:
        wrapper = _mp.replace_torch_grouped(original)
        assert wrapper is not None
        variant_params = list(
            inspect.signature(original, follow_wrapped=False).parameters
        )
        assert variant_params[-1] == "per_expert_output"
        wrapper_params = list(
            inspect.signature(wrapper, follow_wrapped=False).parameters
        )
        assert wrapper_params == variant_params

        expert = model.GroupedExperts(apply_after=True)
        ref_out, ref_grads = _run_dispatch(model._grouped_mm_11, expert, 11, "mixed")
        with pytest.raises(TypeError, match="per_expert_output"):
            _run_dispatch(wrapper, expert, 11, "mixed")
        got_out, got_grads = _run_dispatch(wrapper, expert, 11, "mixed", extra=(None,))
        assert torch.equal(got_out, ref_out)
        for got, ref in zip(got_grads, ref_grads, strict=True):
            assert torch.equal(got, ref)
        assert model.per_expert_calls == []

        x, token_mask, weights, indices, w1, w2 = _dispatch_args(11, "mixed")
        args = (
            x,
            token_mask,
            weights,
            indices,
            w1,
            w2,
            None,
            None,
            N_LOCAL,
            START,
            None,
        )
        with caplog.at_level(logging.WARNING, logger=_LOGGER):
            got = wrapper(expert, *args, _per_expert)
        ref = model._grouped_mm_11(expert, *args)
        assert torch.equal(got, ref)
        assert model.per_expert_calls == [_per_expert]
        assert cb_calls == [(N_TOKENS, HIDDEN)]
        messages = [record.getMessage() for record in caplog.records]
        assert messages == [
            f"{_mp.MOE_ID}: running the original dispatch: "
            "per-expert output callbacks are not covered"
        ]
    finally:
        _support.clear()


def test_combined_zero_rows_use_upstream_dummy_and_keep_gradient_edges(
    tmp_path, monkeypatch
):
    root, experts_py = _make_checkout(tmp_path / "checkout", EXPERTS_SOURCE_12)
    model = _install_synthetic(monkeypatch, root, experts_py)
    original = model.GroupedExperts._forward_grouped_mm
    post_weight = torch.ones(HIDDEN, requires_grad=True)
    per_expert_weight = torch.ones(HIDDEN, requires_grad=True)
    try:
        method = _mp.replace_torch_grouped(original)
        expert = model.GroupedExperts()

        def post(x):
            assert x.shape == (0, HIDDEN)
            return x * post_weight

        def per_expert(x, counts):
            assert x.shape == (0, HIDDEN)
            assert counts.tolist() == [0] * N_LOCAL
            return x * per_expert_weight

        out, grads = _run_dispatch(
            method, expert, 11, "empty_batch", post=post, extra=(per_expert,)
        )
        assert model.per_expert_calls == [None]  # padded upstream call once
        assert out.shape == (0, TOP_K, HIDDEN)
        for grad in (*grads, post_weight.grad, per_expert_weight.grad):
            assert grad is not None and torch.count_nonzero(grad) == 0
    finally:
        _support.clear()


def test_exception_parity(checkout, monkeypatch, caplog):
    root, experts_py = checkout
    model = _install_synthetic(monkeypatch, root, experts_py)
    original = model.GroupedExperts._forward_grouped_mm
    try:
        wrapper = _mp.replace_torch_grouped(original)
        expert = model.GroupedExperts()

        x, token_mask, weights, indices, w1, w2 = _dispatch_args(13, "empty_batch")
        empty_args = (
            x,
            token_mask,
            weights,
            indices,
            w1,
            w2,
            None,
            None,
            N_LOCAL,
            START,
            None,
        )
        with pytest.raises(IndexError):
            original(expert, *empty_args)
        assert wrapper(expert, *empty_args).shape == (0, TOP_K, HIDDEN)

        caplog.clear()
        x, token_mask, weights, indices, _, _ = _dispatch_args(11, "mixed")
        zero_w1 = torch.randn(0, HIDDEN, 2 * INTER, dtype=torch.bfloat16)
        zero_w2 = torch.randn(0, INTER, HIDDEN, dtype=torch.bfloat16)
        zero_args = (
            x,
            token_mask,
            weights,
            indices,
            zero_w1,
            zero_w2,
            None,
            None,
            0,
            START,
            None,
        )
        with pytest.raises(IndexError):
            original(expert, *zero_args)
        with caplog.at_level(logging.WARNING, logger=_LOGGER):
            with pytest.raises(IndexError):
                wrapper(expert, *zero_args)
        messages = [record.getMessage() for record in caplog.records]
        assert messages == [
            f"{_mp.MOE_ID}: running the original dispatch: " "empty local expert window"
        ]

        caplog.clear()
        monkeypatch.delattr(model, "select_grouped_mm")
        x, token_mask, weights, indices, w1, w2 = _dispatch_args(12, "mixed")
        plain_args = (
            x,
            token_mask,
            weights,
            indices,
            w1,
            w2,
            None,
            None,
            N_LOCAL,
            START,
            None,
        )
        with pytest.raises(NameError):
            original(expert, *plain_args)
        with caplog.at_level(logging.WARNING, logger=_LOGGER):
            with pytest.raises(NameError):
                wrapper(expert, *plain_args)
        messages = [record.getMessage() for record in caplog.records]
        assert messages == [
            f"{_mp.MOE_ID}: running the original dispatch: "
            "dispatch helpers missing from the experts module"
        ]
    finally:
        _support.clear()


@pytest.mark.parametrize("after_down", [True, False])
@pytest.mark.parametrize(
    "invalid_kind",
    [
        "masked_overflow",
        "masked_inf",
        "masked_nan",
        "remote_overflow",
        "remote_inf",
        "empty_valid_overflow",
    ],
)
def test_invalid_route_extreme_and_nonfinite_inputs_parity(
    checkout, monkeypatch, after_down, invalid_kind
):
    root, experts_py = checkout
    model = _install_synthetic(monkeypatch, root, experts_py)
    original = model.GroupedExperts._forward_grouped_mm
    try:
        wrapper = _mp.replace_torch_grouped(original)
        expert = model.GroupedExperts(apply_after=after_down)

        def _make_inputs():
            torch.manual_seed(17)
            x_base = torch.randn(N_TOKENS, HIDDEN, dtype=torch.bfloat16)
            weights_base = torch.rand(N_TOKENS, TOP_K, dtype=torch.float32)
            # Rows 0..3 route to local experts [START, START + N_LOCAL); rows 4..5 are invalid/remote.
            indices = torch.tensor(
                [
                    [START, START + 1],
                    [START + 1, START + 2],
                    [START, START + 2],
                    [START + 2, START + N_LOCAL],
                    [START + N_LOCAL, START + N_LOCAL + 1],
                    [START, START + 1],
                ],
                dtype=torch.int64,
            )
            token_mask = torch.tensor(
                [True, True, True, True, True, False], dtype=torch.bool
            )
            bad_val = (
                1e38
                if invalid_kind.endswith("overflow")
                else (float("inf") if invalid_kind.endswith("inf") else float("nan"))
            )
            if invalid_kind.startswith("masked_"):
                x_base[5] = bad_val
                weights_base[5] = bad_val
            elif invalid_kind.startswith("remote_"):
                x_base[4] = bad_val
                weights_base[4] = bad_val
            else:
                token_mask = torch.zeros(N_TOKENS, dtype=torch.bool)
                x_base[:] = bad_val
                weights_base[:] = bad_val
            # Scale up W1 so finite 1e38 overflows BF16 if unmasked before GEMM1.
            w1_base = torch.full(
                (N_LOCAL, HIDDEN, 2 * INTER), 2.0, dtype=torch.bfloat16
            )
            w2_base = torch.full((N_LOCAL, INTER, HIDDEN), 0.1, dtype=torch.bfloat16)
            leaves = tuple(
                t.clone().requires_grad_(True)
                for t in (x_base, weights_base, w1_base, w2_base)
            )
            return leaves, token_mask, indices

        def _run(fn):
            (x, weights, w1, w2), token_mask, indices = _make_inputs()
            out = fn(
                expert,
                x,
                token_mask,
                weights,
                indices,
                w1,
                w2,
                None,
                None,
                N_LOCAL,
                START,
                None,
            )
            out.sum().backward()
            return out, (x.grad, weights.grad, w1.grad, w2.grad)

        ref_out, ref_grads = _run(original)
        got_out, got_grads = _run(wrapper)
        assert torch.isfinite(got_out).all()
        assert torch.equal(got_out, ref_out)
        for got, ref in zip(got_grads, ref_grads, strict=True):
            assert got is not None and torch.isfinite(got).all()
            assert torch.equal(got, ref)
    finally:
        _support.clear()


@pytest.mark.parametrize("after_down", [True, False])
def test_invalid_route_inf_upstream_grad_parity(checkout, monkeypatch, after_down):
    root, experts_py = checkout
    model = _install_synthetic(monkeypatch, root, experts_py)
    original = model.GroupedExperts._forward_grouped_mm
    try:
        wrapper = _mp.replace_torch_grouped(original)
        expert = model.GroupedExperts(apply_after=after_down)

        def _run(fn):
            torch.manual_seed(23)
            x = torch.randn(N_TOKENS, HIDDEN, dtype=torch.bfloat16, requires_grad=True)
            weights = torch.rand(
                N_TOKENS, TOP_K, dtype=torch.float32, requires_grad=True
            )
            indices = torch.tensor(
                [
                    [START, START + 1],
                    [START + 1, START + 2],
                    [START, START + N_LOCAL],
                    [START + N_LOCAL, START + N_LOCAL + 1],
                    [START + N_LOCAL, START + N_LOCAL + 1],
                    [START, START + 1],
                ],
                dtype=torch.int64,
            )
            token_mask = torch.tensor(
                [True, True, True, True, True, False], dtype=torch.bool
            )
            w1 = torch.randn(
                N_LOCAL, HIDDEN, 2 * INTER, dtype=torch.bfloat16, requires_grad=True
            )
            w2 = torch.randn(
                N_LOCAL, INTER, HIDDEN, dtype=torch.bfloat16, requires_grad=True
            )
            out = fn(
                expert,
                x,
                token_mask,
                weights,
                indices,
                w1,
                w2,
                None,
                None,
                N_LOCAL,
                START,
                None,
            )
            grad_out = torch.ones_like(out)
            # Inject inf upstream gradients onto remote-only and masked rows.
            grad_out[3] = float("inf")
            grad_out[4] = float("inf")
            grad_out[5] = float("inf")
            if after_down:
                # Slot (2, 1) is remote while (2, 0) is local.
                grad_out[2, 1] = float("inf")
            out.backward(grad_out)
            return out, (x.grad, weights.grad, w1.grad, w2.grad)

        ref_out, ref_grads = _run(original)
        got_out, got_grads = _run(wrapper)
        assert torch.isfinite(got_out).all()
        assert torch.equal(got_out, ref_out)
        for got, ref in zip(got_grads, ref_grads, strict=True):
            assert got is not None and torch.isfinite(got).all()
            assert torch.equal(got, ref)
    finally:
        _support.clear()
