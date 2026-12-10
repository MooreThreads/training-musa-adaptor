"""Unit tests for MUSA DeepEP compatibility and deterministic MoE reductions."""

from __future__ import annotations

import inspect
import logging
import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from training_musa_adaptor.backends import automodel_moe as _moe
from training_musa_adaptor.backends import automodel_support as _support
from training_musa_adaptor.patches.automodel import deepep


def test_stable_index_select_matches_gather_and_backward():
    tokens = torch.arange(12, dtype=torch.float32).reshape(6, 2).requires_grad_()
    indices = torch.tensor([0, 1, 0, 2, 1, 0], dtype=torch.int64)
    grad_output = torch.arange(12, dtype=torch.float32).reshape(6, 2)

    gathered = deepep._stable_index_select(tokens, indices)
    assert torch.equal(gathered, tokens.detach().index_select(0, indices))
    (gathered * grad_output).sum().backward()

    expected = torch.zeros_like(tokens)
    expected.index_add_(0, indices, grad_output)
    assert torch.equal(tokens.grad, expected)

    empty_tokens = torch.arange(6, dtype=torch.float32).reshape(3, 2).requires_grad_()
    empty_indices = torch.empty((0,), dtype=torch.int64)
    empty_gathered = deepep._stable_index_select(empty_tokens, empty_indices)
    assert empty_gathered.shape == (0, 2)
    empty_gathered.sum().backward()
    assert torch.equal(empty_tokens.grad, torch.zeros_like(empty_tokens))


def test_stable_row_sum_matches_reference_and_preserves_empty_dependency():
    values = torch.arange(12, dtype=torch.float32).reshape(6, 2).requires_grad_()
    indices = torch.tensor([0, 1, 0, 2, 1, 0], dtype=torch.int64)
    reduced = deepep._stable_row_sum(values, indices, 3)

    expected = torch.zeros(3, 2)
    expected.index_add_(0, indices, values.detach())
    assert torch.equal(reduced.detach(), expected)
    reduced.sum().backward()
    assert torch.equal(values.grad, torch.ones_like(values))

    empty = torch.empty((0, 2), dtype=torch.float32, requires_grad=True)
    empty_output = deepep._stable_row_sum(
        empty, torch.empty((0,), dtype=torch.int64), 3
    )
    assert empty_output.shape == (3, 2)
    empty_output.sum().backward()
    assert empty.grad is not None and empty.grad.shape == empty.shape

    # Empty indices with nonfinite values tensor must not evaluate 0 * inf -> NaN.
    inf_values = torch.full(
        (2, 2), float("inf"), dtype=torch.float32, requires_grad=True
    )
    inf_output = deepep._stable_row_sum(
        inf_values, torch.empty((0,), dtype=torch.int64), 3
    )
    assert torch.isfinite(inf_output).all()
    inf_output.sum().backward()
    assert inf_values.grad is not None and torch.equal(
        inf_values.grad, torch.zeros_like(inf_values)
    )


def test_patch_declarations_are_registered_and_paired():
    patch_ids = {patch.id for patch in deepep.PATCHES}
    assert patch_ids == {
        _moe.DEEPEP_EVENT_OVERLAP_PATCH_ID,
        _moe.DEEPEP_BUFFER_SHIM_PATCH_ID,
        *_moe.DEEPEP_CORE_PATCH_IDS,
    }
    unpermute_patch = next(
        patch for patch in deepep.PATCHES if patch.id.endswith("unpermute")
    )
    assert unpermute_patch.requires == ("automodel.deepep.deterministic.permute",)
    assert unpermute_patch.rebind_prefixes == (
        "nemo_automodel.components.moe.megatron",
    )
    for patch in deepep.PATCHES:
        assert all(
            "==" not in gate and ".post" not in gate for gate in patch.version_gates
        )


def test_buffer_shim_consumes_explicit_destroy_and_records_teardown(monkeypatch):
    class Buffer:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

        @staticmethod
        def get_dispatch_config(size):
            return size

    monkeypatch.setattr(
        _support, "require_class_or_method_target", lambda *a, **k: True
    )
    monkeypatch.setattr(deepep, "_deep_ep_version_v1", lambda: True)
    replacement = deepep.replace_buffer(Buffer)
    assert replacement is not None
    shim = replacement("group", 1, explicitly_destroy=True, use_ace=False)
    assert shim.explicitly_destroy_requested is True
    assert shim.teardown_status == "vendor teardown unavailable"
    assert shim.kwargs == {"use_ace": False}
    assert shim.get_dispatch_config(8) == 8
    shim.destroy()
    assert shim.teardown_status == "vendor teardown unavailable"


@pytest.mark.parametrize("vendor_api", ["explicitly_destroy", "destroy"])
def test_buffer_shim_declines_vendor_with_explicit_teardown(
    monkeypatch, caplog, vendor_api
):
    if vendor_api == "explicitly_destroy":

        class Buffer:
            def __init__(
                self, group, num_nvl_bytes=0, num_rdma_bytes=0, explicitly_destroy=False
            ):
                self.group = group

    else:

        class Buffer:
            def __init__(self, group, num_nvl_bytes=0, num_rdma_bytes=0):
                self.group = group

            def destroy(self):
                self.destroyed = True

    vendor_init = Buffer.__init__
    vendor_destroy = getattr(Buffer, "destroy", None)
    monkeypatch.setattr(
        _support, "require_class_or_method_target", lambda *a, **k: True
    )
    monkeypatch.setattr(deepep, "_deep_ep_version_v1", lambda: True)
    with caplog.at_level(logging.WARNING, logger="training_musa_adaptor"):
        assert deepep.replace_buffer(Buffer) is None
    assert (
        "vendor Buffer already supports explicit teardown; declining shim"
        in caplog.text
    )
    assert Buffer.__init__ is vendor_init
    assert getattr(Buffer, "destroy", None) is vendor_destroy


def test_musa_dispatcher_config_disables_permute_fusion(monkeypatch):
    @dataclass
    class Config:
        moe_permute_fusion: bool

    def TokenDispatcherConfig(*, moe_permute_fusion):
        return Config(moe_permute_fusion=moe_permute_fusion)

    namespace: dict[str, object] = {"TokenDispatcherConfig": TokenDispatcherConfig}
    exec(
        "def init_token_dispatcher(self, ep_mesh):\n"
        "    self.config = TokenDispatcherConfig(moe_permute_fusion=True)\n",
        namespace,
    )
    init_token_dispatcher = namespace["init_token_dispatcher"]
    monkeypatch.setattr(_support, "require_target", lambda *args: True)
    replacement = deepep.replace_init_token_dispatcher(init_token_dispatcher)
    assert replacement is not None
    assert tuple(inspect.signature(replacement, follow_wrapped=False).parameters) == (
        "self",
        "ep_mesh",
    )

    musa = type("Mesh", (), {"device_type": "musa"})()
    cuda = type("Mesh", (), {"device_type": "cuda"})()
    owner = type("Owner", (), {})()
    replacement(owner, musa)
    assert owner.config.moe_permute_fusion is False
    replacement(owner, cuda)
    assert owner.config.moe_permute_fusion is True

    group = object()
    manager = SimpleNamespace(
        num_experts=8, num_local_experts=4, router_topk=2, group=group
    )
    namespace["MoEFlexTokenDispatcher"] = SimpleNamespace(shared_deepep_manager=manager)
    config = SimpleNamespace(n_routed_experts=4, n_activated_experts=2)
    shared = SimpleNamespace(
        dispatcher_backend="deepep",
        dispatcher_share_token_dispatcher=True,
        config=config,
    )
    small_mesh = SimpleNamespace(
        device_type="musa", size=lambda: 1, get_group=lambda: group
    )
    with pytest.raises(ValueError, match="ep_size > 1"):
        replacement(shared, small_mesh)
    mesh = SimpleNamespace(device_type="musa", size=lambda: 2, get_group=lambda: group)
    with pytest.raises(ValueError, match="dispatcher_share_token_dispatcher=False"):
        replacement(shared, mesh)
    assert shared.config is config  # Refused before the original constructor.
    fused_manager = SimpleNamespace(
        num_experts=4,
        num_local_experts=2,
        router_topk=2,
        group=group,
        permute_fusion=True,
    )
    namespace["MoEFlexTokenDispatcher"] = SimpleNamespace(
        shared_deepep_manager=fused_manager
    )
    with pytest.raises(ValueError, match="permute_fusion=True"):
        replacement(shared, mesh)
    assert shared.config is config
    shared.dispatcher_share_token_dispatcher = False
    replacement(shared, mesh)
    assert shared.config.moe_permute_fusion is False

    # Newer AutoModel snapshots pass max_num_local_experts=None as a 3rd parameter.
    seen_max_local: list[object] = []
    namespace_v2: dict[str, object] = {
        "TokenDispatcherConfig": TokenDispatcherConfig,
        "seen_max_local": seen_max_local,
    }
    exec(
        "def init_token_dispatcher(self, ep_mesh, max_num_local_experts=None):\n"
        "    seen_max_local.append(max_num_local_experts)\n"
        "    self.config = TokenDispatcherConfig(moe_permute_fusion=True)\n",
        namespace_v2,
    )
    init_v2 = namespace_v2["init_token_dispatcher"]
    wrapped_v2 = deepep.replace_init_token_dispatcher(init_v2)
    assert wrapped_v2 is not None
    assert tuple(inspect.signature(wrapped_v2, follow_wrapped=False).parameters) == (
        "self",
        "ep_mesh",
        "max_num_local_experts",
    )
    owner_v2 = type("Owner", (), {})()
    wrapped_v2(owner_v2, musa, max_num_local_experts=8)
    assert owner_v2.config.moe_permute_fusion is False
    assert seen_max_local == [8]


def test_empty_route_output_has_zero_shape_and_backward_edges():
    local_hidden = torch.empty((0, 4), requires_grad=True)
    gate_and_up = torch.empty((2, 4, 8), requires_grad=True)
    down = torch.empty((2, 8, 4), requires_grad=True)
    frozen_probs = torch.empty((0, 1), requires_grad=False)
    output = deepep._empty_route_output(local_hidden, gate_and_up, down, frozen_probs)
    assert output.shape == (0, 4)
    assert output.requires_grad
    output.sum().backward()
    assert (
        local_hidden.grad is not None and local_hidden.grad.shape == local_hidden.shape
    )
    assert gate_and_up.grad is not None and gate_and_up.grad.shape == gate_and_up.shape
    assert down.grad is not None and down.grad.shape == down.shape

    trainable_probs = torch.empty((0, 1), requires_grad=True)
    output = deepep._empty_route_output(
        local_hidden.detach().requires_grad_(),
        gate_and_up.detach().requires_grad_(),
        down.detach().requires_grad_(),
        trainable_probs,
    )
    output.sum().backward()
    assert (
        trainable_probs.grad is not None
        and trainable_probs.grad.shape == trainable_probs.shape
    )


def test_empty_route_graph_positive_and_empty_branches(monkeypatch):
    class FakeDTensor:
        def __init__(self, tensor: torch.Tensor):
            self._tensor = tensor

        @property
        def requires_grad(self) -> bool:
            return self._tensor.requires_grad

        def to_local(self) -> torch.Tensor:
            return self._tensor

    class FakeMusaTensor:
        def __init__(self, tensor: torch.Tensor):
            self.tensor = tensor
            self.device = SimpleNamespace(type="musa")

    original_calls: list[tuple[object, object]] = []

    def _apply_router_weight_fp32(out, probs, dtype):
        return (out.float() * probs.float()).to(dtype)

    namespace: dict[str, object] = {
        "DTensor": FakeDTensor,
        "_apply_router_weight_fp32": _apply_router_weight_fp32,
        "original_calls": original_calls,
        "GroupedExpertsDeepEP": SimpleNamespace(_has_dispatched_rows=lambda *a: True),
    }
    exec(
        "def forward(self, x, token_mask, weights, indices, post_expert_output=None):\n"
        "    dispatched = self._dispatch_tokens(x, token_mask, weights, indices)\n"
        "    has_rows = self._has_dispatched_rows(dispatched[0], dispatched[1])\n"
        "    original_calls.append((dispatched, has_rows))\n"
        "    return ('upstream', dispatched[0].shape)\n",
        namespace,
    )
    orig_forward = namespace["forward"]
    monkeypatch.setattr(_support, "require_target", lambda *args: True)
    # Missing _has_dispatched_rows on older AutoModel snapshots fails at bind time.
    saved_cls = namespace["GroupedExpertsDeepEP"]
    namespace["GroupedExpertsDeepEP"] = SimpleNamespace()
    with pytest.raises(RuntimeError, match="_has_dispatched_rows"):
        deepep.replace_grouped_experts_forward(orig_forward)
    namespace["GroupedExpertsDeepEP"] = saved_cls
    wrapped = deepep.replace_grouped_experts_forward(orig_forward)
    assert wrapped is not None
    assert tuple(inspect.signature(wrapped, follow_wrapped=False).parameters) == (
        "self",
        "x",
        "token_mask",
        "weights",
        "indices",
        "post_expert_output",
    )

    # 1) Non-MUSA delegates straight to original without touching dispatcher.
    cpu_x = torch.zeros(2, 4)
    cpu_owner = SimpleNamespace(
        _dispatch_tokens=lambda *a: (cpu_x, torch.tensor([2]), torch.ones(2, 1)),
        _has_dispatched_rows=lambda h, t: True,
    )
    assert wrapped(cpu_owner, cpu_x, None, None, None) == ("upstream", (2, 4))
    assert len(original_calls) == 1
    original_calls.clear()

    # 2) MUSA with uninitialized token_dispatcher raises RuntimeError.
    musa_x = FakeMusaTensor(torch.zeros(2, 4))
    uninit = SimpleNamespace(token_dispatcher=None)
    with pytest.raises(RuntimeError, match="token_dispatcher is not initialized"):
        wrapped(uninit, musa_x, None, None, None)

    # 3) MUSA positive branch: _dispatch_tokens and _has_dispatched_rows run ONCE,
    #    then delegates directly to original via ScopedAttributes.
    dispatch_count = 0
    row_check_count = 0
    pos_hidden = torch.ones(3, 4, requires_grad=True)
    pos_counts = torch.tensor([2, 1])
    pos_probs = torch.ones(3, 1)

    def _dispatch_pos(x, mask, weights, indices):
        nonlocal dispatch_count
        dispatch_count += 1
        return pos_hidden, pos_counts, pos_probs

    def _has_rows_pos(h, t):
        nonlocal row_check_count
        row_check_count += 1
        return True

    pos_owner = SimpleNamespace(
        token_dispatcher=SimpleNamespace(token_unpermutation=lambda out: out),
        n_routed_experts=4,
        ep_size=2,
        _dispatch_tokens=_dispatch_pos,
        _has_dispatched_rows=_has_rows_pos,
    )
    assert wrapped(pos_owner, musa_x, None, None, None) == ("upstream", (3, 4))
    assert dispatch_count == 1
    assert row_check_count == 1
    assert len(original_calls) == 1
    assert original_calls[0][0][0] is pos_hidden
    assert original_calls[0][1] is True
    original_calls.clear()

    # 4) MUSA empty branch: original is NOT called; backward populates grads on
    #    local_hidden, weights, trainable biases, and trainable probs.
    empty_hidden = torch.empty((0, 4), dtype=torch.float32, requires_grad=True)
    empty_counts = torch.tensor([0, 0])
    empty_probs = torch.empty((0, 1), dtype=torch.float32, requires_grad=True)
    gate_up = torch.randn(2, 4, 8, requires_grad=True)
    down = torch.randn(2, 8, 4, requires_grad=True)
    gate_up_bias = torch.randn(2, 8, requires_grad=True)
    down_bias = torch.randn(2, 4, requires_grad=True)
    post_seen: list[tuple[int, ...]] = []

    def _post(tensor: torch.Tensor) -> torch.Tensor:
        post_seen.append(tuple(tensor.shape))
        return tensor * 2.0

    unpermuted: list[torch.Tensor] = []

    def _unpermute(tensor: torch.Tensor) -> torch.Tensor:
        unpermuted.append(tensor)
        return tensor

    empty_owner = SimpleNamespace(
        token_dispatcher=SimpleNamespace(token_unpermutation=_unpermute),
        n_routed_experts=4,
        ep_size=2,
        config=SimpleNamespace(apply_router_weight_after_down=True),
        gate_and_up_projs=FakeDTensor(gate_up),
        down_projs=FakeDTensor(down),
        gate_up_proj_bias=FakeDTensor(gate_up_bias),
        down_proj_bias=FakeDTensor(down_bias),
        _dispatch_tokens=lambda *a: (empty_hidden, empty_counts, empty_probs),
        _has_dispatched_rows=lambda h, t: False,
    )
    result = wrapped(empty_owner, musa_x, None, None, None, post_expert_output=_post)
    assert not original_calls
    assert post_seen == [(0, 4)]
    assert len(unpermuted) == 1
    assert result.shape == (0, 4)
    result.sum().backward()
    for tensor in (empty_hidden, gate_up, down, gate_up_bias, down_bias, empty_probs):
        assert tensor.grad is not None and tensor.grad.shape == tensor.shape

    # 5) Newer AutoModel forward signature with per_expert_output forwards on both
    #    positive and empty branches and preserves per-expert parameter grad edges.
    per_expert_calls: list[tuple[tuple[int, ...], list[int]]] = []
    per_expert_scale = torch.ones(2, 4, requires_grad=True)

    def _per_expert(values: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        per_expert_calls.append((tuple(values.shape), counts.tolist()))
        return values + (per_expert_scale[: counts.numel()].sum() * 0.0)

    def _apply_per_expert_output(fn, values, counts):
        return fn(values, counts)

    ns_v2: dict[str, object] = {
        "DTensor": FakeDTensor,
        "_apply_router_weight_fp32": _apply_router_weight_fp32,
        "_apply_per_expert_output": _apply_per_expert_output,
        "original_calls": original_calls,
        "GroupedExpertsDeepEP": SimpleNamespace(_has_dispatched_rows=lambda *a: True),
    }
    exec(
        "def forward(self, x, token_mask, weights, indices, post_expert_output=None, per_expert_output=None):\n"
        "    dispatched = self._dispatch_tokens(x, token_mask, weights, indices)\n"
        "    original_calls.append((dispatched[0].shape, per_expert_output is not None))\n"
        "    return ('upstream_v2', per_expert_output is not None)\n",
        ns_v2,
    )
    wrapped_v2 = deepep.replace_grouped_experts_forward(ns_v2["forward"])
    assert wrapped_v2 is not None
    assert tuple(inspect.signature(wrapped_v2, follow_wrapped=False).parameters) == (
        "self",
        "x",
        "token_mask",
        "weights",
        "indices",
        "post_expert_output",
        "per_expert_output",
    )
    assert wrapped_v2(
        pos_owner, musa_x, None, None, None, per_expert_output=_per_expert
    ) == ("upstream_v2", True)
    original_calls.clear()
    empty_hidden_v2 = torch.empty((0, 4), dtype=torch.float32, requires_grad=True)
    empty_probs_v2 = torch.empty((0, 1), dtype=torch.float32, requires_grad=True)
    empty_owner._dispatch_tokens = lambda *a: (
        empty_hidden_v2,
        torch.tensor([0, 0]),
        empty_probs_v2,
    )
    out_v2 = wrapped_v2(
        empty_owner, musa_x, None, None, None, per_expert_output=_per_expert
    )
    assert not original_calls
    assert per_expert_calls == [((0, 4), [0, 0])]
    out_v2.sum().backward()
    assert per_expert_scale.grad is not None and torch.equal(
        per_expert_scale.grad, torch.zeros_like(per_expert_scale)
    )


def test_event_overlap_version_gate_matches_runtime(monkeypatch):
    from packaging.specifiers import SpecifierSet

    patch = next(
        p
        for p in deepep.PATCHES
        if p.id == "automodel.deepep.utils-event-overlap-export"
    )
    accepted = SpecifierSet(
        next(
            g.split(" ", 1)[1] for g in patch.version_gates if g.startswith("deep-ep ")
        ),
        prereleases=True,
    )
    for version, ok in (
        ("1.1.0", False),
        ("1.9.9", False),
        ("2.0.0rc1", False),
        ("2.0.0", True),
        ("2.1.0+musa5.3.0torch2.13.0.post1", True),
        ("2.6.0", True),
        ("3.0.0rc1", False),
        ("3.0.0", False),
    ):
        monkeypatch.setattr(
            _moe.importlib.metadata, "version", lambda name, v=version: v
        )
        assert (
            accepted.contains(version, prereleases=True)
            == deepep._deep_ep_version_v2()
            == ok
        )


def test_buffer_shim_version_gate_matches_runtime(monkeypatch):
    from packaging.specifiers import SpecifierSet

    patch = next(
        p for p in deepep.PATCHES if p.id == "automodel.deepep.buffer-musa-signature"
    )
    accepted = SpecifierSet(
        next(
            g.split(" ", 1)[1] for g in patch.version_gates if g.startswith("deep-ep ")
        ),
        prereleases=True,
    )
    for version, ok in (
        ("1.0.9", False),
        ("1.1.0rc1", False),
        ("1.1.0", True),
        ("1.1.0+72c1f5c", True),
        ("1.1.0.post1", True),
        ("1.1.1", True),
        ("1.2.0rc1", False),
        ("1.2.0", False),
        ("2.1.0+musa5.3.0torch2.13.0.post1", False),
    ):
        monkeypatch.setattr(
            _moe.importlib.metadata, "version", lambda name, v=version: v
        )
        assert (
            accepted.contains(version, prereleases=True)
            == deepep._deep_ep_version_v1()
            == ok
        )


def test_event_overlap_static_probe_and_required_ids(tmp_path, monkeypatch):
    pkg = tmp_path / "deep_ep"
    utils_dir = pkg / "utils"
    utils_dir.mkdir(parents=True)
    (pkg / "__init__.py").write_text("from .buffer import Buffer\n")
    (pkg / "buffer.py").write_text(
        "class Buffer:\n    def __init__(self, group, num_nvl_bytes=0):\n        pass\n"
    )
    (utils_dir / "event.py").write_text("class EventOverlap:\n    pass\n")
    (utils_dir / "__init__.py").write_text("from .event import EventHandle\n")
    fake_spec = SimpleNamespace(submodule_search_locations=[str(pkg)])
    monkeypatch.delitem(sys.modules, "deep_ep", raising=False)
    monkeypatch.setattr(
        _moe,
        "find_spec_without_watchers",
        lambda name: fake_spec if name == "deep_ep" else None,
    )

    core_ids = set(_moe.DEEPEP_CORE_PATCH_IDS)

    # DeepEP 2.1.0 missing EventOverlap -> utils-event-overlap-export + 4 core patches.
    monkeypatch.setattr(
        _moe.importlib.metadata,
        "version",
        lambda name: "2.1.0+musa5.3.0torch2.13.0.post1",
    )
    ids = deepep.required_patch_ids()
    assert set(ids) == core_ids | {"automodel.deepep.utils-event-overlap-export"}
    assert "automodel.deepep.buffer-musa-signature" not in ids

    # Official fix adds EventOverlap to utils/__init__.py -> only 4 core patches.
    (utils_dir / "__init__.py").write_text(
        "from .event import EventHandle, EventOverlap\n"
    )
    ids_fixed = deepep.required_patch_ids()
    assert set(ids_fixed) == core_ids

    # Older 1.1.0 without native explicit teardown -> buffer-musa-signature + 4 core patches.
    (utils_dir / "__init__.py").write_text("from .event import EventHandle\n")
    monkeypatch.setattr(_moe.importlib.metadata, "version", lambda name: "1.1.0")
    ids_v1 = deepep.required_patch_ids()
    assert set(ids_v1) == core_ids | {"automodel.deepep.buffer-musa-signature"}
    assert "automodel.deepep.utils-event-overlap-export" not in ids_v1


@pytest.mark.parametrize("vendor_api", ["explicitly_destroy", "destroy"])
def test_deepep_v1_required_ids_exclude_shim_when_vendor_supports_teardown(
    tmp_path, monkeypatch, vendor_api
):
    from training_musa_adaptor import activation

    pkg = tmp_path / "deep_ep"
    buffers_dir = pkg / "buffers"
    buffers_dir.mkdir(parents=True)
    if vendor_api == "explicitly_destroy":
        (pkg / "__init__.py").write_text("from .buffer import Buffer\n")
        (pkg / "buffer.py").write_text(
            "class Buffer:\n"
            "    def __init__(self, group, num_nvl_bytes=0, explicitly_destroy=False):\n"
            "        pass\n"
        )
    else:
        (pkg / "__init__.py").write_text("from .buffers.legacy import Buffer\n")
        (buffers_dir / "__init__.py").write_text("")
        (buffers_dir / "legacy.py").write_text(
            "class Buffer:\n"
            "    def __init__(self, group, num_nvl_bytes=0):\n"
            "        pass\n"
            "    def destroy(self):\n"
            "        pass\n"
        )

    core_ids = {
        "automodel.deepep.empty-route-graph",
        "automodel.deepep.moe-permute-unfused",
        "automodel.deepep.deterministic.permute",
        "automodel.deepep.deterministic.unpermute",
    }
    fake_spec = SimpleNamespace(submodule_search_locations=[str(pkg)])
    monkeypatch.delitem(sys.modules, "deep_ep", raising=False)
    monkeypatch.setattr(_moe.importlib.metadata, "version", lambda name: "1.1.0")
    monkeypatch.setattr(
        _moe,
        "find_spec_without_watchers",
        lambda name: fake_spec if name == "deep_ep" else None,
    )

    # 1) Unimported AST probe matches replace_buffer: shim excluded from required_patch_ids.
    assert set(deepep.required_patch_ids()) == core_ids

    # 2) Imported runtime check uses the exact same Buffer capability probe and lets
    # require_deepep_patches() succeed even though replace_buffer() declines the shim.
    if vendor_api == "explicitly_destroy":

        class NativeBuffer:
            def __init__(self, group, num_nvl_bytes=0, explicitly_destroy=False):
                self.group = group

    else:

        class NativeBuffer:
            def __init__(self, group, num_nvl_bytes=0):
                self.group = group

            def destroy(self):
                pass

    fake_deep_ep = types.ModuleType("deep_ep")
    fake_deep_ep.Buffer = NativeBuffer
    monkeypatch.setitem(sys.modules, "deep_ep", fake_deep_ep)
    monkeypatch.setattr(
        _support, "require_class_or_method_target", lambda *a, **k: True
    )
    assert deepep.replace_buffer(NativeBuffer) is None
    assert set(deepep.required_patch_ids()) == core_ids

    applied_calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        activation, "apply", lambda ids: applied_calls.append(tuple(ids))
    )
    monkeypatch.setattr(activation, "is_applied", lambda patch_id: patch_id in core_ids)
    deepep.require_deepep_patches()
    assert applied_calls == [deepep.required_patch_ids()]


def test_prepare_and_undo_event_overlap_lifecycle(monkeypatch):
    class CanonicalEventOverlap:
        pass

    fake_trigger = types.ModuleType(deepep._FUSED_A2A_TRIGGER)
    fake_deep_ep = types.ModuleType("deep_ep")
    fake_deep_ep.EventOverlap = CanonicalEventOverlap
    fake_utils = types.ModuleType("deep_ep.utils")
    fake_event = types.ModuleType("deep_ep.utils.event")
    fake_event.EventOverlap = CanonicalEventOverlap

    modules = {
        "deep_ep": fake_deep_ep,
        "deep_ep.utils": fake_utils,
        "deep_ep.utils.event": fake_event,
    }
    monkeypatch.setitem(sys.modules, deepep._FUSED_A2A_TRIGGER, fake_trigger)
    monkeypatch.setattr(
        _support, "require_module", lambda name: name == deepep._FUSED_A2A_TRIGGER
    )
    monkeypatch.setattr(deepep, "_deep_ep_version_v2", lambda: True)
    monkeypatch.setattr(deepep.importlib, "import_module", lambda name: modules[name])
    monkeypatch.setattr(deepep, "_event_overlap_owned", None)

    try:
        # 1) Missing on deep_ep.utils -> installs canonical alias.
        assert deepep.prepare_event_overlap() is True
        assert fake_utils.EventOverlap is CanonicalEventOverlap
        # Idempotent re-run while owned.
        assert deepep.prepare_event_overlap() is True
        # 2) Undo removes only our owned alias.
        deepep.undo_event_overlap()
        assert "EventOverlap" not in vars(fake_utils)

        # 3) Already exported natively -> declines (no-op) and leaves it intact.
        fake_utils.EventOverlap = CanonicalEventOverlap
        assert deepep.prepare_event_overlap() is False
        assert fake_utils.EventOverlap is CanonicalEventOverlap
        deepep.undo_event_overlap()
        assert fake_utils.EventOverlap is CanonicalEventOverlap

        # 4) Foreign EventOverlap already present -> raises RuntimeError without overwriting.
        foreign = object()
        fake_utils.EventOverlap = foreign
        with pytest.raises(RuntimeError, match="unexpected object"):
            deepep.prepare_event_overlap()
        assert fake_utils.EventOverlap is foreign

        # 5) Version outside >=2.0,<3.0 -> declines without mutating.
        del fake_utils.EventOverlap
        monkeypatch.setattr(deepep, "_deep_ep_version_v2", lambda: False)
        assert deepep.prepare_event_overlap() is False
        assert "EventOverlap" not in vars(fake_utils)
    finally:
        deepep.undo_event_overlap()


def test_permute_and_unpermute_wrappers_keep_signatures_and_non_musa_delegation(
    monkeypatch,
):
    permute_calls: list[tuple[object, ...]] = []
    unpermute_calls: list[tuple[object, ...]] = []

    def orig_permute(
        tokens,
        routing_map,
        probs=None,
        num_out_tokens=None,
        fused=False,
        drop_and_pad=False,
    ):
        permute_calls.append((tokens, fused, drop_and_pad))
        return tokens, probs, torch.tensor([0, 1])

    def orig_unpermute(
        permuted_tokens,
        sorted_indices,
        restore_shape,
        probs=None,
        routing_map=None,
        fused=False,
        drop_and_pad=False,
    ):
        unpermute_calls.append((permuted_tokens, fused, drop_and_pad))
        return permuted_tokens

    monkeypatch.setattr(_support, "require_target", lambda *args: True)
    wrapped_permute = deepep.replace_permute(orig_permute)
    wrapped_unpermute = deepep.replace_unpermute(orig_unpermute)
    assert wrapped_permute is not None and wrapped_unpermute is not None
    assert inspect.signature(
        wrapped_permute, follow_wrapped=False
    ) == inspect.signature(orig_permute)
    assert inspect.signature(
        wrapped_unpermute, follow_wrapped=False
    ) == inspect.signature(orig_unpermute)

    tokens = torch.ones(2, 4)
    routing_map = torch.tensor([[True, False], [False, True]])
    wrapped_permute(tokens, routing_map)
    wrapped_unpermute(tokens, torch.tensor([0, 1]), (2, 4))
    assert len(permute_calls) == 1 and len(unpermute_calls) == 1

    probs = torch.tensor([[0.25, 0.75], [0.4, 0.6]])
    selected = deepep._permuted_probs(
        probs, torch.tensor([0, 1]), routing_map, 2, drop_and_pad=False
    )
    torch.testing.assert_close(selected, torch.tensor([0.25, 0.6]))
    selected_pad = deepep._permuted_probs(
        probs, torch.tensor([0, 1]), routing_map, 2, drop_and_pad=True
    )
    torch.testing.assert_close(selected_pad, torch.tensor([0.25, 0.6]))
