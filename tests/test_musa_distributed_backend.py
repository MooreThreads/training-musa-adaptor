"""Backend routing must keep CPU groups and keyword/positional contracts."""

from __future__ import annotations

from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.torch import distributed as patch


@pytest.fixture
def musa(monkeypatch):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    monkeypatch.setattr(torch._C, "_has_cuda", False)


@pytest.mark.parametrize(
    "backend,expected",
    [
        ("nccl", "mccl"),
        ("NCCL", "mccl"),
        ("mccl", "mccl"),
        ("gloo", "gloo"),
        (None, None),
        ("cpu:gloo,cuda:nccl", "cpu:gloo,musa:mccl"),
        ("cpu:gloo,musa:nccl", "cpu:gloo,musa:mccl"),
        ("cpu:gloo,cuda:custom", "cpu:gloo,cuda:custom"),
    ],
)
def test_backend_mapping(musa, backend, expected):
    assert patch.map_backend(backend) == expected


def test_positional_and_keyword_preserve_remaining_arguments(musa):
    calls = []

    def original(ranks=None, timeout=None, backend=None, **kwargs):
        calls.append((ranks, timeout, backend, kwargs))
        return "group"

    wrapped = patch.replace_group_creation(original)
    assert wrapped([0, 1], 7, "nccl", group_desc="test") == "group"
    assert calls[-1] == ([0, 1], 7, "mccl", {"group_desc": "test"})
    wrapped(backend="cpu:gloo,cuda:nccl", pg_options="options")
    assert calls[-1] == (None, None, "cpu:gloo,musa:mccl", {"pg_options": "options"})


def test_non_musa_factory_declines(monkeypatch):
    monkeypatch.delattr(torch, "musa", raising=False)
    assert patch.replace_group_creation(Mock()) is None


def _partial_torch_musa(monkeypatch):
    """``torch.musa`` as torch_musa binds it mid-``__init__``: the module
    object exists, but ``is_available`` is defined in ``_full.py``, which
    runs later, so the partial module's ``__getattr__`` raises for it
    (torch_musa/__init__.py).  Probes that swallow ``AttributeError``
    answer "not available yet" instead of crashing."""
    partial = ModuleType("torch_musa_partial")

    def _missing(name):
        raise AttributeError(f"partial torch_musa has no attribute {name!r}")

    partial.__getattr__ = _missing
    monkeypatch.setattr(torch, "musa", partial, raising=False)
    monkeypatch.setattr(torch._C, "_has_cuda", False)
    return partial


def test_half_initialized_musa_factory_installs_wrapper(monkeypatch):
    """Regression (2026-12-07): with a ``src`` egg-info flipping the backend
    entry order, the automatic entry's already-imported sweep runs while
    torch_musa is mid-initialization; the old apply-time
    ``torch.musa.is_available()`` probe raised through the partial module's
    ``__getattr__`` and failed the whole ``torch_musa`` backend entry.  The
    factory must install the wrapper -- device availability is a call-time
    question, never an apply-time one."""
    _partial_torch_musa(monkeypatch)
    original = Mock()
    wrapped = patch.replace_group_creation(original)
    assert wrapped is not None
    # Called while torch_musa is still partial: delegate, nothing mapped.
    wrapped(backend="nccl")
    original.assert_called_with(backend="nccl")


def test_half_initialized_musa_wrapper_maps_once_complete(monkeypatch):
    _partial_torch_musa(monkeypatch)
    calls = []

    def original(backend=None):
        calls.append(backend)
        return "group"

    wrapped = patch.replace_group_creation(original)
    # torch_musa finished initializing: torch.musa now answers is_available.
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    assert wrapped(backend="nccl") == "group"
    assert calls == ["mccl"]


def test_musa_form_without_devices_delegates_at_call(monkeypatch):
    """The apply-time gate checks the stack form only; a MUSA-form stack
    with no usable devices delegates each call to the original instead of
    translating backends the accelerator cannot serve."""
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: False), raising=False
    )
    monkeypatch.setattr(torch._C, "_has_cuda", False)
    original = Mock()
    wrapped = patch.replace_group_creation(original)
    assert wrapped is not None
    wrapped(backend="nccl")
    original.assert_called_with(backend="nccl")


def test_mccl_extended_factory_preserves_public_options_and_legacy_defaults():
    from collections import namedtuple
    from datetime import timedelta

    class Native:
        class Options:
            pass

        def __init__(self, store, rank, size, options):
            self.arguments = (store, rank, size, options)

    plugin = namedtuple("Plugin", "creator_fn extended_api")
    original = plugin(Mock(), False)
    extended = patch._mccl_plugin_with_options(original, Native)
    info = SimpleNamespace(
        store=object(), group_rank=1, group_size=2, timeout=timedelta(seconds=7)
    )
    opts = Native.Options()
    opts.is_high_priority_stream = True
    assert extended.extended_api
    pg = extended.creator_fn(info, opts)
    assert pg.arguments == (info.store, 1, 2, opts)
    assert opts.is_high_priority_stream and opts._timeout == info.timeout
    original.creator_fn.assert_not_called()
    for other in (None, object()):
        assert extended.creator_fn(info, other) is original.creator_fn.return_value
        original.creator_fn.assert_called_with(info.store, 1, 2, info.timeout)


@pytest.mark.parametrize("later_owner", [False, True])
def test_mccl_hook_uninstall_respects_a_later_factory_and_class(
    monkeypatch, later_owner
):
    native, previous, extended = (object() for _ in range(3))
    module = SimpleNamespace(ProcessGroupNCCL=native)
    plugins = {"MCCL": extended}
    monkeypatch.setattr(
        patch, "_mccl_registration", (module, native, plugins, previous, extended)
    )
    other = object()
    if later_owner:
        module.ProcessGroupNCCL = other
        plugins["MCCL"] = other
    patch._undo_mccl_options()
    if later_owner:
        assert module.ProcessGroupNCCL is other and plugins["MCCL"] is other
    else:
        assert not hasattr(module, "ProcessGroupNCCL") and plugins["MCCL"] is previous
    assert patch._mccl_registration is None


@pytest.mark.parametrize("device_count,expected", [(8, True), (0, False)])
def test_musa_only_handles_mid_import_torch_musa_without_is_available(
    monkeypatch, device_count, expected
):
    import sys

    # Mirrors torch_musa 2.13 _full.py importing distributed_c10d before
    # exporting is_available onto torch.musa.
    partial_musa = SimpleNamespace(
        _MUSAC=SimpleNamespace(_musa_getDeviceCount=lambda: device_count)
    )
    monkeypatch.setattr(torch, "musa", partial_musa, raising=False)
    monkeypatch.setattr(torch._C, "_has_cuda", False)
    monkeypatch.setitem(sys.modules, "torch_musa", partial_musa)
    assert patch._musa_only() is expected


def test_mccl_options_preserves_native_extended_api_plugin(monkeypatch):
    import sys
    from collections import namedtuple

    class ProcessGroupMCCL:
        class Options:
            pass

    ProcessGroupMCCL.__module__ = "torch.distributed"
    ProcessGroupMCCL.__name__ = "ProcessGroupMCCL"
    ProcessGroupMCCL.Options.__qualname__ = "ProcessGroupMCCL.Options"
    plugin = namedtuple("Plugin", "creator_fn extended_api")
    native_plugin = plugin(Mock(), True)
    plugins = {"MCCL": native_plugin}
    fake_dist = SimpleNamespace(
        ProcessGroupMCCL=ProcessGroupMCCL,
        Backend=SimpleNamespace(_plugins=plugins),
    )
    monkeypatch.setattr(patch, "_musa_only", lambda: True)
    monkeypatch.setattr(patch, "_mccl_registration", None)
    monkeypatch.setitem(sys.modules, "torch.distributed", fake_dist)
    monkeypatch.setattr(torch, "distributed", fake_dist)
    assert patch._install_mccl_options() is True
    assert fake_dist.ProcessGroupNCCL is ProcessGroupMCCL
    assert plugins["MCCL"] is native_plugin
    patch._undo_mccl_options()
    assert not hasattr(fake_dist, "ProcessGroupNCCL")
    assert plugins["MCCL"] is native_plugin
    assert patch._mccl_registration is None


def test_mccl_sync_collective_promotes_musa_sync_and_preserves_other_paths(
    musa, monkeypatch, stub_module
):
    mccl_group, gloo_group, hybrid_group = object(), object(), object()
    backends = {
        mccl_group: "mccl",
        gloo_group: "gloo",
        hybrid_group: "cpu:gloo,musa:mccl",
    }
    coalesce_state: dict[object, list[object]] = {}
    stub_module(
        "torch.distributed.distributed_c10d",
        is_initialized=lambda: True,
        _get_default_group=lambda: mccl_group,
        get_backend=lambda g: backends[g],
        _world=SimpleNamespace(pg_coalesce_state=coalesce_state),
    )

    class FakeTensor:
        def __init__(self, device_type):
            self.device = SimpleNamespace(type=device_type)

    monkeypatch.setattr(torch, "Tensor", FakeTensor)
    calls = []
    waits = []

    def broadcast(tensor, src=None, group=None, async_op=False, group_src=None):
        calls.append((tensor, src, group, async_op, group_src))
        if async_op:
            work = Mock()
            work.wait.side_effect = lambda: waits.append(len(calls))
            return work
        return None

    wrapped = patch.replace_mccl_sync_collective(broadcast)
    musa_t = FakeTensor("musa")
    cpu_t = FakeTensor("cpu")

    # Sync MUSA broadcast on default MCCL group -> async_op=True + work.wait(), returns None.
    assert wrapped(musa_t, 0) is None
    assert calls[-1] == (musa_t, 0, None, True, None)
    assert waits == [1]

    # Explicit async_op=True -> returns Work directly without calling wait().
    work = wrapped(musa_t, src=1, async_op=True)
    assert work is not None
    work.wait.assert_not_called()
    assert calls[-1] == (musa_t, 1, None, True, None)

    # Gloo group or CPU tensor on hybrid group -> untouched sync call.
    assert wrapped(musa_t, 0, group=gloo_group) is None
    assert calls[-1] == (musa_t, 0, gloo_group, False, None)
    assert wrapped(cpu_t, 0, group=hybrid_group) is None
    assert calls[-1] == (cpu_t, 0, hybrid_group, False, None)

    # Inside active _coalescing_manager -> keep async_op=False so c10d records _CollOp.
    coalesce_state[mccl_group] = []
    assert wrapped(musa_t, 0, group=mccl_group) is None
    assert calls[-1] == (musa_t, 0, mccl_group, False, None)
    coalesce_state.clear()

    # Invalid arguments are rejected before backend lookup.
    with pytest.raises(TypeError):
        wrapped(musa_t, unknown=True)


def test_mccl_sync_barrier_promotes_and_waits(musa, stub_module):
    mccl_group, gloo_group = object(), object()
    backends = {mccl_group: "mccl", gloo_group: "gloo"}
    stub_module(
        "torch.distributed.distributed_c10d",
        is_initialized=lambda: True,
        _get_default_group=lambda: mccl_group,
        get_backend=lambda g: backends[g],
        _world=SimpleNamespace(pg_coalesce_state={}),
    )
    calls = []
    waited = []

    def barrier(group=None, async_op=False, device_ids=None, timeout=None):
        calls.append((group, async_op, device_ids, timeout))
        if async_op:
            work = Mock()
            work.wait.side_effect = lambda: waited.append(group)
            return work
        return None

    wrapped = patch.replace_mccl_sync_collective(barrier)
    assert wrapped() is None
    assert calls[-1] == (None, True, None, None)
    assert waited == [None]

    assert wrapped(group=gloo_group) is None
    assert calls[-1] == (gloo_group, False, None, None)
    assert len(waited) == 1


def test_mccl_coalescing_manager_sync_uses_async_and_clears_works(musa, stub_module):
    import contextlib

    mccl_group, gloo_group = object(), object()
    backends = {mccl_group: "mccl", gloo_group: "gloo"}
    stub_module(
        "torch.distributed.distributed_c10d",
        is_initialized=lambda: True,
        _get_default_group=lambda: mccl_group,
        get_backend=lambda g: backends[g],
        _world=SimpleNamespace(pg_coalesce_state={}),
    )
    seen = []

    @contextlib.contextmanager
    def _coalescing_manager(group=None, device=None, async_ops=False):
        work = Mock()
        cm = SimpleNamespace(
            works=[work] if async_ops else [],
            wait=Mock(side_effect=lambda: work.wait()),
        )
        seen.append((group, device, async_ops, cm))
        yield cm

    wrapped = patch.replace_mccl_coalescing_manager(_coalescing_manager)
    with wrapped(group=mccl_group) as cm:
        pass
    assert seen[-1][:3] == (mccl_group, None, True)
    cm.wait.assert_called_once_with()
    assert cm.works == []

    # Exception inside body skips cm.wait() and propagates.
    with pytest.raises(RuntimeError, match="boom"):
        with wrapped(group=mccl_group) as cm_err:
            raise RuntimeError("boom")
    cm_err.wait.assert_not_called()

    # Explicit async_ops=True, Gloo, and CPU device delegate untouched.
    with wrapped(group=mccl_group, async_ops=True) as cm_async:
        pass
    assert seen[-1][:3] == (mccl_group, None, True)
    cm_async.wait.assert_not_called()
    assert len(cm_async.works) == 1

    with wrapped(group=gloo_group) as cm_gloo:
        pass
    assert seen[-1][:3] == (gloo_group, None, False)
    cm_gloo.wait.assert_not_called()

    with wrapped(group=mccl_group, device="cpu") as cm_cpu:
        pass
    assert seen[-1][:3] == (mccl_group, "cpu", False)
    cm_cpu.wait.assert_not_called()


@pytest.mark.parametrize(
    "version,allowed",
    [
        ("2.9.0.post1", False),
        ("2.12.9", False),
        ("2.13.0", True),
        ("2.13.0.post1+ea6d1ac", True),
        ("2.14.0rc0", False),
        ("2.14.0", False),
    ],
)
def test_mccl_single_stream_version_gate(monkeypatch, version, allowed):
    from training_musa_adaptor._engine import compat

    monkeypatch.setattr(
        compat,
        "distribution_version",
        lambda name: version if name == "torch-musa" else None,
    )
    specs = [p for p in patch.PATCHES if p.id.endswith(".mccl-single-stream")]
    assert len(specs) == 15
    for spec in specs:
        assert len(spec.version_gates) == 1
        blocked, detail = compat.check_version_gate(spec.version_gates[0])
        assert (not blocked) is allowed, f"{spec.id} at torch_musa={version}: {detail}"
        if not allowed:
            assert "does not match" in detail


def test_mccl_single_stream_applies_before_torch_musa_and_declines_on_cuda(monkeypatch):
    def broadcast(tensor, src=None, group=None, async_op=False, group_src=None):
        return None

    monkeypatch.delattr(torch, "musa", raising=False)
    monkeypatch.setattr(torch._C, "_has_cuda", False)
    assert patch.replace_mccl_sync_collective(broadcast) is not None
    assert patch.replace_mccl_coalescing_manager(lambda *a, **k: None) is not None

    monkeypatch.setattr(torch._C, "_has_cuda", True)
    assert patch.replace_mccl_sync_collective(broadcast) is None
    assert patch.replace_mccl_coalescing_manager(lambda *a, **k: None) is None


def test_mccl_single_stream_detects_composite_undefined_group(
    musa, monkeypatch, stub_module
):
    class FakePGMCCL:
        pass

    class CompositeGroup:
        def _get_backend(self, device):
            assert str(device) == "musa"
            return FakePGMCCL()

    class FakeTensor:
        def __init__(self, device_type):
            self.device = SimpleNamespace(type=device_type)

    composite = CompositeGroup()
    stub_module(
        "torch.distributed.distributed_c10d",
        is_initialized=lambda: True,
        _get_default_group=lambda: composite,
        get_backend=lambda g: "undefined",
        ProcessGroupMCCL=FakePGMCCL,
        _world=SimpleNamespace(pg_coalesce_state={}),
    )
    monkeypatch.setattr(torch, "Tensor", FakeTensor)
    monkeypatch.setattr(torch, "device", lambda name: name)
    seen = []

    def all_gather_single(output_tensor, input_tensor, group=None, async_op=False):
        seen.append((group, async_op))
        return Mock() if async_op else None

    wrapped = patch.replace_mccl_sync_collective(all_gather_single)
    # Composite "undefined" group with MUSA tensor promotes to async_op=True + wait().
    assert wrapped(FakeTensor("musa"), FakeTensor("musa"), group=composite) is None
    assert seen[-1] == (composite, True)
    # Composite "undefined" group with CPU tensor stays untouched sync Gloo.
    assert wrapped(FakeTensor("cpu"), FakeTensor("cpu"), group=composite) is None
    assert seen[-1] == (composite, False)


def test_mccl_onerank_avg_rewrites_float_and_complex_only(
    musa, monkeypatch, stub_module
):
    mccl_1, mccl_2, gloo_1 = object(), object(), object()
    backends = {mccl_1: "mccl", mccl_2: "mccl", gloo_1: "gloo"}
    sizes = {mccl_1: 1, mccl_2: 2, gloo_1: 1}
    fake_reduce_op = SimpleNamespace(SUM="SUM", AVG="AVG", MAX="MAX")
    stub_module(
        "torch.distributed.distributed_c10d",
        is_initialized=lambda: True,
        _get_default_group=lambda: mccl_1,
        get_backend=lambda g: backends[g],
        get_world_size=lambda g=None: sizes[mccl_1 if g is None else g],
        ReduceOp=fake_reduce_op,
    )
    monkeypatch.setattr(
        torch,
        "musa",
        SimpleNamespace(
            is_available=lambda: True,
            mccl=SimpleNamespace(version=lambda: (2, 30, 4, "dev")),
        ),
        raising=False,
    )

    class FakeTensor:
        def __init__(self, device_type, *, floating=False, complex_=False):
            self.device = SimpleNamespace(type=device_type)
            self._floating = floating
            self._complex = complex_

        def is_floating_point(self):
            return self._floating

        def is_complex(self):
            return self._complex

    monkeypatch.setattr(torch, "Tensor", FakeTensor)
    calls = []

    def all_reduce(tensor, op="SUM", group=None, async_op=False):
        calls.append((tensor, op, group, async_op))
        return "work" if async_op else None

    wrapped = patch.replace_mccl_onerank_avg(all_reduce)
    assert wrapped is not None

    fp_musa = FakeTensor("musa", floating=True)
    cx_musa = FakeTensor("musa", complex_=True)
    int_musa = FakeTensor("musa")
    fp_cpu = FakeTensor("cpu", floating=True)

    # 1-rank MCCL float & complex AVG (sync & async, default & explicit group) -> SUM.
    assert wrapped(fp_musa, op="AVG") is None
    assert calls[-1] == (fp_musa, "SUM", None, False)
    assert wrapped(cx_musa, "AVG", mccl_1, True) == "work"
    assert calls[-1] == (cx_musa, "SUM", mccl_1, True)

    # Multi-rank MCCL, Gloo, CPU, int/bool, non-AVG stay untouched.
    wrapped(fp_musa, op="AVG", group=mccl_2)
    assert calls[-1][1] == "AVG"
    wrapped(fp_musa, op="AVG", group=gloo_1)
    assert calls[-1][1] == "AVG"
    wrapped(fp_cpu, op="AVG", group=mccl_1)
    assert calls[-1][1] == "AVG"
    wrapped(int_musa, op="AVG", group=mccl_1)
    assert calls[-1][1] == "AVG"
    wrapped(fp_musa, op="MAX", group=mccl_1)
    assert calls[-1][1] == "MAX"

    # Coalesced list input rewrites when containing float MUSA tensor.
    coal_calls = []

    def all_reduce_coalesced(tensors, op="SUM", group=None, async_op=False):
        coal_calls.append((tensors, op, group, async_op))

    wrapped_coal = patch.replace_mccl_onerank_avg(all_reduce_coalesced)
    wrapped_coal([fp_musa], op="AVG", group=mccl_1)
    assert coal_calls[-1][1] == "SUM"

    # Invalid arguments are rejected before backend/group lookup.
    with pytest.raises(TypeError):
        wrapped(fp_musa, unknown=True)


def test_mccl_onerank_avg_factory_guards(monkeypatch, stub_module):
    stub_module(
        "torch.distributed.distributed_c10d",
        ReduceOp=SimpleNamespace(SUM="SUM", AVG="AVG"),
    )

    def reduce(tensor, dst=None, op="SUM", group=None, async_op=False, group_dst=None):
        return None

    # Declines on CUDA build.
    monkeypatch.setattr(torch._C, "_has_cuda", True)
    assert patch.replace_mccl_onerank_avg(reduce) is None

    # Declines on non-2.30.4 MCCL.
    monkeypatch.setattr(torch._C, "_has_cuda", False)
    monkeypatch.setattr(
        torch,
        "musa",
        SimpleNamespace(mccl=SimpleNamespace(version=lambda: (2, 31, 0))),
        raising=False,
    )
    assert patch.replace_mccl_onerank_avg(reduce) is None

    # Applies on MCCL 2.30.4 and when torch.musa is not yet exported (early import).
    monkeypatch.setattr(
        torch,
        "musa",
        SimpleNamespace(mccl=SimpleNamespace(version=lambda: (2, 30, 4, "dev"))),
        raising=False,
    )
    assert patch.replace_mccl_onerank_avg(reduce) is not None
    monkeypatch.delattr(torch, "musa", raising=False)
    assert patch.replace_mccl_onerank_avg(reduce) is not None


@pytest.mark.parametrize(
    "version,allowed",
    [
        ("2.9.0.post1", False),
        ("2.12.9", False),
        ("2.13.0", True),
        ("2.13.0.post1+ea6d1ac", True),
        ("2.14.0rc0", False),
        ("2.14.0", False),
    ],
)
def test_mccl_onerank_avg_version_gate(monkeypatch, version, allowed):
    from training_musa_adaptor._engine import compat

    monkeypatch.setattr(
        compat,
        "distribution_version",
        lambda name: version if name == "torch-musa" else None,
    )
    specs = [p for p in patch.PATCHES if p.id.endswith(".mccl-onerank-avg")]
    assert len(specs) == 3
    for spec in specs:
        blocked, detail = compat.check_version_gate(spec.version_gates[0])
        assert (not blocked) is allowed, f"{spec.id} at torch_musa={version}: {detail}"
        if not allowed:
            assert "does not match" in detail


class _Bound:
    def __init__(self, name, splitting, device="musa:0"):
        self._name = name
        self.supports_splitting = splitting
        self.device = device

    def name(self):
        return self._name


class _Parent:
    def __init__(self, backend):
        self.backend = backend
        self.bound_device_id = backend.device
        self.assignments = []

    def _get_backend(self, device):
        self.seen_device = device
        return self.backend


def _mesh_world(monkeypatch, stub_module, parent):
    import sys

    c10d = stub_module(
        "torch.distributed.distributed_c10d",
        _get_default_group=lambda: parent,
    )
    # The wrapper reads the already-imported c10d module.
    assert sys.modules["torch.distributed.distributed_c10d"] is c10d
    monkeypatch.setattr(
        torch,
        "accelerator",
        SimpleNamespace(current_accelerator=lambda: "musa"),
        raising=False,
    )
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    monkeypatch.setattr(torch._C, "_has_cuda", False)


def test_device_mesh_clears_binding_only_for_unsplittable_mccl(
    monkeypatch, stub_module
):
    parent = _Parent(_Bound("mccl", False))
    _mesh_world(monkeypatch, stub_module, parent)
    seen = []

    def original(sub_layout, rank_map, dim_name, backend_override):
        seen.append(
            (sub_layout, rank_map, dim_name, backend_override, parent.bound_device_id)
        )
        return "sequence"

    wrapped = patch.replace_device_mesh_init_group(original)
    assert wrapped is not None
    assert wrapped("layout", "ranks", "sequence", ("mccl", "opts")) == "sequence"
    assert seen == [("layout", "ranks", "sequence", ("mccl", "opts"), None)]
    assert parent.seen_device == "musa"
    assert parent.bound_device_id == "musa:0"


def test_device_mesh_restores_binding_when_the_mesh_call_fails(
    monkeypatch, stub_module
):
    parent = _Parent(_Bound("mccl", False, device="musa:2"))
    _mesh_world(monkeypatch, stub_module, parent)

    def original(sub_layout, rank_map, dim_name, backend_override):
        assert parent.bound_device_id is None
        raise RuntimeError("mesh failed")

    wrapped = patch.replace_device_mesh_init_group(original)
    with pytest.raises(RuntimeError, match="mesh failed"):
        wrapped("layout", "ranks", "sequence", (None, None))
    assert parent.bound_device_id == "musa:2"


def test_device_mesh_delegates_when_split_is_available_or_not_mccl(
    monkeypatch, stub_module
):
    def original(sub_layout, rank_map, dim_name, backend_override):
        return parent.bound_device_id

    for backend in (_Bound("mccl", True), _Bound("nccl", False), _Bound("gloo", False)):
        parent = _Parent(backend)
        _mesh_world(monkeypatch, stub_module, parent)
        wrapped = patch.replace_device_mesh_init_group(original)
        assert wrapped("layout", "ranks", "data", (None, None)) == backend.device
        assert parent.bound_device_id == backend.device


def test_device_mesh_delegates_an_unbound_parent(monkeypatch, stub_module):
    parent = _Parent(_Bound("mccl", False))
    parent.bound_device_id = None
    _mesh_world(monkeypatch, stub_module, parent)
    calls = []

    def original(sub_layout, rank_map, dim_name, backend_override):
        calls.append(parent.bound_device_id)
        return "world"

    wrapped = patch.replace_device_mesh_init_group(original)
    assert wrapped("layout", "ranks", "data", (None, None)) == "world"
    assert calls == [None]


def test_device_mesh_factory_declines_on_cuda_or_signature_drift(monkeypatch):
    monkeypatch.setattr(torch._C, "_has_cuda", True)

    def original(sub_layout, rank_map, dim_name, backend_override):
        return None

    assert patch.replace_device_mesh_init_group(original) is None

    monkeypatch.setattr(torch._C, "_has_cuda", False)
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )

    def drifted(sub_layout, rank_map, dim_name):
        return None

    assert patch.replace_device_mesh_init_group(drifted) is None
    assert patch.replace_device_mesh_init_group(original) is not None


def test_device_mesh_rejects_unexpected_arguments(monkeypatch, stub_module):
    parent = _Parent(_Bound("mccl", False))
    _mesh_world(monkeypatch, stub_module, parent)

    def original(sub_layout, rank_map, dim_name, backend_override):
        return "ok"

    wrapped = patch.replace_device_mesh_init_group(original)
    with pytest.raises(TypeError):
        wrapped("layout", "ranks", "sequence")
    with pytest.raises(TypeError):
        wrapped("layout", "ranks", "sequence", (None, None), extra=True)
    assert parent.bound_device_id == "musa:0"


def test_device_mesh_delegates_when_no_device_is_available(monkeypatch, stub_module):
    parent = _Parent(_Bound("mccl", False))
    _mesh_world(monkeypatch, stub_module, parent)
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: False), raising=False
    )

    def original(sub_layout, rank_map, dim_name, backend_override):
        return parent.bound_device_id

    wrapped = patch.replace_device_mesh_init_group(original)
    assert wrapped("layout", "ranks", "sequence", (None, None)) == "musa:0"


def test_device_mesh_delegates_when_the_binding_cannot_be_cleared(
    monkeypatch, stub_module
):
    parent = _Parent(_Bound("mccl", False))

    def _refuse(value):
        raise AttributeError("read only")

    type(parent).bound_device_id = property(lambda self: "musa:0", _refuse)
    _mesh_world(monkeypatch, stub_module, parent)
    calls = []

    def original(sub_layout, rank_map, dim_name, backend_override):
        calls.append(True)
        return "delegated"

    wrapped = patch.replace_device_mesh_init_group(original)
    assert wrapped("layout", "ranks", "sequence", (None, None)) == "delegated"
    assert calls == [True]
    del type(parent).bound_device_id


@pytest.mark.parametrize(
    "version,allowed",
    [
        ("2.12.9", False),
        ("2.13.0", True),
        ("2.13.0.post1+ea6d1ac", True),
        ("2.14.0", False),
    ],
)
def test_device_mesh_unbound_subgroup_version_gate(monkeypatch, version, allowed):
    from training_musa_adaptor._engine import compat

    monkeypatch.setattr(
        compat,
        "distribution_version",
        lambda name: version if name == "torch-musa" else None,
    )
    specs = [
        p
        for p in patch.PATCHES
        if p.id == "torch.distributed.device-mesh.mccl-unbound-subgroup"
    ]
    assert len(specs) == 1
    blocked, detail = compat.check_version_gate(specs[0].version_gates[0])
    assert (not blocked) is allowed, detail
    if not allowed:
        assert "does not match" in detail
