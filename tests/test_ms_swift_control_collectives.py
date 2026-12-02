"""Swift host ordering preserves the upstream generator and distributed scope."""

from contextlib import contextmanager
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from training_musa_adaptor.patches.ms_swift import control_collectives as patch


def setup_context(*, master=True, local_master=True, backend="mccl", initialized=True):
    events = []
    world = SimpleNamespace(options=SimpleNamespace(_timeout=timedelta(seconds=600)))

    def barrier(group=None, async_op=False, device_ids=None):
        events.append(("barrier", group))

    dist = SimpleNamespace(
        barrier=barrier,
        all_reduce=Mock(),
        is_initialized=lambda: initialized,
        get_backend=lambda: backend,
        group=SimpleNamespace(WORLD=world),
        new_group=Mock(side_effect=[object(), object()]),
    )
    proxy = patch.replace_dist(dist)
    namespace = {
        "__name__": "swift.utils.torch_utils",
        "contextmanager": contextmanager,
        "dist": proxy,
        "_DISABLE_USE_BARRIER": False,
        "is_dist": lambda: True,
        "master": master,
        "local_master": local_master,
        "events": events,
    }
    exec(
        """
@contextmanager
def safe_ddp_context(hash_id, use_barrier=True):
    if _DISABLE_USE_BARRIER:
        use_barrier = False
    if use_barrier and dist.is_initialized():
        if is_dist():
            if not master:
                dist.barrier()
            if not local_master:
                dist.barrier()
        yield
        if is_dist():
            if master:
                dist.barrier()
            if local_master:
                dist.barrier()
    else:
        events.append(('lock', hash_id))
        yield

def unrelated_barrier():
    dist.barrier()
""",
        namespace,
    )
    original = namespace["safe_ddp_context"]
    fixed = patch.replace_safe_context(original)
    return namespace, dist, proxy, events, original, fixed


@pytest.mark.parametrize(
    "master,local_master,pre,post",
    [
        (True, True, 0, 2),
        (False, True, 1, 1),
        (False, False, 2, 0),
    ],
)
def test_host_group_created_before_original_rank_branches(
    master, local_master, pre, post
):
    ns, dist, proxy, events, _, fixed = setup_context(
        master=master, local_master=local_master
    )
    with fixed("dataset"):
        dist.new_group.assert_called_once_with(
            backend="gloo", timeout=timedelta(seconds=600)
        )
        group = proxy._group
        assert events == [("barrier", group)] * pre
        ns["unrelated_barrier"]()
        proxy.all_reduce("tensor")
    assert (
        events
        == [("barrier", group)] * pre
        + [("barrier", None)]
        + [("barrier", group)] * post
    )
    dist.all_reduce.assert_called_once_with("tensor")
    assert proxy._active_group.get() is patch._UNSET


@pytest.mark.parametrize(
    "backend,initialized", [("nccl", True), ("gloo", True), ("mccl", False)]
)
def test_other_backends_and_uninitialized_context_keep_original(backend, initialized):
    _, dist, _, events, _, fixed = setup_context(
        backend=backend, initialized=initialized
    )
    with fixed("cache"):
        pass
    dist.new_group.assert_not_called()
    assert events == ([("barrier", None)] * 2 if initialized else [("lock", "cache")])


@pytest.mark.parametrize("disable_flag,use_barrier", [(True, True), (False, False)])
def test_explicit_no_barrier_keeps_lock(disable_flag, use_barrier):
    ns, dist, _, events, _, fixed = setup_context()
    ns["_DISABLE_USE_BARRIER"] = disable_flag
    with fixed("cache", use_barrier):
        pass
    assert events == [("lock", "cache")]
    dist.new_group.assert_not_called()


def test_nested_failure_resets_scope_and_world_reinitialization():
    _, dist, proxy, _, _, fixed = setup_context()
    with fixed(None):
        outer = proxy._active_group.get()
        with pytest.raises(ValueError, match="body error"), fixed(None):
            raise ValueError("body error")
        assert proxy._active_group.get() is outer
    assert proxy._active_group.get() is patch._UNSET
    assert dist.new_group.call_count == 1
    dist.group.WORLD = SimpleNamespace(
        options=SimpleNamespace(_timeout=timedelta(seconds=600))
    )
    with fixed(None):
        assert proxy._active_group.get() is not outer
    assert dist.new_group.call_count == 2


def test_generic_world_reads_actual_backend_timeout(stub_module):
    _, dist, proxy, _, _, fixed = setup_context()
    backend = SimpleNamespace(options=SimpleNamespace(_timeout=timedelta(seconds=4)))
    world = SimpleNamespace(_get_backend=Mock(return_value=backend))
    dist.group.WORLD = world
    stub_module("torch", device=lambda name: name)
    with fixed(None):
        pass
    world._get_backend.assert_called_once_with("musa")
    dist.new_group.assert_called_once_with(backend="gloo", timeout=timedelta(seconds=4))


def test_group_creation_error_is_not_hidden_or_cached():
    _, dist, proxy, _, _, fixed = setup_context()
    dist.new_group.side_effect = RuntimeError("group failure")
    with pytest.raises(RuntimeError, match="group failure"), fixed(None):
        raise AssertionError("entered after failure")
    assert proxy._world is None and proxy._group is None
    assert proxy._active_group.get() is patch._UNSET


def test_wrapper_alone_and_invalid_barrier_calls():
    ns, dist, proxy, events, _, fixed = setup_context()
    ns["dist"] = dist
    with fixed(None):
        pass
    assert events == [("barrier", None)] * 2
    dist.new_group.assert_not_called()
    with pytest.raises(TypeError):
        proxy.barrier(unknown=True)
    assert patch.replace_safe_context(lambda: None) is None


@pytest.mark.parametrize(
    "distribution,version,allowed",
    [
        ("ms-swift", "3.12.6", False),
        ("ms-swift", "4.0.0", True),
        ("ms-swift", "4.5.3", True),
        ("ms-swift", "4.6.0", True),
        ("ms-swift", "4.6.1", True),
        ("ms-swift", "4.7.0", False),
        ("ms-swift", "4.0.0rc0", False),
        ("ms-swift", "4.6.0rc1", True),
        ("ms-swift", "4.5.3+musa", True),
        ("torch", "2.8.0", True),
        ("torch", "3.1.0", True),
        ("torch-musa", "2.7.1", True),
    ],
)
def test_registration_gate_and_reversible_bindings(
    engine, stub_module, monkeypatch, distribution, version, allowed
):
    from training_musa_adaptor._engine import compat

    ns, dist, _, _, original, _ = setup_context()
    ns["dist"] = dist
    module = stub_module("swift_context_gate", dist=dist, safe_ddp_context=original)
    versions = {
        "ms-swift": "4.5.3",
        "torch": "2.9.0.post1",
        "torch-musa": "2.9.0.post1",
    }
    versions[distribution] = version
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    engine.register(
        [
            replace(
                p,
                target=p.target.replace(
                    "swift.utils.torch_utils", "swift_context_gate"
                ),
                rebind_prefixes=(),
            )
            for p in patch.PATCHES
        ]
    )
    engine.install()
    records = engine.report()["patches"]
    assert [r["status"] for r in records] == ["applied" if allowed else "skipped"] * 2
    if not allowed:
        assert all("does not match" in r["detail"] for r in records)
    engine.uninstall()
    assert module.dist is dist and module.safe_ddp_context is original
    dist.new_group.assert_not_called()
