import runpy
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("failure", [None, "in_restore", "mismatched_state"])
def test_checked_restore_refreezes_and_propagates_failures(monkeypatch, failure):
    plugin = (
        Path(__file__).resolve().parents[1]
        / "scripts/ut_sweep/tma_core_torch_settings.py"
    )
    make_restore = runpy.run_path(str(plugin))["_checked_restore"]
    monkeypatch.delenv("TORCHELASTIC_ERROR_FILE", raising=False)
    frozen = True
    state = {"deterministic": False}

    @contextmanager
    def bracket():
        nonlocal frozen
        old = frozen
        frozen = False
        try:
            yield
        finally:
            frozen = old

    def original(wanted):
        assert not frozen
        if failure == "in_restore":
            raise ValueError("restore failed")
        if failure != "mismatched_state":
            state.update(wanted)

    backends = SimpleNamespace(
        flags_frozen=lambda: frozen, __allow_nonbracketed_mutation=bracket
    )
    module = SimpleNamespace(
        _restore_torch_settings=original, _snapshot_torch_settings=lambda: state.copy()
    )
    restore = make_restore(module, backends)
    target = {"deterministic": True}
    if failure:
        error = ValueError if failure == "in_restore" else AssertionError
        with pytest.raises(error):
            restore(target)
    else:
        restore(target)
        assert state == target
    assert frozen


@pytest.mark.parametrize(
    "engine,version,path,ambient,overrides,want",
    [
        ("new", "0.20.1", "training/test_param_norm.py", None, [], "1"),
        ("new", "0.20.1", "transformer/moe/test_aux_loss.py", None, [], "1"),
        ("new", "0.20.1", "training/test_param_norm.py", "0", [], "0"),
        (
            "new",
            "0.20.1",
            "training/test_param_norm.py",
            "1",
            ["TORCH_GLOO_LAZY_INIT=0"],
            "0",
        ),
        ("none", "0.20.1", "training/test_param_norm.py", None, [], None),
        ("new", "0.19.1", "training/test_param_norm.py", None, [], None),
        ("new", "0.20.1", "training/test_data.py", None, [], None),
    ],
)
def test_sweep_gloo_connection_mode(
    monkeypatch, tmp_path, engine, version, path, ambient, overrides, want
):
    import sys

    monkeypatch.setattr(sys, "path", list(sys.path))
    runner = Path(__file__).resolve().parents[1] / "scripts/ut_sweep/sweep_megatron.py"
    make = runpy.run_path(str(runner))["build_env"]
    monkeypatch.setitem(make.__globals__, "mcore_version", lambda ml: version)
    if ambient is None:
        monkeypatch.delenv("TORCH_GLOO_LAZY_INIT", raising=False)
    else:
        monkeypatch.setenv("TORCH_GLOO_LAZY_INIT", ambient)
    args = SimpleNamespace(
        ml=tmp_path,
        meta=str(tmp_path),
        engine=engine,
        env=overrides,
        extra_pythonpath=[],
    )
    assert make(args, "tests/unit_tests/" + path).get("TORCH_GLOO_LAZY_INIT") == want


@pytest.mark.parametrize(
    "engine,upstream,version,path,expected",
    [
        (
            "new",
            False,
            "0.20.1",
            "dist_checkpointing/models/test_hash_router.py",
            ["-p", "tma_core_distributed_setup"],
        ),
        ("new", True, "0.20.1", "dist_checkpointing/models/test_hash_router.py", []),
        ("none", False, "0.20.1", "dist_checkpointing/models/test_hash_router.py", []),
        ("new", False, "0.19.1", "dist_checkpointing/models/test_hash_router.py", []),
        (
            "new",
            False,
            "0.20.1",
            "distributed/mfsdp_v2/test_parameter.py",
            ["-p", "tma_core_mfsdp_allocator"],
        ),
        ("new", True, "0.20.1", "distributed/mfsdp_v2/test_parameter.py", []),
        (
            "new",
            False,
            "0.20.1",
            "data/test_bin_reader.py",
            ["-p", "tma_core_msc_fixture"],
        ),
        ("new", True, "0.20.1", "data/test_bin_reader.py", []),
        (
            "new",
            False,
            "0.20.1",
            "distributed/mfsdp_v2/test_checkpoint.py",
            ["-p", "tma_core_mfsdp_allocator"],
        ),
        ("new", False, "0.19.1", "distributed/mfsdp_v2/test_checkpoint.py", []),
        (
            "new",
            False,
            "0.20.1",
            "distributed/mfsdp_v2/test_mcore_adapter.py",
            ["-p", "tma_core_mfsdp_allocator"],
        ),
        ("new", False, "0.20.1", "distributed/mfsdp_v2/test_symmetric_memory.py", []),
        ("new", False, "0.20.1", "dist_checkpointing/test_mapping.py", []),
        (
            "new",
            False,
            "0.20.1",
            "resharding/test_copy_services.py",
            ["-p", "tma_core_torch_settings"],
        ),
        ("new", True, "0.20.1", "resharding/test_copy_services.py", []),
        ("new", False, "0.19.1", "resharding/test_copy_services.py", []),
        (
            "new",
            False,
            "0.20.1",
            "determinism/kernels/test_runtime_cp_attention.py",
            ["-p", "tma_core_torch_settings"],
        ),
    ],
)
def test_isolated_core_fixture_selection(
    engine, upstream, version, path, expected, monkeypatch, tmp_path
):
    import sys

    monkeypatch.setattr(sys, "path", list(sys.path))
    runner = Path(__file__).resolve().parents[1] / "scripts/ut_sweep/sweep_megatron.py"
    plugins = runpy.run_path(str(runner))["fixture_plugins"]
    monkeypatch.setitem(plugins.__globals__, "mcore_version", lambda _: version)
    args = SimpleNamespace(ml=tmp_path, engine=engine, upstream_fixtures=upstream)
    assert plugins(args, "tests/unit_tests/" + path) == expected


@pytest.mark.parametrize(
    "symmetric,ordinary", [(False, True), (True, False), (None, False)]
)
def test_graph_allocator_is_selected_per_case(monkeypatch, symmetric, ordinary):
    script = (
        Path(__file__).resolve().parents[1]
        / "scripts/ut_sweep/tma_core_mfsdp_allocator.py"
    )
    monkeypatch.syspath_prepend(str(script.parent))
    mod = runpy.run_path(str(script))
    name = mod["GRAPH_FILE"]
    item = SimpleNamespace(
        nodeid=name + "::test_captures_full_iteration",
        path=Path("/repo") / name,
        originalname="test_captures_full_iteration",
        callspec=SimpleNamespace(params={"use_symmetric_memory": symmetric}),
    )
    assert (mod["_ordinary_file_digest"](item) is not None) is ordinary
    item.originalname = "another_case"
    assert mod["_ordinary_file_digest"](item) is None


@pytest.mark.parametrize(
    "file,name,params,ordinary",
    [
        ("DBUFFER_FILE", "test_sharded_allgather_round_trip", {}, True),
        (
            "DBUFFER_FILE",
            "test_symmetric_memory_partial_reduce_scatter_to_row_atomic_average",
            {},
            False,
        ),
        (
            "DBUFFER_FILE",
            "test_multi_axis_allgather_on_3d_mesh",
            {"symmetric_memory": False},
            True,
        ),
        (
            "DBUFFER_FILE",
            "test_multi_axis_allgather_on_3d_mesh",
            {"symmetric_memory": True},
            False,
        ),
        ("DBUFFER_FILE", "test_multi_axis_allgather_on_3d_mesh", {}, False),
        (
            "OVERLAP_FILE",
            "test_prefetch_size_zero_disables_allgather_overlap",
            {},
            True,
        ),
        (
            "OVERLAP_FILE",
            "test_overlaps_communication_and_compute",
            {"use_symmetric_memory": False},
            True,
        ),
        (
            "OVERLAP_FILE",
            "test_overlaps_communication_and_compute",
            {"use_symmetric_memory": True},
            False,
        ),
        ("MCORE_FILE", "test_finish_grad_sync_waits_for_delayed_wgrad", {}, True),
        ("MCORE_FILE", "test_nccl_ub_enables_symmetric_memory", {}, False),
    ],
)
def test_mixed_fsdp_allocators_follow_the_original_case(
    monkeypatch, file, name, params, ordinary
):
    script = (
        Path(__file__).resolve().parents[1]
        / "scripts/ut_sweep/tma_core_mfsdp_allocator.py"
    )
    monkeypatch.syspath_prepend(str(script.parent))
    mod = runpy.run_path(str(script))
    path = mod[file]
    item = SimpleNamespace(
        path=Path("/repo") / path,
        nodeid=path + "::" + name,
        originalname=name,
        callspec=SimpleNamespace(params=params),
    )
    assert (mod["_ordinary_file_digest"](item) is not None) is ordinary


@pytest.mark.parametrize("replaced", [False, True])
def test_graph_fixture_restored_after_setup(monkeypatch, replaced):
    script = (
        Path(__file__).resolve().parents[1]
        / "scripts/ut_sweep/tma_core_mfsdp_allocator.py"
    )
    monkeypatch.syspath_prepend(str(script.parent))
    hook = runpy.run_path(str(script))["pytest_runtest_setup"]
    original, adapted, other = object(), object(), object()
    fixture = SimpleNamespace(func=original)
    monkeypatch.setitem(hook.__globals__, "_fixture_for_item", lambda _: fixture)
    monkeypatch.setitem(hook.__globals__, "_ordinary_fixture", lambda _: adapted)
    iterator = hook(object())
    next(iterator)
    assert fixture.func is adapted
    if replaced:
        fixture.func = other
    iterator.close()
    assert fixture.func is (other if replaced else original)


def _device_binding():
    plugin = (
        Path(__file__).resolve().parents[1] / "scripts/ut_sweep/tma_sweep_reports.py"
    )
    return runpy.run_path(str(plugin))["_bind_local_device"]


@pytest.mark.parametrize("rank", range(8))
def test_core_sweep_binds_each_worker_before_collection(rank):
    from unittest.mock import Mock

    musa = Mock()
    musa.device_count.return_value = 8
    musa.current_device.return_value = rank
    env = {
        "LOCAL_RANK": str(rank),
        "LOCAL_WORLD_SIZE": "8",
        "MUSA_VISIBLE_DEVICES": "7,6,5,4,3,2,1,0",
    }
    data = _device_binding()(musa, env)
    musa.set_device.assert_called_once_with(rank)
    assert data == {
        "local_rank": rank,
        "visible_devices": 8,
        "device": rank,
        "visibility_mask": env["MUSA_VISIBLE_DEVICES"],
    }


def test_core_sweep_respects_cpu_masks_and_rejects_duplicate_placement():
    from unittest.mock import Mock

    fn = _device_binding()
    musa = Mock()
    assert fn(None, {}) is None and fn(musa, {}) is None
    env = {"LOCAL_RANK": "3", "LOCAL_WORLD_SIZE": "8"}
    musa.device_count.return_value = 0
    assert fn(musa, env)["device"] is None
    musa.device_count.return_value = 4
    with pytest.raises(RuntimeError, match="one visible MUSA device"):
        fn(musa, env)
    musa.set_device.assert_not_called()
    musa.device_count.return_value = 8
    musa.current_device.return_value = 0
    with pytest.raises(RuntimeError, match="worker 3 selected MUSA device 0"):
        fn(musa, env)


@pytest.mark.parametrize(
    "version,engine,override,want",
    [
        ("0.20.1", "new", None, "1"),
        ("0.20.1", "none", None, "1"),
        ("0.19.1", "new", None, None),
        ("0.20.1", "new", "0", "0"),
    ],
)
def test_rank_binding_scope(monkeypatch, tmp_path, version, engine, override, want):
    runner = Path(__file__).resolve().parents[1] / "scripts/ut_sweep/sweep_megatron.py"
    fn = runpy.run_path(str(runner))["build_env"]
    monkeypatch.setitem(fn.__globals__, "mcore_version", lambda _: version)
    monkeypatch.delenv("TMA_SWEEP_BIND_LOCAL_RANK", raising=False)
    env = [] if override is None else ["TMA_SWEEP_BIND_LOCAL_RANK=" + override]
    args = SimpleNamespace(
        ml=tmp_path, meta=str(tmp_path), engine=engine, env=env, extra_pythonpath=[]
    )
    assert (
        fn(args, "tests/unit_tests/fusions/test_fused_mhc_kernels.py").get(
            "TMA_SWEEP_BIND_LOCAL_RANK"
        )
        == want
    )
