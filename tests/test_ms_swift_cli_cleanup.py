"""Trainer CLI owns only the world it creates, after successful completion."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from training_musa_adaptor._engine import compat
from training_musa_adaptor.patches.ms_swift import cli_cleanup as patch

VERSIONS = {"ms-swift": "4.5.3", "torch": "2.9.0.post1", "torch-musa": "2.9.0.post1"}
ENTRIES = [
    ("sft", "sft", "sft_main"),
    ("pt", "pretrain", "pretrain_main"),
    ("rlhf", "rlhf", "rlhf_main"),
]


@pytest.fixture
def runtime(monkeypatch, stub_module):
    monkeypatch.setattr(compat, "distribution_version", VERSIONS.get)
    state = SimpleNamespace(
        initialized=False, create_world=True, error=None, result=object(), events=[]
    )

    def run(args):
        state.events.append(("run", args))
        if state.create_world:
            state.initialized = True
        if state.error:
            raise state.error
        return state.result

    def destroy():
        state.events.append("destroy")
        state.initialized = False

    dist = SimpleNamespace(
        is_available=Mock(return_value=True),
        is_initialized=Mock(side_effect=lambda: state.initialized),
        get_backend=Mock(return_value="mccl"),
        destroy_process_group=Mock(side_effect=destroy),
    )
    musa = SimpleNamespace(
        is_available=Mock(return_value=True),
        synchronize=Mock(side_effect=lambda: state.events.append("sync")),
    )
    stub_module("torch", distributed=dist, musa=musa)

    def entry(cli="sft", module="sft", name="sft_main"):
        file = f"/audited/swift/pipelines/train/{module}.py"
        namespace = {
            "__name__": f"swift.pipelines.train.{module}",
            "__file__": file,
            "run": run,
        }
        exec(
            compile(f"def {name}(args=None):\n    return run(args)\n", file, "exec"),
            namespace,
        )
        original = namespace[name]
        return original, patch.replace_cli_main(original)

    def invoke(fixed, cli="sft", *, filename=None, main=True, nested=False):
        file = filename or f"/audited/swift/cli/{cli}.py"
        owner = stub_module(
            "__main__" if main else "embedded",
            __file__=file,
            entry=fixed,
            argument=state.result,
        )
        code = "result = entry(argument)"
        if nested:
            code = "def callback():\n    return entry(argument)\nresult = callback()"
        exec(compile(code, file, "exec"), vars(owner))
        return owner.result

    return state, dist, musa, entry, invoke


@pytest.mark.parametrize("cli,module,name", ENTRIES)
def test_success_keeps_result_and_releases_once(runtime, cli, module, name):
    state, dist, musa, entry, invoke = runtime
    original, fixed = entry(cli, module, name)
    assert fixed.__wrapped__ is original
    assert invoke(fixed, cli) is state.result
    assert state.events == [("run", state.result), "sync", "destroy"]
    dist.destroy_process_group.assert_called_once_with()
    musa.synchronize.assert_called_once_with()
    assert not state.initialized
    with pytest.raises(TypeError):
        fixed(unexpected=True)
    assert len(state.events) == 3


@pytest.mark.parametrize(
    "case",
    [
        "api",
        "wrong_file",
        "embedded",
        "nested",
        "borrowed",
        "no_world",
        "no_dist",
        "nccl",
        "gloo",
        "custom_mccl",
        "no_musa",
    ],
)
def test_non_owned_or_non_cli_calls_do_not_cleanup(runtime, case):
    state, dist, musa, entry, invoke = runtime
    _, fixed = entry()
    if case == "borrowed":
        state.initialized = True
    elif case == "no_world":
        state.create_world = False
    elif case == "no_dist":
        dist.is_available.return_value = False
    elif case in ("nccl", "gloo", "custom_mccl"):
        dist.get_backend.return_value = case
    elif case == "no_musa":
        musa.is_available.return_value = False
    if case == "api":
        result = fixed(state.result)
    else:
        result = invoke(
            fixed,
            filename="/user/train.py" if case == "wrong_file" else None,
            main=case != "embedded",
            nested=case == "nested",
        )
    assert result is state.result
    assert state.events == [("run", state.result)]
    dist.destroy_process_group.assert_not_called()
    musa.synchronize.assert_not_called()
    if case in ("api", "wrong_file", "embedded", "nested"):
        dist.is_initialized.assert_not_called()


@pytest.mark.parametrize("phase", ["training", "synchronize", "destroy"])
def test_errors_propagate_without_retry_or_finally_cleanup(runtime, phase):
    state, dist, musa, entry, invoke = runtime
    _, fixed = entry()
    error = RuntimeError(phase)
    if phase == "training":
        state.error = error
    elif phase == "synchronize":
        musa.synchronize.side_effect = error
    else:
        dist.destroy_process_group.side_effect = error
    with pytest.raises(RuntimeError) as caught:
        invoke(fixed)
    assert caught.value is error
    assert state.initialized
    assert musa.synchronize.call_count == (phase != "training")
    assert dist.destroy_process_group.call_count == (phase == "destroy")


@pytest.mark.parametrize("missing", list(VERSIONS))
def test_missing_metadata_declines(runtime, monkeypatch, missing):
    monkeypatch.setattr(
        compat,
        "distribution_version",
        {k: v for k, v in VERSIONS.items() if k != missing}.get,
    )
    assert runtime[3]()[1] is None


def test_foreign_function_declines(runtime):
    assert patch.replace_cli_main(lambda args=None: None) is None
    original, _ = runtime[3]()
    original.__globals__["__file__"] = "/other/file.py"
    assert patch.replace_cli_main(original) is None


@pytest.mark.parametrize(
    "distribution,version,allowed",
    [
        ("ms-swift", "3.12.6", False),
        ("ms-swift", "4.0.0", True),
        ("ms-swift", "4.5.3", True),
        ("ms-swift", "4.6.0", True),
        ("ms-swift", "4.6.1", False),
        ("ms-swift", "4.0.0rc0", False),
        ("ms-swift", "4.6.0rc1", True),
        ("ms-swift", "4.5.3+musa", True),
        ("torch", "2.8.0", True),
        ("torch", "3.1.0", True),
        ("torch-musa", "2.7.1", True),
    ],
)
def test_gates_and_undo(
    runtime, engine, stub_module, monkeypatch, distribution, version, allowed
):
    monkeypatch.setattr(
        compat, "distribution_version", {**VERSIONS, distribution: version}.get
    )
    targets = []
    records = []
    for spec, (cli, module, name) in zip(patch.PATCHES, ENTRIES, strict=True):
        original, _ = runtime[3](cli, module, name)
        target = stub_module(f"cleanup_gate_{cli}", entry=original)
        targets.append((target, original))
        records.append(
            replace(spec, target=f"cleanup_gate_{cli}:entry", rebind_prefixes=())
        )
    engine.register(records)
    engine.install()
    assert [r["status"] for r in engine.report()["patches"]] == [
        "applied" if allowed else "skipped"
    ] * 3
    if not allowed:
        assert all("does not match" in r["detail"] for r in engine.report()["patches"])
        assert all(target.entry is original for target, original in targets)
    engine.uninstall()
    assert all(target.entry is original for target, original in targets)
    runtime[1].destroy_process_group.assert_not_called()


@pytest.mark.musa
@pytest.mark.parametrize(
    "route,mode",
    [("sft", "owned"), ("pt", "borrowed"), ("rlhf", "error"), ("sft", "rank_error")],
)
def test_two_rank_cli_lifecycle(tmp_path, route, mode):
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env

    for gate in patch.PATCHES[0].version_gates:
        blocked, detail = compat.check_version_gate(gate)
        if blocked:
            pytest.skip(detail)
    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    import torch
    import torch_musa  # noqa: F401

    if torch.musa.device_count() < 2:
        pytest.skip("two visible MUSA devices required")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=2",
            str(Path(__file__).with_name("swift_cli_cleanup_worker.py")),
            route,
            mode,
            str(tmp_path),
        ],
        env=integration_env({"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}),
        capture_output=True,
        text=True,
        timeout=120,
    )
    (tmp_path / "worker.log").write_text(result.stdout + result.stderr)
    if mode == "rank_error":
        assert result.returncode != 0
        assert (
            "TrainingFailure: expected pipeline failure"
            in result.stdout + result.stderr
        )
        return
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count(f"CLI_CLEANUP_OK {route} {mode}") == 2
    assert {p.name for p in tmp_path.glob("*.pt")} == {"rank-0.pt", "rank-1.pt"}
