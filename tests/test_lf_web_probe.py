"""Probe child settings at the server boundary without starting a listener."""

import json
import os
import runpy
import signal
import subprocess
import sys
from pathlib import Path

import pytest


def _isolate_yaml(main, monkeypatch):
    # The payload is never launched. Exercise the actual option handling and
    # receipt checks even in the minimal CPU environment without PyYAML.
    monkeypatch.setitem(
        main.__globals__,
        "_yaml",
        lambda path, values: path.write_text(json.dumps(values, default=str)),
    )


@pytest.mark.parametrize("case", ["webui", "webchat"])
def test_web_probe_never_inherits_sharing(monkeypatch, tmp_path, case):
    script = Path(__file__).parents[1] / "scripts/llamafactory/interface_smoke.py"
    main = runpy.run_path(str(script))["main"]
    _isolate_yaml(main, monkeypatch)
    monkeypatch.setenv("GRADIO_SHARE", "1")
    monkeypatch.setenv("GRADIO_SERVER_NAME", "0.0.0.0")
    monkeypatch.setenv("PATH", "/vendor/musa/bin:/usr/bin")
    monkeypatch.delenv("DS_ACCELERATOR", raising=False)
    monkeypatch.setenv("USE_V1", "1")
    path = str(tmp_path)
    argv = [
        str(script),
        "--case",
        case,
        "--port",
        "28888",
        "--output",
        str(tmp_path / "out.json"),
    ]
    for flag in ("--env", "--model", "--dataset-dir", "--run-root"):
        argv.extend([flag, path])
    monkeypatch.setattr(sys, "argv", argv)
    seen = []

    def probe(cmd, env, *args):
        assert env["PATH"] == f"{tmp_path}/bin:/vendor/musa/bin:/usr/bin"
        assert "DS_ACCELERATOR" not in env and "USE_V1" not in env
        seen.append(
            (
                cmd[1],
                env["GRADIO_SHARE"],
                env["GRADIO_SERVER_NAME"],
                env["GRADIO_SERVER_PORT"],
            )
        )
        return {"status": 200, "gradio_config": True}

    monkeypatch.setitem(main.__globals__, "_server", probe)
    assert main() == 0
    assert seen == [(case, "0", "127.0.0.1", "28888")]
    assert os.environ["GRADIO_SHARE"] == "1"


@pytest.mark.parametrize("timeout", [False, True])
def test_server_owns_and_stops_its_process_group(monkeypatch, tmp_path, timeout):
    from unittest.mock import Mock

    probe = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/llamafactory/interface_smoke.py")
    )["_server"]
    proc = Mock(pid=12345)
    proc.poll.return_value = None
    proc.wait.side_effect = [
        subprocess.TimeoutExpired("server", 20) if timeout else 0,
        0,
    ]
    start = Mock(return_value=proc)
    monkeypatch.setattr(subprocess, "Popen", start)
    signals = []

    def killpg(pid, sig):
        assert pid == proc.pid
        if not timeout and sig == signal.SIGKILL:
            raise ProcessLookupError
        signals.append(sig)

    monkeypatch.setattr(os, "killpg", killpg)
    monkeypatch.setitem(
        probe.__globals__, "_poll", Mock(side_effect=RuntimeError("probe failed"))
    )
    with pytest.raises(RuntimeError, match="probe failed"):
        probe(["dummy"], {}, tmp_path / "s.log", 0, "/", 10)
    assert start.call_args.kwargs["start_new_session"]
    assert signals == [signal.SIGTERM] + ([signal.SIGKILL] if timeout else [])


def test_interface_error_records_nested_receipt_only_once(monkeypatch, tmp_path):
    script = Path(__file__).parents[1] / "scripts/llamafactory/interface_smoke.py"
    main = runpy.run_path(str(script))["main"]
    dest = tmp_path / "logs/out.json"
    argv = [str(script), "--case", "version", "--output", str(dest)]
    for flag in ("--env", "--model", "--dataset-dir", "--run-root"):
        argv.extend([flag, str(tmp_path)])
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(FileNotFoundError, match="llamafactory-cli"):
        main()
    before = dest.read_bytes()
    assert json.loads(before)["status"] == "FAIL"
    with pytest.raises(SystemExit) as err:
        main()
    assert err.value.code == 2 and dest.read_bytes() == before


def test_server_stops_polling_on_early_exit(monkeypatch, tmp_path):
    from unittest.mock import Mock

    probe = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/llamafactory/interface_smoke.py")
    )["_server"]
    proc = Mock(pid=34567, returncode=19)
    proc.poll.side_effect = [None, 19]
    proc.wait.return_value = 19
    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=proc))
    signals = []
    monkeypatch.setattr(os, "killpg", lambda pid, sig: signals.append((pid, sig)))
    get = Mock(
        side_effect=[(0, "not ready"), AssertionError("polled again after exit")]
    )
    monkeypatch.setitem(probe.__globals__, "_get", get)
    monkeypatch.setitem(probe.__globals__, "time", Mock(monotonic=Mock(return_value=0)))
    with pytest.raises(RuntimeError, match="server exited: 19"):
        probe(["dummy"], {}, tmp_path / "s.log", 0, "/", 120)
    get.assert_called_once()
    assert signals == [(proc.pid, signal.SIGTERM), (proc.pid, signal.SIGKILL)]
    proc.wait.assert_called()


@pytest.mark.parametrize(
    "case", ["pt", "kto", "example", "vl_sft", "v1_train", "v1_rm"]
)
def test_training_probe_does_not_accept_successful_fake_log(
    tmp_path, monkeypatch, case
):
    script = Path(__file__).parents[1] / "scripts/llamafactory/interface_smoke.py"
    main = runpy.run_path(str(script))["main"]
    _isolate_yaml(main, monkeypatch)
    args = [
        str(script),
        "--case",
        case,
        "--output",
        str(tmp_path / "result.json"),
        "--v1-dataset",
        str(script),
    ]
    for key in ("--run-root", "--env", "--dataset-dir", "--model", "--qwen3-vl-model"):
        args.extend([key, str(tmp_path)])
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setenv("MUSA_VISIBLE_DEVICES", "0")
    monkeypatch.setitem(
        main.__globals__, "_run", lambda *a: (0, "CPU; step: 0; loss: nan")
    )
    assert main() == 2
    rec = json.loads((tmp_path / "result.json").read_bytes())
    assert (
        rec["cli_ok"] and rec["status"] == "FAIL" and not rec["musa_training_verified"]
    )


@pytest.mark.parametrize("sub", ["train", "rm"])
def test_incomplete_training_artifacts_fail_closed(tmp_path, sub):
    check = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/llamafactory/interface_smoke.py")
    )["_verified_steps"]
    (tmp_path / "worker.json").write_text('[{"device":"musa:0","step":1,"loss":0.1}]')
    assert not check(tmp_path, sub, 1)
    (tmp_path / "model").mkdir()
    state = (
        tmp_path
        / "model"
        / ("trainer_state.json" if sub == "train" else "trainer_log.jsonl")
    )
    for invalid in ["broken", "{}", "null"]:
        state.write_text(invalid)
        assert not check(tmp_path, sub, 1)
    state.write_text(
        '{"global_step":1,"log_history":[{"train_loss":0.1}]}'
        if sub == "train"
        else '{"step":1,"loss":0.1}'
    )
    assert check(tmp_path, sub, 1)
    (tmp_path / "worker.json").write_text(
        '[{"device":"musa-fake","step":1,"loss":0.1}]'
    )
    assert not check(tmp_path, sub, 1)


@pytest.mark.parametrize(
    "exception", [subprocess.TimeoutExpired("trainer", 1), KeyboardInterrupt()]
)
def test_training_launcher_reaps_its_own_session(tmp_path, monkeypatch, exception):
    from unittest.mock import Mock

    run = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/llamafactory/interface_smoke.py")
    )["_run"]
    proc = Mock(pid=4567)
    proc.wait.side_effect = [exception, 0, 0]
    start = Mock(return_value=proc)
    monkeypatch.setattr(subprocess, "Popen", start)
    kill = Mock(side_effect=[None, ProcessLookupError()])
    monkeypatch.setattr(os, "killpg", kill)
    with pytest.raises(type(exception)) as err:
        run(["trainer"], {}, tmp_path / "train.log", 1)
    assert err.value is exception and start.call_args.kwargs["start_new_session"]
    assert [c.args for c in kill.call_args_list] == [
        (proc.pid, signal.SIGTERM),
        (proc.pid, signal.SIGKILL),
    ]
    assert proc.wait.call_count == 3


@pytest.mark.parametrize("devices", ["", "   ", "0,1"])
def test_training_needs_one_visible_device(tmp_path, monkeypatch, devices):
    script = Path(__file__).parents[1] / "scripts/llamafactory/interface_smoke.py"
    main = runpy.run_path(str(script))["main"]
    _isolate_yaml(main, monkeypatch)
    args = [str(script), "--case", "pt", "--output", str(tmp_path / "result.json")]
    for key in ("--run-root", "--env", "--dataset-dir", "--model"):
        args.extend([key, str(tmp_path)])
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setenv("MUSA_VISIBLE_DEVICES", devices)
    monkeypatch.setitem(
        main.__globals__, "_run", lambda *a: pytest.fail("invalid devices launched")
    )
    with pytest.raises(ValueError, match="single device"):
        main()
    assert json.loads((tmp_path / "result.json").read_bytes())["status"] == "FAIL"


@pytest.mark.parametrize("sub", ["sft", "rm"])
@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), -float("inf"), None, True, "1.0", 0.0, 1.5]
)
def test_v1_checks_every_reported_gradient_norm(sub, value, tmp_path):
    check = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/llamafactory/interface_smoke.py")
    )["_verified_steps"]
    rows = [dict(step=step, loss=0.25, device="musa:0") for step in (1, 2, 3)]
    (tmp_path / "worker.json").write_text(json.dumps(rows))
    (tmp_path / "model").mkdir()
    log = tmp_path / "model/trainer_log.jsonl"
    rows[1]["grad_norm"] = value
    log.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert check(tmp_path, sub, 3) is (type(value) is float and value in (0.0, 1.5))


@pytest.mark.parametrize("rc", [0, 9])
def test_elastic_exited_launcher_cannot_abandon_workers(monkeypatch, tmp_path, rc):
    from unittest.mock import Mock

    run = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/llamafactory/interface_smoke.py")
    )["run_logged"]
    proc = Mock(pid=123, returncode=rc)
    proc.wait.return_value = rc
    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=proc))
    remember = Mock()
    finish = Mock(return_value=[456])
    monkeypatch.setitem(run.__globals__, "_remember_workers", remember)
    monkeypatch.setitem(run.__globals__, "_finish_workers", finish)
    with (tmp_path / "events").open("w") as log:
        with pytest.raises(RuntimeError, match="456"):
            run(["python", "-m", "torch.distributed.run"], {}, log, 10)
    remember.assert_called()
    finish.assert_called_once()


def test_elastic_cleanup_never_masks_original_timeout(monkeypatch, tmp_path):
    from unittest.mock import Mock

    run = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/llamafactory/interface_smoke.py")
    )["run_logged"]
    proc = Mock(pid=123)
    error = KeyboardInterrupt()
    proc.wait.side_effect = error
    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=proc))
    monkeypatch.setitem(run.__globals__, "_remember_workers", Mock())
    monkeypatch.setitem(
        run.__globals__, "_stop_session", Mock(side_effect=ProcessLookupError("gone"))
    )
    monkeypatch.setitem(run.__globals__, "_finish_workers", Mock(return_value=[456]))
    with (tmp_path / "events").open("w") as log:
        with pytest.raises(KeyboardInterrupt) as caught:
            run(["python", "-m", "torch.distributed.run"], {}, log, 10)
    assert caught.value is error and "456" in (tmp_path / "events").read_text()


def test_pid_reuse_never_signals_a_replacement(monkeypatch):
    from unittest.mock import Mock

    ns = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/llamafactory/interface_smoke.py")
    )
    kill = Mock()
    monkeypatch.setattr(os, "kill", kill)
    monkeypatch.setitem(
        ns["_finish_workers"].__globals__,
        "_worker_identity",
        lambda pid: (pid, pid, 222),
    )
    assert not ns["_finish_workers"]({123: ((123, 123, 111), None)})
    kill.assert_not_called()


@pytest.mark.parametrize("pending", [[], [456]])
def test_cp_timeout_chains_unconfirmed_worker_cleanup(monkeypatch, tmp_path, pending):
    from unittest.mock import Mock

    run = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/llamafactory/interface_smoke.py")
    )["run_logged"]
    proc = Mock(pid=123)
    err = subprocess.TimeoutExpired("torchrun", 0.5)
    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=proc))
    monkeypatch.setitem(run.__globals__, "_remember_workers", Mock())
    stop = Mock()
    monkeypatch.setitem(run.__globals__, "_stop_session", stop)
    monkeypatch.setitem(run.__globals__, "_finish_workers", Mock(return_value=pending))
    proc.wait.side_effect = err
    monkeypatch.setitem(
        run.__globals__, "time", Mock(monotonic=Mock(side_effect=[0, 0.1, 0.6]))
    )
    with (tmp_path / "log").open("w") as stream:
        with pytest.raises(
            RuntimeError if pending else subprocess.TimeoutExpired
        ) as exc:
            run(
                ["python", "-m", "torch.distributed.run"],
                {},
                stream,
                0.5,
                strict_grace=4,
            )
    stop.assert_called_once_with(proc, grace=4)
    if pending:
        assert "456" in str(exc.value) and isinstance(
            exc.value.__cause__, subprocess.TimeoutExpired
        )
    else:
        assert exc.value.timeout == 0.5


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "invisible",
        "missing",
        "duplicate_pid",
        "wrong_start",
        "stale",
        "pending",
        "helper",
        "wrong_parent",
    ],
)
def test_strict_cp_identity_not_just_worker_count(tmp_path, monkeypatch, fault):
    from unittest.mock import Mock

    run = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/llamafactory/interface_smoke.py")
    )["run_logged"]
    proc = Mock(pid=100)
    proc.wait.side_effect = subprocess.TimeoutExpired("launcher", 0.5)
    ids = {101: ((101, 101, 700), None), 102: ((102, 102, 800), None)}
    if fault == "invisible":
        ids.clear()
    if fault == "helper":
        ids.pop(102)
        ids[199] = ((199, 199, 999), None)
    for rank in range(2):
        row = dict(
            run="run",
            world=2,
            rank=rank,
            local_rank=rank,
            pid=101 + rank,
            start=700 + 100 * rank,
            parent=100,
        )
        if rank:
            if fault == "missing":
                continue
            row.update(
                {
                    "duplicate_pid": dict(pid=101, start=700),
                    "wrong_start": dict(start=801),
                    "stale": dict(run="old"),
                    "wrong_parent": dict(parent=9),
                }.get(fault, {})
            )
        (tmp_path / f"rank{rank}.json").write_text(json.dumps(row))
    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=proc))
    monkeypatch.setitem(
        run.__globals__, "_remember_workers", lambda parent, track: track.update(ids)
    )
    monkeypatch.setitem(run.__globals__, "_stop_session", Mock())
    finish = Mock(return_value=[102] if fault == "pending" else [])
    monkeypatch.setitem(run.__globals__, "_finish_workers", finish)
    monkeypatch.setitem(
        run.__globals__, "time", Mock(monotonic=Mock(side_effect=[0, 0.1, 0.6]))
    )
    with (tmp_path / "log").open("w") as stream:
        with pytest.raises(RuntimeError if fault else subprocess.TimeoutExpired) as exc:
            run(
                ["python", "-m", "torch.distributed.run"],
                {},
                stream,
                0.5,
                strict_grace=1,
                rank_receipts=(tmp_path, "run", 2),
            )
    finish.assert_called_once_with(ids)
    if fault:
        assert isinstance(
            exc.value.__cause__, subprocess.TimeoutExpired
        ) and "unverified" in str(exc.value)


@pytest.mark.parametrize(
    "exited,with_fd", [(False, True), (True, True), (False, False)]
)
def test_registered_worker_loss_of_proc_visibility_is_not_exit(
    monkeypatch, exited, with_fd
):
    import select
    from unittest.mock import Mock

    fn = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/llamafactory/interface_smoke.py")
    )["_finish_workers"]
    poll = Mock()
    poll.poll.return_value = [(7, select.POLLIN)] if exited else []
    monkeypatch.setattr(select, "poll", lambda: poll)
    monkeypatch.setitem(fn.__globals__, "_worker_identity", lambda pid: None)
    monkeypatch.setitem(
        fn.__globals__, "time", Mock(monotonic=Mock(side_effect=range(20)))
    )
    send = Mock()
    close = Mock()
    monkeypatch.setattr(signal, "pidfd_send_signal", send, raising=False)
    monkeypatch.setattr(os, "close", close)
    pending = fn({123: ((123, 123, 111), 7 if with_fd else None)})
    assert pending == ([] if exited else [123])
    send.assert_not_called()
    if with_fd:
        close.assert_called_once_with(7)
    else:
        close.assert_not_called()
