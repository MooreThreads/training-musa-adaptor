#!/usr/bin/env python3
"""Execute one LF public-interface smoke and write a compact receipt.

This is deliberately outside product runtime. It starts only local processes, uses a
fresh output directory, never edits LF or installed packages, and fails closed. Use
one invocation per interface; the JSON receipt distinguishes PASS/FAIL/BLOCKED.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import select
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from contextlib import suppress
from pathlib import Path
from typing import Any

CASES = {
    "version",
    "env",
    "pt",
    "kto",
    "chat",
    "api",
    "webchat",
    "webui",
    "export",
    "v1_train",
    "v1_rm",
    "v1_chat",
    "v1_merge",
    "vl_sft",
    "example",
}


def _yaml(path: Path, values: dict[str, Any]) -> None:
    import yaml

    path.write_text(yaml.safe_dump(values, sort_keys=False), encoding="utf-8")


def _base(args: argparse.Namespace, output: Path) -> dict[str, Any]:
    return {
        "model_name_or_path": str(args.model),
        "dataset_dir": str(args.dataset_dir),
        "template": args.template,
        "dataset": args.dataset,
        "stage": "sft",
        "do_train": True,
        "finetuning_type": "lora",
        "lora_rank": 8,
        "lora_target": "all",
        "cutoff_len": args.cutoff_len,
        "max_samples": args.max_samples,
        "max_steps": args.steps,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 1,
        "gradient_checkpointing": False,
        "disable_gradient_checkpointing": True,
        "bf16": args.bf16,
        "fp16": False,
        "learning_rate": 1e-5,
        "logging_steps": 1,
        "report_to": "none",
        "save_strategy": "no",
        "output_dir": str(output),
        "overwrite_cache": True,
        "overwrite_output_dir": True,
    }


def _stop_session(proc: subprocess.Popen, grace: float = 20) -> None:
    # Worker processes can outlive the launcher. Only signal our own session.
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    with suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=grace)
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait(timeout=10)


def _worker_identity(pid, parent=None):
    # comm can contain spaces and parentheses. Fields 3,4,5,6,22 of proc(5).
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    if fields[0] in ("Z", "X") or (parent is not None and int(fields[1]) != parent):
        return None
    return int(fields[2]), int(fields[3]), int(fields[19])


def _remember_workers(parent, workers):
    # Inspect only children of our launcher (possibly LF -> torchrun -> ranks).
    # Elastic's subprocess workers each start a new session. Register them
    # while the parent is alive; a post-mortem lookup would lose ancestry.
    try:
        tasks = list(Path(f"/proc/{parent}/task").iterdir())
    except (FileNotFoundError, ProcessLookupError):
        return
    for task in tasks:
        try:
            children = (task / "children").read_text().split()
        except (FileNotFoundError, ProcessLookupError):
            continue
        for pid in map(int, children):
            if pid in workers:
                continue
            identity = _worker_identity(pid, parent)
            if identity is None:
                continue
            if identity[:2] != (pid, pid):
                _remember_workers(pid, workers)
                continue
            fd = None
            if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
                try:
                    fd = os.pidfd_open(pid)
                except ProcessLookupError:
                    continue
            try:
                if _worker_identity(pid, parent) == identity:
                    workers[pid] = (identity, fd)
            finally:
                if fd is not None and pid not in workers:
                    os.close(fd)


def _finish_workers(workers):
    """Bounded fallback only for previously identified Elastic workers."""
    pending = set(workers)
    try:
        poll = select.poll()
        by_fd = {fd: pid for pid, (_, fd) in workers.items() if fd is not None}
        for fd in by_fd:
            poll.register(fd, select.POLLIN)

        def observe(timeout):
            # /proc can disappear even though the original task is still alive.
            # A readable pidfd, not the absence of a stat entry, proves exit.
            for fd, events in poll.poll(timeout):
                if events & select.POLLIN:
                    pending.discard(by_fd[fd])
                # Error-only events are not exit evidence; don't spin on them.
                poll.unregister(fd)

        for sig in (signal.SIGTERM, signal.SIGKILL):
            observe(0)
            for pid in tuple(pending):
                identity, fd = workers[pid]
                try:
                    current = _worker_identity(pid)
                    if fd is None:
                        # A different start time proves reuse. Never send a
                        # signal to a numeric PID, even after an identity check.
                        if current is not None and current[2] != identity[2]:
                            pending.remove(pid)
                    elif current == identity:
                        signal.pidfd_send_signal(fd, sig)
                except (ProcessLookupError, PermissionError):
                    continue  # Require exit evidence even if the signal failed.
            if not any(pid in pending for pid in by_fd.values()):
                break
            deadline = time.monotonic() + 2
            while pending and time.monotonic() < deadline:
                observe(100)
        return sorted(pending)
    finally:
        for _, fd in workers.values():
            if fd is not None:
                os.close(fd)


def _unverified_ranks(receipts, parent, workers, pending):
    """A registration can corroborate discovery, never authorize a signal."""
    directory, run, world = receipts
    expected = set(range(world))
    matched = {}
    files = set(directory.glob("*.json"))
    for rank in sorted(expected):
        path = directory / f"rank{rank}.json"
        if path not in files:
            continue
        row = json.loads(path.read_bytes())
        if not isinstance(row, dict) or row.get("run") != run:
            continue
        if any(
            type(row.get(k)) is not int
            for k in ("world", "rank", "local_rank", "pid", "start", "parent")
        ):
            continue
        pid = row["pid"]
        if (
            row["world"] == world
            and row["rank"] == row["local_rank"] == rank
            and row["parent"] == parent
            and pid not in matched.values()
            and pid in workers
            and workers[pid][0] == (pid, pid, row["start"])
        ):
            matched[rank] = pid
    exited = {rank for rank, pid in matched.items() if pid not in pending}
    if exited != expected or len(files) != world:
        return (
            f"CP cleanup unverified: expected={world}, observed={sorted(matched)}, "
            f"exited={sorted(exited)}, unconfirmed={sorted(expected-exited)}, receipts={len(files)}"
        )
    return None


def run_logged(cmd, env, stream, timeout, *, strict_grace=None, rank_receipts=None):
    """Wait for this launcher and its own Elastic workers, not just the parent."""
    elastic = sys.platform == "linux" and (
        "torch.distributed.run" in cmd or "train" in cmd or "_train_worker" in cmd
    )
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=stream,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    workers = {}
    deadline = time.monotonic() + timeout
    try:
        if not elastic:
            return proc.wait(timeout=timeout)
        while True:
            _remember_workers(proc.pid, workers)
            left = deadline - time.monotonic()
            if left <= 0:
                raise subprocess.TimeoutExpired(cmd, timeout)
            try:
                rc = proc.wait(timeout=min(0.25, left))
                break
            except subprocess.TimeoutExpired:
                continue
    except BaseException as original:
        # Normal probes preserve the original timeout. A strict CP check also
        # needs an explicit failure if its ranks cannot be accounted for.
        failures = []
        try:
            if elastic:
                _remember_workers(proc.pid, workers)
        except Exception as exc:
            failures.append(f"worker discovery failed: {exc}")
        try:
            grace = 75 if elastic else 20
            _stop_session(proc, grace=grace if strict_grace is None else strict_grace)
        except Exception as exc:
            failures.append(f"launcher {proc.pid} cleanup failed: {exc}")
        pending = set(workers)
        try:
            pending = _finish_workers(workers)
            if pending:
                failures.append(f"unconfirmed worker exit: {pending}")
        except Exception as exc:
            failures.append(f"worker cleanup failed for {sorted(workers)}: {exc}")
        if rank_receipts is not None:
            try:
                problem = _unverified_ranks(rank_receipts, proc.pid, workers, pending)
                if problem:
                    failures.append(problem)
            except (OSError, ValueError) as exc:
                failures.append(f"CP cleanup unverified: {exc}")
        for message in failures:
            print(message, file=stream, flush=True)
        if (strict_grace is not None or rank_receipts is not None) and failures:
            raise RuntimeError("; ".join(failures)) from original
        raise
    pending = _finish_workers(workers)
    if rank_receipts is not None:
        problem = _unverified_ranks(rank_receipts, proc.pid, workers, pending)
        if problem:
            raise RuntimeError(problem)
    if pending:
        raise RuntimeError(f"launcher exit {rc}; unconfirmed worker exit: {pending}")
    if (
        rc == 0
        and "torch.distributed.run" in cmd
        and "--no_python" in cmd
        and elastic
        and not workers
    ):
        raise RuntimeError("Elastic worker identity not observed; unverified launch")
    return rc


def _run(
    cmd: list[str], env: dict[str, str], log: Path, timeout: int
) -> tuple[int, str]:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as stream:
        rc = run_logged(cmd, env, stream, timeout)
    return rc, log.read_text(encoding="utf-8", errors="replace")


def _get(url: str, timeout: float = 5.0) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status, response.read(20000).decode(errors="replace")
    except Exception as exc:  # noqa: BLE001 - receipt records probe failure
        return 0, f"{type(exc).__name__}: {exc}"


def _post(url: str, body: dict[str, Any], timeout: float = 15.0) -> tuple[int, str]:
    data = json.dumps(body).encode()
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read(30000).decode(errors="replace")
    except Exception as exc:  # noqa: BLE001 - receipt records probe failure
        return 0, f"{type(exc).__name__}: {exc}"


def _poll(proc: subprocess.Popen, url: str, seconds: int) -> tuple[int, str]:
    deadline = time.monotonic() + seconds
    last = "not probed"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited: {proc.returncode}")
        status, text = _get(url)
        if status == 200:
            return status, text
        last = text
        # Stop waiting immediately when the server dies between HTTP probes.
        with suppress(subprocess.TimeoutExpired):
            code = proc.wait(timeout=min(2, max(0, deadline - time.monotonic())))
            raise RuntimeError(f"server exited: {code}")
    return 0, last


def _server(
    cmd: list[str], env: dict[str, str], log: Path, port: int, probe: str, timeout: int
) -> dict[str, Any]:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as stream:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as available:
            available.bind(("127.0.0.1", port))
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        try:
            status, body = _poll(
                proc, f"http://127.0.0.1:{port}{probe}", min(timeout, 120)
            )
            if proc.poll() is not None:
                raise RuntimeError(f"server exited: {proc.returncode}")
            info = {"status": status, "body": body[:1200]}
            if probe == "/v1/models" and status == 200:
                model_id = json.loads(body)["data"][0]["id"]
                code, response = _post(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": "请说你好。"}],
                        "max_tokens": 12,
                    },
                    timeout=120,
                )
                info["reply"] = (
                    json.loads(response)["choices"][0]["message"]["content"]
                    if code == 200
                    else None
                )
            elif status == 200:
                code, gradio = _get(f"http://127.0.0.1:{port}/config")
                info["gradio_config"] = (
                    code == 200 and bool(json.loads(gradio).get("components"))
                    if len(gradio) < 20000
                    else code == 200 and "components" in gradio
                )
            return info
        finally:
            _stop_session(proc)


def _write_config(args: argparse.Namespace, output: Path, config: Path) -> None:
    values = _base(args, output / "model")
    if args.case == "pt":
        values.update(stage="pt", dataset="c4_demo")
    elif args.case == "kto":
        values.update(stage="kto", dataset="kto_en_demo")
    if args.case == "vl_sft":
        if args.qwen3_vl_model is None:
            raise ValueError("--qwen3-vl-model is required")
        values.update(
            model_name_or_path=str(args.qwen3_vl_model),
            template="qwen3_vl_nothink",
            dataset="mllm_demo",
        )
    if args.case in ("chat", "api", "webchat", "webui"):
        values = dict(
            model_name_or_path=str(args.model),
            template=args.template,
            max_new_tokens=20,
        )
    if args.case in ("v1_train", "v1_rm"):
        if not args.v1_dataset or not args.v1_dataset.is_file():
            raise ValueError("--v1-dataset must be a local LF v1 dataset YAML")
        values = dict(
            model=str(args.model),
            model_class="llm",
            template="qwen3_nothink",
            train_dataset=str(args.v1_dataset.resolve()),
            output_dir=str(output / "model"),
            micro_batch_size=1,
            cutoff_len=max(args.cutoff_len, 2048 if args.case == "v1_rm" else 32),
            max_steps=args.steps,
            logging_steps=1,
            learning_rate=1e-5,
            bf16=True,
            peft_config=dict(name="lora", r=8, lora_alpha=16, target_modules="all"),
        )
    if args.case == "v1_rm":
        # LF v1 RM uses a token-classification head; v0.9.5's optional v1
        # LoRA plugin is hard-coded to CAUSAL_LM, so validate the default full RM.
        values.pop("peft_config", None)
    if args.case == "v1_chat":
        values = dict(
            model=str(args.model),
            template="qwen3_nothink",
            sample_backend="hf",
            max_new_tokens=12,
        )
    if args.case in ("export", "v1_merge"):
        if not args.adapter or not (args.adapter / "adapter_config.json").is_file():
            raise ValueError("--adapter must contain a compatible LoRA checkpoint")
        if args.case == "v1_merge":
            values = dict(
                model=str(args.model),
                peft_config=dict(
                    name="lora",
                    adapter_name_or_path=str(args.adapter),
                    export_dir=str(output / "merged"),
                    export_size=4,
                    infer_dtype="auto",
                ),
            )
        else:
            values = dict(
                model_name_or_path=str(args.model),
                template=args.template,
                adapter_name_or_path=str(args.adapter),
                finetuning_type="lora",
                export_dir=str(output / "merged"),
                export_device="cpu",
                export_size=4,
            )
    if args.case == "example":
        values.update(stage="sft", dataset="alpaca_en_demo")
    _yaml(config, values)


def _train_worker(destination, cli, sub, config):
    """Observe loss tensors in the same single-device process as the LF CLI."""
    import runpy

    rows = []

    def observe(frame, event, value):
        if event != "return":
            return
        name = frame.f_code.co_name
        module = frame.f_globals.get("__name__", "")
        if sub == "train":
            if name != "training_step" or module != "transformers.trainer":
                return
            step = frame.f_locals["self"].state.global_step + 1
        else:
            if name != "compute_loss" or not module.startswith(
                "llamafactory.v1.trainers."
            ):
                return
            step = frame.f_locals["self"].state.global_step
        if value is not None:
            loss = float(value.detach().item())
            rows.append(
                dict(
                    step=int(step),
                    device=str(value.device),
                    loss=loss if math.isfinite(loss) else None,
                )
            )

    sys.argv = [cli, sub, config]
    old = sys.getprofile()
    sys.setprofile(observe)
    try:
        runpy.run_path(cli, run_name="__main__")
    finally:
        sys.setprofile(old)
        with Path(destination).open("x") as file:
            json.dump(rows, file, allow_nan=False)


def _verified_steps(output, sub, steps):
    try:
        return _check_worker_files(output, sub, steps)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        # A successful launcher with missing or malformed worker evidence is
        # a failed training probe, not a successful CLI-only check.
        return False


def _check_worker_files(output, sub, steps):
    def finite(value):
        return type(value) in (int, float) and math.isfinite(value)

    path = output / "worker.json"
    if steps <= 0 or not path.is_file():
        return False
    rows = json.loads(path.read_bytes())
    if (
        not isinstance(rows, list)
        or [x["step"] for x in rows] != list(range(1, steps + 1))
        or not all(
            type(x["step"]) is int
            and re.fullmatch(r"musa(?::[0-9]+)?", x["device"])
            and finite(x["loss"])
            for x in rows
        )
    ):
        return False
    model = output / "model"
    if sub == "train":
        state = json.loads((model / "trainer_state.json").read_bytes())
        history = state.get("log_history", [])
        return (
            type(state.get("global_step")) is int
            and state["global_step"] == steps
            and any(finite(x.get("train_loss")) for x in history)
            and all(
                finite(x[key])
                for x in history
                for key in ("loss", "train_loss", "grad_norm")
                if key in x
            )
        )
    logs = [
        json.loads(line)
        for line in (model / "trainer_log.jsonl").read_text().splitlines()
    ]
    return [x["step"] for x in logs] == list(range(1, steps + 1)) and all(
        type(x["step"]) is int
        and finite(x["loss"])
        and ("grad_norm" not in x or finite(x["grad_norm"]))
        for x in logs
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--case", choices=sorted(CASES), required=True)
    parser.add_argument("--dataset", default="alpaca_zh_demo")
    parser.add_argument("--template", default="qwen")
    parser.add_argument("--cutoff-len", type=int, default=512)
    parser.add_argument("--max-samples", type=int, default=48)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument(
        "--port", type=int, default=0, help="loopback port; zero selects an unused port"
    )
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--qwen3-vl-model", type=Path)
    parser.add_argument(
        "--adapter", type=Path, help="existing compatible LoRA adapter for merge/export"
    )
    parser.add_argument(
        "--v1-dataset", type=Path, help="LF v1 LOCAL dataset YAML, pair format for RM"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.port == 0 and args.case in {"api", "webchat", "webui"}:
        with socket.socket() as available:
            available.bind(("127.0.0.1", 0))
            args.port = available.getsockname()[1]

    for path in (args.env, args.model, args.dataset_dir):
        if not path.exists():
            parser.error(f"missing path: {path}")
    if args.output.exists():
        parser.error(f"refusing to overwrite receipt: {args.output}")
    args.run_root.mkdir(parents=True, exist_ok=True)
    output = args.run_root / args.case
    env = dict(os.environ)
    env.update(
        {
            "PATH": str(args.env / "bin")
            + os.pathsep
            + os.environ.get("PATH", os.defpath),
            "PYTHON_EXEC": str(args.env / "bin/python"),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "1",
            "MUSA_LAUNCH_BLOCKING": "1",
            "MUSA_VISIBLE_DEVICES": env.get("MUSA_VISIBLE_DEVICES", "0"),
        }
    )
    for key in (
        "PYTHONPATH",
        "USE_V1",
        "FORCE_TORCHRUN",
        "NPROC_PER_NODE",
        "DISABLE_VERSION_CHECK",
    ):
        env.pop(key, None)
    cli = str(args.env / "bin/llamafactory-cli")
    receipt: dict[str, Any] = {
        "case": args.case,
        "env": str(args.env),
        "model": str(args.model),
        "status": "FAIL",
    }
    config = output / "config.yaml"
    output.mkdir(parents=True, exist_ok=False)
    try:
        if args.case not in {"version", "env"}:
            _write_config(args, output, config)
        if args.case in {"version", "env"}:
            rc, text = _run([cli, args.case], env, output / "run.log", 120)
            receipt.update(
                returncode=rc,
                output=text[-20000:],
                status="PASS" if rc == 0 else "FAIL",
            )
        elif args.case in {"pt", "kto", "example", "vl_sft", "v1_train", "v1_rm"}:
            sub = {"v1_train": "sft", "v1_rm": "rm"}.get(args.case, "train")
            if sub != "train":
                env["USE_V1"] = "1"
            if not env["MUSA_VISIBLE_DEVICES"].strip().isdigit():
                raise ValueError(
                    "the interface training probe requires a single device"
                )
            cmd = [
                str(args.env / "bin/python"),
                "-I",
                str(Path(__file__).resolve()),
                "_train_worker",
                str(output / "worker.json"),
                cli,
                sub,
                str(config),
            ]
            rc, text = _run(cmd, env, output / "run.log", 900)
            receipt.update(returncode=rc, cli_ok=rc == 0, output=text[-30000:])
            ok = rc == 0 and _verified_steps(output, sub, args.steps)
            receipt.update(status="PASS" if ok else "FAIL", musa_training_verified=ok)
            if rc == 0 and not ok:
                receipt["error"] = "missing or invalid worker metrics or trainer state"
        elif args.case == "chat":
            p = subprocess.run(
                [cli, "chat", str(config)],
                input="你好\nexit\n",
                env=env,
                capture_output=True,
                text=True,
                timeout=300,
            )
            receipt.update(
                returncode=p.returncode,
                output=(p.stdout + p.stderr)[-30000:],
                status=(
                    "PASS" if p.returncode == 0 and "Assistant" in p.stdout else "FAIL"
                ),
            )
        elif args.case == "api":
            env.update(API_HOST="127.0.0.1", API_PORT=str(args.port))
            r = _server(
                [cli, "api", str(config)],
                env,
                output / "server.log",
                args.port,
                "/v1/models",
                120,
            )
            receipt.update(
                api=r,
                status="PASS" if r["status"] == 200 and r.get("reply") else "FAIL",
            )
        elif args.case in {"webchat", "webui"}:
            env.update(
                GRADIO_SERVER_NAME="127.0.0.1",
                GRADIO_SERVER_PORT=str(args.port),
                GRADIO_SHARE="0",
            )
            cmd = (
                [cli, "webchat", str(config)]
                if args.case == "webchat"
                else [cli, "webui"]
            )
            r = _server(cmd, env, output / "server.log", args.port, "/", 120)
            receipt.update(
                http=r,
                status=(
                    "PASS" if r["status"] == 200 and r.get("gradio_config") else "FAIL"
                ),
            )
        elif args.case in {"v1_chat", "v1_merge"}:
            sub = {
                "v1_chat": "chat",
                "v1_merge": "merge",
            }[args.case]
            env["USE_V1"] = "1"
            if sub == "chat":
                p = subprocess.run(
                    [cli, sub, str(config)],
                    input="你好\nexit\n",
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
                rc, text = p.returncode, p.stdout + p.stderr
                (output / "run.log").write_text(text)
                receipt.update(
                    returncode=rc,
                    status="PASS" if rc == 0 and "Assistant:" in text else "FAIL",
                )
            else:
                rc, text = _run([cli, sub, str(config)], env, output / "run.log", 900)
                ok = (output / "merged/config.json").is_file()
                receipt.update(
                    returncode=rc, status="PASS" if rc == 0 and ok else "FAIL"
                )
        elif args.case == "export":
            rc, text = _run([cli, "export", str(config)], env, output / "run.log", 900)
            receipt.update(
                returncode=rc,
                output=text[-30000:],
                status="PASS" if rc == 0 else "FAIL",
            )
        if args.case in ("export", "v1_merge") and receipt.get("status") == "PASS":
            code = 'import sys,torch;from transformers import AutoModelForCausalLM as M; m=M.from_pretrained(sys.argv[1],local_files_only=True,dtype=torch.bfloat16).to("musa:0").eval(); x=torch.tensor([[11,12,13]],device="musa:0"); logits=m(x).logits.detach();print(list(logits.shape));sys.exit(0 if logits.device.type=="musa" and logits.isfinite().all() else 1)'
            rc, text = _run(
                [
                    str(args.env / "bin/python"),
                    "-I",
                    "-c",
                    code,
                    str(output / "merged"),
                ],
                env,
                output / "reload.log",
                180,
            )
            receipt.update(
                fresh_forward=(rc == 0), status="PASS" if rc == 0 else "FAIL"
            )
    except Exception as exc:
        receipt.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, indent=2, ensure_ascii=False)
    print(json.dumps(receipt, indent=2, ensure_ascii=False))
    return 0 if receipt["status"] == "PASS" else 2


if __name__ == "__main__":
    if sys.argv[1:2] == ["_train_worker"]:
        _train_worker(*sys.argv[2:])
    else:
        raise SystemExit(main())
