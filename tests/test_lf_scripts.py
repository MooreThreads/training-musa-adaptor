"""Exercise LF script entry points without importing LF or launching a training job."""

import json
import os
import runpy
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "scripts/llamafactory"


@pytest.mark.parametrize(
    "case,world,devices,entry,v1,nproc",
    [
        ("sft", 1, "7", "train", "", ""),
        ("cp", 2, "4,5", "sft", "1", "2"),
        ("dpo", 8, "0,1,2,3,4,5,6,7", "train", "", "8"),
    ],
)
def test_run_case_child_environment(tmp_path, case, world, devices, entry, v1, nproc):
    binary = tmp_path / "bin"
    binary.mkdir()
    pytest.importorskip("yaml", reason="run_case reads its YAML before dispatch")
    # A symlink in a fake venv silently resolves to the *system* site-packages.
    python = binary / "python"
    python.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
    python.chmod(0o700)
    cli = binary / "llamafactory-cli"
    cli.write_text(
        '#!/bin/bash\nprintf "%s\\n" "$1" "$USE_V1" "$FORCE_TORCHRUN" "$NPROC_PER_NODE" '
        '"$MUSA_VISIBLE_DEVICES" "$DS_ACCELERATOR" "$PYTHON_EXEC"\n'
    )
    cli.chmod(0o700)
    cfg = tmp_path / "configs" / f"{case}_{world}gpu.yaml"
    cfg.parent.mkdir()
    output = tmp_path / "out"
    cfg.write_text(json.dumps({"output_dir": str(output)}))
    env = dict(
        os.environ,
        USE_V1="1",
        FORCE_TORCHRUN="1",
        NPROC_PER_NODE="41",
        PYTHON_EXEC="wrong",
    )
    env.pop("DS_ACCELERATOR", None)
    cmd = [
        "bash",
        str(TOOLS / "run_case.sh"),
        "--run-root",
        str(tmp_path),
        "--env",
        str(tmp_path),
        "--case",
        case,
        "--world-size",
        str(world),
        "--devices",
        devices,
    ]
    proc = subprocess.run(cmd, env=env, check=True, text=True, capture_output=True)
    assert proc.stdout.splitlines() == [
        entry,
        v1,
        "",
        nproc,
        devices,
        "",
        str(binary / "python"),
    ]
    output.mkdir()
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
    assert proc.returncode == 2 and "refusing existing output_dir" in proc.stderr


def test_runner_rejects_missing_option_value():
    proc = subprocess.run(
        ["bash", str(TOOLS / "run_case.sh"), "--env"], text=True, capture_output=True
    )
    assert proc.returncode and "missing value for --env" in proc.stderr


def test_matrix_uses_absolute_model_paths_without_overwriting(tmp_path):
    yaml = pytest.importorskip("yaml", reason="recipe generation requires PyYAML")

    (tmp_path / "alpaca_en_demo.json").write_text(json.dumps([{}] * 48))
    model = tmp_path / "model dir"
    model.mkdir()
    cmd = [
        sys.executable,
        str(TOOLS / "generate_matrix.py"),
        "--run-root",
        "recipes",
        "--model",
        model.name,
        "--lf-root",
        ".",
        "--dataset-dir",
        ".",
    ]
    subprocess.run(cmd, cwd=tmp_path, check=True)
    manifest = tmp_path / "recipes/manifest.json"
    previous = manifest.read_bytes()
    cases = json.loads(previous)["cases"]
    assert len(cases) == 12
    for name, entry in cases.items():
        cfg = yaml.safe_load(Path(entry["config"]).read_bytes())
        assert cfg["model" if name.startswith("cp_") else "model_name_or_path"] == str(
            model
        )
        assert isinstance(cfg["learning_rate"], float)
    assert subprocess.run(cmd, cwd=tmp_path).returncode == 2
    assert manifest.read_bytes() == previous


@pytest.mark.parametrize("name", ["forward_check", "qlora_nf4_musa_probe"])
def test_existing_receipt_blocks_device_work(monkeypatch, tmp_path, name):
    entry = TOOLS / f"{name}.py"
    main = runpy.run_path(str(entry))["main"]
    if name == "forward_check":
        dest = tmp_path / "sft_forward.json"
        argv = ["--case", "sft", "--yaml", "test.yaml", "--evidence", str(tmp_path)]
        run = "run"
    else:
        dest = tmp_path / "nf4.json"
        argv = ["--output", str(dest)]
        run = "_run"
    dest.write_text("original")
    monkeypatch.setattr(sys, "argv", [str(entry), *argv])
    monkeypatch.setitem(
        main.__globals__, run, lambda *args: pytest.fail("probe should not start")
    )
    with pytest.raises(FileExistsError):
        main()
    assert dest.read_text() == "original"


@pytest.mark.parametrize(
    "tool", ["packing_parity", "preferences_matrix", "forward_check", "interface_smoke"]
)
def test_acceptance_conditions_survive_python_optimization(tool):
    import ast

    tree = ast.parse((TOOLS / (tool + ".py")).read_bytes())
    assert not any(isinstance(n, ast.Assert) for n in ast.walk(tree))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and "import sys,torch;" in node.value
        ):
            assert not any(
                isinstance(n, ast.Assert) for n in ast.walk(ast.parse(node.value))
            )


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "missing",
        "duplicate",
        "world",
        "device",
        "stale",
        "digest",
        "steps",
        "incomplete",
        "bool",
        "physical",
    ],
)
def test_dpo_receipts_must_prove_actual_worker_set(tmp_path, fault):
    ns = runpy.run_path(str(TOOLS / "preferences_matrix.py"))
    check = ns["_verified_workers"]
    for rank in range(2):
        row = dict(
            rank=rank,
            world=2,
            local_rank=rank,
            device=rank,
            visible="5,3",
            steps=3,
            run_id="job",
            config_sha256="a" * 64,
            complete=True,
            backend="mccl",
        )
        if rank:
            if fault == "missing":
                continue
            row.update(
                {
                    "duplicate": {"rank": 0},
                    "world": {"world": 1},
                    "device": {"device": 0},
                    "stale": {"run_id": "old"},
                    "digest": {"config_sha256": "b" * 64},
                    "steps": {"steps": 1},
                    "incomplete": {"complete": False},
                    "bool": {"rank": True},
                    "physical": {"device": 3},
                }.get(fault, {})
            )
        ns["_publish_worker"](tmp_path, rank, row)
        with pytest.raises(FileExistsError):
            ns["_publish_worker"](tmp_path, rank, {})
    if fault:
        with pytest.raises(ValueError):
            check(tmp_path, "job", "a" * 64, ["5", "3"], 3)
    else:
        observed = check(tmp_path, "job", "a" * 64, ["5", "3"], 3)
        assert [x["rank"] for x in observed] == [0, 1]


def test_rank_receipt_closed_and_synced_before_link(tmp_path, monkeypatch):
    publish = runpy.run_path(str(TOOLS / "preferences_matrix.py"))["_publish_worker"]
    original_open = Path.open
    original_link = os.link
    original_sync = os.fsync
    observed = []

    def capture(path, *a, **kw):
        stream = original_open(path, *a, **kw)
        if path.suffix == ".tmp":
            observed.append(stream)
        return stream

    def sync(fd):
        assert observed[0].fileno() == fd
        original_sync(fd)
        observed.append("synced")

    def link(src, dest):
        assert observed[0].closed and observed[1] == "synced"
        assert json.loads(src.read_bytes()) == {"complete": True}
        original_link(src, dest)

    monkeypatch.setattr(Path, "open", capture)
    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(os, "link", link)
    publish(tmp_path, 0, {"complete": True})
    assert [p.name for p in tmp_path.iterdir()] == ["rank0.json"]
