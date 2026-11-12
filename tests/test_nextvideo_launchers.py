"""Exercise the twelve independent launchers without starting model training."""

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/ms_swift"
SCRIPTS = sorted(path.name for path in EXAMPLES.glob("run_*.sh"))
TEXT = [name for name in SCRIPTS if not name.endswith("full_sft.sh")]
MEGATRON = [name for name in SCRIPTS if "qwen3_5_9b" not in name]


@pytest.fixture
def inputs(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    model = tmp_path / "model weights"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "text_config": {"num_hidden_layers": 64}})
    )
    (model / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"weight": "model.safetensors"}})
    )
    (model / "model.safetensors").write_bytes(b"dry-run fixture")
    data = tmp_path / "data inputs"
    (data / "raw").mkdir(parents=True)
    (data / "raw_hf2/data").mkdir(parents=True)
    # CHECK_ONLY launches run prepare_dataset.py --check-video, which decodes
    # annotated videos via torchcodec; encode a tiny real clip for it.
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        # Without ffmpeg the video-check tests fail at decode time, while the
        # remaining launchers still exercise path handling.
        (data / "video.mp4").write_bytes(b"path validation only")
    else:
        subprocess.run(
            [
                ffmpeg,
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=1:size=64x64:rate=8",
                "-pix_fmt",
                "yuv420p",
                "-y",
                str(data / "video.mp4"),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    (data / "train.jsonl").write_text(
        json.dumps(
            {
                "video": "video.mp4",
                "messages": [
                    {"role": "user", "content": "<video>What?"},
                    {"role": "assistant", "content": "Answer"},
                ],
            }
        )
        + "\n"
    )
    pq.write_table(
        pa.Table.from_pylist([{"text": ""}, {"text": "training text"}]),
        data / "raw/wikitext2-train.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "chosen": [
                        {"role": "user", "content": "Question"},
                        {"role": "assistant", "content": "Good"},
                    ],
                    "rejected": [
                        {"role": "user", "content": "Question"},
                        {"role": "assistant", "content": "Bad"},
                    ],
                }
            ]
        ),
        data / "raw_hf2/data/train-00000-of-00001.parquet",
    )
    python = tmp_path / "python link"
    python.symlink_to(sys.executable)
    return tmp_path, model, data


def launch(inputs, name, *, extra=None, args=()):
    cwd, model, data = inputs
    env = {
        "PATH": os.environ["PATH"],
        "PYTHON_BIN": "./python link",
        "MODEL_DIR": model.name,
        "DATASET_ROOT": data.name,
        "RUN_DIR": "run outputs",
        "DRY_RUN": "1",
    }
    for key in ("LD_LIBRARY_PATH", "LANG", "LC_ALL"):
        if key in os.environ:
            env[key] = os.environ[key]
    env.update(extra or {})
    return subprocess.run(
        ["bash", str(EXAMPLES / name), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def command(result):
    assert result.returncode == 0, result.stdout + result.stderr
    return shlex.split(
        next(
            line[9:]
            for line in result.stdout.splitlines()
            if line.startswith("Command: ")
        )
    )


@pytest.mark.parametrize("name", SCRIPTS)
def test_relative_paths_three_path_setup_and_extra_args(inputs, name):
    cmd = command(launch(inputs, name, args=("--seed", "77")))
    assert cmd[0] == str(
        inputs[0] / "python link"
    )  # preserve a venv/interpreter symlink
    assert cmd[cmd.index("--model") + 1] == str(inputs[1])
    assert cmd[cmd.index("--output_dir") + 1] == str(
        inputs[0] / "run outputs/checkpoints"
    )
    assert cmd[-2:] == ["--seed", "77"]
    assert (inputs[0] / "run outputs/cache/huggingface").is_dir()
    assert (
        "--module" in cmd if "qwen3_5_9b" in name else "swift.cli._megatron.main" in cmd
    )


@pytest.mark.parametrize("name", MEGATRON)
def test_megatron_step_budget_and_dp_batch_validation(inputs, name):
    cmd = command(
        launch(
            inputs,
            name,
            extra={
                "MAX_STEPS": "2",
                "NPROC_PER_NODE": "2",
                "TP": "1",
                "PP": "1",
                "GLOBAL_BATCH_SIZE": "8",
            },
        )
    )
    assert cmd[cmd.index("--train_iters") + 1] == "2"
    assert cmd[cmd.index("--lr_decay_iters") + 1] == "2"
    assert "--num_train_epochs" not in cmd
    bad = launch(
        inputs,
        name,
        extra={"NPROC_PER_NODE": "2", "TP": "1", "PP": "1", "GLOBAL_BATCH_SIZE": "3"},
    )
    assert bad.returncode == 2 and "GLOBAL_BATCH_SIZE" in bad.stderr
    assert "Prepared" not in bad.stdout  # reject before decoding/conversion


@pytest.mark.parametrize("name", TEXT)
def test_check_only_never_launches_training(inputs, name):
    result = launch(inputs, name, extra={"DRY_RUN": "0", "CHECK_ONLY": "1"})
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Prepared" in result.stdout and "Command:" not in result.stdout
    assert not (inputs[0] / "run outputs/train.log").exists()


@pytest.mark.parametrize("name", SCRIPTS)
@pytest.mark.parametrize(
    "extra,reason",
    [
        ({"MAX_STEPS": "0"}, "MAX_STEPS"),
        ({"DRY_RUN": "true"}, "DRY_RUN"),
        ({"NPROC_PER_NODE": "9"}, "NPROC_PER_NODE"),
    ],
)
def test_invalid_controls_fail_before_data_work(inputs, name, extra, reason):
    result = launch(inputs, name, extra=extra)
    assert result.returncode == 2 and reason in result.stderr
    assert "Prepared" not in result.stdout


@pytest.mark.parametrize("name", ["run_qwen3_5_9b_dpo.sh", "run_qwen3_8_27b_dpo.sh"])
def test_dpo_rejects_empty_and_identical_responses(inputs, name):
    import pyarrow as pa
    import pyarrow.parquet as pq

    answer = {"role": "assistant", "content": "same"}
    good = {
        "chosen": [dict(answer, content="good")],
        "rejected": [dict(answer, content="bad")],
    }
    rows = [
        {"chosen": [answer], "rejected": []},
        {"chosen": [answer], "rejected": [answer]},
        {"chosen": [None], "rejected": [answer]},
        good,
    ]
    pq.write_table(
        pa.Table.from_pylist(rows),
        inputs[2] / "raw_hf2/data/train-00000-of-00001.parquet",
    )
    cmd = command(launch(inputs, name))
    prepared = Path(cmd[cmd.index("--dataset") + 1])
    assert [json.loads(line) for line in prepared.read_text().splitlines()] == [
        {"messages": good["chosen"], "rejected_response": "bad"}
    ]


@pytest.mark.parametrize("name", [name for name in SCRIPTS if name.endswith("_dpo.sh")])
def test_reference_model_path_is_resolved_before_cd(inputs, name):
    reference = inputs[0] / "reference weights"
    reference.mkdir()
    (reference / "config.json").write_bytes((inputs[1] / "config.json").read_bytes())
    cmd = command(launch(inputs, name, extra={"REF_MODEL_DIR": reference.name}))
    assert cmd[cmd.index("--ref_model") + 1] == str(reference)


@pytest.mark.parametrize(
    "name",
    ["run_qwen3_5_9b_continued_pretrain.sh", "run_qwen3_vl_32b_continued_pretrain.sh"],
)
def test_training_failure_survives_log_tee(inputs, name):
    interpreter = inputs[0] / "python shim"
    interpreter.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "if sys.argv[1] == '-m':\n"
        "    print('SIMULATED_TRAIN_FAILURE', flush=True)\n"
        "    sys.exit(17)\n"
        f"os.execv({sys.executable!r}, [{sys.executable!r}, *sys.argv[1:]])\n"
    )
    interpreter.chmod(0o755)
    result = launch(inputs, name, extra={"PYTHON_BIN": "./python shim", "DRY_RUN": "0"})
    assert result.returncode == 17, result.stdout + result.stderr
    assert "SIMULATED_TRAIN_FAILURE" in result.stdout
    assert (
        "SIMULATED_TRAIN_FAILURE" in (inputs[0] / "run outputs/train.log").read_text()
    )
