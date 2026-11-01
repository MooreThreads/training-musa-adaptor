"""Real SwiftSft fixture and enabled/disabled metadata-cache training parity."""

import os
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def swift_fixture(tmp_path_factory):
    if os.environ.get("TMA_RUN_INTEGRATION") != "1":
        pytest.skip("set TMA_RUN_INTEGRATION=1 with the audited Swift/MUSA stack")
    try:
        swift_version = version("ms-swift")
    except PackageNotFoundError:
        pytest.skip("ms-swift distribution is not installed")
    if swift_version != "4.5.3":
        pytest.skip("this real training fixture audits ms-swift 4.5.3")

    from tests.conftest import integration_env

    scripts = Path(__file__).parent
    fixture = tmp_path_factory.mktemp("swift-fixture")
    common = {
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "WANDB_MODE": "disabled",
        # This fixture is a single-card parity test.  Without an explicit
        # visibility set Swift's device_map=auto spreads even the tiny model
        # across arbitrary visible cards, making the callback's CPU snapshot
        # depend on unrelated multi-card state.
        "MUSA_VISIBLE_DEVICES": "0",
    }
    prepare_env = integration_env(
        {
            **common,
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
            "TRAINING_MUSA_ADAPTOR_AUTOLOAD": "0",
        }
    )
    result = subprocess.run(
        [
            sys.executable,
            str(scripts / "swift_qwen35_fixture.py"),
            "--output-dir",
            str(fixture),
        ],
        env=prepare_env,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return scripts, fixture, common


@pytest.mark.integration
@pytest.mark.musa
def test_real_swift_image_training(tmp_path, swift_fixture):
    import torch

    from tests.conftest import integration_env

    scripts, fixture, common = swift_fixture
    states = {}
    for name, disabled in (
        (
            "baseline",
            "transformers.qwen3_5.vision.patch-embed.linear,transformers.qwen3_5.vision.shape-cache",
        ),
        ("enabled", ""),
    ):
        output = tmp_path / name
        command = [
            sys.executable,
            str(scripts / "swift_qwen35_training_smoke.py"),
            "--fixture-dir",
            str(fixture),
            "--output-dir",
            str(output),
        ]
        if name == "baseline":
            command.append("--baseline")
        result = subprocess.run(
            command,
            env=integration_env({**common, "TRAINING_MUSA_ADAPTOR_DISABLE": disabled}),
            text=True,
            capture_output=True,
            timeout=450,
        )
        (tmp_path / (name + ".log")).write_text(result.stdout + result.stderr)
        assert result.returncode == 0, result.stdout + result.stderr
        assert "SWIFT_VISION_AUDIT_PASS" in result.stdout
        files = list(output.rglob("audit-parameters.pt"))
        assert len(files) == 1
        states[name] = torch.load(files[0], map_location="cpu", weights_only=True)
    # This audited Swift build already provides GEMM for Conv3d. The adaptor
    # preserves it; caching this fixture's integer-aligned grid is exact.
    torch.testing.assert_close(states["enabled"], states["baseline"], rtol=0, atol=0)


@pytest.mark.integration
@pytest.mark.musa
def test_real_swift_image_checkpoint_resume(tmp_path, swift_fixture):
    import torch

    from tests.conftest import integration_env

    scripts, fixture, common = swift_fixture

    def run(name, extra):
        output = tmp_path / name
        result = subprocess.run(
            [
                sys.executable,
                str(scripts / "swift_qwen35_training_smoke.py"),
                "--fixture-dir",
                str(fixture),
                "--output-dir",
                str(output),
                "--checkpoint-roundtrip",
                *extra,
            ],
            env=integration_env(common),
            text=True,
            capture_output=True,
            timeout=600,
        )
        (tmp_path / f"{name}.log").write_text(result.stdout + result.stderr)
        assert result.returncode == 0, result.stdout + result.stderr
        states = list(output.rglob("audit-state-0.pt"))
        assert len(states) == 1
        return output, torch.load(states[0], map_location="cpu", weights_only=False)

    full_output, full = run("full", ["--steps", "4"])
    first_output, _ = run("first", ["--steps", "4", "--stop-after", "2"])
    checkpoints = list(first_output.rglob("checkpoint-2"))
    assert len(checkpoints) == 1
    resumed_output, resumed = run(
        "resumed", ["--steps", "4", "--resume", str(checkpoints[0])]
    )
    assert list(resumed_output.rglob("audit-state-0.pt"))

    def assert_state_equal(left, right, path="state"):
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0, msg=path)
        elif isinstance(left, dict):
            assert left.keys() == right.keys(), path
            for key in left:
                assert_state_equal(left[key], right[key], f"{path}.{key}")
        elif isinstance(left, (tuple, list)):
            assert len(left) == len(right), path
            for index, (item, expected) in enumerate(zip(left, right, strict=True)):
                assert_state_equal(item, expected, f"{path}.{index}")
        else:
            assert left == right, path

    assert_state_equal(resumed, full)


@pytest.mark.integration
@pytest.mark.musa
def test_real_swift_image_ddp_checkpoint_resume(tmp_path, swift_fixture):
    """DDP checkpoint restore must preserve each rank's optimizer and RNG state."""

    import torch

    from tests.conftest import integration_env

    scripts, fixture, common = swift_fixture
    world = 2

    def run(name, extra):
        output = tmp_path / name
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc-per-node={world}",
                str(scripts / "swift_qwen35_training_smoke.py"),
                "--fixture-dir",
                str(fixture),
                "--output-dir",
                str(output),
                "--checkpoint-roundtrip",
                "--disable-gradient-checkpointing",
                *extra,
            ],
            env=integration_env(
                {
                    **common,
                    "MUSA_VISIBLE_DEVICES": "0,1",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                }
            ),
            text=True,
            capture_output=True,
            timeout=900,
        )
        (tmp_path / f"{name}.log").write_text(result.stdout + result.stderr)
        assert result.returncode == 0, result.stdout + result.stderr
        states = {}
        for rank in range(world):
            paths = list(output.rglob(f"audit-state-{rank}.pt"))
            assert len(paths) == 1
            path = paths[0]
            states[rank] = torch.load(path, map_location="cpu", weights_only=False)
        return output, states

    full_output, full = run("ddp-full", ["--steps", "4"])
    first_output, _ = run("ddp-first", ["--steps", "4", "--stop-after", "2"])
    checkpoints = list(first_output.rglob("checkpoint-2"))
    assert len(checkpoints) == 1
    resumed_output, resumed = run(
        "ddp-resumed", ["--steps", "4", "--resume", str(checkpoints[0])]
    )
    assert list(resumed_output.rglob("audit-state-0.pt"))
    assert list(full_output.rglob("audit-state-0.pt"))

    def assert_state_equal(left, right, path="state"):
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0, msg=path)
        elif isinstance(left, dict):
            assert left.keys() == right.keys(), path
            for key in left:
                assert_state_equal(left[key], right[key], f"{path}.{key}")
        elif isinstance(left, (tuple, list)):
            assert len(left) == len(right), path
            for index, (item, expected) in enumerate(zip(left, right, strict=True)):
                assert_state_equal(item, expected, f"{path}.{index}")
        else:
            assert left == right, path

    for rank in range(world):
        assert_state_equal(resumed[rank], full[rank], f"rank{rank}")


@pytest.mark.integration
@pytest.mark.musa
@pytest.mark.parametrize("world", [2, 8])
def test_real_swift_lora_keeps_native_bucket_policy(tmp_path, swift_fixture, world):
    import torch

    from tests.conftest import integration_env

    scripts, fixture, common = swift_fixture
    for label in ("enabled", "baseline"):
        output = tmp_path / label
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={world}",
            str(scripts / "swift_qwen35_lora_ddp_smoke.py"),
            "--fixture-dir",
            str(fixture),
            "--output-dir",
            str(output),
        ]
        if label == "baseline":
            command.append("--baseline")
        result = subprocess.run(
            command,
            env=integration_env(
                {
                    **common,
                    "MUSA_VISIBLE_DEVICES": ",".join(map(str, range(world))),
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "TRAINING_MUSA_ADAPTOR_DISABLE": (
                        "accelerate.ddp.gradient-as-bucket-view.musa"
                        if label == "baseline"
                        else ""
                    ),
                }
            ),
            text=True,
            capture_output=True,
            timeout=450,
        )
        (tmp_path / f"{label}.log").write_text(result.stdout + result.stderr)
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stdout.count("SWIFT_LORA_DDP_PASS") == world
    for rank in range(world):
        enabled = torch.load(
            tmp_path / "enabled" / f"audit-{rank}.pt",
            map_location="cpu",
            weights_only=True,
        )
        baseline = torch.load(
            tmp_path / "baseline" / f"audit-{rank}.pt",
            map_location="cpu",
            weights_only=True,
        )
        torch.testing.assert_close(enabled, baseline, rtol=0, atol=0)
