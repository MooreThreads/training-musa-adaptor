"""Opt-in BF16 two-device DeepSpeed model training acceptance."""

import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import pytest
from packaging.specifiers import SpecifierSet


@pytest.fixture(scope="module")
def training_env():
    if os.getenv("TMA_RUN_INTEGRATION") != "1":
        pytest.skip("set TMA_RUN_INTEGRATION=1 for the two-rank model training matrix")
    for package, spec in (
        ("transformers", ">=5.17,<5.18"),
        ("deepspeed", ">=0.19.9,<0.20"),
        ("torch-musa", ">=2.13,<2.14"),
        ("peft", ">=0.20,<0.21"),
    ):
        try:
            version = metadata.version(package)
        except metadata.PackageNotFoundError:
            pytest.skip(f"{package} missing")
        if version not in SpecifierSet(spec):
            pytest.skip(f"{package} {version} outside the verified model matrix")
    env = dict(
        os.environ,
        TRAINING_MUSA_ADAPTOR_AUTOLOAD="1",
        TORCH_DEVICE_BACKEND_AUTOLOAD="1",
        HF_HUB_OFFLINE="1",
    )
    source = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (source, env.get("PYTHONPATH"))))
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch, torch_musa; raise SystemExit(0 if torch.musa.device_count() >= 2 else 77)",
        ],
        env=env,
        timeout=60,
    )
    if probe.returncode == 77:
        pytest.skip("two MUSA devices required")
    probe.check_returncode()
    return env


@pytest.mark.musa
@pytest.mark.integration
@pytest.mark.parametrize(
    "family", ["llama", "deepseek", "kimi", "kimi-linear", "glm", "minimax"]
)
def test_training_and_resume(family, tmp_path, training_env):
    script = Path(__file__).with_name("deepspeed_model_training_smoke.py")
    for task, stage in (("pretrain", "3"), ("sft", "2"), ("dpo", "3")):
        for phase in ("save", "resume"):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc-per-node=2",
                    str(script),
                    family,
                    task,
                    stage,
                    phase,
                    str(tmp_path),
                ],
                env=training_env,
                cwd=tmp_path,
                check=True,
                timeout=900,
            )
