"""Optional hardware gate for LF's real Ulysses path (new process per length)."""

import json
import os
import runpy
import sys
import uuid
from pathlib import Path

import pytest


@pytest.mark.musa
@pytest.mark.integration
@pytest.mark.parametrize("length", [33, 64])
@pytest.mark.parametrize("broadcast", [False, True])
def test_qwen3_ulysses_matches_unsplit(tmp_path, length, broadcast):
    if os.environ.get("TMA_RUN_INTEGRATION") != "1":
        pytest.skip(
            "set TMA_RUN_INTEGRATION=1 with two reserved MUSA devices for Ulysses parity"
        )
    import torch
    import torch_musa  # noqa: F401

    assert torch.musa.device_count() >= 2, "hardware gate requires two real MUSA GPUs"
    worker = Path(__file__).with_name("_cp_parity_worker.py")
    # Run worker using this venv, not a globally installed torchrun.
    env = dict(
        os.environ,
        TORCH_DEVICE_BACKEND_AUTOLOAD="1",
        OMP_NUM_THREADS="1",
    )
    env.pop("PYTHONPATH", None)
    env.pop("DS_ACCELERATOR", None)
    run_logged = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/llamafactory/interface_smoke.py")
    )["run_logged"]
    run_id = uuid.uuid4().hex
    identities = tmp_path / run_id
    identities.mkdir()
    cmd = [
        sys.executable,
        "-I",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=2",
        str(worker),
        str(length),
        str(tmp_path),
        "--worker-run",
        run_id,
        *(["--broadcast"] if broadcast else []),
    ]
    log = tmp_path / "cp-worker.log"
    with log.open("x") as stream:
        rc = run_logged(
            cmd,
            env,
            stream,
            timeout=180,
            strict_grace=10,
            rank_receipts=(identities, run_id, 2),
        )
    assert rc == 0, log.read_text(errors="replace")[-4000:]
    result = json.loads((tmp_path / f"cp_parity_{length}.json").read_text())
    assert result["broadcast_positions"] is broadcast
    assert (
        result["backend"] == "mccl"
        and result["device"].startswith("musa")
        and result["world_size"] == 2
    )
    assert (
        result["loss_ok"]
        and result["grad_ok"]
        and result["logits_ok"]
        and result["finite"]
    )
