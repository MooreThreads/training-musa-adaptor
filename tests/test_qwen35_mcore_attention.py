"""Actual bridge layer specs, attention numerics and selective recomputation."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import integration_env


@pytest.mark.integration
@pytest.mark.musa
@pytest.mark.parametrize("use_mcore_gdn", ["1", "0"])
def test_qwen35_head256_actual_layer_spec(use_mcore_gdn):
    if os.environ.get("TMA_RUN_INTEGRATION") != "1":
        pytest.skip(
            "set TMA_RUN_INTEGRATION=1 with the audited MUSA/mcore-bridge stack"
        )
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("qwen35_mcore_attention_smoke.py")),
        ],
        env=integration_env({"USE_MCORE_GDN": use_mcore_gdn}),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count('"status": "QWEN35_MATE_PASS"') == 6
