"""Performance summaries must exclude startup and reject incomplete evidence."""

import json
import runpy
from pathlib import Path

import pytest

summarize = runpy.run_path(
    str(
        Path(__file__).resolve().parents[1]
        / "examples/ms_swift/summarize_performance.py"
    )
)["summarize"]


@pytest.fixture
def evidence(tmp_path):
    rows = []
    elapsed = 50.0  # Startup overhead must not enter the measurement window.
    for step in range(1, 31):
        elapsed += 1.0 if step % 2 else 2.0
        rows.append(
            {
                "loss": 1.0,
                "grad_norm": 2.0,
                "iteration": f"{step}/30",
                "train_speed(s/it)": elapsed / step,
                "memory(GiB)": 1.0,
            }
        )
    memory = tmp_path / "memory.log"
    memory.write_text(
        "\n".join(
            f"{device} MTT S5000 |0000:18:00.0 |0%    {1024 + device}MiB(81920MiB)"
            for device in range(8)
        )
        + "\n7 MTT S5000 |0000:18:00.0 |90%    2048MiB(81920MiB)\n"
        + "7 123 /usr/bin/python3 99999MiB\n"  # Process table is not a device total.
    )
    return rows, tmp_path / "logging.jsonl", memory


@pytest.mark.parametrize("step_key", ["iteration", "global_step/max_steps"])
def test_startup_summary_excluded_and_window_differs_from_arithmetic_mean(
    evidence, step_key
):
    rows, logging, memory = evidence
    for row in rows:
        row[step_key] = row.pop("iteration")
    logging.write_text(
        "\n".join(map(json.dumps, rows + [{"train_runtime": 9999, step_key: "30/30"}]))
    )
    result = summarize(logging, memory, 8)
    assert result["window_samples_per_second"] == pytest.approx(160 / 30)
    assert "mean_samples_per_second" not in result
    assert result["window_seconds"] == pytest.approx(30)
    assert result["sampled_peak_device_gib"] == 2.0
    assert len(result["step_seconds"]) == 20


@pytest.mark.parametrize(
    "fault, message",
    [
        ("missing", "Expected unique steps"),
        ("duplicate", "Duplicate step"),
        ("wrong_total", "Expected a 30-step run"),
        ("nan", "nonfinite"),
        ("negative_duration", "Nonpositive"),
        ("missing_device", "Expected memory samples"),
    ],
)
def test_reject_incomplete_or_invalid_evidence(evidence, fault, message):
    rows, logging, memory = evidence
    if fault == "missing":
        rows.pop(15)
    elif fault == "duplicate":
        rows.append(rows[-1])
    elif fault == "wrong_total":
        rows[0]["iteration"] = "1/32"
    elif fault == "nan":
        rows[20]["grad_norm"] = float("nan")
    elif fault == "negative_duration":
        rows[20]["train_speed(s/it)"] = 0
    elif fault == "missing_device":
        memory.write_text(
            "\n".join(
                x for x in memory.read_text().splitlines() if not x.startswith("6 ")
            )
        )
    logging.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match=message):
        summarize(logging, memory, 8)
