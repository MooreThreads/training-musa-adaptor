"""Summarize a successful 30-step Swift run from its original JSONL and GMI log."""

import argparse
import json
import math
import re
from pathlib import Path


def summarize(logging_path: Path, memory_path: Path, global_batch_size: int) -> dict:
    if global_batch_size <= 0:
        raise ValueError("global_batch_size must be positive")
    steps = {}
    for line in logging_path.read_text().splitlines():
        row = json.loads(line)
        if "loss" not in row:  # Exclude args and the final train_runtime summary.
            continue
        marker = row.get("iteration", row.get("global_step/max_steps"))
        match = re.fullmatch(r"(\d+)/30", str(marker))
        if not match:
            raise ValueError(f"Expected a 30-step run, got {marker!r}")
        step = int(match[1])
        if step in steps:
            raise ValueError(f"Duplicate step {step}")
        for key in ("loss", "grad_norm", "train_speed(s/it)"):
            if key not in row or not math.isfinite(float(row[key])):
                raise ValueError(f"Step {step}: missing or nonfinite {key}")
        steps[step] = row
    if set(steps) != set(range(1, 31)):
        raise ValueError(f"Expected unique steps 1–30, found {sorted(steps)}")
    elapsed = {i: i * float(row["train_speed(s/it)"]) for i, row in steps.items()}
    durations = [elapsed[i] - elapsed[i - 1] for i in range(11, 31)]
    if any(t <= 0 or not math.isfinite(t) for t in durations):
        raise ValueError("Nonpositive or nonfinite step duration")
    # Device totals, not the per-process table. Includes runtime/context allocations.
    memory = {}
    for line in memory_path.read_text().splitlines():
        match = re.match(r"^\s*(\d+)\s+MTT\s+.*?\|\d+%\s+(\d+)MiB\(", line)
        if match:
            device, mib = int(match[1]), int(match[2])
            memory[device] = max(memory.get(device, 0), mib)
    if set(memory) != set(range(8)):
        raise ValueError(
            f"Expected memory samples from devices 0–7, found {sorted(memory)}"
        )
    return {
        "logging_path": str(logging_path.resolve()),
        "memory_path": str(memory_path.resolve()),
        "global_batch_size": global_batch_size,
        "measurement_steps": [11, 30],
        "step_seconds": durations,
        "window_samples_per_second": 20 * global_batch_size / sum(durations),
        "window_seconds": sum(durations),
        "sampled_peak_device_gib": max(memory.values()) / 1024,
        "sampled_peak_device_mib": memory,
        "swift_peak_reserved_gib": max(
            float(row["memory(GiB)"]) for row in steps.values()
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logging", type=Path, required=True)
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--global-batch-size", type=int, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            summarize(args.logging, args.memory, args.global_batch_size), indent=2
        )
    )


if __name__ == "__main__":
    main()
