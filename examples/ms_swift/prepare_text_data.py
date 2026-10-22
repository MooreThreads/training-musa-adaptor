"""Prepare small, local continued-pretraining and DPO JSONL slices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq


def prepare_pt(source: Path, output: Path, limit: int) -> int:
    rows = []
    for row in pq.ParquetFile(source).iter_batches(batch_size=256, columns=["text"]):
        for text in row.column("text").to_pylist():
            if isinstance(text, str) and text.strip():
                rows.append({"text": text})
                if len(rows) >= limit:
                    break
        if len(rows) >= limit:
            break
    if not rows:
        raise ValueError(f"No nonempty text rows in {source}")
    output.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n",
        encoding="utf-8",
    )
    return len(rows)


def prepare_dpo(source: Path, output: Path, limit: int) -> int:
    rows = []
    for batch in pq.ParquetFile(source).iter_batches(batch_size=128):
        for row in batch.to_pylist():
            chosen, rejected = row.get("chosen"), row.get("rejected")
            if not isinstance(chosen, list) or not isinstance(rejected, list):
                continue
            if not chosen or not rejected or chosen[:-1] != rejected[:-1]:
                continue
            answer = chosen[-1]
            rejected_answer = rejected[-1]
            if not isinstance(answer, dict) or not isinstance(rejected_answer, dict):
                continue
            if (
                answer.get("role") != "assistant"
                or rejected_answer.get("role") != "assistant"
            ):
                continue
            if (
                not isinstance(answer.get("content"), str)
                or not answer["content"].strip()
            ):
                continue
            if (
                not isinstance(rejected_answer.get("content"), str)
                or not rejected_answer["content"].strip()
            ):
                continue
            if answer["content"] == rejected_answer["content"]:
                continue
            messages = chosen
            rows.append(
                {
                    "messages": messages,
                    "rejected_response": rejected_answer.get("content", ""),
                }
            )
            if len(rows) >= limit:
                break
        if len(rows) >= limit:
            break
    if not rows:
        raise ValueError(f"No compatible preference rows in {source}")
    output.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n",
        encoding="utf-8",
    )
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["pt", "dpo"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=256)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = (prepare_pt if args.kind == "pt" else prepare_dpo)(
        args.source, args.output, args.limit
    )
    print(f"Prepared {count} {args.kind} samples: {args.output}")


if __name__ == "__main__":
    main()
