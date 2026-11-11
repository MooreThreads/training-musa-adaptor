"""Clean the tulu-3 SFT mixture for Megatron-Bridge full SFT.
"""

from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import polars as pl

# Mirrors bridge.data.conversation_processing.is_text_only_chat_example.
_MEDIA_KEYS = (
    "image",
    "images",
    "image_path",
    "image_paths",
    "video",
    "videos",
    "video_path",
    "video_paths",
    "audio",
    "audio_path",
    "audio_paths",
)
_MEDIA_MARKERS = ("<image>", "<video>", "<audio>")

_TOKENIZER = None
_BOUNDARY = None
_SEQ_LENGTH = 4096
_TOKENIZE = None


def is_text_only(example: dict[str, Any]) -> bool:
    """Match Bridge's text-only SFT check."""
    if any(example.get(key) is not None for key in _MEDIA_KEYS):
        return False
    for message in example.get("messages") or []:
        content = message.get("content")
        if content is None:
            continue
        if isinstance(content, str):
            if any(marker in content for marker in _MEDIA_MARKERS):
                return False
            continue
        if isinstance(content, (list, tuple)):
            for part in content:
                if isinstance(part, str):
                    continue
                if not isinstance(part, dict) or part.get("type") != "text":
                    return False
            continue
        return False
    return True


def _worker_init(tokenizer_path: str, seq_length: int) -> None:
    global _TOKENIZER, _BOUNDARY, _SEQ_LENGTH, _TOKENIZE
    from megatron.bridge.data.conversation_processing import (
        infer_assistant_mask_boundary_config,
        tokenize_chat_example,
    )
    from transformers import AutoTokenizer

    _TOKENIZER = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    _BOUNDARY = infer_assistant_mask_boundary_config(_TOKENIZER)
    _SEQ_LENGTH = seq_length
    _TOKENIZE = tokenize_chat_example


def _check_chunk(rows: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Return (id, reason) for rows the Bridge mask builder rejects or leaves unsupervised."""
    drop: list[tuple[str, str]] = []
    for row in rows:
        try:
            tokenized = _TOKENIZE(
                {"messages": row["messages"]},
                _TOKENIZER,
                max_length=_SEQ_LENGTH,
                loss_mode="assistant",
                boundary_config=_BOUNDARY,
                warn_on_all_masked=False,
            )
        except Exception as error:  # exact Bridge exception type varies with version
            drop.append((row["id"], f"mask_error: {type(error).__name__}: {error}"))
            continue
        if int(tokenized.assistant_mask.sum()) == 0:
            drop.append((row["id"], "all_masked"))
    return drop


def _deep_drop(frames: list[pl.DataFrame], args: argparse.Namespace) -> dict[str, str]:
    rows: list[dict[str, Any]] = []
    for frame in frames:
        rows.extend(frame.select(["id", "messages"]).to_dicts())
    size = args.chunk_size
    chunks = [rows[i : i + size] for i in range(0, len(rows), size)]
    print(
        f"  tokenizing {len(rows)} rows in {len(chunks)} chunks, {args.workers} workers",
        flush=True,
    )

    dropped: dict[str, str] = {}
    started = time.time()
    if args.workers <= 1:
        _worker_init(args.tokenizer, args.seq_length)
        for index, chunk in enumerate(chunks, start=1):
            dropped.update(dict(_check_chunk(chunk)))
            if index % 20 == 0:
                print(
                    f"    {index * size}/{len(rows)}, {len(dropped)} drop, {time.time() - started:.0f}s",
                    flush=True,
                )
        return dropped

    with mp.get_context("fork").Pool(
        processes=args.workers,
        initializer=_worker_init,
        initargs=(args.tokenizer, args.seq_length),
    ) as pool:
        for index, result in enumerate(
            pool.imap_unordered(_check_chunk, chunks), start=1
        ):
            dropped.update(dict(result))
            if index % 20 == 0:
                print(
                    f"    {min(index * size, len(rows))}/{len(rows)}, {len(dropped)} drop, {time.time() - started:.0f}s",
                    flush=True,
                )
    return dropped


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--src", type=Path, default=Path("data/tulu3-sft-mixture"))
    parser.add_argument(
        "--dst", type=Path, default=Path("data/tulu3-sft-mixture-clean")
    )
    parser.add_argument("--tokenizer", default="/ipfs/models/Qwen3-30B-A3B")
    parser.add_argument("--seq-length", type=int, default=4096)
    parser.add_argument(
        "--workers", type=int, default=max(1, min(16, os.cpu_count() or 4))
    )
    parser.add_argument("--chunk-size", type=int, default=2000)
    parser.add_argument(
        "--no-tokenize-check", action="store_true", help="skip the truncation/mask pass"
    )
    parser.add_argument(
        "--drop-all-masked", action="store_true", help="also drop zero-supervision rows"
    )
    parser.add_argument(
        "--limit-rows",
        type=int,
        default=0,
        help="debug: keep only first N rows per file",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.src, "data", "train-*.parquet")))
    if not files:
        print(f"no parquet files under {args.src}/data", file=sys.stderr)
        return 1
    if args.dst.exists() and any(args.dst.iterdir()) and not args.overwrite:
        print(f"{args.dst} exists and is not empty; pass --overwrite", file=sys.stderr)
        return 1
    args.dst.mkdir(parents=True, exist_ok=True)

    frames: list[tuple[Path, pl.DataFrame]] = []
    dropped: dict[str, str] = {}
    reasons = Counter()
    by_source = Counter()
    total = 0
    for path in files:
        frame = pl.read_parquet(path)
        if args.limit_rows:
            frame = frame.head(args.limit_rows)
        total += frame.height
        keep = pl.Series(
            [is_text_only({"messages": m}) for m in frame["messages"].to_list()]
        )
        for row in frame.filter(~keep).iter_rows(named=True):
            dropped[row["id"]] = "multimodal"
            reasons["multimodal"] += 1
            by_source[row.get("source") or "?"] += 1
        frames.append((args.dst / "data" / Path(path).name, frame.filter(keep)))

    if not args.no_tokenize_check:
        deep = _deep_drop([frame for _, frame in frames], args)
        for row_id, reason in deep.items():
            category = "all_masked" if reason == "all_masked" else "mask_error"
            if category == "all_masked" and not args.drop_all_masked:
                continue
            dropped[row_id] = reason
            reasons[category] += 1
        drop_ids = list(dropped)
        frames = [
            (out, frame.filter(~pl.col("id").is_in(drop_ids))) for out, frame in frames
        ]

    (args.dst / "data").mkdir(parents=True, exist_ok=True)
    kept = 0
    for out_path, frame in frames:
        frame.write_parquet(out_path)
        kept += frame.height

    summary = {
        "source": str(args.src),
        "dst": str(args.dst),
        "rows_read": total,
        "rows_kept": kept,
        "rows_dropped": len(dropped),
        "drop_reasons": dict(reasons),
        "dropped_by_source": dict(by_source),
        "seq_length": None if args.no_tokenize_check else args.seq_length,
        "tokenizer": None if args.no_tokenize_check else args.tokenizer,
    }
    (args.dst / "dropped_ids.json").write_text(
        json.dumps(
            {"summary": summary, "dropped": dropped}, ensure_ascii=False, indent=1
        )
    )

    print("\n==== summary ====")
    print(f"read {total}, kept {kept}, dropped {len(dropped)} {dict(reasons)}")
    print(f"output: {args.dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
