"""Convert the local NeXTVideo subset to ms-swift messages/videos JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def convert_row(row: dict, root: Path) -> dict:
    video = (root / row["video"]).resolve(strict=True)
    if not video.is_file():
        raise ValueError(f"Not a video file: {video}")
    messages = []
    for message in row["messages"]:
        if message["role"] not in {"system", "user", "assistant"}:
            raise ValueError(f"Unsupported role: {message['role']}")
        content = message["content"]
        if isinstance(content, list):
            parts = []
            for block in content:
                if block["type"] == "video":
                    parts.append("<video>")
                elif block["type"] == "text" and isinstance(block.get("text"), str):
                    parts.append(block["text"])
                else:
                    raise ValueError(f"Unsupported content block: {block}")
            content = "".join(parts)
        if not isinstance(content, str):
            raise ValueError("Expected text or video/text content blocks")
        messages.append({"role": message["role"], "content": content})
    if sum(m["content"].count("<video>") for m in messages) != 1:
        raise ValueError("Each source row must contain exactly one <video> placeholder")
    if (
        not messages
        or messages[-1]["role"] != "assistant"
        or not messages[-1]["content"]
    ):
        raise ValueError("Expected a nonempty assistant answer")
    return {"messages": messages, "videos": [str(video)]}


def check_videos(rows: list[dict]) -> None:
    # Import and ABI errors intentionally propagate; do not silently switch readers.
    from torchcodec.decoders import VideoDecoder

    videos = dict.fromkeys(row["videos"][0] for row in rows)
    for path in videos:
        decoder = VideoDecoder(path, device="cpu", num_ffmpeg_threads=1)
        count = decoder.metadata.num_frames
        fps = decoder.metadata.average_fps
        if not count or not fps or fps <= 0:
            raise ValueError(f"Invalid video metadata: {path}: {decoder.metadata}")
        frames = decoder.get_frames_at(indices=[0, count // 2]).data
        if frames.device.type != "cpu" or frames.ndim != 4 or frames.shape[1] != 3:
            raise ValueError(f"Unexpected decoded frames: {path}: {frames.shape}")
    print(f"TorchCodec CPU decoding OK: {len(videos)} videos (first/middle frames)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-video", action="store_true")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    output = args.output.resolve()
    if source == output:
        parser.error("--output must differ from the original annotations")
    rows = []
    with source.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(convert_row(json.loads(line), source.parent))
            except (KeyError, TypeError, ValueError, OSError) as exc:
                raise ValueError(f"{source}:{line_number}: {exc}") from exc
    if not rows:
        raise ValueError(f"Empty dataset: {source}")
    if args.check_video:
        check_videos(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Prepared {len(rows)} samples: {output}")


if __name__ == "__main__":
    main()
