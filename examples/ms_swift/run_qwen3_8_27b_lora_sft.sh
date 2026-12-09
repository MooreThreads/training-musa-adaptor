#!/usr/bin/env bash
# Qwen3.8-27B LoRA SFT: Megatron, TP=1 and PP=8 by default.
set -euo pipefail

DRY_RUN="${DRY_RUN:-0}"
CHECK_ONLY="${CHECK_ONLY:-0}"
[[ "$DRY_RUN" =~ ^[01]$ && "$CHECK_ONLY" =~ ^[01]$ ]] || {
  echo "DRY_RUN and CHECK_ONLY must be 0 or 1" >&2; exit 2;
}
if [[ "$DRY_RUN" == 1 && "$CHECK_ONLY" == 1 ]]; then
  echo "Use DRY_RUN=1 or CHECK_ONLY=1 separately" >&2; exit 2
fi
MAX_STEPS="${MAX_STEPS:-30}"
[[ "$MAX_STEPS" =~ ^(-1|[1-9][0-9]*)$ ]] || {
  echo "MAX_STEPS must be -1 or a positive integer" >&2; exit 2;
}
LORA_RANK="${LORA_RANK:-8}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
[[ "$LORA_RANK" =~ ^[1-9][0-9]*$ ]] || {
  echo "LORA_RANK must be a positive integer" >&2; exit 2;
}
for name in LORA_ALPHA LORA_DROPOUT; do
  [[ "${!name}" =~ ^[0-9]+(\.[0-9]+)?$ ]] || {
    echo "$name must be a nonnegative number" >&2; exit 2;
  }
done
awk -v a="$LORA_ALPHA" 'BEGIN { exit !(a > 0) }' || {
  echo "LORA_ALPHA must be positive" >&2; exit 2;
}
awk -v d="$LORA_DROPOUT" 'BEGIN { exit !(d >= 0 && d < 1) }' || {
  echo "LORA_DROPOUT must be in [0, 1)" >&2; exit 2;
}
EXAMPLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$(command -v -- "${PYTHON_BIN:-python3}")" || {
  echo "Python executable not found" >&2; exit 2;
}
# Keep the interpreter/venv symlink, but anchor relative paths before cd.
PYTHON_BIN="$(realpath -s -e -- "$PYTHON_BIN")"
MODEL=qwen3_5
BACKEND=megatron
CLI_MODULE=swift.cli._megatron.main
MODEL_DIR="${MODEL_DIR:-/mnt/his_test/models/Qwen3.8-27B}"
DATASET_ROOT="${DATASET_ROOT:-${DATA_ROOT:-/mnt/his_test/datasets/NeXTVideo}}"
RUN_ROOT="${RUN_ROOT:-${RUN_DIR:-/mnt/his_test/sam.chen/runs/nextvideo-lora-sft}}"
RUN_DIR="${RUN_DIR:-$RUN_ROOT/qwen3_8_27b-${BACKEND}-$(date +%Y%m%d-%H%M%S)-$$}"

export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=',' read -r -a visible_devices <<< "$MUSA_VISIBLE_DEVICES"
export NPROC_PER_NODE="${NPROC_PER_NODE:-${#visible_devices[@]}}"
export MASTER_PORT="${MASTER_PORT:-29571}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
MAX_LENGTH="${MAX_LENGTH:-4096}"
TP="${TP:-1}"
PP="${PP:-8}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-8}"
for name in NPROC_PER_NODE MASTER_PORT MICRO_BATCH_SIZE MAX_LENGTH TP PP GLOBAL_BATCH_SIZE; do
  [[ "${!name}" =~ ^[1-9][0-9]*$ ]] || {
    echo "$name must be a positive integer" >&2; exit 2;
  }
done
if (( NPROC_PER_NODE > ${#visible_devices[@]} )); then
  echo "NPROC_PER_NODE exceeds the number of visible devices" >&2; exit 2
fi
if (( ${#MASTER_PORT} > 5 || MASTER_PORT > 65535 )); then
  echo "MASTER_PORT must be between 1 and 65535" >&2; exit 2
fi
if (( NPROC_PER_NODE % (TP * PP) != 0 )); then
  echo "NPROC_PER_NODE must be divisible by TP * PP (CP=1)" >&2; exit 2
fi
DP=$((NPROC_PER_NODE / TP / PP))
if (( GLOBAL_BATCH_SIZE % (MICRO_BATCH_SIZE * DP) != 0 )); then
  echo "GLOBAL_BATCH_SIZE must be divisible by MICRO_BATCH_SIZE * DP" >&2; exit 2
fi
if (( 64 % PP != 0 )); then
  echo "PP must divide the 64 decoder layers" >&2; exit 2
fi
export CUDA_DEVICE_MAX_CONNECTIONS=1

MODEL_DIR="$(realpath -e -- "$MODEL_DIR")"
[[ -f "$MODEL_DIR/config.json" ]] || {
  echo "Missing model config.json: $MODEL_DIR" >&2; exit 2;
}
DATASET_ROOT="$(realpath -e -- "$DATASET_ROOT")"
[[ -f "$DATASET_ROOT/train.jsonl" ]] || {
  echo "Missing annotations: $DATASET_ROOT/train.jsonl" >&2; exit 2;
}
"$PYTHON_BIN" - "$MODEL_DIR/config.json" <<'PY_CONFIG'
import json
import sys
from pathlib import Path
path = Path(sys.argv[1])
config = json.loads(path.read_text())
if config.get("model_type") != "qwen3_5" or config["text_config"]["num_hidden_layers"] != 64:
    raise ValueError("This example expects the Qwen3.8-27B dense 64-layer config")
index = json.loads((path.parent / "model.safetensors.index.json").read_text())
missing = [name for name in set(index["weight_map"].values()) if not (path.parent / name).is_file()]
if missing:
    raise FileNotFoundError(f"Missing checkpoint shards: {missing}")
PY_CONFIG
RUN_ROOT="$(realpath -m -- "$RUN_ROOT")"
RUN_DIR="$(realpath -m -- "$RUN_DIR")"
mkdir -p -- "$RUN_DIR"

export TORCH_DEVICE_BACKEND_AUTOLOAD=1
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export FORCE_QWENVL_VIDEO_READER=torchcodec
export TORCHCODEC_NUM_THREADS="${TORCHCODEC_NUM_THREADS:-1}"
export VIDEO_MAX_TOKEN_NUM="${VIDEO_MAX_TOKEN_NUM:-128}"
export FPS_MAX_FRAMES="${FPS_MAX_FRAMES:-16}"
export FPS="${FPS:-1}"
# Persistent caches follow RUN_ROOT; temporary files default to local storage.
export HF_HOME="${HF_HOME:-$RUN_ROOT/cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$RUN_ROOT/cache/modelscope}"
export TMPDIR="${TMPDIR:-/tmp/training-musa-adaptor-${UID}}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$RUN_ROOT/cache/torch_extensions}"
for cache_var in HF_HOME HF_DATASETS_CACHE MODELSCOPE_CACHE TMPDIR TORCH_EXTENSIONS_DIR; do
  printf -v "$cache_var" '%s' "$(realpath -m -- "${!cache_var}")"
  mkdir -p -- "${!cache_var}"
done
# Avoid uninstalled workspace packages shadowing the installed training stack.
cd -- "$EXAMPLE_DIR"

prepare_args=(--source "$DATASET_ROOT/train.jsonl" --output "$RUN_DIR/train.jsonl")
if [[ "${DRY_RUN:-0}" != 1 ]]; then
  prepare_args+=(--check-video)
fi
"$PYTHON_BIN" - "${prepare_args[@]}" <<'PY_DATA'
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
PY_DATA
if [[ "${CHECK_ONLY:-0}" == 1 ]]; then
  echo "Data preparation/video check finished; no model weights loaded."
  exit 0
fi

cmd=("$PYTHON_BIN" -m "$CLI_MODULE" sft
  --model "$MODEL_DIR" --model_type "$MODEL" --template qwen3_8 --enable_thinking false --add_non_thinking_prefix true
  --tuner_type lora --target_modules all-linear
  --freeze_llm false --freeze_vit true --freeze_aligner true
  --lora_rank "$LORA_RANK" --lora_alpha "$LORA_ALPHA" --lora_dropout "$LORA_DROPOUT"
  --dataset "$RUN_DIR/train.jsonl" --split_dataset_ratio 0 --strict true
  --torch_dtype bfloat16 --weight_decay 0.01
  --max_length "${MAX_LENGTH:-4096}" --truncation_strategy delete
  --padding_free false --packing false --lazy_tokenize true
  --dataset_num_proc 1 --dataloader_num_workers 0 --dataloader_pin_memory false
  --dataloader_persistent_workers false
  --save_strategy epoch --logging_steps 1 --seed 42
  --output_dir "$RUN_DIR/checkpoints" --add_version false
)
# Dense hybrid model: 64 decoder layers, eight per stage at PP=8.
cmd+=(
  --bridge_backend mcore-bridge --bf16 true --finetune true --check_model false
  --tensor_model_parallel_size "$TP" --pipeline_model_parallel_size "$PP"
  --context_parallel_size 1 --sequence_parallel false
  --micro_batch_size "$MICRO_BATCH_SIZE" --global_batch_size "$GLOBAL_BATCH_SIZE"
  --attention_backend flash --vit_attn_impl sdpa
  --recompute_granularity full --recompute_method uniform --recompute_num_layers 1
  --vit_gradient_checkpointing true
  --apply_rope_fusion false --masked_softmax_fusion false
  --bias_activation_fusion false --bias_dropout_fusion false
  --gradient_accumulation_fusion false --cross_entropy_loss_fusion false
  --use_distributed_optimizer true --accumulate_allreduce_grads_in_fp32 true
  --optimizer_cpu_offload true --use_precision_aware_optimizer true
  --optimizer_offload_fraction "${OPTIMIZER_OFFLOAD_FRACTION:-0.5}"
  --overlap_grad_reduce false --overlap_param_gather false --tp_comm_overlap false
  --lr "${LEARNING_RATE:-1e-4}" --lr_warmup_fraction 0.05 --lr_decay_style cosine
  --clip_grad 1 --eval_iters 0 --report_to tensorboard
  --save_safetensors false --async_save false --save_total_limit 2
  --no_save_optim "${SAVE_ONLY_MODEL:-true}" --no_save_rng "${SAVE_ONLY_MODEL:-true}"
)
if [[ "$MAX_STEPS" == -1 ]]; then
  cmd+=(--num_train_epochs "${NUM_TRAIN_EPOCHS:-1}")
else
  # Megatron's epoch calculation would otherwise overwrite train_iters.
  cmd+=(--train_iters "$MAX_STEPS" --lr_decay_iters "$MAX_STEPS")
fi
echo "Megatron: TP=$TP PP=$PP DP=$DP global_batch=$GLOBAL_BATCH_SIZE"
cmd+=("$@")
printf 'Command: '; printf '%q ' "${cmd[@]}"; printf '\n'
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  echo "DRY_RUN: annotations checked; decoding, model loading and training not executed."
  exit 0
fi
"${cmd[@]}" 2>&1 | tee "$RUN_DIR/train.log"
