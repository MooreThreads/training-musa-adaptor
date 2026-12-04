#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 --config <VLM recipe.yaml> [--dotted.key value ...]"
    echo "Set NPROC_PER_NODE to the number of local devices (default: 1)."
}
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    --config|-c) [[ -f "${2:-}" ]] || { usage >&2; exit 2; } ;;
    *) usage >&2; exit 2 ;;
esac

example_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=0
export TORCHADA_FORCE_CUDA_AVAILABLE=0
export TORCHADA_DISABLE_OP_OVERRIDE_multinomial=1
export PYTHONDONTWRITEBYTECODE=1
exec "${PYTHON:-python3}" -m torch.distributed.run --standalone \
    --nproc-per-node="${NPROC_PER_NODE:-1}" "$example_dir/vlm_worker.py" "$@"
