#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 --config <LLM/VLM MoE recipe.yaml> [--dispatcher torch|deepep] [--experts-backend torch|torch_mm] [--mate-grouped-mm] [--preflight] [--dotted.key value ...]"
    echo "Set NPROC_PER_NODE to the number of local devices (default: 1)."
}

preflight=0
has_config=0
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
    case "${args[$i]}" in
        -h|--help) usage; exit 0 ;;
        --preflight) preflight=1 ;;
        --config|-c)
            if ((i + 1 < ${#args[@]})) && [[ -f "${args[$((i + 1))]}" ]]; then
                has_config=1
            else
                usage >&2; exit 2
            fi
            ;;
        --config=*)
            cfg=${args[$i]#*=}
            [[ -f "$cfg" ]] && has_config=1 || { usage >&2; exit 2; }
            ;;
    esac
done
if ((has_config == 0)); then
    usage >&2
    exit 2
fi

example_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
python_cmd=${PYTHON:-python3}
python_exe=$(command -v -- "$python_cmd" || true)
if [[ -z "$python_exe" ]]; then
    echo "Python interpreter not found: $python_cmd" >&2
    exit 2
fi
if [[ "$python_exe" != /* ]]; then
    python_exe="$PWD/$python_exe"
fi
nproc=${NPROC_PER_NODE:-1}

export TRAINING_MUSA_ADAPTOR_AUTOLOAD=0
export TORCHADA_FORCE_CUDA_AVAILABLE=0
export TORCHADA_DISABLE_OP_OVERRIDE_multinomial=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONSAFEPATH=1
export PYTHON_EXEC="$python_exe"

if ((preflight == 1)); then
    WORLD_SIZE="$nproc" LOCAL_WORLD_SIZE="$nproc" \
        exec "$python_exe" -B "$example_dir/moe_worker.py" "$@"
fi
exec "$python_exe" -B -m torch.distributed.run --standalone \
    --nproc-per-node="$nproc" "$example_dir/moe_worker.py" "$@"
