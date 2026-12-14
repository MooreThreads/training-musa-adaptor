#!/usr/bin/env bash
# Execute one generated matrix case on MUSA. Explicit action; no install or cleanup.
set -euo pipefail
unset USE_V1 FORCE_TORCHRUN NPROC_PER_NODE PYTHONPATH DISABLE_VERSION_CHECK
run_root= env_dir= case= world=1 devices=""
while (($#)); do
  case $1 in
    --run-root) run_root=${2:?missing value for $1}; shift 2;;
    --env) env_dir=${2:?missing value for $1}; shift 2;;
    --case) case=${2:?missing value for $1}; shift 2;;
    --world-size) world=${2:?missing value for $1}; shift 2;;
    --devices) devices=${2:?missing value for $1}; shift 2;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done
[[ -n $run_root && -n $env_dir && -n $case ]] || { echo 'usage: --run-root ROOT --env VENV --case NAME [--world-size 1|2|8] [--devices 0[,1,...]]' >&2; exit 2; }
[[ $world == 1 || $world == 2 || $world == 8 ]] || exit 2
config="$run_root/configs/${case}_${world}gpu.yaml"
[[ -f "$config" ]] || config="$run_root/configs/$case.yaml"
[[ -f "$config" ]] || { echo "missing config: $config" >&2; exit 2; }
devices=${devices:-${MUSA_VISIBLE_DEVICES:-}}
[[ -n "$devices" ]] || { echo "explicitly reserve devices via --devices or MUSA_VISIBLE_DEVICES" >&2; exit 2; }
[[ $devices =~ ^[0-9]+(,[0-9]+)*$ ]] || exit 2
IFS=',' read -r -a device_list <<< "$devices"
[[ ${#device_list[@]} == "$world" ]] || { echo "--devices count must equal --world-size" >&2; exit 2; }
export MUSA_VISIBLE_DEVICES="$devices"
output_dir=$("$env_dir/bin/python" - "$config" <<'PY'
import pathlib, sys
import yaml
cfg=yaml.safe_load(pathlib.Path(sys.argv[1]).read_text()) or {}
print(cfg.get("output_dir", ""))
PY
)
[[ -n "$output_dir" ]] || { echo 'config has no output_dir' >&2; exit 2; }
[[ ! -e "$output_dir" ]] || { echo "refusing existing output_dir: $output_dir" >&2; exit 2; }
export PATH="$env_dir/bin:$PATH" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export PYTHON_EXEC="$env_dir/bin/python"
if [[ $world != 1 ]]; then export NPROC_PER_NODE="$world"; fi
if [[ $case == cp ]]; then
  export USE_V1=1
  exec "$env_dir/bin/llamafactory-cli" sft "$config"
fi
exec "$env_dir/bin/llamafactory-cli" train "$config"
