#!/usr/bin/env bash
# Multi-node NVIDIA CUDA (e.g. 2x H20) launcher for vit_bubble run_spec.json files.
# Usage:
#   bash run_cuda_node.sh /path/to/run/run_spec.json 0   # on node 0
#   bash run_cuda_node.sh /path/to/run/run_spec.json 1   # on node 1
#
# Optional network overrides (passed through if exported by caller):
#   NCCL_SOCKET_IFNAME, GLOO_SOCKET_IFNAME, NCCL_IB_HCA, NCCL_IB_GID_INDEX, NCCL_DEBUG

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <run_spec.json> <node_rank>" >&2
    exit 2
fi

SPEC="$1"
NODE_RANK="$2"
NNODES="${NNODES:-2}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

PYTHON_BIN=$(python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); print(s.get("python_bin") or "python3")' "$SPEC")
ENV_SCRIPT=$(python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); print(s.get("env_script") or "")' "$SPEC")

if [[ -n "$ENV_SCRIPT" ]]; then
    # shellcheck disable=SC1090
    source "$ENV_SCRIPT"
fi
ulimit -l unlimited 2>/dev/null || true

export VB_BACKEND=cuda
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

"$PYTHON_BIN" - "$SPEC" "$NODE_RANK" "$PYTHON_BIN" "$NNODES" "$NPROC_PER_NODE" << "PY"
import json
import os
import pathlib
import socket
import subprocess
import sys

spec = json.loads(pathlib.Path(sys.argv[1]).read_text())
node_rank = int(sys.argv[2])
python_bin = sys.argv[3]
nnodes = int(sys.argv[4])
nproc_per_node = int(sys.argv[5])

env = dict(os.environ)
env.update(spec["environment"])
env["VB_BACKEND"] = "cuda"

for dkey in ("TMP", "TEMP", "TMPDIR", "TRITON_CACHE_DIR", "UV_CACHE_DIR", "DCVLM_TRACE_LOCAL"):
    val = env.get(dkey)
    if val:
        pathlib.Path(val).mkdir(parents=True, exist_ok=True)

host = socket.gethostname()
env["PYTHONPATH"] = os.pathsep.join(spec["pythonpath"] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
env["MEGATRON_LM_PATH"] = spec.get("megatron_lm", spec["pythonpath"][3])

cmd = [
    "timeout",
    "--signal=TERM",
    "--kill-after=30s",
    f"{os.environ.get('RUN_TIMEOUT_S', '28800')}s",
    python_bin,
    "-m",
    "torch.distributed.run",
    f"--nnodes={nnodes}",
    f"--nproc_per_node={nproc_per_node}",
    f"--node_rank={node_rank}",
    f"--master_addr={spec['master_addr']}",
    f"--master_port={spec['master_port']}",
    *spec["arguments"],
]

out_dir = pathlib.Path(spec["output"])
out_dir.mkdir(parents=True, exist_ok=True)
log_path = out_dir / f"train.node{node_rank}.log"
with log_path.open("wb") as logf:
    res = subprocess.run(cmd, env=env, cwd=spec["bridge"], stdout=logf, stderr=subprocess.STDOUT)

(out_dir / f"done.node{node_rank}.json").write_text(
    json.dumps({"node_rank": node_rank, "host": host, "returncode": res.returncode, "backend": "cuda"}) + "\n"
)
sys.exit(res.returncode)
PY
