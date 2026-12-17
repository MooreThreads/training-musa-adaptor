#!/usr/bin/env bash
# Multi-node MTT S5000 launcher for vit_bubble run_spec.json files.
# Usage:
#   bash run_node.sh /path/to/run/run_spec.json 0   # on node 0
#   bash run_node.sh /path/to/run/run_spec.json 1   # on node 1

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <run_spec.json> <node_rank>" >&2
    exit 2
fi

SPEC="$1"
NODE_RANK="$2"
NNODES="${NNODES:-2}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

PYTHON_BIN=$(python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); print(s.get("python_bin","python3"))' "$SPEC")
ENV_SCRIPT=$(python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); print(s.get("env_script",""))' "$SPEC")

source "$ENV_SCRIPT"
ulimit -l unlimited 2>/dev/null || true

export MCCL_SOCKET_IFNAME=${MCCL_SOCKET_IFNAME:-bond0}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-bond0}
export MCCL_IB_HCA=${MCCL_IB_HCA:-^=mlx5_0,mlx5_1,mlx5_bond_0}
export MCCL_BUFFSIZE=${MCCL_BUFFSIZE:-1048576}
export MCCL_IB_GID_INDEX=${MCCL_IB_GID_INDEX:-3}
export MCCL_IB_TC=${MCCL_IB_TC:-136}
export MCCL_IB_TIMEOUT=${MCCL_IB_TIMEOUT:-20}
export MCCL_IB_RETRY_CNT=${MCCL_IB_RETRY_CNT:-7}
export MCCL_CROSS_NIC=${MCCL_CROSS_NIC:-0}
export MCCL_NET_SHARED_BUFFERS=${MCCL_NET_SHARED_BUFFERS:-0}
export MCCL_CHECK_POINTERS=${MCCL_CHECK_POINTERS:-0}
export MCCL_DEBUG=${MCCL_DEBUG:-WARN}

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

for dkey in ("TMP", "TEMP", "TMPDIR", "TRITON_CACHE_DIR", "UV_CACHE_DIR", "DCVLM_TRACE_LOCAL"):
    val = env.get(dkey)
    if val:
        pathlib.Path(val).mkdir(parents=True, exist_ok=True)

host = socket.gethostname()
gdr_off = env.get("MCCL_GDR_OFF_HOSTS", "").split()
if host in gdr_off:
    env["MCCL_NET_GDR_LEVEL"] = "LOC"

env["PYTHONPATH"] = os.pathsep.join(spec["pythonpath"] + [env.get("PYTHONPATH", "")])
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
log_path = out_dir / f"train.node{node_rank}.log"
with log_path.open("wb") as logf:
    res = subprocess.run(cmd, env=env, cwd=spec["bridge"], stdout=logf, stderr=subprocess.STDOUT)

(out_dir / f"done.node{node_rank}.json").write_text(
    json.dumps({"node_rank": node_rank, "host": host, "returncode": res.returncode}) + "\n"
)
sys.exit(res.returncode)
PY
