"""Run the DeepSpeed 0.19.9 folded GLM gradient reference under two-node torchrun."""

import argparse
import os
import sys
from pathlib import Path

import deepspeed
import torch


def run(stage):
    root = Path(deepspeed.__file__).resolve().parents[1] / "tests"
    sys.path[:0] = [str(root), str(root / "unit" / "v1")]
    from moe.test_autoep_autotp_sharded_attention import _check_folded_matches_reference

    torch.musa.set_device(int(os.environ["LOCAL_RANK"]))
    deepspeed.init_distributed(dist_backend="mccl", auto_mpi_discovery=False)
    assert torch.distributed.get_world_size() == 4
    _check_folded_matches_reference(
        tp_size=4, ep_size=4, zero_stage=stage, zero_init=False
    )
    print(f"PASS TP4 EP4 stage={stage} rank={torch.distributed.get_rank()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=int, choices=(2, 3))
    try:
        run(parser.parse_args().stage)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
