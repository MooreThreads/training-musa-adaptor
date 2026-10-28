"""Real delayed-peer shape exchange followed by untouched MCCL payloads."""

import argparse
import os
import time
from datetime import timedelta

import torch
import torch.distributed as dist
from megatron.core.model_parallel_config import ModelParallelConfig
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator

import training_musa_adaptor as adaptor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stall-seconds", type=float, default=0)
    parser.add_argument("--timeout-seconds", type=float, default=600)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    torch.musa.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("mccl", timeout=timedelta(seconds=args.timeout_seconds))
    assert dist.get_world_size() == 2
    config = ModelParallelConfig(
        pipeline_model_parallel_size=2,
        pipeline_dtype=torch.float32,
        variable_seq_lengths=True,
        batch_p2p_comm=True,
        overlap_p2p_comm=False,
    )
    comm = P2PCommunicator(dist.group.WORLD, config)
    assert (
        adaptor.is_applied("megatron.pipeline.host-shape-exchange") is not args.native
    )
    tensor = torch.full((7, 2, 8), 3.25, device="musa")
    warmup = torch.tensor([rank + 1.0], device="musa")
    dist.all_reduce(warmup)
    assert warmup.item() == 3
    print("READY", rank, time.time(), flush=True)
    if rank == 0:
        time.sleep(args.stall_seconds)
        comm.send_forward(tensor, is_last_stage=False)
        gradient = comm.recv_backward(tensor.shape, is_last_stage=False)
        torch.testing.assert_close(gradient, torch.full_like(tensor, 2), atol=0, rtol=0)
    else:
        received = comm.recv_forward(tensor.shape, is_first_stage=False)
        torch.testing.assert_close(received, tensor, atol=0, rtol=0)
        comm.send_backward(torch.full_like(tensor, 2), is_first_stage=False)
    # Simultaneous forward/backward control messages can have different shapes.
    forward = torch.full((5, 1, 8), 4.5, device="musa")
    backward = torch.full((3, 1, 8), 7.5, device="musa")
    if rank == 0:
        actual = comm.send_forward_recv_backward(
            forward, backward.shape, is_last_stage=False
        )
        torch.testing.assert_close(actual, backward, atol=0, rtol=0)
    else:
        actual = comm.send_backward_recv_forward(
            backward, forward.shape, is_first_stage=False
        )
        torch.testing.assert_close(actual, forward, atol=0, rtol=0)
    print("PASS shape protocol and MCCL payload", rank, time.time(), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
