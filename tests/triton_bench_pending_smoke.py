"""Two-rank regression: benchmarking must finish before a pending recv can finish.

Run with torchrun --standalone --nproc_per_node=2. Disable
triton.musa.autotune-current-stream in a fresh process to reproduce the original
Gloo timeout after BENCH_ENTER (the timeout bounds the communication deadlock).
"""

import os
from datetime import timedelta

import torch
import torch.distributed as dist

import training_musa_adaptor as tma

tma.install()

from triton.testing import do_bench  # noqa: E402

rank = int(os.environ["LOCAL_RANK"])
torch.musa.set_device(rank)
dist.init_process_group("nccl", timeout=timedelta(seconds=60))
host = dist.new_group(backend="gloo", timeout=timedelta(seconds=30))
x = torch.ones(1024, device=f"musa:{rank}")
buf = torch.ones_like(x)
dist.all_reduce(buf)
# P2P uses its own communicator; initialize it on BOTH peers before arranging
# the dependency cycle, otherwise even irecv cannot return on its first use.
if rank == 0:
    dist.recv(buf, src=1)
else:
    dist.send(buf, dst=0)
torch.musa.synchronize()
do_bench(lambda: x.add_(1), warmup=1, rep=1)
dist.barrier(group=host)

if rank == 0:
    request = dist.irecv(buf, src=1)
    print("BENCH_ENTER", flush=True)
    result = do_bench(lambda: x.add_(1), warmup=1, rep=1)
    assert result > 0
    print("BENCH_DONE", flush=True)
    dist.barrier(group=host)
    request.wait()
    torch.testing.assert_close(buf, torch.full_like(buf, 2))
else:
    dist.barrier(group=host)
    dist.send(buf, dst=0)
torch.musa.synchronize()
print("PASS", rank, flush=True)
dist.destroy_process_group()
