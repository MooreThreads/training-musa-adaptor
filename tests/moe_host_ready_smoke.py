"""Actual MoE preprocess/count-D2H on two disjoint EP groups, one delayed peer."""

import os
import time
from datetime import timedelta

import torch
import torch.distributed as dist

import training_musa_adaptor as tma

tma.install()

from megatron.core.process_groups_config import ProcessGroupCollection  # noqa: E402
from megatron.core.transformer.moe.token_dispatcher import (  # noqa: E402
    MoEAlltoAllTokenDispatcher,
)
from megatron.core.transformer.transformer_config import TransformerConfig  # noqa: E402

rank = int(os.environ["LOCAL_RANK"])
torch.musa.set_device(rank)
dist.init_process_group("nccl", timeout=timedelta(seconds=360))
for ranks in ([0, 1, 2, 3], [4, 5, 6, 7]):
    group = dist.new_group(ranks)
    if rank in ranks:
        ep = group
for peer in range(8):
    group = dist.new_group([peer])
    if peer == rank:
        tp = group
config = TransformerConfig(
    num_layers=1,
    hidden_size=128,
    num_attention_heads=1,
    num_moe_experts=256,
    expert_model_parallel_size=4,
    moe_token_dispatcher_type="alltoall",
    moe_router_topk=8,
    moe_permute_fusion=True,
)
owner = MoEAlltoAllTokenDispatcher(
    64,
    list(range(rank % 4 * 64, (rank % 4 + 1) * 64)),
    config,
    pg_collection=ProcessGroupCollection(ep=ep, expt_tp=tp, tp_ep=ep),
)
status = {p["id"]: p["status"] for p in tma.report()["patches"]}
assert status["megatron.moe.ep-host-ready"] == "applied", status


def routing(peer, step):
    result = torch.zeros(128, 256, dtype=torch.bool)
    indices = (
        torch.arange(128)[:, None] * 8 + torch.arange(8)[None, :] + peer + step
    ) % 256
    result.scatter_(1, indices, True)
    return result


for step in range(3):
    route = routing(rank, step).to(f"musa:{rank}")
    torch.musa.current_stream().synchronize()
    if step == 1 and rank == 6:
        print("EP_READY_DELAY 210", flush=True)
        time.sleep(210)
    counts = owner.preprocess(route)
    counts = owner._maybe_dtoh_and_synchronize("before_permutation_1", counts)
    counts = owner._maybe_dtoh_and_synchronize("before_ep_alltoall", counts)
    all_counts = torch.stack(
        [routing(p, step).sum(0) for p in range(rank // 4 * 4, rank // 4 * 4 + 4)]
    )
    local = slice(rank % 4 * 64, (rank % 4 + 1) * 64)
    torch.testing.assert_close(counts, all_counts[:, local].sum(0))
    torch.testing.assert_close(
        torch.as_tensor(owner.input_splits),
        routing(rank, step).sum(0).reshape(4, 64).sum(1),
    )
    torch.testing.assert_close(
        torch.as_tensor(owner.output_splits), all_counts[:, local].sum(1)
    )
print(f"EP_READY_PASS {rank}", flush=True)
dist.destroy_process_group()
