"""Keep pipeline shape metadata on the host while a peer compiles kernels."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch
from ..._engine.compat import distribution_version

_MODULE = "megatron.core.pipeline_parallel.p2p_communication"
# 0.16 adds pp_group to every shape P2POp and mtp_standalone to the caller.
# The constructor, shape protocol and _communicate AST are unchanged through
# core_v0.19.2 (4b4acac9a1d2) and core_v0.20.1 (f7aa73b; P2PCommunicator
# __init__/_communicate_shapes verified). <0.21 is an
# unreviewed-version boundary, not a known incompatibility: no core_v0.21
# tag exists on NVIDIA/Megatron-LM at audit time. See
# QWEN35_DPO_PIPELINE_2026-10-27.md for tag SHAs, caller/config review and
# device evidence.
_GATES = ("megatron-core >=0.16,<0.21",)


def _synchronous_pipeline(config: Any) -> bool:
    return (
        config.batch_p2p_comm
        and not config.overlap_p2p_comm
        and not config.use_ring_exchange_p2p
        and config.virtual_pipeline_model_parallel_size is None
        and not config.mtp_standalone
        and getattr(config, "cuda_graph_impl", None) in (None, "none")
    )


def replace_initializer(original: Any) -> Any:
    if any(
        distribution_version(name) is None
        for name in ("megatron-core", "torch", "torch-musa")
    ):
        return None
    import torch
    import torch.distributed as dist

    # torch_musa installs this namespace at runtime; upstream stubs omit it.
    torch_runtime: Any = torch
    cached_world: Any = None
    groups: dict[Any, Any] = {}

    @functools.wraps(original)
    def init(self, pp_group, config):
        nonlocal cached_world
        result = original(self, pp_group, config)
        self._training_musa_adaptor_host_shapes = None
        if not (
            dist.is_initialized()
            and "mccl" in str(dist.get_backend(pp_group)).lower()
            and pp_group.size() > 1
            and _synchronous_pipeline(config)
        ):
            return result
        world: Any = dist.group.WORLD
        if world is not cached_world:
            groups.clear()
            cached_world = world
        if pp_group not in groups:
            timeout = pp_group._get_backend(torch.device("musa")).options._timeout
            # The control group spans WORLD and the peer ranks below stay global,
            # so PP < WORLD (disjoint PP subgroups, e.g. PP=2 over 8 ranks) uses
            # this same host path. Every world rank constructs its communicator
            # before entering the schedule, so the collective group creation
            # still lines up.
            host = dist.new_group(backend="gloo", timeout=timeout)
            # The first collective on a batched-P2P group must include every
            # member. GPU shape traffic used to initialize that communicator;
            # host-only shapes no longer do. Bootstrap the PP group here
            # collectively, before any pipeline subset starts payload P2P. This
            # is required initialization, not a capability probe or a retry.
            dist.barrier(group=host)
            dist.barrier(
                group=pp_group, device_ids=[torch_runtime.musa.current_device()]
            )
            groups[pp_group] = host
        self._training_musa_adaptor_host_shapes = (world, pp_group, groups[pp_group])
        return result

    return init


def replace_shape_exchange(original: Any) -> Any:
    import torch
    import torch.distributed as dist

    @functools.wraps(original)
    def communicate_shapes(
        self, tensor_send_next, tensor_send_prev, recv_prev, recv_next
    ):
        state = getattr(self, "_training_musa_adaptor_host_shapes", None)
        if (
            state is None
            or state[0] is not dist.group.WORLD
            or state[1] is not self.pp_group
            or not _synchronous_pipeline(self.config)
        ):
            return original(
                self, tensor_send_next, tensor_send_prev, recv_prev, recv_next
            )
        host_group = state[2]
        # The same four directional messages and the same three int64 shape
        # fields as upstream, with no activation copy or CUDA synchronization.
        prev_shape = (
            torch.empty(3, dtype=torch.int64, device="cpu") if recv_prev else None
        )
        next_shape = (
            torch.empty(3, dtype=torch.int64, device="cpu") if recv_next else None
        )
        send_prev = (
            torch.tensor(tensor_send_prev.size(), dtype=torch.int64, device="cpu")
            if tensor_send_prev is not None
            else None
        )
        send_next = (
            torch.tensor(tensor_send_next.size(), dtype=torch.int64, device="cpu")
            if tensor_send_next is not None
            else None
        )
        # Match upstream _batched_p2p_ops: enqueue forward traffic before
        # backward traffic so PP=2 (where prev_rank == next_rank) pairs
        # send_next with recv_prev and send_prev with recv_next even when
        # forward and backward shapes differ.
        operations = []
        for op, tensor, peer in (
            (dist.isend, send_next, self.next_rank),
            (dist.irecv, prev_shape, self.prev_rank),
            (dist.isend, send_prev, self.prev_rank),
            (dist.irecv, next_shape, self.next_rank),
        ):
            if tensor is not None:
                operations.append(dist.P2POp(op, tensor, peer, host_group))
        if operations:
            for request in dist.batch_isend_irecv(operations):
                request.wait()
        return (
            prev_shape.tolist() if prev_shape is not None else [0, 0, 0],
            next_shape.tolist() if next_shape is not None else [0, 0, 0],
        )

    return communicate_shapes


PATCHES = (
    AttrPatch(
        id="megatron.pipeline.host-shape-init",
        target=f"{_MODULE}:P2PCommunicator.__init__",
        replace=replace_initializer,
        version_gates=_GATES,
        rationale="Pipeline shape metadata can wait for a peer's cold kernel compilation; issuing that wait as a device P2P operation can trip MUSA's watchdog.",
        strategy="At communicator construction, create/cache a WORLD-wide Gloo group for a synchronous, non-interleaved MCCL pipeline with PP > 1, including PP < WORLD subgroups. Once all peers reach its host barrier, collectively initialize that PP group's MCCL payload communicator before subset P2P. Preserve the configured timeout, reset cache across WORLD lifetimes, and leave group destruction to distributed teardown. Other topologies and CUDA graph mode remain native.",
        upstream="Megatron core_v0.15 through core_v0.20.1 constructor, shape protocol, config and schedule audited; 0.16 introduces the required explicit PP group and MTP condition, and the three target/caller methods remain unchanged through 0.19.2 and 0.20.1. See QWEN35_DPO_PIPELINE_2026-10-27.md; original device evidence is in SWIFT_NEXTVIDEO_FIX_2026-10-20.md.",
        remove_when="Remove together with host-shape-exchange after delayed-peer shape/payload and real cold-start DPO runs pass natively without watchdog failures.",
    ),
    AttrPatch(
        id="megatron.pipeline.host-shape-exchange",
        target=f"{_MODULE}:P2PCommunicator._communicate_shapes",
        replace=replace_shape_exchange,
        requires=("megatron.pipeline.host-shape-init",),
        version_gates=_GATES,
        rationale="Three-element int64 shape messages are control data, but upstream allocates them on the accelerator and synchronizes the device while waiting for the adjacent pipeline stage.",
        strategy="Preserve directional message ordering, global peer ranks, three-field shapes and return lists using CPU Gloo P2P on the WORLD-wide control group, for PP > 1 (subgroup layouts included). Leave original activation/gradient transfers and the pipeline schedule on MCCL. No tensor offload, graph suppression, kernel retries or process-wide torch replacement.",
        upstream="P2PCommunicator._communicate_shapes through core_v0.20.1 still allocates device shape tensors and synchronizes. The 0.19.2 DPO report reaches this native path because the previous <0.17 gate skips both patches. See QWEN35_DPO_PIPELINE_2026-10-27.md.",
        remove_when="Remove with host-shape-init after native delayed-peer control transfers and cold-start full DPO pass; retain original data communication and optimizer-gradient checks in the regression.",
    ),
)
