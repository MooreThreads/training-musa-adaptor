"""Bound MCCL's device wait by rendezvousing EP ranks before count gathering."""

from __future__ import annotations

import functools
import inspect
from typing import Any

from ..._engine import AttrPatch
from ..._engine.compat import distribution_version

_MODULE = "megatron.core.transformer.moe.token_dispatcher"


def replace_preprocess(original: Any) -> Any:
    if getattr(original, "__module__", None) != _MODULE or any(
        distribution_version(name) is None for name in ("megatron-core", "torch-musa")
    ):
        return None
    import torch
    import torch.distributed as dist

    cached_world = None
    groups: dict[Any, Any] = {}

    @functools.wraps(original)
    def preprocess(self, routing_map):
        nonlocal cached_world
        if not (
            torch.is_tensor(routing_map)
            and routing_map.device.type == "musa"
            and self.tp_size == 1
            and self.ep_size > 1
            and not self.drop_and_pad
            and self.config.cuda_graph_impl == "none"
            and dist.is_initialized()
            and "mccl" in str(dist.get_backend(self.tp_ep_group)).lower()
        ):
            return original(self, routing_map)
        world = dist.group.WORLD
        if world is not cached_world:
            groups.clear()
            cached_world = world
        group = self.tp_ep_group
        if group not in groups:
            timeout = group._get_backend(torch.device("musa")).options._timeout
            # Pipeline stages reach this point independently. Only members of
            # this disjoint EP subgroup participate; a WORLD barrier deadlocks
            # 1F1B. Distributed teardown owns the extra control group.
            groups[group] = dist.new_group(
                ranks=dist.get_process_group_ranks(group),
                backend="gloo",
                timeout=timeout,
                use_local_synchronization=True,
            )
        # With a peer compiling for ~195s, even an initialized small int64
        # MCCL all-gather can remain stuck after the peer arrives. Keep that
        # wait on the host. All tensor math, count gathering, expert payloads
        # and autograd remain in the captured native method.
        dist.barrier(group=groups[group])
        return original(self, routing_map)

    if inspect.signature(original, follow_wrapped=False) != inspect.signature(
        preprocess, follow_wrapped=False
    ):
        return None
    return preprocess


PATCHES = (
    AttrPatch(
        id="megatron.moe.ep-host-ready",
        target=f"{_MODULE}:MoEAlltoAllTokenDispatcher.preprocess",
        replace=replace_preprocess,
        version_gates=("megatron-core >=0.19,<0.20", "torch_musa >=2.9.0,<2.10.0"),
        rationale="On the verified MCCL stack, an EP peer spending 210s on the host leaves count all-gather/D2H stuck even after it joins. Driver dumps identify MUSA_ERROR_LAUNCH_TIMEOUT/ContextSwitchTimeout in mcclKernel_AllGather_RING_SIMPLE. First GDN backward JIT creates this skew in 122B PP=2/EP=4.",
        strategy="For eager MUSA alltoall dispatch without capacity padding, expert TP=1 and EP>1, rendezvous only the EP members on Gloo before native preprocess. Cache control groups by WORLD and native group identity. Preserve native count math, activation/gradient collectives and errors; no world barrier or tensor transfer added.",
        upstream="Megatron core_v0.18.0 ba7b5ebc, core_v0.19.0 5be96267 and core_v0.19.2 4b4acac9 dispatcher/preprocess and MoELayer callers audited. 0.19.0/0.19.2 files are byte-identical to the installed source; runtime enablement is conservatively limited to the verified 0.19.2/MUSA build, not a claim of incompatibility in the other audited releases. See GDN_122B_AUTOTUNE_DEADLOCK_2026-10-29.md.",
        remove_when="Remove when the native EP count path survives delayed peers without host rendezvous; verify delayed subgroup metadata plus cold-JIT 122B backward, gradients and checkpoint continuation without this patch.",
    ),
)
