"""ZeRO++ quantized gradient reduction."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch


def replace_quant_reduce_fallback(original: Any) -> Any:
    import inspect

    import torch

    from ..._engine.compat import has_positional_signature

    # DS's NVTX wrapper does not set __wrapped__. Inspect the captured
    # no_grad function before specializing the underlying reduction contract.
    if (
        not hasattr(torch, "musa")
        or not inspect.isfunction(original)
        or original.__module__ != "deepspeed.utils.nvtx"
        or original.__qualname__ != "instrument_w_nvtx.<locals>.wrapped_fn"
    ):
        return None
    inner = inspect.getclosurevars(original).nonlocals.get("func")
    if not inspect.isfunction(inner):
        return None
    body = inspect.unwrap(inner)
    if not has_positional_signature(body, ("tensors", "groups")):
        return None

    from deepspeed.runtime.comm import coalesced_collectives as comm

    if not hasattr(comm, "quantizer_module") or not callable(
        getattr(comm, "reduce_scatter_coalesced", None)
    ):
        return None

    @torch.no_grad()
    def fallback(tensors, world_size):
        result = []
        for tensor in tensors:
            if tensor.dim() != 1:
                comm.logger.warning(
                    f"qgZ falls back to reduce_scatter because tensor size = {tensor.numel()} "
                    f"is not divisible by (2 * global_world_size) = {2 * world_size}. "
                    "Please consider allocating a new world to enable qgZ"
                )
            result.append(comm.reduce_scatter_coalesced([tensor])[0])
        return result

    fallback.__qualname__ = "all_to_all_quant_reduce"
    run_fallback = comm.instrument_w_nvtx(fallback)

    @functools.wraps(inner)
    def all_to_all_quant_reduce(tensors, groups):
        if (
            comm.quantizer_module is None
            and isinstance(tensors, (list, tuple))
            and tensors
            and all(
                type(t) is torch.Tensor and t.device.type == "musa" for t in tensors
            )
        ):
            world_size = comm.dist.get_world_size()
            if all(t.dim() == 1 or t.numel() % (2 * world_size) != 0 for t in tensors):
                return run_fallback(tensors, world_size)
        return original(tensors, groups)

    return all_to_all_quant_reduce


# The supported DS 0.19 integration starts at .3. Target/caller comparisons
# and the conservative release-line ceiling are recorded in the ledger.
PATCHES = (
    AttrPatch(
        id="deepspeed.zero.musa-quant-reduce-fallback",
        target="deepspeed.runtime.comm.coalesced_collectives:all_to_all_quant_reduce",
        replace=replace_quant_reduce_fallback,
        version_gates=("deepspeed >=0.19.3,<0.21",),
        rationale="ZeRO++ loads the CUDA quantizer even for batches where every tensor already takes reduce-scatter.",
        strategy="Before JIT, recognize uniform fallback batches by the upstream shape predicates. Keep one native collective per tensor in input order and delegate mixed/quantized requests intact.",
        upstream="DeepSpeed coalesced_collectives.all_to_all_quant_reduce and stage3 gradient reduction; see PATCH_LEDGER. Upper bound widened to <0.21 on 2026-12-15: nvtx.py is byte-identical across the five audited sources and the 0.20.2 coalesced_collectives change stays inside the delegation path the wrapper preserves.",
        remove_when="Upstream loads the quantizer only when required and both fallback shapes reduce correctly on MUSA.",
    ),
)
