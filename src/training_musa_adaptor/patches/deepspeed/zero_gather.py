"""ZeRO-3 gathered parameter ownership."""

from __future__ import annotations

from typing import Any, cast

from ..._engine import AttrPatch


def replace_gathered_parameter_depth(original: Any) -> Any:
    """Publish actual outer ownership for the existing HF gather filters."""
    import torch

    from ..._engine.compat import module_source_contains

    if (
        not hasattr(torch, "musa")
        or not isinstance(original, type)
        or original.__module__ != "deepspeed.runtime.zero.partition_parameters"
        or getattr(original, "_tma_depth_tracking", False)
    ):
        return None
    missing = object()
    marker = "_ds_z3_gathered_param_context_depth"
    if module_source_contains(original.__module__, marker) is not False:
        return None

    class GatheredParameters(original):
        _tma_depth_tracking = True

        def __enter__(self):
            result = super().__enter__()
            marked = []
            if self.enabled:
                for parameter in self.params:
                    if (
                        type(parameter) not in (torch.Tensor, torch.nn.Parameter)
                        or parameter.device.type != "musa"
                    ):
                        continue
                    old: Any = getattr(parameter, marker, missing)
                    if old is not missing and type(old) is not int:
                        continue
                    depth = 1 if old is missing else cast(int, old) + 1
                    setattr(parameter, marker, depth)
                    marked.append((parameter, old, depth))
            if not hasattr(self, "_tma_depth_scopes"):
                self._tma_depth_scopes = []
            self._tma_depth_scopes.append(marked)
            return result

        def __exit__(self, *exc):
            try:
                return super().__exit__(*exc)
            finally:
                scopes = getattr(self, "_tma_depth_scopes", [])
                marked = scopes.pop() if scopes else ()
                for parameter, old, depth in reversed(marked):
                    current = getattr(parameter, marker, missing)
                    if type(current) is int and current == depth:
                        if old is missing:
                            delattr(parameter, marker)
                        else:
                            setattr(parameter, marker, old)

    GatheredParameters.__module__ = original.__module__
    GatheredParameters.__qualname__ = original.__qualname__
    GatheredParameters.__doc__ = original.__doc__
    return GatheredParameters


PATCHES = (
    AttrPatch(
        id="deepspeed.zero3.gather-ownership-depth",
        target="deepspeed.runtime.zero.partition_parameters:GatheredParameters",
        replace=replace_gathered_parameter_depth,
        rebind_prefixes=("deepspeed.runtime.zero",),
        version_gates=("deepspeed >=0.19.3,<0.20",),
        rationale="HF initialization filters inspect outer-gather depth, but the installed DS fork never publishes it. A nested initializer repartitions a logically nonempty parameter, and the outer broadcast returns None for its now-empty shard.",
        strategy="Subclass the native context without changing its constructor, gather, broadcast or partition operations. Mark plain MUSA parameters only after a successful enter so existing audited HF initializer filters avoid overlapping gathers; restore owned depth on exit, including exceptions. Preserve CPU/subclass inputs and third-party marker writes. This does not suppress None handles or make arbitrary nested native contexts safe.",
        upstream="DS vendor 3791c4da and d9080f7f GatheredParameters init/enter/exit are AST-identical and omit _ds_z3_gathered_param_context_depth; HF zero_init and zero_init_shapes already read that marker. ColPali diagnostic: logical ds_numel=32, ds_shape=(1,1,32), but data is shape(0) at outer exit. Upstream 0.19.7/0.19.8/0.19.9 sdists ship the complete DS_Z3 depth machine (DS_Z3_GATHERED_PARAM_CONTEXT_DEPTH_ATTR constant plus GatheredParameters enter/exit/del depth bookkeeping, line-for-line identical across the three), and the installed editable 0.19.9 tree matches the sdist, so the factory marker probe declines there (live status skipped); transformers 5.17.0 no longer reads the marker anywhere. Upstream 0.19.3-0.19.6 ownership of the machine is unverified, so the gate keeps the conservative <0.20 boundary and the source-fingerprint probe stays authoritative; retirement candidate pending a disabled-patch reproduction.",
        remove_when="Remove after the vendor context supplies compatible outer ownership and all recorded initialization/resize nodes pass with correct two-rank gathered values and repartitioning without this marker bridge.",
    ),
)
