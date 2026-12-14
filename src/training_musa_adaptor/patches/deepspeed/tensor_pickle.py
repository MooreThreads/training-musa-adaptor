"""Pickle identity of the torchada tensor factory captured by ZeRO."""

from __future__ import annotations

import sys
from typing import Any

from ..._engine import HookPatch

_tensor_name_binding: tuple[Any, str] | None = None


def repair_tensor_pickle_name() -> bool:
    """Keep the wrapper object already registered with torchada/JIT."""
    from types import FunctionType

    import torch

    global _tensor_name_binding
    if _tensor_name_binding is not None:
        return True
    adapter = sys.modules.get("torchada._patch")
    factory = getattr(adapter, "_wrap_factory_function", None)
    fn = torch.tensor
    if (
        not isinstance(factory, FunctionType)
        or not isinstance(fn, FunctionType)
        or fn.__code__ not in factory.__code__.co_consts
        or fn.__module__ != "torch"
        or fn.__name__ != "tensor"
        or fn.__qualname__ != "_VariableFunctionsClass.tensor"
        or getattr(fn, "__wrapped__", None) is not torch._C._VariableFunctions.tensor
    ):
        return False
    old = fn.__qualname__
    fn.__qualname__ = "tensor"
    _tensor_name_binding = fn, old
    return True


def restore_tensor_pickle_name() -> None:
    global _tensor_name_binding
    if _tensor_name_binding is not None:
        fn, old = _tensor_name_binding
        if fn.__qualname__ == "tensor":
            fn.__qualname__ = old
        _tensor_name_binding = None


PATCHES = (
    HookPatch(
        id="deepspeed.tensor-factory.pickle-name",
        trigger="deepspeed.runtime.zero.partition_parameters",
        run=repair_tensor_pickle_name,
        undo=restore_tensor_pickle_name,
        version_gates=("torchada >=0.1.112,<0.1.122",),
        rationale="Forkserver cannot pickle the translated torch.tensor function passed as a DeepSpeed worker argument.",
        strategy="Correct the qualified name of the identified torchada tensor wrapper in place before ZeRO snapshots it; restore the previous name if still owned.",
        upstream="torchada 0.1.109-121 _wrap_factory_function and apply_patches (unchanged in 0.1.121, 0a6cdb2); DeepSpeed snapshots _orig_torch_tensor at partitioner import.",
        remove_when="The published torch.tensor callable round-trips through pickle in a fresh translated worker.",
    ),
)
