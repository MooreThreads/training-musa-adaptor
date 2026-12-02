"""Retain nested buffers in the native auto-placement work queue."""

from __future__ import annotations

import functools
import inspect
from typing import Any

from ..._engine import AttrPatch

# HF targets/callers match v5.16.1; public Torch operations and unchanged
# DeepSpeed partitioner re-audited on the 2.9.0.post1 image. <2.9.1 remains
# a conservative review boundary; see IMAGE_VERSION_GATE_AUDIT_2026-10-19.md.


def _complete_queue(model: Any, result: Any) -> Any:
    import torch

    if (
        not isinstance(model, torch.nn.Module)
        or getattr(model, "is_quantized", False)
        or getattr(model, "hf_quantizer", None) is not None
        or getattr(model, "_no_placement_params", None)
    ):
        return result
    # Do not override custom enumeration or shared-buffer placement semantics.
    pending = [model]
    seen = set()
    buffer_ids = set()
    nonpersistent = []
    while pending:
        module = pending.pop()
        if id(module) in seen:
            return result
        seen.add(id(module))
        for method in (
            "named_children",
            "named_parameters",
            "named_buffers",
            "named_modules",
            "modules",
        ):
            if method in vars(module) or inspect.getattr_static(
                type(module), method
            ) is not getattr(torch.nn.Module, method):
                return result
        if getattr(module, "_hf_hook", None) is not None:
            return result
        for value in module._buffers.values():
            if value is None:
                continue
            if (
                type(value) is not torch.Tensor
                or value.layout != torch.strided
                or value.is_nested
                or id(value) in buffer_ids
            ):
                return result
            buffer_ids.add(id(value))
        pending.extend(child for child in module._modules.values() if child is not None)
    devices, memory, main, gpus, sizes, ties, no_split, entries = result
    for prefix, module in model.named_modules():
        for name in module._non_persistent_buffers_set:
            if module._buffers.get(name) is not None:
                key = f"{prefix}.{name}" if prefix else name
                if key not in sizes:
                    return result
                nonpersistent.append((key, sizes[key]))
    capacities = [value for key, value in memory.items() if key != "disk"]
    if capacities and all(type(value) is int for value in capacities):
        largest = max(capacities)
        for name, size in nonpersistent:
            if size > largest:
                raise ValueError(
                    f"Non-persistent buffer {name!r} requires {size} bytes, exceeding every execution-device "
                    f"budget (largest {largest}); a disk mapping cannot avoid materializing this buffer."
                )
    changed = False

    def expand(items):
        nonlocal changed
        flat = []
        for name, module in items:
            if (
                isinstance(module, torch.nn.Module)
                and type(module).__name__ not in no_split
            ):
                children = list(module.named_children())
                if children:
                    buffers = list(module.named_buffers(recurse=False))
                    changed = changed or bool(buffers)
                    placement_children: list[tuple[str, Any]] = [
                        *module.named_parameters(recurse=False),
                        *children,
                        *buffers,
                    ]
                    flat.extend(
                        expand(
                            [
                                (f"{name}.{key}", value)
                                for key, value in placement_children
                            ]
                        )
                    )
                    continue
            flat.append((name, module))
        return flat

    flat = expand(entries)
    # Keep the original metadata objects and native planner; only the queue changes.
    return (*result[:-1], flat) if changed else result


def _native(original: Any, module: str) -> bool:
    return (
        inspect.isfunction(original)
        and inspect.unwrap(original) is original
        and original.__module__ == module
        and original.__name__ == "_init_infer_auto_device_map"
    )


def replace_hf_init(original: Any) -> Any:
    if not _native(original, "transformers.integrations.accelerate"):
        return None

    @functools.wraps(original)
    def initialize(
        model,
        max_memory=None,
        no_split_module_classes=None,
        tied_parameters=None,
        hf_quantizer=None,
    ):
        result = original(
            model, max_memory, no_split_module_classes, tied_parameters, hf_quantizer
        )
        return _complete_queue(model, result) if hf_quantizer is None else result

    return initialize


def replace_accelerate_init(original: Any) -> Any:
    if not _native(original, "accelerate.utils.modeling"):
        return None

    @functools.wraps(original)
    def initialize(
        model,
        max_memory=None,
        no_split_module_classes=None,
        dtype=None,
        special_dtypes=None,
    ):
        result = original(
            model, max_memory, no_split_module_classes, dtype, special_dtypes
        )
        return _complete_queue(model, result)

    return initialize


PATCHES: tuple[AttrPatch, ...] = (
    AttrPatch(
        id="transformers.loading.nested-buffer-work-queue",
        target="transformers.integrations.accelerate:_init_infer_auto_device_map",
        replace=replace_hf_init,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "accelerate >=1.12,<1.17",
        ),
        rationale="Native auto placement loses direct buffers when splitting nested modules and can exceed explicit memory budgets.",
        strategy="For ordinary unquantized module trees, expand splittable queue entries into parameters, children and buffers before native planning; retain no-split modules and all original metadata. Reject a nonpersistent buffer larger than every normalized execution-device budget. Shared buffers/modules, custom enumeration, existing dispatch hooks and no-placement policies retain the original path. No model/tensor copies or mutation and no budget increases.",
        upstream="HF5.15.1/5.16.1/5.17.0 initializer/recursive-split contracts and actual GPTBigCode budget counterexample; accelerate initializer signature stable through 1.16.0 (wheels 1.12.0-1.14.0; _init_infer_auto_device_map symbol-identical v1.15.0-v1.16.0 and the installed 1.16.0 matches the tag).",
        remove_when="Remove when native planning retains nested buffers and original GPTBigCode loading respects real CPU/GPU residency and infeasible-budget rejection without queue completion.",
    ),
    AttrPatch(
        id="transformers.loading.accelerate-buffer-work-queue",
        target="accelerate.utils.modeling:_init_infer_auto_device_map",
        replace=replace_accelerate_init,
        version_gates=("accelerate >=1.12,<1.17",),
        rationale="Accelerate's planner used by the existing BFS fallback has the same nested-buffer omission.",
        strategy="Apply the same stateless queue completion at Accelerate's own initializer; preserve dtype/special_dtypes sizing, native tie groups, fallback allocation and original errors. Independently selectable; no hidden dependency on the HF patch.",
        upstream="Accelerate1.10-1.12 initializer and recursive-split source audit; signature identical through 1.16.0 (wheels 1.12.0-1.14.0; _init_infer_auto_device_map symbol-identical v1.15.0-v1.16.0, installed 1.16.0 matches the tag; 1.14 normalizes no-split entries internally while the wrapper still calls the original); MUSA2.7.1 runtime validation.",
        remove_when="Remove when Accelerate natively includes nested buffers with equivalent residency, alias and budget contracts.",
    ),
)


def replace_bool_size(original: Any) -> Any:
    import torch

    if (
        not inspect.isfunction(original)
        or inspect.unwrap(original) is not original
        or original.__module__ != "accelerate.utils.modeling"
        or original.__name__ != "dtype_byte_size"
    ):
        return None

    @functools.wraps(original)
    def size(dtype):
        return 1 if dtype is torch.bool else original(dtype)

    return size


PATCHES += (
    AttrPatch(
        id="transformers.loading.accelerate-bool-storage-size",
        target="accelerate.utils.modeling:dtype_byte_size",
        replace=replace_bool_size,
        rebind_prefixes=("accelerate.utils",),
        version_gates=("accelerate >=1.12,<1.17",),
        rationale="Accelerate estimates torch.bool as one eighth of a byte although Torch bool tensors occupy one byte per element, undercounting causal-mask buffers.",
        strategy="Return the real byte size for the exact torch.bool dtype; delegate every other dtype and error to the captured function. Do not change packed INT2/INT4 or FP8 accounting.",
        upstream="Accelerate1.10/1.11/1.12 dtype_byte_size returns 1/8 for bool; actual Torch2.7.1 bool element_size is 1. Bool branch unchanged through 1.16.0: the float8 size list widened in 1.14, and v1.16.0 replaces the trailing bit-size regex with dtype.itemsize, which torch.bool never reaches because the explicit bool branch precedes it (full-source audit; installed 1.16.0 matches the tag).",
        remove_when="Remove when native Accelerate bool sizing agrees with Tensor.element_size and the recorded placement budgets remain respected without the repair.",
    ),
)
