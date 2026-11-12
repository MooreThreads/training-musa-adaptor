"""Byte-exact FP8 .dat transport for Accelerate's NumPy-based offloader."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch

# Accelerate offload.py is byte-identical in wheels 1.12.0-1.14.0; 1.15.0 adds
# native FP8 branches (uint8 view + dtype-name restore) that fix the original
# problem, so >=1.15 is excluded with cause. Byte views and offload callers
# are also audited on torch/MUSA 2.9.0.post1 (IMAGE_VERSION_GATE_AUDIT_2026-10-19.md).
_NAMES = (
    "float8_e4m3fn",
    "float8_e5m2",
    "float8_e4m3fnuz",
    "float8_e5m2fnuz",
    "float8_e8m0fnu",
)


def replace_reader(original: Any) -> Any:
    import torch

    dtypes = {name: getattr(torch, name) for name in _NAMES if hasattr(torch, name)}

    @functools.wraps(original)
    def load(weight_file, weight_info):
        if (
            type(weight_info) is not dict
            or not isinstance(weight_info.get("dtype"), str)
            or weight_info.get("dtype") not in dtypes
        ):
            return original(weight_file, weight_info)
        info = dict(weight_info)
        info["dtype"] = "uint8"
        return original(weight_file, info).view(dtypes[weight_info["dtype"]])

    return load


def replace_writer(original: Any) -> Any:
    import torch

    names = {getattr(torch, name): name for name in _NAMES if hasattr(torch, name)}

    @functools.wraps(original)
    def offload(weight, weight_name, offload_folder, index=None):
        if (
            type(weight) not in (torch.Tensor, torch.nn.Parameter)
            or weight.dtype not in names
            or weight.layout != torch.strided
            or weight.is_nested
            or weight.requires_grad
            or weight.numel() == 0
            or (index is not None and type(index) is not dict)
        ):
            return original(weight, weight_name, offload_folder, index=index)
        # The native implementation owns file I/O and its errors. Publish
        # caller metadata only after it has successfully written the bytes.
        temporary: dict[str, Any] | None = {} if index is not None else None
        original(weight.view(torch.uint8), weight_name, offload_folder, index=temporary)
        if index is not None and temporary is not None:
            entry = temporary[weight_name]
            entry["dtype"] = names[weight.dtype]
            index[weight_name] = entry
        return index

    return offload


PATCHES = (
    AttrPatch(
        id="transformers.fp8.offload-read-bytes",
        target="accelerate.utils.offload:load_offloaded_weight",
        replace=replace_reader,
        rebind_prefixes=("accelerate.utils",),
        version_gates=(
            "accelerate >=1.12,<1.15",
            "torch >=2.7.1,<2.9.1,!=2.8.*",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="NumPy cannot map FP8 dtype names, preventing Accelerate from restoring byte-backed FP8 .dat weights.",
        strategy="For a plain FP8 metadata dict, call the captured reader with a copied uint8 dtype descriptor and reinterpret its result as the real FP8 dtype. Preserve scalar shape, payload bits, caller metadata and I/O errors. Other metadata/dtypes delegate.",
        upstream="Accelerate offload_weight/load_offloaded_weight and utility import aliases; offload.py byte-identical in wheels 1.12.0-1.14.0, 1.15.0 restores FP8 natively (excluded with cause); all-byte round trips in FP8 .dat record.",
        remove_when="Remove when native Accelerate .dat FP8 round trips preserve all payload bits and metadata without the uint8 bridge.",
    ),
    AttrPatch(
        id="transformers.fp8.offload-write-bytes",
        target="accelerate.utils.offload:offload_weight",
        replace=replace_writer,
        requires=("transformers.fp8.offload-read-bytes",),
        rebind_prefixes=("accelerate.utils",),
        version_gates=(
            "accelerate >=1.12,<1.15",
            "torch >=2.7.1,<2.9.1,!=2.8.*",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="Accelerate offload_weight calls Tensor.numpy(), which rejects FP8 weights even before file writing.",
        strategy="For plain nonempty dense no-grad FP8 tensors and a plain dict/None index, serialize a uint8 view through the native writer and retain the true FP8 dtype tag. Commit metadata only after successful I/O. Reader is an explicit same-module prerequisite; unsupported inputs and errors are not retried.",
        upstream="Same audited .dat format and import aliases as the paired reader; CPU staging is part of MUSA offload.",
        remove_when="Remove with the paired reader after native FP8 serialization and all-byte fresh-process recovery pass.",
    ),
)
