"""Exact CPU conversion and byte transport for missing MUSA UE8M0 casts."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch


def _eligible(torch, tensor):
    return (
        type(tensor) in (torch.Tensor, torch.nn.Parameter)
        and tensor.device.type == "musa"
        and tensor.layout == torch.strided
        and not tensor.is_nested
        and not tensor.requires_grad
    )


def _require_eager(torch):
    if torch.musa.is_current_stream_capturing():
        raise RuntimeError("MUSA UE8M0 CPU conversion requires eager execution")


def _replace_to(original: Any, *, decode: bool = False) -> Any:
    import torch

    dtype = getattr(torch, "float8_e8m0fnu", None)
    if dtype is None:
        return None

    target_dtype = torch.float32 if decode else dtype

    # Tensor.to has three native overload families. Only the dtype-only
    # overload below is adapted; device/other-Tensor forms and invalid calls
    # retain the captured native parser instead of a synthetic union signature.
    @functools.wraps(original)
    def to(self, *args, **kwargs):
        target = args[0] if args else kwargs.get("dtype")
        if target is not target_dtype:
            return original(self, *args, **kwargs)
        names = ("dtype", "non_blocking", "copy")
        if (
            len(args) > 3
            or kwargs.keys() - {*names, "memory_format"}
            or set(names[: len(args)]) & kwargs.keys()
        ):
            return original(self, *args, **kwargs)
        values = dict(zip(names, args, strict=False))
        values.update(kwargs)
        memory_format = values.get("memory_format")
        if memory_format is not None and type(memory_format) is not torch.memory_format:
            return original(self, *args, **kwargs)
        if (
            values.get("dtype") is not target_dtype
            or values.get("non_blocking", False) is not False
            or type(values.get("copy", False)) is not bool
            or not _eligible(torch, self)
            or (self.dtype != dtype if decode else self.dtype == dtype)
        ):
            return original(self, *args, **kwargs)
        _require_eager(torch)
        if decode:
            host = original(self.view(torch.uint8), device="cpu").view(dtype)
            decoded = original(host, *args, **kwargs)
            return original(decoded, device=self.device)
        host = original(self, device="cpu")
        encoded = original(host, *args, **kwargs)
        payload = original(encoded.view(torch.uint8), device=self.device)
        return payload.view(dtype)

    return to


def replace_to(original: Any) -> Any:
    return _replace_to(original)


def replace_to_fp32(original: Any) -> Any:
    return _replace_to(original, decode=True)


def replace_float(original: Any) -> Any:
    import torch

    dtype = getattr(torch, "float8_e8m0fnu", None)
    if dtype is None:
        return None

    @functools.wraps(original)
    def float(self, *, memory_format=torch.preserve_format):
        if (
            not _eligible(torch, self)
            or self.dtype != dtype
            or (
                memory_format is not None
                and type(memory_format) is not torch.memory_format
            )
        ):
            return original(self, memory_format=memory_format)
        _require_eager(torch)
        host = self.view(torch.uint8).cpu().view(dtype)
        result = original(host, memory_format=memory_format)
        return result.to(device=self.device)

    return float


PATCHES: tuple[AttrPatch, ...] = (
    AttrPatch(
        id="torch.ops.ue8m0.to-cpu-conversion",
        target="torch._tensor:Tensor.to",
        replace=replace_to,
        version_gates=("torch ==2.7.1", "torch_musa ==2.7.1"),
        rationale="The vendor exposes UE8M0 dtype and raw storage but its MuDNN dtype map rejects numerical conversion to it, blocking quantization scale preparation.",
        strategy="For non-grad plain dense MUSA tensors using synchronous dtype-only to(UE8M0), use the captured CPU conversion, transfer uint8 payload bytes back and restore the real UE8M0 view. Preserve CPU rounding, layout and dtype; delegate other overloads/dtypes/devices, subclass, grad and asynchronous requests. Reject capture; no retry.",
        upstream="Tensor.to native overload contract; vendor Utils.cpp SetMUTensorDType lacks UE8M0 in kuae-release-v2.1.4/v2.1.5/v2.1.6-rc1. CPU conversion and all 256 MUSA byte encodings verified on 2.7.1; see UE8M0 record.",
        remove_when="Remove when native MUSA UE8M0 conversions preserve CPU reference bytes, edge rounding and layouts; this patch does not provide FP4/DeepGEMM compute kernels.",
    ),
    AttrPatch(
        id="torch.ops.ue8m0.float-cpu-conversion",
        target="torch._tensor:Tensor.float",
        replace=replace_float,
        version_gates=("torch ==2.7.1", "torch_musa ==2.7.1"),
        rationale="UE8M0 scale decoding through Tensor.float also reaches the unsupported MuDNN dtype map.",
        strategy="For non-grad plain dense MUSA UE8M0 only, transfer raw uint8 storage to CPU, decode through captured float and return FP32 on the original device. Preserve memory_format and native errors; reject capture and retain all other paths.",
        upstream="Tensor.float keyword-only memory_format contract and vendor SetMUTensorDType; same source audit as the paired UE8M0 conversion.",
        remove_when="Remove with the paired encoding repair after native decoding of all 256 byte patterns and original scale preparation nodes pass.",
    ),
)


def replace_copy(original: Any) -> Any:
    import torch

    binding: Any = torch._C
    overlaps = binding._overlaps
    dtype = getattr(torch, "float8_e8m0fnu", None)
    if dtype is None:
        return None

    @functools.wraps(original)
    def copy_(self, src, non_blocking=False):
        if (
            non_blocking is not False
            or not _eligible(torch, self)
            or not _eligible(torch, src)
            or self.dtype != torch.float32
            or src.dtype != dtype
            or overlaps(self, src)
        ):
            return original(self, src, non_blocking=non_blocking)
        _require_eager(torch)
        decoded = src.view(torch.uint8).cpu().view(dtype).float().to(self.device)
        return original(self, decoded, non_blocking=non_blocking)

    return copy_


PATCHES += (
    AttrPatch(
        id="torch.ops.ue8m0.copy-fp32-conversion",
        target="torch._tensor:Tensor.copy_",
        replace=replace_copy,
        version_gates=("torch ==2.7.1", "torch_musa ==2.7.1"),
        rationale="Copying UE8M0 scales into an FP32 staging buffer also enters the missing vendor dtype conversion.",
        strategy="For synchronous non-grad plain dense MUSA UE8M0 source to FP32 destination with distinct storage, decode raw bytes on CPU, move FP32 to the destination device and delegate the captured copy_. Preserve destination identity/storage/version and native broadcasting/errors. Aliased, grad, asynchronous and all other paths delegate; reject capture.",
        upstream="Tensor.copy_ src/non_blocking overload and CPU UE8M0 decoding; vendor Utils.cpp lacks UE8M0. This is numerical conversion, never raw-byte copy into FP32 storage.",
        remove_when="Remove when native UE8M0 to FP32 copy_ passes bitwise values, broadcasting, strided destination and ownership checks; no DeepGEMM compute capability is implied.",
    ),
)


PATCHES += (
    AttrPatch(
        id="torch.ops.ue8m0.to-fp32-conversion",
        target="torch._tensor:Tensor.to",
        replace=replace_to_fp32,
        version_gates=("torch ==2.7.1", "torch_musa ==2.7.1"),
        rationale="Quantization paths decode UE8M0 via Tensor.to(float32), which bypasses Tensor.float and still reaches the unsupported MuDNN dtype map.",
        strategy="For plain dense no-grad MUSA UE8M0 with the synchronous dtype-only FP32 overload, transport uint8 bytes to CPU, use captured native decoding with the original dtype/copy/memory_format arguments, and return FP32 on the source device. Device/other-Tensor/async/grad/subclass and invalid overloads delegate; capture retains the explicit eager-only boundary. No arithmetic approximation or retry.",
        upstream="Same Tensor.to overload and MUSA dtype support audit as UE8M0 encoding; HF Fp8Quantize._quantize_one calls inv_scales.to(float32). Separate ID with independent device validation.",
        remove_when="Remove when native MUSA UE8M0 to(FP32) passes all 256 byte patterns, layout/overload ownership and scale-conversion tests without CPU transport.",
    ),
)
