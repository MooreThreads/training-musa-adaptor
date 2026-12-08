"""Exact conversions and byte transport for missing MUSA UE8M0 operations."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch, HookPatch
from ...backends import musa_available

# 2.7.1 and 2.9.0.post1 targets/callers audited; no torch_musa 2.8 line.
# <2.9.1 is an unaudited-release boundary, not a known incompatibility.
# Evidence: docs/PATCH_LEDGER.md, image version-gate audit round.


def _eligible(torch, tensor):
    nn_mod = getattr(torch, "nn", None)
    param_type = getattr(nn_mod, "Parameter", None)
    t_type = type(tensor)
    return (
        (t_type is torch.Tensor or (param_type is not None and t_type is param_type))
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
        # Ordinary dtype conversions must not trace the eager-only UE8M0
        # overload parser (Dynamo cannot reconstruct its dict_keys operations).
        if (
            target is not target_dtype
            or not _eligible(torch, self)
            or (self.dtype != dtype if decode else self.dtype == dtype)
        ):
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


PATCHES: tuple[AttrPatch | HookPatch, ...] = (
    AttrPatch(
        id="torch.ops.ue8m0.to-cpu-conversion",
        target="torch._tensor:Tensor.to",
        replace=replace_to,
        version_gates=("torch_musa >=2.7.1,<2.10.0",),
        rationale="The vendor exposes UE8M0 dtype and raw storage but its MuDNN dtype map rejects numerical conversion to it, blocking quantization scale preparation.",
        strategy="For non-grad plain dense MUSA tensors using synchronous dtype-only to(UE8M0), use the captured CPU conversion, transfer uint8 payload bytes back and restore the real UE8M0 view. Preserve CPU rounding, layout and dtype; delegate other overloads/dtypes/devices, subclass, grad and asynchronous requests. Reject capture; no retry.",
        upstream="Tensor.to native overload contract; vendor Utils.cpp SetMUTensorDType lacks UE8M0 in kuae-release-v2.1.4/v2.1.5/v2.1.6-rc1. CPU conversion and all 256 MUSA byte encodings verified on 2.7.1; see UE8M0 record.",
        remove_when="Remove when native MUSA UE8M0 conversions preserve CPU reference bytes, edge rounding and layouts; this patch does not provide FP4/DeepGEMM compute kernels.",
    ),
    AttrPatch(
        id="torch.ops.ue8m0.float-cpu-conversion",
        target="torch._tensor:Tensor.float",
        replace=replace_float,
        version_gates=("torch_musa >=2.7.1,<2.10.0",),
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
        version_gates=("torch_musa >=2.7.1,<2.10.0",),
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
        version_gates=("torch_musa >=2.7.1,<2.10.0",),
        rationale="Quantization paths decode UE8M0 via Tensor.to(float32), which bypasses Tensor.float and still reaches the unsupported MuDNN dtype map.",
        strategy="For plain dense no-grad MUSA UE8M0 with the synchronous dtype-only FP32 overload, transport uint8 bytes to CPU, use captured native decoding with the original dtype/copy/memory_format arguments, and return FP32 on the source device. Device/other-Tensor/async/grad/subclass and invalid overloads delegate; capture retains the explicit eager-only boundary. No arithmetic approximation or retry.",
        upstream="Same Tensor.to overload and MUSA dtype support audit as UE8M0 encoding; HF Fp8Quantize._quantize_one calls inv_scales.to(float32). Separate ID with independent device validation.",
        remove_when="Remove when native MUSA UE8M0 to(FP32) passes all 256 byte patterns, layout/overload ownership and scale-conversion tests without CPU transport.",
    ),
)


def replace_contiguous(original: Any) -> Any:
    import torch

    dtype = getattr(torch, "float8_e8m0fnu", None)
    if dtype is None:
        return None

    @functools.wraps(original)
    def contiguous(self, *, memory_format=torch.contiguous_format):
        if (
            not _eligible(torch, self)
            or self.dtype != dtype
            or type(memory_format) is not torch.memory_format
            or (
                memory_format != torch.contiguous_format
                and not (
                    (memory_format == torch.channels_last and self.ndim == 4)
                    or (memory_format == torch.channels_last_3d and self.ndim == 5)
                )
            )
        ):
            return original(self, memory_format=memory_format)
        payload = self.view(torch.uint8)
        result = original(payload, memory_format=memory_format)
        return self if result is payload else result.view(dtype)

    return contiguous


PATCHES += (
    AttrPatch(
        id="torch.ops.ue8m0.contiguous-bytes",
        target="torch._tensor:Tensor.contiguous",
        replace=replace_contiguous,
        version_gates=("torch_musa >=2.7.1,<2.10.0",),
        rationale="Saving FP8 checkpoints splits UE8M0 scale grids into noncontiguous views; native MUSA contiguous cannot clone this dtype.",
        strategy="For plain dense no-grad MUSA UE8M0 tensors, call captured contiguous on a uint8 view and restore the dtype. Return the original tensor when no copy is needed; preserve memory-format validation, payload bits and native errors without CPU transfer or retry. Other inputs delegate.",
        upstream="PyTorch v2.6.0/v2.7.1/v2.8.0 TensorProperties.cpp contiguous and native schema retain the same keyword-only memory_format, identity fast path and clone/error behavior; exact MUSA2.7.1 dtype gap and HF Chunk.convert checkpoint caller verified.",
        remove_when="Remove after native MUSA UE8M0 contiguous passes bitwise layout/alias, invalid-format, graph and quantized checkpoint save/reload checks.",
    ),
)


def replace_join(original: Any) -> Any:
    import torch

    dtype = getattr(torch, "float8_e8m0fnu", None)
    if dtype is None:
        return None

    @functools.wraps(original)
    def join(*args, **kwargs):
        # The native parser accepts axis as an alias for dim (including on
        # ordinary tensors). A Python dim-only signature rejects valid calls
        # before we can delegate. Parse only the byte-join candidate; preserve
        # the complete native call for other overloads and duplicate arguments.
        if (
            len(args) > 2
            or any(name not in ("tensors", "dim", "axis", "out") for name in kwargs)
            or (args and "tensors" in kwargs)
            or (len(args) == 2 and ("dim" in kwargs or "axis" in kwargs))
            or ("dim" in kwargs and "axis" in kwargs)
        ):
            return original(*args, **kwargs)
        tensors = args[0] if args else kwargs.get("tensors")
        dim = args[1] if len(args) == 2 else kwargs.get("dim", kwargs.get("axis", 0))
        out = kwargs.get("out")
        if (
            type(tensors) not in (list, tuple)
            or not tensors
            or type(dim) is not int
            or out is not None
            or not all(_eligible(torch, tensor) for tensor in tensors)
            or not all(
                tensor.dtype == dtype and tensor.device == tensors[0].device
                for tensor in tensors
            )
        ):
            return original(*args, **kwargs)
        payloads = [tensor.view(torch.uint8) for tensor in tensors]
        return original(payloads, dim=dim, out=None).view(dtype)

    return join


PATCHES += tuple(
    AttrPatch(
        id=f"torch.ops.ue8m0.{operation}-bytes",
        target=f"torch._torch_docs:torch.{operation}",
        replace=replace_join,
        version_gates=("torch_musa >=2.7.1,<2.10.0",),
        rationale=f"Reloading FP8 expert checkpoints uses {operation} on UE8M0 scale tensors, which the native MUSA dtype map rejects.",
        strategy="For nonempty plain list/tuple inputs of dense no-grad UE8M0 tensors on one MUSA device, call captured operation on uint8 views and restore UE8M0. Preserve dimension/shape errors and payload bits without host transfers or retry. Bind through the completed torch._torch_docs torch alias so backend autoload does not miss the still-initializing root module. Mixed dtypes/devices, subclasses, named dimensions, out buffers and other requests delegate.",
        upstream="PyTorch v2.6.0/v2.7.1/v2.8.0 stack/cat schemas and TensorShape.cpp audited; HF5.16.1 MergeModulelist/Concatenate checkpoint consumers and actual MUSA2.7.1 failure verified.",
        remove_when="Remove when native MUSA UE8M0 joining preserves bytes, layouts and error/ownership contracts and expert checkpoint restoration passes without this bridge.",
    )
    for operation in ("stack", "cat")
)


def replace_zero_(original: Any) -> Any:
    """Zero plain dense MUSA UE8M0 tensors via their uint8 byte view."""
    import torch

    dtype = getattr(torch, "float8_e8m0fnu", None)
    if dtype is None:
        return None

    @functools.wraps(original)
    def zero_(self, /):
        if _eligible(torch, self) and self.dtype == dtype:
            original(self.view(torch.uint8))
            return self
        return original(self)

    return zero_


def _is_musa_target_device(torch: Any, device: Any) -> bool:
    if device is None:
        device = torch.get_default_device()
    if isinstance(device, str):
        if device == "cuda" or device.startswith("cuda:"):
            return True
        if device == "musa" or device.startswith("musa:"):
            return True
        return False
    if isinstance(device, torch.device):
        return device.type in ("musa", "cuda")
    return False


def _wrap_ue8m0_zeros(original: Any) -> Any:
    import torch

    dtype = getattr(torch, "float8_e8m0fnu", None)
    if dtype is None:
        return original

    @functools.wraps(original)
    def zeros(*size, **kwargs):
        if (
            kwargs.get("dtype") is not dtype
            or kwargs.get("layout", torch.strided) != torch.strided
            or kwargs.get("requires_grad", False)
            or not _is_musa_target_device(torch, kwargs.get("device"))
        ):
            return original(*size, **kwargs)
        out = kwargs.get("out")
        if out is not None:
            if not (_eligible(torch, out) and out.dtype == dtype):
                return original(*size, **kwargs)
            forwarded = {k: v for k, v in kwargs.items() if k not in ("dtype", "out")}
            forwarded["dtype"] = torch.uint8
            out_u8 = out.view(torch.uint8)
            forwarded["out"] = out_u8
            result_u8 = original(*size, **forwarded)
            if (
                out.shape != result_u8.shape
                or out.stride() != result_u8.stride()
                or out.storage_offset() != result_u8.storage_offset()
            ):
                out.set_(
                    result_u8.untyped_storage(),
                    result_u8.storage_offset(),
                    result_u8.shape,
                    result_u8.stride(),
                )
            return out
        forwarded = dict(kwargs)
        forwarded["dtype"] = torch.uint8
        return original(*size, **forwarded).view(dtype)

    return zeros


def _wrap_ue8m0_zeros_like(original: Any) -> Any:
    import torch

    dtype = getattr(torch, "float8_e8m0fnu", None)
    if dtype is None:
        return original

    @functools.wraps(original)
    def zeros_like(
        input,
        *,
        dtype=None,
        layout=None,
        device=None,
        requires_grad=False,
        memory_format=torch.preserve_format,
        pin_memory=False,
    ):
        e8m0 = getattr(torch, "float8_e8m0fnu", None)
        target_dtype = (
            input.dtype if dtype is None and isinstance(input, torch.Tensor) else dtype
        )
        if (
            target_dtype is not e8m0
            or not isinstance(input, torch.Tensor)
            or type(input) not in (torch.Tensor, torch.nn.Parameter)
            or input.is_nested
            or (layout is not None and layout != torch.strided)
            or input.layout != torch.strided
            or requires_grad
            or pin_memory
        ):
            return original(
                input,
                dtype=dtype,
                layout=layout,
                device=device,
                requires_grad=requires_grad,
                memory_format=memory_format,
                pin_memory=pin_memory,
            )
        target_device = input.device if device is None else device
        if not _is_musa_target_device(torch, target_device):
            return original(
                input,
                dtype=dtype,
                layout=layout,
                device=device,
                requires_grad=requires_grad,
                memory_format=memory_format,
                pin_memory=pin_memory,
            )
        base = input.view(torch.uint8) if input.dtype == e8m0 else input
        return original(
            base,
            dtype=torch.uint8,
            layout=layout,
            device=device,
            requires_grad=False,
            memory_format=memory_format,
            pin_memory=False,
        ).view(e8m0)

    return zeros_like


_zeros_owned: dict[str, tuple[Any, Any]] = {}


def _install_ue8m0_zeros_factories() -> bool | None:
    """Wrap torch.zeros/zeros_like after the device-compat layer installs."""
    import sys

    torch = sys.modules.get("torch")
    if (
        _zeros_owned
        or torch is None
        or getattr(torch, "float8_e8m0fnu", None) is None
        or not musa_available()
    ):
        return False
    try:
        for name, wrapper_factory in (
            ("zeros", _wrap_ue8m0_zeros),
            ("zeros_like", _wrap_ue8m0_zeros_like),
        ):
            original = getattr(torch, name, None)
            if original is None:
                continue
            wrapped = wrapper_factory(original)
            setattr(torch, name, wrapped)
            _zeros_owned[name] = (original, wrapped)
    except BaseException:
        _uninstall_ue8m0_zeros_factories()
        raise
    return None if _zeros_owned else False


def _uninstall_ue8m0_zeros_factories() -> None:
    import sys

    torch = sys.modules.get("torch")
    if torch is None:
        _zeros_owned.clear()
        return
    for name, (original, wrapped) in list(_zeros_owned.items()):
        if getattr(torch, name, None) is wrapped:
            setattr(torch, name, original)
        _zeros_owned.pop(name, None)


_UE8M0_ZEROS_GATES = ("torch_musa >=2.9,<2.14",)

PATCHES += (
    AttrPatch(
        id="torch.ops.ue8m0.zero_-bytes",
        target="torch._tensor:Tensor.zero_",
        replace=replace_zero_,
        version_gates=_UE8M0_ZEROS_GATES,
        rationale="MUSA Fill.cpp rejects Float8_e8m0fnu via SetMUTensorDType on Tensor.zero_() in torch_musa 2.9 and 2.13.",
        strategy="For plain dense no-grad MUSA UE8M0 tensors, zero the underlying storage in place via its uint8 byte view (matching CPU zero-bit semantics) and return self. No host transfer; graph-capture safe. Other dtypes, devices, subclasses and grad tensors delegate.",
        upstream="PyTorch 2.9/2.13 Tensor.zero_() contract; torch_musa 2.9.0.post1+ea46892 and 2.13.0.post1+ea6d1ac Fill.cpp SetMUTensorDType gap verified live.",
        remove_when="Remove when native MUSA Tensor.zero_() supports Float8_e8m0fnu on contiguous and strided views with zero-bit parity against CPU.",
    ),
    HookPatch(
        id="torch.ops.ue8m0.zeros-bytes",
        trigger="megatron.core",
        run=_install_ue8m0_zeros_factories,
        undo=_uninstall_ue8m0_zeros_factories,
        version_gates=_UE8M0_ZEROS_GATES,
        rationale="torch.zeros and torch.zeros_like with dtype=torch.float8_e8m0fnu call ATen C++ FillOp on MUSA, which fails with SetMUTensorDType Unsupported tensor dtype: Float8_e8m0fnu in torch_musa 2.9 and 2.13.",
        strategy="After the platform device-compat hook installs torchada's factory wrappers (preserving torchada's _device_constructors discovery and AOT cache registration), wrap torch.zeros and torch.zeros_like so plain dense no-grad MUSA UE8M0 allocations zero uint8 storage on device and return a float8_e8m0fnu view. Preserve out= identity, memory_format, default-device contexts and all non-UE8M0/CPU calls. Boundary: earliest legal megatron boundary in torch-first order.",
        upstream="PyTorch 2.9/2.13 torch.zeros/zeros_like contracts; torchada 0.1.112 _discover_factory_functions; torch_musa 2.9.0.post1+ea46892 and 2.13.0.post1+ea6d1ac Fill.cpp gap; Core 0.20.1 test_mxfp8_utils.py ref_swizzle.",
        remove_when="Remove with the late-boundary hook when native MUSA torch.zeros/zeros_like support Float8_e8m0fnu without FillOp SetMUTensorDType errors.",
    ),
    HookPatch(
        id="torch.ops.ue8m0.zeros-bytes.megatron-late-boundary",
        trigger="megatron.core.parallel_state",
        run=_install_ue8m0_zeros_factories,
        undo=_uninstall_ue8m0_zeros_factories,
        version_gates=_UE8M0_ZEROS_GATES,
        rationale="Same MUSA UE8M0 torch.zeros/zeros_like FillOp defect when megatron.core triggers the first torch import.",
        strategy="First megatron boundary reachable in megatron-first import order, after the platform late-boundary hook installs torchada. Declines if the primary hook already installed.",
        upstream="Same audit as torch.ops.ue8m0.zeros-bytes and platform.py megatron-late-boundary.",
        remove_when="Remove alongside torch.ops.ue8m0.zeros-bytes.",
    ),
)
