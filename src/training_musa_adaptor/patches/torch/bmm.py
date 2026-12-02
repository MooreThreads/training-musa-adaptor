"""Canonicalize unused singleton strides at the MUSA Inductor extern boundary."""

from __future__ import annotations

import functools
import inspect
from typing import Any

from ..._engine import HookPatch, compat

_owned: tuple[Any, Any, Any, Any, dict, set[str]] | None = None


def singleton_strides(size, stride):
    result = list(stride)
    for index in (2, 1, 0):
        if size[index] == 1 and result[index] == 0:
            result[index] = max(
                [1] + [size[j] * result[j] for j in range(index + 1, 3)]
            )
    return tuple(result)


def normalized(tensor, *, input_operand=True):
    import torch

    stride = tensor.stride()
    adjusted = singleton_strides(tensor.shape, stride)
    if adjusted == stride:
        return tensor
    if input_operand and torch._debug_has_internal_overlap(tensor) != 0:
        # as_strided backward can redistribute gradients for overlapping
        # leaves. A real clone retains the logical input gradient instead.
        return tensor.clone(memory_format=torch.contiguous_format)
    return tensor.as_strided(tensor.shape, adjusted, tensor.storage_offset())


def replace_bmm(original: Any) -> Any:
    import torch

    plain = (torch.Tensor, torch.nn.Parameter)
    names = ("input", "mat2", "out_dtype")

    @functools.wraps(original)
    def bmm(*args, **kwargs):
        if (
            len(args) > 3
            or set(kwargs) - {"input", "mat2", "out_dtype", "out"}
            or set(names[: len(args)]) & set(kwargs)
        ):
            return original(*args, **kwargs)
        bound = dict(zip(names, args, strict=False))
        bound.update(kwargs)
        left: Any = bound.get("input")
        right: Any = bound.get("mat2")
        if not (
            type(left) in plain
            and type(right) in plain
            and left.layout == right.layout == torch.strided
            and not left.is_nested
            and not right.is_nested
            and left.device.type == "musa"
            and right.device == left.device
            and left.dtype == right.dtype
            and left.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and left.ndim == right.ndim == 3
            and left.shape[0] == right.shape[0]
            and left.shape[2] == right.shape[1]
            and left.numel() > 0
            and right.numel() > 0
        ):
            return original(*args, **kwargs)
        out = bound.get("out")
        if out is not None and (
            type(out) not in plain
            or out.layout != torch.strided
            or out.is_nested
            or out.device != left.device
        ):
            return original(*args, **kwargs)
        if out is not None and any(
            n > 1 and s == 0 for n, s in zip(out.shape, out.stride(), strict=True)
        ):
            return original(*args, **kwargs)
        lhs, rhs = normalized(left), normalized(right)
        target = out
        if out is not None and out.shape == (
            left.shape[0],
            left.shape[1],
            right.shape[2],
        ):
            target = normalized(out, input_operand=False)
        if lhs is left and rhs is right and target is out:
            return original(*args, **kwargs)
        forwarded_args = list(args)
        forwarded_kwargs = dict(kwargs)
        for index, (name, value) in enumerate((("input", lhs), ("mat2", rhs))):
            if index < len(args):
                forwarded_args[index] = value
            else:
                forwarded_kwargs[name] = value
        if target is not out:
            forwarded_kwargs["out"] = target
        result = original(*forwarded_args, **forwarded_kwargs)
        return out if target is not out and result is target else result

    return bmm


def replace_baddbmm(original: Any) -> Any:
    import torch

    plain = (torch.Tensor, torch.nn.Parameter)
    names = ("input", "batch1", "batch2")

    @functools.wraps(original)
    def baddbmm(*args, **kwargs):
        if (
            len(args) > 3
            or set(kwargs) - {"input", "batch1", "batch2", "alpha", "beta", "out"}
            or set(names[: len(args)]) & set(kwargs)
        ):
            return original(*args, **kwargs)
        bound = dict(zip(names, args, strict=False))
        bound.update(kwargs)
        bias: Any = bound.get("input")
        left: Any = bound.get("batch1")
        right: Any = bound.get("batch2")
        if (
            any(
                type(t) not in plain or t.layout != torch.strided or t.is_nested
                for t in (bias, left, right)
            )
            or left.device.type != "musa"
            or right.device != left.device
            or bias.device != left.device
            or left.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            or left.dtype != right.dtype
            or bias.dtype != left.dtype
            or left.ndim != 3
            or right.ndim != 3
            or left.shape[0] != right.shape[0]
            or left.shape[2] != right.shape[1]
            or not all(t.numel() for t in (bias, left, right))
            or any(
                type(bound.get(name, 1)) not in (int, float, bool)
                for name in ("alpha", "beta")
            )
        ):
            return original(*args, **kwargs)
        out = bound.get("out")
        if out is not None and (
            type(out) not in plain
            or out.layout != torch.strided
            or out.is_nested
            or out.device != left.device
            or any(
                n > 1 and stride == 0
                for n, stride in zip(out.shape, out.stride(), strict=True)
            )
        ):
            return original(*args, **kwargs)
        values = (
            normalized(bias) if bias.ndim == 3 else bias,
            normalized(left),
            normalized(right),
        )
        target = out
        if out is not None and out.shape == (
            left.shape[0],
            left.shape[1],
            right.shape[2],
        ):
            target = normalized(out, input_operand=False)
        if (
            all(a is b for a, b in zip(values, (bias, left, right), strict=True))
            and target is out
        ):
            return original(*args, **kwargs)
        positional, keywords = list(args), dict(kwargs)
        for index, (name, value) in enumerate(zip(names, values, strict=True)):
            if index < len(positional):
                positional[index] = value
            else:
                keywords[name] = value
        if target is not out:
            keywords["out"] = target
        result = original(*positional, **keywords)
        return out if target is not out and result is target else result

    return baddbmm


def _install_extern(kind: str) -> bool:
    global _owned
    import torch

    if not hasattr(torch, "musa") or torch.version.cuda is not None:
        return False
    fragments = (
        ('aten_bmm = ExternKernelChoice(torch.bmm, "at::bmm_out")', 'name="bmm_dtype",')
        if kind == "bmm"
        else ("aten_baddbmm = ExternKernelChoice(", 'torch.baddbmm, "at::baddbmm_out"')
    )
    if (
        compat.module_source_contains("torch._inductor.kernel.bmm", *fragments)
        is not True
    ):
        return False
    if _owned is not None:
        cls, _, wrapper, _, _, active = _owned
        if kind in active or cls.__init__ is not wrapper:
            return False
        active.add(kind)
        return True
    import importlib

    select_algorithm = importlib.import_module("torch._inductor.select_algorithm")
    cls = select_algorithm.ExternKernelChoice
    original = cls.__init__
    if (
        getattr(original, "__globals__", None) is not vars(select_algorithm)
        or getattr(getattr(original, "__code__", None), "co_filename", None)
        != select_algorithm.__file__
    ):
        return False
    namespace = select_algorithm.extern_kernels
    entries: dict[str, tuple[Any, Any, str]] = {}
    active = {kind}

    @functools.wraps(original)
    def initialize(
        self,
        kernel,
        cpp_kernel=None,
        *,
        name=None,
        has_out_variant=True,
        op_overload=None,
        use_fallback_kernel=False,
        kernel_creator=None,
    ):
        key: Any = name or getattr(kernel, "__name__", None)
        replacement = kernel
        entry = entries.get(key)
        can_replace = (
            not hasattr(namespace, key)
            or (entry is not None and getattr(namespace, key) is entry[1])
            if isinstance(key, str)
            else False
        )
        if (
            can_replace
            and "bmm" in active
            and key in ("bmm", "bmm_dtype")
            and cpp_kernel in ("at::bmm_out", "at::_bmm_out_dtype_cuda")
            and kernel is torch.bmm
            and inspect.unwrap(kernel) is torch._C._VariableFunctions.bmm
            and has_out_variant
            and not use_fallback_kernel
            and kernel_creator is None
        ):
            replacement = (
                entries[key][1]
                if key in entries and entries[key][0] is kernel
                else replace_bmm(kernel)
            )
            route = "bmm"
        elif (
            can_replace
            and "baddbmm" in active
            and key == "baddbmm"
            and cpp_kernel == "at::baddbmm_out"
            and kernel is torch.baddbmm
            and inspect.unwrap(kernel) is torch._C._VariableFunctions.baddbmm
            and has_out_variant
            and not use_fallback_kernel
            and kernel_creator is None
        ):
            replacement = (
                entries[key][1]
                if key in entries and entries[key][0] is kernel
                else replace_baddbmm(kernel)
            )
            route = "baddbmm"
        result = original(
            self,
            replacement,
            cpp_kernel,
            name=name,
            has_out_variant=has_out_variant,
            op_overload=op_overload,
            use_fallback_kernel=use_fallback_kernel,
            kernel_creator=kernel_creator,
        )
        if replacement is not kernel:
            entries[key] = (kernel, replacement, route)
        return result

    cls.__init__ = initialize
    _owned = (cls, original, initialize, namespace, entries, active)
    return True


def _uninstall_extern(kind: str) -> None:
    global _owned
    if _owned is None:
        return
    cls, before, after, namespace, entries, active = _owned
    if kind not in active:
        return
    active.remove(kind)
    for name, (original, replacement, route) in list(entries.items()):
        if route == kind:
            if getattr(namespace, name, None) is replacement:
                setattr(namespace, name, original)
            del entries[name]
    if not active:
        if cls.__init__ is after:
            cls.__init__ = before
        _owned = None


def install_bmm_extern() -> bool:
    return _install_extern("bmm")


def uninstall_bmm_extern() -> None:
    _uninstall_extern("bmm")


def install_baddbmm_extern() -> bool:
    return _install_extern("baddbmm")


def uninstall_baddbmm_extern() -> None:
    _uninstall_extern("baddbmm")


PATCHES: tuple[HookPatch, ...] = (
    HookPatch(
        id="torch.inductor.bmm.musa-singleton-strides",
        trigger="torch._inductor.kernel.bmm",
        run=install_bmm_extern,
        undo=uninstall_bmm_extern,
        version_gates=("torch_musa>=2.9.0,<2.10.0",),
        rationale="Inductor emits legal size-one zero strides which MUSA BmmCall forwards as an invalid zero leading dimension; contiguous() may retain them.",
        strategy="Wrap only registered native bmm/bmm_dtype Python extern callables. Normalize zero strides only on singleton dimensions using storage-sharing views when non-overlap is known; otherwise materialize inputs to preserve logical gradients. Never fabricate multi-element broadcast data; retain offsets and out identity. Keep ordinary torch.bmm and other externs unchanged; undo only owned entries.",
        upstream="Torch v2.7.1/vendor 2.9.0.post1 ExternKernelChoice constructor and dynamic namespace lookup audited; vendor kernel/bmm.py registers torch.bmm while MUSA Matmul.cpp BmmCall uses leading strides. Runtime validation is restricted to 2.9 Python extern codegen.",
        remove_when="Native MUSA descriptors accept singleton zero strides and original compiled BMM/graph/gradient cases pass without canonicalization. C++ wrapper codegen is outside this Python-extern variant.",
    ),
)


# baddbmm extends to <2.14 while bmm stays
# narrow (its defect reproduces as fixed on 2.13.0.post1; retirement
# candidate, report only). On 2.13.0.post1 (muDNN v3500) the native baddbmm
# defect still reproduces -- batch1/out views like (8,1,8)/(8,0,1) hit muDNN
# lda-0 -- and the fix path passed at the real engine boundary: install()
# fired at the kernel.bmm exec boundary (2.13 select_algorithm transitively
# imports kernel.bmm, so only the engine flow routes the module-level
# ExternKernelChoice constructions), extern_kernels.baddbmm was the routed
# wrapper including through the new to_callable() lookup, and the wrapper
# matched native dense calls bitwise for fp32/bf16/fp16 across all
# singleton-stride cases with out= identity preserved. No torch_musa
# 2.10/2.12 line exists; <2.14 is an unaudited-release boundary, not a
# proven incompatibility. Evidence: docs/PATCH_LEDGER.md.
PATCHES += (
    HookPatch(
        id="torch.inductor.baddbmm.musa-singleton-strides",
        trigger="torch._inductor.kernel.bmm",
        run=install_baddbmm_extern,
        undo=uninstall_baddbmm_extern,
        version_gates=("torch_musa >=2.9.0,<2.14",),
        rationale="GPTNeoXJapanese compiled attention emits a legal singleton zero stride for batch1, but native BaddbmmOutImpl forwards an invalid leading dimension to muDNN.",
        strategy="Normalize only unused singleton strides at the native baddbmm Python extern boundary. Preserve alpha, beta, input broadcasting, out identity, gradients and errors; do not split or replace the arithmetic. Share one owned constructor interceptor with the independent BMM route, removing only the selected route on undo.",
        upstream="Torch v2.7.1 and installed v2.9.0/2.13.0.post1 kernel/bmm.py baddbmm registration and ExternKernelChoice call contract audited (2.13 resolves callables through extern_kernels/to_callable); native MUSA Matmul.cpp descriptor constraints match the observed (8,1,8)/(8,0,1) input. Gates cover the audited 2.9.0/2.13.0.post1 Python extern stacks.",
        remove_when="Remove when native MUSA accepts singleton zero strides for baddbmm and value/gradient, beta=0, out, graph replay and the original GPTNeoXJapanese node pass without adaptation.",
    ),
)
