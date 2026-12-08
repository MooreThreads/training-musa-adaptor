"""Bounded CPU FP64 kernels for missing MUSA softmax, mean and where."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch

# 2.7.1 and 2.9.0.post1 targets/callers audited; no torch_musa 2.8 line.
# On torch_musa 2.13.0.post1, muDNN v3500 still rejects
# every FP64 route this family bridges — softmax workspace, INT64->DOUBLE
# reduce output, DOUBLE TernarySelect (device probe: 12/14 native cases
# fail), and mudnn/{Softmax,Ternary,Reduce}.cpp saw zero commits in
# v2.9.1..2.13.0.post1 (a707fb86 only added FP64-*input* reduce support,
# 070cc128 removed dead ops-layer code). <2.14 is the unverified next
# release boundary, not a known incompatibility.
# Evidence: docs/PATCH_LEDGER.md 2026-11-30 entries.


# C++ reductions/where expose overloaded function and Tensor-method APIs,
# including scalar/dimension/out forms. Keep native overload resolution rather
# than inventing a Python union signature; invalid forms delegate to the native
# callable, and only the explicitly checked operand forms enter CPU fallback.
class _DoubleBuiltin:
    """Callable operator identity, rather than a Python function to script."""

    def __init__(self, function, original, symbol):
        functools.update_wrapper(self, original)
        self._function = function
        self._name = getattr(original, "__name__", "call")
        self.__dict__["_tma_cpu_double_builtin"] = (self, symbol)

    def __call__(self, *args, **kwargs):
        return self._function(*args, **kwargs)

    def __reduce__(self):
        # Public operators serialize by their torch attribute, so loading does
        # not introduce a dependency on a private adapter closure.
        return self._name


def _plain(torch, value):
    return (
        type(value) in (torch.Tensor, torch.nn.Parameter)
        and value.layout == torch.strided
        and not value.is_nested
    )


def _same_device(torch, args, kwargs, device):
    return all(
        _plain(torch, value) and value.device == device
        for value in (*args, *kwargs.values())
        if isinstance(value, torch.Tensor)
    )


def _cpu_call(torch, original, args, kwargs, device):
    musa = getattr(torch, "musa", None)
    if musa is not None and musa.is_current_stream_capturing():
        raise RuntimeError("MUSA FP64 CPU operators require eager execution")

    def move(value):
        return value.cpu() if isinstance(value, torch.Tensor) else value

    cpu_args = tuple(move(value) for value in args)
    cpu_kwargs = {name: move(value) for name, value in kwargs.items()}
    result = original(*cpu_args, **cpu_kwargs)
    out = kwargs.get("out")
    if out is not None:
        out.resize_(result.shape)
        out.copy_(result)
        return out
    return result.to(device)


def _make_reduction(original: Any, *, operation: str, method: bool) -> Any:
    import torch

    names = ("input", "dim", "dtype" if operation == "softmax" else "keepdim")
    allowed = {*names, "dtype"} | (set() if method else {"out"})

    @functools.wraps(original)
    def call(*args, **kwargs):
        value: Any = args[0] if args else kwargs.get("input")
        dtype = (
            args[2] if operation == "softmax" and len(args) > 2 else kwargs.get("dtype")
        )
        # Metadata rejects ordinary reductions before eager-only overload and
        # host-dispatch handling, keeping the common path traceable by Dynamo.
        if not (
            _plain(torch, value)
            and value.device.type == "musa"
            and (
                dtype == torch.float64
                or (dtype is None and value.dtype == torch.float64)
            )
        ):
            return original(*args, **kwargs)
        if (
            (method and not args)
            or len(args) > 3
            or set(kwargs) - allowed
            or set(names[: len(args)]) & set(kwargs)
        ):
            return original(*args, **kwargs)
        if _same_device(torch, args, kwargs, value.device):
            return _cpu_call(torch, original, args, kwargs, value.device)
        return original(*args, **kwargs)

    if not method:
        return _DoubleBuiltin(call, original, f"aten::{operation}")
    return call


def replace_softmax(original: Any) -> Any:
    return _make_reduction(original, operation="softmax", method=False)


def replace_tensor_softmax(original: Any) -> Any:
    return _make_reduction(original, operation="softmax", method=True)


def replace_mean(original: Any) -> Any:
    return _make_reduction(original, operation="mean", method=False)


def replace_tensor_mean(original: Any) -> Any:
    return _make_reduction(original, operation="mean", method=True)


def _make_where(original: Any, *, method: bool) -> Any:
    import torch

    names = (
        ("input", "condition", "other") if method else ("condition", "input", "other")
    )
    allowed = set(names) | (set() if method else {"out"})

    @functools.wraps(original)
    def call(*args, **kwargs):
        condition_index = 1 if method else 0
        condition: Any = (
            args[condition_index]
            if len(args) > condition_index
            else kwargs.get("condition")
        )
        if not (
            _plain(torch, condition)
            and condition.device.type == "musa"
            and condition.dtype == torch.bool
        ):
            return original(*args, **kwargs)
        input_index = 0 if method else 1
        left = args[input_index] if len(args) > input_index else kwargs.get("input")
        right = args[2] if len(args) > 2 else kwargs.get("other")
        # result_type(Tensor, scalar) returns a Python dtype and is not a
        # traceable torch op. Only ask it for potential FP64 operands. Keep
        # scalar/default-dtype and zero-dimensional promotion to the native
        # result_type check below rather than approximating its rules.
        if not (
            (isinstance(left, torch.Tensor) and left.dtype == torch.float64)
            or (isinstance(right, torch.Tensor) and right.dtype == torch.float64)
            or (
                (type(left) is float or type(right) is float)
                and torch.get_default_dtype() == torch.float64
            )
        ):
            return original(*args, **kwargs)
        if (
            (method and not args)
            or len(args) > 3
            or set(kwargs) - allowed
            or set(names[: len(args)]) & set(kwargs)
        ):
            return original(*args, **kwargs)
        values = {**dict(zip(names, args, strict=False)), **kwargs}
        if not all(name in values for name in names):
            return original(*args, **kwargs)
        left, right = values["input"], values["other"]
        if (
            all(
                _plain(torch, value) or type(value) in (float, int, bool)
                for value in (left, right)
            )
            and _same_device(torch, args, kwargs, condition.device)
            and torch.result_type(left, right) == torch.float64
        ):
            return _cpu_call(torch, original, args, kwargs, condition.device)
        return original(*args, **kwargs)

    if not method:
        return _DoubleBuiltin(call, original, "aten::where")
    return call


def replace_where(original: Any) -> Any:
    return _make_where(original, method=False)


def replace_tensor_where(original: Any) -> Any:
    return _make_where(original, method=True)


# Both audited torch 2.7.1 and 2.9 export VariableFunctions after _tensor,
# then execute _meta_registrations before backend autoload; torch 2.13 keeps
# that order (device-verified through the explicit-install and
# documentation-boundary tests). Its torch alias is ready in both
# explicit-before-torch and backend-autoload activation.
_GATES = ("torch_musa >=2.7.1,<2.14",)


def _patch(patch_id, target, factory, rationale):
    return AttrPatch(
        id=patch_id,
        target=target,
        replace=factory,
        version_gates=_GATES,
        rationale=rationale,
        strategy="For plain dense MUSA tensors with FP64 result, invoke the captured CPU implementation without downcasting and copy the result to the original device. Preserve autograd, dtype arguments, broadcasting and functional out identity; reject graph capture before copies, delegate other inputs, and never retry execution errors.",
        upstream="PyTorch v2.7.1 operator signatures; torch_musa SoftMax.cpp/Ternary.cpp/Reduce.cpp audited across kuae-release-v2.1.4/v2.1.5/v2.1.6-rc1; see TRANSFORMERS_MUSA_DOUBLE_OPS_2026-10-09.md.",
        remove_when="Remove when native MUSA double forward/backward and dtype/out cases pass independent reference tests and the original SynthID statistical nodes pass without these copies.",
    )


# Boundary: the ATen functions bind into the ``torch`` namespace while
# torch/__init__.py walks ``_C._VariableFunctions``, but ``torch._torch_docs``
# later calls ``add_docstr(torch.mean/where/multinomial, ...)``, which rejects
# callable-object wrappers (it needs a function or builtin). Importing
# ``torch.functional`` pulls in ``torch.nn.functional`` and therefore
# ``_torch_docs`` first, so patching at that boundary is after every
# ``add_docstr`` call; ``torch.functional.torch`` is the torch module to patch.
PATCHES: tuple[AttrPatch, ...] = (
    _patch(
        "torch.ops.softmax.double-cpu",
        "torch._meta_registrations:torch.softmax",
        replace_softmax,
        "MuDNN Softmax explicitly rejects DOUBLE input/output used by SynthID scores.",
    ),
    _patch(
        "torch.ops.softmax.double-tensor-cpu",
        "torch._tensor:Tensor.softmax",
        replace_tensor_softmax,
        "Tensor.softmax and nn.functional.softmax share the missing MUSA double kernel.",
    ),
    _patch(
        "torch.ops.mean.double-cpu",
        "torch._meta_registrations:torch.mean",
        replace_mean,
        "MuDNN MEAN rejects INT64 input with DOUBLE output used for SynthID bias statistics.",
    ),
    _patch(
        "torch.ops.mean.double-tensor-cpu",
        "torch._tensor:Tensor.mean",
        replace_tensor_mean,
        "Tensor.mean needs the same FP64 accumulator/output repair.",
    ),
    _patch(
        "torch.ops.where.double-cpu",
        "torch._meta_registrations:torch.where",
        replace_where,
        "MuDNN Ternary SELECT rejects DOUBLE branches used by SynthID finite/repeated-context masks.",
    ),
    _patch(
        "torch.ops.where.double-tensor-cpu",
        "torch._tensor:Tensor.where",
        replace_tensor_where,
        "Tensor.where shares the missing DOUBLE selection kernel.",
    ),
)


def replace_jit_builtin_lookup(original: Any) -> Any:
    import types

    @functools.wraps(original)
    def lookup(fn):
        result = original(fn)
        if result is not None:
            return result
        if isinstance(fn, types.FunctionType) or (
            callable(fn) and isinstance(getattr(fn, "__dict__", None), dict)
        ):
            marker = fn.__dict__.get("_tma_cpu_double_builtin")
            if (
                isinstance(marker, tuple)
                and len(marker) == 2
                and marker[0] is fn
                and marker[1] in ("aten::softmax", "aten::mean", "aten::where")
            ):
                return marker[1]
        return None

    return lookup


PATCHES += (
    AttrPatch(
        id="torch.ops.double.torchscript-builtins",
        target="torch.jit._builtins:_find_builtin",
        replace=replace_jit_builtin_lookup,
        version_gates=_GATES,
        rebind_prefixes=("torch.jit",),
        rationale="TorchScript cannot inspect a Python FP64 wrapper whose wrapped target is a builtin; DeBERTa import-time scripting fails to resolve torch.where.",
        strategy="Only identify this module's exact functional wrapper identities as their existing aten softmax/mean/where symbols. Preserve existing compiler mappings and all other callables, do not mutate the builtin table, and keep Tensor-method argument order untouched. Rebind only torch.jit lookup aliases.",
        upstream="PyTorch v2.7.1 _find_builtin/_recursive aliases and DeBERTa make_log_bucket_position; eager FP64 bridges remain eager-only, scripted execution uses the original aten operators.",
        remove_when="Remove with the three functional FP64 bridges, or when TorchScript natively recognizes their wrapper identities. Check import-order, native graph symbols, ownership and CPU/MUSA fp32 execution.",
    ),
)
