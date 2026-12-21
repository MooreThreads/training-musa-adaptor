"""MATE grouped GEMM capability window and custom-op dispatch.

Provides the verified BF16 M-grouped forward and input-gradient (``dgrad``)
acceleration on MUSA (MP31+) via offline MATE MUBIN kernels while preserving
native ``torch._grouped_mm`` for weight gradients (``wgrad``) and all
out-of-window calls. Top-level imports stay standard-library only; ``torch``
and ``mate`` load lazily when the patch binds or runs.
"""

from __future__ import annotations

import functools
import logging
import os
import threading
from collections.abc import Callable
from typing import Any

__all__ = [
    "CUSTOM_OP_DGRAD",
    "CUSTOM_OP_FWD",
    "CUSTOM_OP_NAMESPACE",
    "MARKER",
    "clear_device_capability_cache",
    "clear_mubin_ready_cache",
    "ensure_custom_ops_registered",
    "make_mate_grouped_mm",
    "mate_mubin_gemm_ready",
    "mate_mubin_gemm_unavailable_reason",
    "selective_ac_fwd_op",
    "supports_mate_grouped_mm",
]

logger = logging.getLogger("training_musa_adaptor")

#: Marks the ``torch._grouped_mm`` wrapper installed by this module.
MARKER = "_tma_mate_grouped_mm"

CUSTOM_OP_NAMESPACE = "tma_automodel"
CUSTOM_OP_FWD = f"{CUSTOM_OP_NAMESPACE}::grouped_mm_mate_fwd"
CUSTOM_OP_DGRAD = f"{CUSTOM_OP_NAMESPACE}::grouped_mm_mate_dgrad"

_BF16_ALIGN_ELEMS = 8  # 16 bytes / 2 bytes per BF16 element
_PTR_ALIGN_BYTES = 16
_MIN_MP31_CAPABILITY = (3, 1)
# Matches Torch 2.13 Python binding: torch._grouped_mm(input, mat2, offs=..., bias=..., out_dtype=...).
_POSITIONAL = ("input", "mat2", "offs", "bias", "out_dtype")
_ALLOWED_KWARGS = frozenset(_POSITIONAL)

_warned: set[str] = set()
_dispatch_noted = False
_ops_lock = threading.Lock()
_ops_registered = False
_native_grouped_mm: Callable[..., Any] | None = None
_thread_ctx = threading.local()


def _warn_once(key: str, message: str, *args: Any) -> None:
    if key not in _warned:
        _warned.add(key)
        logger.warning(message, *args)


def mate_mubin_gemm_ready() -> bool:
    """Return whether local offline MATE MUBIN ``gemm`` artifacts are complete.

    Checks ``mate.artifacts.get_active_mubin_artifacts_status(("gemm",))`` once
    per process without triggering any network download or device probes.
    Supports both preinstalled ``mate-mubin`` packages and local caches.
    Missing ``mate`` or incomplete artifacts return ``False`` so callers retain
    native ``torch._grouped_mm``. Unexpected filesystem or internal ``mate``
    errors propagate rather than being cached as ``False``.

    SHA-256 verification runs inside ``mate.artifacts`` unless
    ``MATE_MUBIN_VERIFY_DISABLED`` is set in the environment, in which case a
    warning is emitted to make the unhashed check explicit.
    """
    return mate_mubin_gemm_unavailable_reason() is None


@functools.cache
def mate_mubin_gemm_unavailable_reason() -> str | None:
    """Share the offline probe result between both patches and their diagnostics."""
    try:
        import mate  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "mate":
            raise
        reason = "The Python package 'mate' is not installed."
        _warn_once(
            "mate-missing",
            "training-musa-adaptor: %s Skipping MATE grouped GEMM.",
            reason,
        )
        return reason
    from mate.artifacts import get_active_mubin_artifacts_status

    root, source, statuses = get_active_mubin_artifacts_status(("gemm",))
    status, directory = next(
        ((state, path) for name, state, path in statuses if name == "gemm"),
        ("not reported", root),
    )
    if status != "Downloaded":
        reason = (
            f"Offline MUBIN GEMM artifacts are unavailable (status: {status}).\n"
            f"  Checked {source}: {directory}"
        )
        _warn_once(
            "mate-mubin-gemm-incomplete",
            "training-musa-adaptor: skipping MATE grouped GEMM. %s",
            reason,
        )
        return reason
    if os.environ.get("MATE_MUBIN_VERIFY_DISABLED"):
        _warn_once(
            "mate-mubin-verify-disabled",
            "training-musa-adaptor: MATE_MUBIN_VERIFY_DISABLED is set; "
            "local MATE MUBIN gemm files are present, but SHA-256 "
            "integrity verification was skipped.",
        )
    return None


def clear_mubin_ready_cache() -> None:
    """Clear the cached offline MUBIN readiness check (intended for tests)."""
    mate_mubin_gemm_unavailable_reason.cache_clear()


@functools.cache
def _device_supports_mp31(device_index: int) -> bool:
    """Return whether the target MUSA device satisfies MP31+ (capability >= 3.1)."""
    import torch

    musa_mod = getattr(torch, "musa", None)
    if musa_mod is None or not hasattr(musa_mod, "get_device_capability"):
        return False
    capability = tuple(musa_mod.get_device_capability(device_index))
    return capability >= _MIN_MP31_CAPABILITY


def clear_device_capability_cache() -> None:
    """Clear the cached per-device MP31 capability check (intended for tests)."""
    _device_supports_mp31.cache_clear()


def _ensure_thread_musa_context(device: Any) -> None:
    """Bind the MUSA driver context once per thread and device before MATE launch.

    Fresh C++ autograd worker threads do not bind a MUSA driver primary context
    on ``set_device`` or cached empty allocations alone, causing Driver API
    ``muModuleLoad`` / ``muLaunchKernelEx`` inside MATE MUBIN launchers to fail
    with ``MUSA_ERROR_INVALID_CONTEXT (201)``. One 4-byte device fill per
    thread and device binds the context for the validated thread lifetime on
    the current ``torch_musa`` / ``mate`` stack with zero steady-state overhead.
    """
    dev_index = int(device.index) if device.index is not None else 0
    bound: set[int] | None = getattr(_thread_ctx, "devices", None)
    if bound is None:
        bound = set()
        _thread_ctx.devices = bound
    if dev_index in bound:
        return
    import torch

    torch.zeros((1,), device=device, dtype=torch.int32)
    bound.add(dev_index)


def _is_plain_tensor_or_param(tensor: Any, torch_mod: Any) -> bool:
    if type(tensor) not in (torch_mod.Tensor, torch_mod.nn.Parameter):
        return False
    if getattr(tensor, "layout", None) is not torch_mod.strided:
        return False
    if getattr(tensor, "is_nested", False) or getattr(tensor, "is_meta", False):
        return False
    torch_c = getattr(torch_mod, "_C", None)
    functorch_c = getattr(torch_c, "_functorch", None)
    is_functorch = getattr(functorch_c, "is_functorch_wrapped_tensor", None)
    if is_functorch is not None and is_functorch(tensor):
        return False
    is_functional = getattr(torch_mod, "_is_functional_tensor", None)
    if is_functional is not None and is_functional(tensor):
        return False
    has_storage = getattr(torch_c, "_has_storage", None)
    if has_storage is not None and not has_storage(tensor):
        return False
    return True


def _can_use_mate_dgrad(grad_out: Any, mat_b: Any, torch_mod: Any) -> bool:
    if not _is_plain_tensor_or_param(grad_out, torch_mod):
        return False
    if not _is_plain_tensor_or_param(mat_b, torch_mod):
        return False
    if grad_out.device != mat_b.device or grad_out.dtype is not torch_mod.bfloat16:
        return False
    if grad_out.ndim != 2 or int(grad_out.shape[1]) != int(mat_b.shape[2]):
        return False
    m, n = int(grad_out.shape[0]), int(grad_out.shape[1])
    if m > 0 and (grad_out.data_ptr() % _PTR_ALIGN_BYTES) != 0:
        return False
    g_s0, g_s1 = int(grad_out.stride(0)), int(grad_out.stride(1))
    return g_s1 == 1 and g_s0 >= n and (g_s0 % _BF16_ALIGN_ELEMS) == 0


def supports_mate_grouped_mm(
    mat_a: Any,
    mat_b: Any,
    offs: Any,
    bias: Any = None,
    out_dtype: Any = None,
) -> tuple[bool, bool]:
    """Check whether ``torch._grouped_mm`` inputs fall inside the audited MATE window.

    Returns ``(supported, major_b_is_k)``. Enforces MP31+ hardware capability,
    plain ``Tensor``/``Parameter`` types, and upstream 16-byte pointer,
    dimension, and non-overlapping stride constraints while preserving strided
    expert views (such as ``W[::2]``) and transposed weight views.
    """
    import torch

    if bias is not None:
        return False, False
    if out_dtype is not None and out_dtype is not torch.bfloat16:
        return False, False
    if (
        not _is_plain_tensor_or_param(mat_a, torch)
        or not _is_plain_tensor_or_param(mat_b, torch)
        or not _is_plain_tensor_or_param(offs, torch)
    ):
        return False, False
    if (
        mat_a.device.type != "musa"
        or mat_b.device != mat_a.device
        or offs.device != mat_a.device
    ):
        return False, False
    dev_index = int(mat_a.device.index) if mat_a.device.index is not None else 0
    if not _device_supports_mp31(dev_index):
        return False, False
    if (
        mat_a.dtype is not torch.bfloat16
        or mat_b.dtype is not torch.bfloat16
        or offs.dtype is not torch.int32
    ):
        return False, False
    if mat_a.ndim != 2 or mat_b.ndim != 3 or offs.ndim != 1:
        return False, False
    if not offs.is_contiguous():
        return False, False

    m, k = int(mat_a.shape[0]), int(mat_a.shape[1])
    num_experts, b_k, n = (
        int(mat_b.shape[0]),
        int(mat_b.shape[1]),
        int(mat_b.shape[2]),
    )
    if num_experts <= 0 or int(offs.shape[0]) != num_experts or k != b_k:
        return False, False
    if k <= 0 or n <= 0 or (k % _BF16_ALIGN_ELEMS) != 0 or (n % _BF16_ALIGN_ELEMS) != 0:
        return False, False

    if m > 0 and (mat_a.data_ptr() % _PTR_ALIGN_BYTES) != 0:
        return False, False
    if (mat_b.data_ptr() % _PTR_ALIGN_BYTES) != 0:
        return False, False

    a_s0, a_s1 = int(mat_a.stride(0)), int(mat_a.stride(1))
    if a_s1 != 1 or a_s0 < k or (a_s0 % _BF16_ALIGN_ELEMS) != 0:
        return False, False

    b_s0, b_s1, b_s2 = (
        int(mat_b.stride(0)),
        int(mat_b.stride(1)),
        int(mat_b.stride(2)),
    )
    if (b_s0 % _BF16_ALIGN_ELEMS) != 0:
        return False, False
    if b_s2 == 1 and b_s1 >= n and (b_s1 % _BF16_ALIGN_ELEMS) == 0:
        if num_experts == 1 or b_s0 >= k * b_s1:
            return True, False
    if b_s1 == 1 and b_s2 >= k and (b_s2 % _BF16_ALIGN_ELEMS) == 0:
        if num_experts == 1 or b_s0 >= n * b_s2:
            return True, True
    return False, False


def _offs_to_counts(offs: Any) -> Any:
    import torch

    if int(offs.numel()) == 1:
        return offs
    counts = torch.diff(offs, prepend=offs.new_zeros((1,)))
    return counts if counts.dtype is torch.int32 else counts.to(torch.int32)


def _resolve_native_grouped_mm() -> Callable[..., Any]:
    import torch

    native = _native_grouped_mm
    if native is None:
        candidate = torch._grouped_mm
        if getattr(candidate, MARKER, False):
            raise RuntimeError(
                "native torch._grouped_mm reference was not captured before MATE dispatch"
            )
        native = candidate
    return native


def _call_native_dgrad(grad_out: Any, mat_b: Any, offs: Any) -> Any:
    native = _resolve_native_grouped_mm()
    return native(grad_out, mat_b.transpose(-2, -1), offs=offs)


def _call_native_wgrad(mat_a: Any, grad_out: Any, offs: Any) -> Any:
    native = _resolve_native_grouped_mm()
    return native(mat_a.transpose(0, 1), grad_out, offs=offs)


def ensure_custom_ops_registered() -> None:
    """Register MATE grouped GEMM forward/dgrad custom ops once per process."""
    global _ops_registered
    if _ops_registered:
        return
    with _ops_lock:
        if _ops_registered:
            return
        import torch

        @torch.library.custom_op(
            CUSTOM_OP_FWD,
            mutates_args=(),
            schema=(
                "(Tensor mat_a, Tensor mat_b, Tensor offs, Tensor counts, "
                "bool major_b_is_k) -> Tensor"
            ),
        )
        def _grouped_mm_mate_fwd(
            mat_a: Any,
            mat_b: Any,
            offs: Any,
            counts: Any,
            major_b_is_k: bool,
        ) -> Any:
            m = int(mat_a.shape[0])
            n = int(mat_b.shape[2])
            if m == 0:
                return mat_a.new_empty((0, n))
            _ensure_thread_musa_context(mat_a.device)
            import mate.gemm

            out = torch.empty((m, n), device=mat_a.device, dtype=mat_a.dtype)
            b_phys = mat_b.transpose(-2, -1) if major_b_is_k else mat_b
            major_b = "K" if major_b_is_k else "N"
            mate.gemm.ragged_m_moe_gemm_16bit(
                mat_a,
                b_phys,
                counts,
                out,
                gemm_mode="per_expert",
                major_a_mode="K",
                major_b_mode=major_b,
                backend="mubin",
            )
            return out

        @_grouped_mm_mate_fwd.register_fake
        def _grouped_mm_mate_fwd_fake(
            mat_a: Any,
            mat_b: Any,
            offs: Any,
            counts: Any,
            major_b_is_k: bool,
        ) -> Any:
            del offs, counts, major_b_is_k
            return mat_a.new_empty((mat_a.shape[0], mat_b.shape[2]))

        @torch.library.custom_op(
            CUSTOM_OP_DGRAD,
            mutates_args=(),
            schema=(
                "(Tensor grad_out, Tensor mat_b, Tensor counts, "
                "bool major_b_is_k) -> Tensor"
            ),
        )
        def _grouped_mm_mate_dgrad(
            grad_out: Any,
            mat_b: Any,
            counts: Any,
            major_b_is_k: bool,
        ) -> Any:
            m = int(grad_out.shape[0])
            k = int(mat_b.shape[1])
            if m == 0:
                return grad_out.new_empty((0, k))
            _ensure_thread_musa_context(grad_out.device)
            import mate.gemm

            out = torch.empty((m, k), device=grad_out.device, dtype=grad_out.dtype)
            b_phys = mat_b.transpose(-2, -1) if major_b_is_k else mat_b
            major_b = "N" if major_b_is_k else "K"
            mate.gemm.ragged_m_moe_gemm_16bit(
                grad_out,
                b_phys,
                counts,
                out,
                gemm_mode="per_expert",
                major_a_mode="K",
                major_b_mode=major_b,
                backend="mubin",
            )
            return out

        @_grouped_mm_mate_dgrad.register_fake
        def _grouped_mm_mate_dgrad_fake(
            grad_out: Any,
            mat_b: Any,
            counts: Any,
            major_b_is_k: bool,
        ) -> Any:
            del counts, major_b_is_k
            return grad_out.new_empty((grad_out.shape[0], mat_b.shape[1]))

        def _setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
            del output
            mat_a, mat_b, offs, counts, major_b_is_k = inputs
            needs = getattr(ctx, "needs_input_grad", None)
            if needs is not None and len(needs) >= 2:
                need_a = bool(needs[0])
                need_b = bool(needs[1])
            else:
                need_a = bool(getattr(mat_a, "requires_grad", False))
                need_b = bool(getattr(mat_b, "requires_grad", False))
            m = int(mat_a.shape[0])
            ctx.m = m
            ctx.k = int(mat_a.shape[1])
            ctx.a_device = mat_a.device
            ctx.a_dtype = mat_a.dtype
            ctx.b_shape = tuple(int(dim) for dim in mat_b.shape)
            ctx.b_device = mat_b.device
            ctx.b_dtype = mat_b.dtype
            ctx.major_b_is_k = bool(major_b_is_k)
            if not need_a and not need_b:
                ctx.save_for_backward(None, None, None, None)
                return
            ctx.save_for_backward(
                mat_a if need_b else None,
                mat_b if need_a else None,
                offs,
                counts if (need_a and m > 0) else None,
            )

        def _backward(ctx: Any, grad_out: Any) -> tuple[Any, Any, None, None, None]:
            mat_a, mat_b, offs, counts = ctx.saved_tensors
            need_a = bool(ctx.needs_input_grad[0])
            need_b = bool(ctx.needs_input_grad[1])
            if not need_a and not need_b:
                return None, None, None, None, None
            if ctx.m == 0 and not torch.is_grad_enabled():
                grad_a = (
                    torch.empty((0, ctx.k), device=ctx.a_device, dtype=ctx.a_dtype)
                    if need_a
                    else None
                )
                grad_b = (
                    torch.zeros(ctx.b_shape, device=ctx.b_device, dtype=ctx.b_dtype)
                    if need_b
                    else None
                )
                return grad_a, grad_b, None, None, None
            grad_plain = _is_plain_tensor_or_param(grad_out, torch)
            grad_aligned = grad_plain and (grad_out.data_ptr() % _PTR_ALIGN_BYTES) == 0
            grad_contig = grad_out.contiguous() if grad_aligned else grad_out
            if need_a:
                use_mate_dgrad = not torch.is_grad_enabled() and _can_use_mate_dgrad(
                    grad_contig, mat_b, torch
                )
                grad_a = (
                    torch.ops.tma_automodel.grouped_mm_mate_dgrad(
                        grad_contig, mat_b, counts, ctx.major_b_is_k
                    )
                    if use_mate_dgrad
                    else _call_native_dgrad(grad_contig, mat_b, offs)
                )
            else:
                grad_a = None
            grad_b = _call_native_wgrad(mat_a, grad_contig, offs) if need_b else None
            return grad_a, grad_b, None, None, None

        _grouped_mm_mate_fwd.register_autograd(_backward, setup_context=_setup_context)
        _ops_registered = True


def selective_ac_fwd_op() -> Any:
    """Return the registered ``OpOverload`` for Selective AC save-set matching."""
    ensure_custom_ops_registered()
    import torch

    return torch.ops.tma_automodel.grouped_mm_mate_fwd.default


def _parse_grouped_mm_args(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[Any, Any, Any, Any, Any] | None:
    if len(args) > len(_POSITIONAL):
        return None
    if any(key not in _ALLOWED_KWARGS for key in kwargs):
        return None
    bound: dict[str, Any] = dict(zip(_POSITIONAL, args, strict=False))
    for key, value in kwargs.items():
        if key in bound:
            return None
        bound[key] = value
    if "input" not in bound or "mat2" not in bound:
        return None
    return (
        bound["input"],
        bound["mat2"],
        bound.get("offs"),
        bound.get("bias"),
        bound.get("out_dtype"),
    )


def make_mate_grouped_mm(original: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap ``torch._grouped_mm`` with MATE M-grouped fwd/dgrad + native wgrad."""
    global _native_grouped_mm
    ensure_custom_ops_registered()
    _native_grouped_mm = original
    import torch

    fwd_op = torch.ops.tma_automodel.grouped_mm_mate_fwd

    @functools.wraps(original)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        global _dispatch_noted
        parsed = _parse_grouped_mm_args(args, kwargs)
        if parsed is None:
            return original(*args, **kwargs)
        mat_a, mat_b, offs, bias, out_dtype = parsed
        supported, major_b_is_k = supports_mate_grouped_mm(
            mat_a, mat_b, offs, bias, out_dtype
        )
        if not supported:
            return original(*args, **kwargs)
        if not _dispatch_noted:
            _dispatch_noted = True
            logger.info(
                "training-musa-adaptor: dispatching BF16 grouped GEMM fwd/dgrad via MATE (mubin)."
            )
        counts = _offs_to_counts(offs)
        return fwd_op(mat_a, mat_b, offs, counts, major_b_is_k)

    wrapped.__dict__[MARKER] = True
    return wrapped
