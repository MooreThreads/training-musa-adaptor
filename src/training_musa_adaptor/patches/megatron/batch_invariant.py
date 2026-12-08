"""Adapt Core's batch-invariant SiLU and persistent GEMM kernels to S5000."""

from __future__ import annotations

import functools
from types import FunctionType

from ..._engine import AttrPatch
from ...backends import musa_available

_TARGET = "megatron.core.inference.moe.batch_invariant"
# Audited on triton 3.2.0+musa4.3.10 and triton-musa 3.2.0+musa5.3.0.
_GATES = (
    "megatron-core >=0.20,<0.21",
    "triton_musa >=3.2,<3.3",
)


def _silu_launcher(original, kernel_name, before, after):
    if not musa_available():
        return None
    import triton
    from megatron.core.fusions.fused_bias_swiglu import weighted_swiglu

    if not callable(getattr(weighted_swiglu, "_torchdynamo_orig_callable", None)):
        return None
    kernel = getattr(original, "__globals__", {}).get(kernel_name)
    if kernel is None or not hasattr(kernel, "fn") or not hasattr(kernel, "src"):
        return None
    replacement = triton.jit(kernel.fn)
    if replacement.src != kernel.src or kernel.src.count(before) != 1:
        return None
    # Preserve all addressing, masks, persistent-grid scheduling and output casts.
    replacement.src = kernel.src.replace(before, after)
    return FunctionType(
        original.__code__,
        {**original.__globals__, kernel_name: replacement},
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )


def _eligible(x, weights):
    import torch

    return (
        type(x) is torch.Tensor
        and x.device.type == "musa"
        and x.dtype == torch.bfloat16
        and type(weights) is torch.Tensor
        and weights.device == x.device
        and weights.dtype == torch.float32
        and torch.musa.get_device_capability(x.device) == (3, 1)
    )


def _mapped(original):
    launch = _silu_launcher(
        original,
        "_swiglu_with_probs_kernel",
        "value = (gate / (1.0 + libdevice.exp(-gate))) * up * prob",
        "value = (gate * tl.sigmoid(gate)) * up * prob",
    )
    if launch is None:
        return None

    @functools.wraps(original)
    def swiglu_with_probs(x, permutation_map, n_used, probs, zero_padding=False):
        implementation = launch if _eligible(x, probs) else original
        return implementation(x, permutation_map, n_used, probs, zero_padding)

    return swiglu_with_probs


def _bounded(original):
    launch = _silu_launcher(
        original,
        "_weighted_silu_mul_bounded_kernel",
        "tmp2 = -tmp1\n        tmp3 = libdevice.exp(tmp2)\n        tmp4 = tl.full([1], 1.0, tl.float32)\n        tmp5 = tmp3 + tmp4\n        tmp6 = tmp1 / tmp5",
        "tmp6 = tmp1 * tl.sigmoid(tmp1)",
    )
    if launch is None:
        return None

    @functools.wraps(original)
    def weighted_silu_mul_bounded(
        y, weights_flat, bound_elems, num_programs=None, xblock=1024
    ):
        implementation = launch if _eligible(y, weights_flat) else original
        return implementation(y, weights_flat, bound_elems, num_programs, xblock)

    return weighted_silu_mul_bounded


class _PersistentKernel:
    def __init__(self, kernel, fp16):
        self.kernel = kernel
        self.fp16 = fp16

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def run(a, *args, **settings):
            # Three FP16 stages of Core's 128 x 256 tile can require 215040
            # bytes on S5000. Its per-block shared memory limit is 196608.
            if a.dtype == self.fp16:
                settings["num_stages"] = 2
            return launch(a, *args, **settings)

        return run


def _persistent_matmul(original):
    if not musa_available():
        return None
    import torch
    import triton

    namespace = getattr(original, "__globals__", {})
    kernel = namespace.get("matmul_kernel_persistent")
    metadata = namespace.get("_matmul_launch_metadata")
    if (
        kernel is None
        or not hasattr(kernel, "fn")
        or not hasattr(kernel, "src")
        or "get_compute_units" not in namespace
    ):
        return None
    replacement = triton.jit(kernel.fn, launch_metadata=metadata)
    hint = ", flatten=True"
    if replacement.src != kernel.src or kernel.src.count(hint) != 1:
        return None
    replacement.src = kernel.src.replace(hint, "")

    def compute_units():
        return torch.musa.get_device_properties(
            torch.musa.current_device()
        ).multi_processor_count

    launch = FunctionType(
        original.__code__,
        {
            **namespace,
            "get_compute_units": compute_units,
            "matmul_kernel_persistent": _PersistentKernel(replacement, torch.float16),
        },
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )

    @functools.wraps(original)
    def matmul_persistent(a, b, bias=None):
        if (
            a.device.type == "musa"
            and b.device == a.device
            and a.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and (bias is None or bias.device == a.device)
            and torch.musa.get_device_capability(a.device) == (3, 1)
        ):
            with torch.musa.device(a.device):
                return launch(a, b, bias.contiguous() if bias is not None else None)
        return original(a, b, bias)

    return matmul_persistent


PATCHES = tuple(
    AttrPatch(
        id=patch_id,
        target=f"{_TARGET}:{name}",
        replace=factory,
        version_gates=_GATES,
        rationale="S5000 Inductor lowers the training SiLU to x * tl.sigmoid(x). The upstream inference kernel's libdevice division rounds differently at BF16 boundaries.",
        strategy="Specialize the reviewed inference launch for BF16 activations and FP32 probabilities. Keep the device bound, map, untouched rows and single final BF16 round.",
        upstream="Megatron Core 0.20.1 batch_invariant.py and compiled weighted_swiglu on torch_musa 2.9.0.post1.",
        remove_when="The original inference and compiled training operators agree bitwise on the documented boundary inputs and masked or bounded launches.",
    )
    for patch_id, name, factory in (
        ("megatron.inference.swiglu.batch-invariant", "swiglu_with_probs", _mapped),
        ("megatron.inference.swiglu.bounded", "weighted_silu_mul_bounded", _bounded),
    )
) + (
    AttrPatch(
        id="megatron.batch-invariant.persistent-matmul",
        target="megatron.core.transformer.custom_layers.batch_invariant_kernels:matmul_persistent",
        replace=_persistent_matmul,
        version_gates=_GATES,
        rebind_prefixes=("megatron",),
        rationale="The vendor Triton tl.range does not accept the flatten hint, Core's compute-unit query falls back to the CPU thread count, and three-stage FP16 GEMM can exceed the S5000 shared memory limit.",
        strategy="Use Core's persistent tile schedule, masks, FP32 accumulation and bias on the input device. Remove the unsupported loop hint, query the actual MUSA multiprocessor count and use two stages for the FP16 tile.",
        upstream="Megatron Core 0.20.1 batch_invariant_kernels.matmul_persistent and torch_musa 2.9.0.post1 device properties.",
        remove_when="The upstream S5000 launcher passes the original replay test and preserves individual output rows across batch sizes.",
    ),
)
