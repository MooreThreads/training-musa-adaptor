"""Device-side grouped GEMM reference for MUSA.

The upstream MoE grouped-GEMM path requires the fanshiqing ``grouped_gemm``
CUDA extension, which has no MUSA build. This module provides a reference
``ops.gmm`` built from per-expert ``torch.matmul`` so ``GroupedMLP`` keeps its
weights, checkpoint keys and sharding exactly as upstream. It is a performance
fallback, not a second model implementation: one GEMM per local expert.
"""

from __future__ import annotations

import functools
import inspect
import logging
import os
from typing import Any

from ..._engine import AttrPatch
from ...backends import musa_available

__all__ = ["PATCHES"]


logger = logging.getLogger("training_musa_adaptor")

_UTIL = "megatron.core.transformer.moe.grouped_gemm_util"


def _grouped_gemm_module():
    import sys

    return sys.modules.get(_UTIL)


def _vendor_grouped_gemm_missing() -> bool:
    module = _grouped_gemm_module()
    return module is not None and getattr(module, "grouped_gemm", None) is None


def gmm(a, b, tokens_per_expert, trans_b=False):
    """Grouped matmul: ``y[e] = a[e] @ b[e]`` (or ``b[e].T`` with trans_b).

    ``a`` is [num_tokens, K] with tokens already grouped by expert, ``b`` is
    [num_experts, K, N] (trans_b=False), and ``tokens_per_expert`` gives each
    expert's row count. Only the token counts cross to the CPU; every matmul
    stays on the activations' device and autograd flows through the split and
    the concatenation, so empty experts still receive zero gradients instead
    of losing the edge.
    """
    import torch

    if a.ndim != 2 or b.ndim != 3:
        raise ValueError(
            "gmm expects a [tokens, K] and b [experts, K, N] (or [experts, N, K])"
        )
    if tokens_per_expert.ndim != 1 or tokens_per_expert.numel() != b.size(0):
        raise ValueError("tokens_per_expert must contain one count per expert")
    counts = tokens_per_expert.tolist()
    if any(not isinstance(count, int) or count < 0 for count in counts):
        raise ValueError("tokens_per_expert must contain nonnegative integer counts")
    if sum(counts) != a.size(0):
        raise ValueError(
            f"tokens_per_expert sums to {sum(counts)} but a has {a.size(0)} rows"
        )
    if trans_b:
        b = b.transpose(-2, -1)
    if not counts:
        # Even the zero-expert case retains both autograd edges.
        return torch.matmul(a, b.sum(dim=0))
    outputs = [
        torch.matmul(chunk, weight)
        for chunk, weight in zip(a.split(counts), b, strict=True)
    ]
    return torch.cat(outputs, dim=0)


class _GroupedGemmOps:
    """Minimal stand-in for ``grouped_gemm.ops``."""

    gmm = staticmethod(gmm)


def _grouped_gemm_ops(original: Any) -> Any:
    if not _vendor_grouped_gemm_missing():
        return None
    return _GroupedGemmOps()


def _grouped_gemm_is_available(original: Any) -> Any:
    if not _vendor_grouped_gemm_missing():
        return None

    def grouped_gemm_is_available() -> bool:
        return True

    return grouped_gemm_is_available


def _assert_grouped_gemm_is_available(original: Any) -> Any:
    if not _vendor_grouped_gemm_missing():
        return None

    @functools.wraps(original)
    def assert_grouped_gemm_is_available() -> None:
        module = _grouped_gemm_module()
        check = getattr(module, "grouped_gemm_is_available", None)
        if check is not None and not check():
            raise AssertionError(
                "Grouped GEMM is not available. Please run "
                "`pip install git+https://github.com/fanshiqing/grouped_gemm@v1.1.4`."
            )

    return assert_grouped_gemm_is_available


def _te_grouped_wgrad(original):
    """Keep TE's saved/offloaded tensors; replace only plain NT GEMM+bgrad."""
    import inspect

    from ...backends import musa_available

    if not musa_available():
        return None
    # TE releases differ in quantization/workspace options; the GEMM adapter
    # is shared across those audited signatures and binds before dispatch.
    signature = inspect.signature(original)

    @functools.wraps(original)
    def grouped(*args, **kwargs):
        import torch

        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        v = bound.arguments
        a, b, outputs = v["A"], v["B"], v["out"]
        if not (
            v["layout"] == "NT"
            and v["grad"]
            and not v["gelu"]
            and not v["single_output"]
            and v["D_dtype"] is None
            and a
            and len(a) == len(b) == len(outputs)
            and all(
                type(t) is torch.Tensor
                and t.device.type == "musa"
                and t.dtype in (torch.float16, torch.bfloat16, torch.float32)
                for t in (*a, *b, *outputs)
            )
        ):
            return original(*args, **kwargs)
        if not v["use_bias"]:
            return original(*args, **kwargs)
        # MuDNN NT GEMM supports wgrad, but not fused bgrad. Keep its
        # workspace/accumulation semantics and reduce bias separately.
        v["use_bias"] = False
        result, _, gelu_inputs = original(*bound.args, **bound.kwargs)
        return result, [dy.sum(0) for dy in b], gelu_inputs

    return grouped


def _expert_destinations(a, b, out, layout, single, sizes):
    """Validate the entire partition before writing the first caller-owned buffer."""
    if single:
        if (
            layout == "NT"
            or len(out) != 1
            or not isinstance(sizes, (tuple, list))
            or len(sizes) != len(a)
            or any(type(n) is not int or n < 0 for n in sizes)
            or sum(sizes) != out[0].size(0)
        ):
            return None
        dests = out[0].split(sizes, dim=0)
    else:
        if len(out) != len(a):
            return None
        dests = out

    for weight, data, dst in zip(a, b, dests, strict=True):
        inner, cols = weight.shape if layout != "TN" else weight.shape[::-1]
        rows, reduction = data.shape if layout != "NT" else data.shape[::-1]
        if reduction != inner or dst.shape != (rows, cols) or not dst.is_contiguous():
            return None
    return dests


def _deterministic_te_grouped(original):
    if not musa_available():
        return None
    import torch

    # Other TE layout repairs can wrap this callable before GroupedLinear imports it.
    bindings = inspect.unwrap(original).__globals__
    gemm, empty = bindings.get("general_gemm"), bindings.get("_empty_tensor")
    if not callable(empty) or not callable(gemm):
        return None

    @functools.wraps(original)
    def grouped(
        A,
        B,
        out,
        quantization_params,
        out_dtype,
        layout="TN",
        m_splits=None,
        gelu=False,
        grad=False,
        accumulate=False,
        bias=None,
        use_bias=False,
        use_split_accumulator=False,
        D_dtype=None,
        single_output=False,
    ):
        if (
            os.environ.get("NVTE_ALLOW_NONDETERMINISTIC_ALGO") == "0"
            and not use_bias
            and not gelu
            and D_dtype is None
            and layout in ("TN", "NN", "NT")
            and all(
                isinstance(ts, (tuple, list)) for ts in (A, B, out, quantization_params)
            )
            and A
            and out
            and len(A) == len(B) == len(quantization_params)
            and all(q is None for q in quantization_params)
            and all(
                type(t) in (torch.Tensor, torch.nn.Parameter) and t.ndim == 2
                for t in (*A, *B, *out)
            )
            and A[0].device.type == "musa"
            and all(t.device == A[0].device for t in (*A, *B, *out))
            and all(t.dtype == torch.bfloat16 for t in (*A, *B))
            and out[0].dtype in (torch.bfloat16, torch.float32)
            and all(t.dtype == out[0].dtype for t in out)
            and not torch.compiler.is_compiling()
            and not torch.musa.is_current_stream_capturing()
            and torch.musa.get_device_capability(A[0].device) == (3, 1)
        ):
            dests = _expert_destinations(A, B, out, layout, single_output, m_splits)
            if dests is not None:
                for weight, data, dst in zip(A, B, dests, strict=True):
                    if weight.numel() and data.numel():
                        gemm(
                            weight,
                            data,
                            layout=layout,
                            out=dst,
                            out_dtype=dst.dtype,
                            grad=grad,
                            accumulate=accumulate,
                            use_split_accumulator=use_split_accumulator,
                        )
                    elif not accumulate:
                        dst.zero_()
                auxiliaries = [empty()] * len(A)
                return out, auxiliaries, auxiliaries
        return original(
            A,
            B,
            out,
            quantization_params,
            out_dtype,
            layout=layout,
            m_splits=m_splits,
            gelu=gelu,
            grad=grad,
            accumulate=accumulate,
            bias=bias,
            use_bias=use_bias,
            use_split_accumulator=use_split_accumulator,
            D_dtype=D_dtype,
            single_output=single_output,
        )

    return grouped


def _expert_precision_override(original):
    """Honor Core's per-projection precision selection on the split-weight TE ABI."""
    import __future__

    import ast
    import sys
    import textwrap
    from types import CodeType, FunctionType

    te_extension = sys.modules.get("megatron.core.extensions.transformer_engine")
    if (
        not musa_available()
        or getattr(te_extension, "_TE_GROUPED_LINEAR_SUPPORTS_GROUPED_TENSOR", None)
        is not False
        or inspect.unwrap(original) is not original
    ):
        return None
    import torch

    try:
        lines, first = inspect.getsourcelines(original)
    except (OSError, TypeError):
        return None
    definition = ast.parse(textwrap.dedent("".join(lines))).body[0]
    if not isinstance(definition, ast.FunctionDef):
        return None
    # Core builds both TE projections before checking the optional fuser.
    # Keep its quantization/recipe decision and let that decision guard the check.
    pos = next(
        i
        for i, node in enumerate(definition.body)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "self.config.use_transformer_engine_op_fuser"
    )
    check, decision = definition.body[pos : pos + 2]
    if (
        not isinstance(check, ast.If)
        or not isinstance(decision, ast.AnnAssign)
        or ast.unparse(decision.target) != "self._with_fused_impl"
    ):
        return None
    check.test = ast.copy_location(
        ast.parse("self._with_fused_impl", mode="eval").body, check.test
    )
    definition.body[pos : pos + 2] = [decision, check]
    grouped = next(
        node
        for node in definition.body
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) == "self._use_grouped_tensor"
    )
    if ast.unparse(grouped.value) != "self.config.moe_use_grouped_tensor":
        return None
    # This constructor variant is called only when the fuser was requested.
    # An unfused expert uses the native split-weight GroupedLinear interface.
    grouped.value = ast.copy_location(
        ast.parse(
            "self.config.moe_use_grouped_tensor and self._with_fused_impl", mode="eval"
        ).body,
        grouped.value,
    )
    owner = ast.parse("class _Owner:\n    pass")
    owner_cls = owner.body[0]
    assert isinstance(owner_cls, ast.ClassDef)
    owner_cls.body = [definition]
    ast.increment_lineno(owner, first - 1)
    ast.fix_missing_locations(owner)
    root = compile(
        owner,
        original.__code__.co_filename,
        "exec",
        flags=original.__code__.co_flags & __future__.annotations.compiler_flag,
        dont_inherit=True,
    )
    cls = next(node for node in root.co_consts if isinstance(node, CodeType))
    code = next(
        node
        for node in cls.co_consts
        if isinstance(node, CodeType) and node.co_name == original.__name__
    )
    if code.co_freevars != original.__code__.co_freevars:
        return None
    # The original __class__ cell is required for its zero-argument super().
    effective = FunctionType(
        code,
        original.__globals__,
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )
    effective.__kwdefaults__ = original.__kwdefaults__

    @functools.wraps(original)
    def init(
        self, num_local_experts, config, submodules, pg_collection=None, name=None
    ):
        constructor = original
        if (
            config.use_transformer_engine_op_fuser
            and config.quant_recipe is not None
            and torch.musa.is_available()
            and torch.musa.get_device_capability() == (3, 1)
        ):
            constructor = effective
        return constructor(
            self, num_local_experts, config, submodules, pg_collection, name
        )

    return init


PATCHES = (
    AttrPatch(
        id="transformer_engine.grouped-gemm.deterministic-bf16",
        target="transformer_engine.pytorch.module.grouped_linear:general_grouped_gemm",
        replace=_deterministic_te_grouped,
        version_gates=("transformer_engine >=2.13,<2.14", "torch_musa >=2.9,<2.10"),
        rationale="S5000 TE grouped BF16 GEMM varies between identical inputs and weights under NVTE_ALLOW_NONDETERMINISTIC_ALGO=0. The original delayed-wgrad comparison diverges in its first forward even with two reference models.",
        strategy="In the reviewed GroupedLinear binding use TE's own single GEMM per expert for unquantized bias-free BF16 deterministic requests. Preserve destination storage, weight-gradient accumulation, empty experts and TE's auxiliary returns.",
        upstream="MUSA Transformer Engine 2.13.0+496599c8 grouped_linear.py and cpp_extensions/gemm.py, used by Megatron Core 0.20.1 MoE.",
        remove_when="Native BF16 grouped TN, NN and NT replay bit-exactly for identical inputs and the original reference-vs-delayed SGD comparison agrees after every update.",
    ),
    AttrPatch(
        id="transformer_engine.grouped-gemm.wgrad-reference",
        target="transformer_engine.pytorch.cpp_extensions.gemm:general_grouped_gemm",
        rebind_prefixes=("transformer_engine",),
        # TE-side target; its megatron-side consumers (GroupedMLP/TEGroupedLinear
        # offload flows) are present through core_v0.19.0, the newest release
        # line in the checkout. MT-TE 2.0 is the fork with the broken grouped
        # NT+bgrad kernel.
        version_gates=(
            "megatron-core >=0.16,<0.20",
            "transformer_engine >=2.0,<2.1",
        ),
        replace=_te_grouped_wgrad,
        rationale="MT-TE plain grouped NT weight-gradient GEMM with bias fails RunLt in offloading tests.",
        strategy=(
            "Use native grouped GEMM without fused bgrad and separate bias reduction for MUSA NT gradients, "
            "writing the original output buffers and honoring accumulation. TE retains "
            "its autograd and activation offload protocol; FP8 and other layouts stay native. "
            "This adds one bias reduction per expert."
        ),
        upstream="TransformerEngine pytorch/cpp_extensions/gemm.py:general_grouped_gemm",
        remove_when="Remove when native grouped NT+bgrad passes offloading tests and accumulation checks.",
    ),
    AttrPatch(
        id="megatron.moe.grouped-gemm.torch-ops",
        rebind_prefixes=("megatron",),
        target=f"{_UTIL}:ops",
        # megatron/core/transformer/moe/grouped_gemm_util.py (ops,
        # grouped_gemm_is_available, assert_grouped_gemm_is_available) exists
        # from core_v0.5.0 and is removed in core_v0.17.0, which reworks
        # grouped-GEMM backend selection (inference_grouped_gemm_backend):
        # there is nothing to patch beyond that line.
        version_gates=("megatron-core >=0.5,<0.17",),
        replace=_grouped_gemm_ops,
        rationale=(
            "GroupedMLP builds through gg.assert_grouped_gemm_is_available() and "
            "runs gg.ops.gmm, but the fanshiqing grouped_gemm extension is a CUDA "
            "build with no MUSA port, so every grouped-expert construction fails "
            "with 'Grouped GEMM is not available' (72 upstream cases in "
            "dist_checkpointing/models/test_moe_experts.py)."
        ),
        strategy=(
            "When the vendor package is absent, provide a minimal ops namespace "
            "whose gmm splits the activations by tokens_per_expert and runs one "
            "torch.matmul per local expert on the device, honouring trans_b and "
            "concatenating in expert order. Only the token counts cross to the "
            "CPU; autograd flows through the split/cat so empty experts keep "
            "zero (not None) weight gradients, and weight1/weight2 layouts, "
            "checkpoint keys and expert sharding are untouched. Declines when a "
            "real grouped_gemm is importable."
        ),
        upstream=(
            "NVIDIA/Megatron-LM megatron/core/transformer/moe/grouped_gemm_util.py; "
            "fanshiqing/grouped_gemm ops.gmm"
        ),
        remove_when=(
            "Remove when a validated MUSA grouped_gemm (vendor or community) is "
            "installable: disable this patch id and re-run "
            "dist_checkpointing/models/test_moe_experts.py plus a GroupedMLP "
            "forward/backward comparison; delete only if the vendor path passes."
        ),
    ),
    AttrPatch(
        id="megatron.moe.grouped-gemm.available-flag",
        rebind_prefixes=("megatron",),
        target=f"{_UTIL}:grouped_gemm_is_available",
        # Same grouped_gemm_util envelope as the torch-ops fallback
        # (core_v0.5.0 through core_v0.16.x).
        version_gates=("megatron-core >=0.5,<0.17",),
        replace=_grouped_gemm_is_available,
        requires=("megatron.moe.grouped-gemm.torch-ops",),
        rationale=(
            "Consumers gate the grouped path on grouped_gemm_is_available(); "
            "with the reference ops installed the flag must tell the truth "
            "about the fallback instead of reporting a missing vendor package."
        ),
        strategy=(
            "Report True only while the torch-ops fallback is actually applied; "
            "the requires declaration keeps the flag from ever advertising a "
            "fallback that is not installed. Declines when the vendor package "
            "is present."
        ),
        upstream="NVIDIA/Megatron-LM megatron/core/transformer/moe/grouped_gemm_util.py",
        remove_when=(
            "Remove together with megatron.moe.grouped-gemm.torch-ops when a "
            "validated MUSA grouped_gemm is available."
        ),
    ),
    AttrPatch(
        id="megatron.moe.grouped-gemm.assert-noop",
        rebind_prefixes=("megatron",),
        target=f"{_UTIL}:assert_grouped_gemm_is_available",
        # Same grouped_gemm_util envelope as the torch-ops fallback
        # (core_v0.5.0 through core_v0.16.x).
        version_gates=("megatron-core >=0.5,<0.17",),
        replace=_assert_grouped_gemm_is_available,
        requires=("megatron.moe.grouped-gemm.torch-ops",),
        rationale=(
            "GroupedMLP.__init__ asserts availability before building; with the "
            "fallback installed the assertion must consult the patched flag "
            "rather than fail on the absent vendor package."
        ),
        strategy=(
            "Re-check the module's (patched) grouped_gemm_is_available at call "
            "time and keep the upstream error message for the genuinely "
            "unavailable case; becomes a no-op only while the fallback is live."
        ),
        upstream="NVIDIA/Megatron-LM megatron/core/transformer/moe/grouped_gemm_util.py",
        remove_when=(
            "Remove together with megatron.moe.grouped-gemm.torch-ops when a "
            "validated MUSA grouped_gemm is available."
        ),
    ),
    AttrPatch(
        id="megatron.moe.grouped-precision-override",
        target="megatron.core.transformer.moe.experts:TEGroupedMLP.__init__",
        replace=_expert_precision_override,
        version_gates=("megatron-core >=0.20,<0.21", "transformer_engine >=2.13,<2.14"),
        rationale="Core checks for fused grouped operations before consulting the two projection recipes. A high-precision override on either projection selects an unfused expert.",
        strategy="Require the fuser only for experts Core actually schedules through it. On the S5000 TE split-weight ABI use the native grouped linears for the effective unfused path.",
        upstream="Megatron Core 0.20.1 TEGroupedMLP.__init__ and TEGroupedLinear.",
        remove_when="Core resolves precision overrides before checking the fuser and selects a grouped-weight layout supported by TE.",
    ),
)
