"""Qwen3.5 Transformers GDN bindings for audited MUSA execution paths.

The Megatron and mcore-bridge Qwen3.5 paths have separate bindings. The
Transformers path imports the same FLA reference function into each model
module, so it needs its own AttrPatch targets. The shared dispatcher keeps
unsupported calls on the captured reference implementation.

The separate Torch 2.9 head8 repair selects HF's existing Torch implementation
before the FLA compiler can abort; ordinary model head widths keep their backend.
"""

from __future__ import annotations

import functools
import inspect
from types import FunctionType
from typing import Any

from ..._engine import AttrPatch
from ..._engine.compat import distribution_version
from ...ops.gated_delta_rule import make_tilelang_dispatcher

__all__ = ["PATCHES"]


def _replace(original: Any) -> Any:
    return make_tilelang_dispatcher(original)


def replace_small_head_reference(original: Any) -> Any:
    """Avoid the audited FLA compiler abort before launching eight-wide GDN."""
    import torch

    # kernels is optional: without it HF's stub decorator returns the plain
    # fallback function, which dispatch_function wraps below. An installed
    # kernels must match the audited version gate.
    if any(
        distribution_version(name) is None
        for name in (
            "transformers",
            "torch",
            "torch-musa",
            "triton-musa",
            "fla-core",
        )
    ):
        return None

    @functools.wraps(original)
    def factory(func_name, package, internal_path=None):
        decorate = original(func_name, package, internal_path=internal_path)
        if (func_name, package) != ("chunk_gated_delta_rule", "fla"):
            return decorate

        @functools.wraps(decorate)
        def decorate_qwen(reference):
            wrapped = decorate(reference)
            if (
                type(reference) is not FunctionType
                or reference.__name__ != "torch_chunk_gated_delta_rule"
                or reference.__module__
                not in (
                    "transformers.models.qwen3_5.modeling_qwen3_5",
                    "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe",
                )
                or reference.__globals__.get("__name__") != reference.__module__
                or reference.__code__.co_filename
                != reference.__globals__.get("__file__")
            ):
                return wrapped
            signature = inspect.signature(reference)

            def supported(args, kwargs):
                query = args[0] if args else kwargs.get("query")
                if (
                    type(query) is not torch.Tensor
                    or query.device.type != "musa"
                    or query.dtype != torch.bfloat16
                    or query.layout != torch.strided
                    or query.is_nested
                    or query.ndim != 4
                    or query.shape[-1] != 8
                    or not all(query.shape[:3])
                ):
                    return False
                try:
                    bound = signature.bind(*args, **kwargs)
                except TypeError:
                    return False
                bound.apply_defaults()
                call = bound.arguments
                # use_cache is model metadata ignored by both implementations.
                if (
                    set(call.get("kwargs", {})) - {"cu_seqlens", "use_cache"}
                    or call.get("kwargs", {}).get("cu_seqlens") is not None
                ):
                    return False
                if type(call.get("chunk_size")) is not int or call["chunk_size"] != 64:
                    return False
                if any(
                    type(call.get(name)) is not bool
                    for name in ("output_final_state", "use_qk_l2norm_in_kernel")
                ):
                    return False
                for name in ("query", "key", "value", "g", "beta"):
                    tensor: Any = call.get(name)
                    expected_shape = (
                        query.shape
                        if name in ("query", "key", "value")
                        else query.shape[:3]
                    )
                    expected_dtype = torch.float32 if name == "g" else torch.bfloat16
                    if (
                        type(tensor) is not torch.Tensor
                        or tensor.device != query.device
                        or tensor.layout != torch.strided
                        or tensor.shape != expected_shape
                        or tensor.dtype != expected_dtype
                    ):
                        return False
                state = call.get("initial_state")
                return state is None or (
                    type(state) is torch.Tensor
                    and state.device == query.device
                    and state.layout == torch.strided
                    and state.dtype == torch.float32
                    and state.shape == (query.shape[0], query.shape[2], 8, 8)
                )

            if isinstance(wrapped, torch.nn.Module):
                # A fresh Func class belongs to this decoration. Kernelize can
                # still replace its class/forward; keep the instance and metadata.
                owner: Any = type(wrapped)
                if (
                    owner.__module__ != "kernels.layer.layer"
                    or owner.__qualname__ != "_create_func_module.<locals>.Func"
                ):
                    return wrapped
                forward = owner.forward

                @functools.wraps(forward)
                def dispatch(self, *args, **kwargs):
                    if supported(args, kwargs):
                        return reference(*args, **kwargs)
                    return forward(self, *args, **kwargs)

                owner.forward = dispatch
                return wrapped

            @functools.wraps(wrapped)
            def dispatch_function(*args, **kwargs):
                if supported(args, kwargs):
                    return reference(*args, **kwargs)
                return wrapped(*args, **kwargs)

            return dispatch_function

        return decorate_qwen

    return factory


PATCHES = tuple(
    AttrPatch(
        id=f"transformers.{model}.gated-delta-rule.tilelang",
        target=f"transformers.models.{model}.modeling_{model}:torch_chunk_gated_delta_rule",
        replace=_replace,
        rationale=(
            "Qwen3.5's Transformers implementation binds the chunked gated "
            "delta rule in each model module. On MUSA the FLA fallback is the "
            "correctness path but has no native MUSA kernel; route the same "
            "audited bf16 shape envelope through torch-musa-op-extension TileLang when "
            "that optional backend is installed."
        ),
        strategy=(
            "Wrap only the module-local chunk binding. Accept the Transformers "
            "chunk_size keyword as an API-only specialization hint, then use "
            "the shared dispatcher for MUSA bf16 calls; CPU, unsupported "
            "shapes, unknown FLA keywords and missing torch-musa-op-extension delegate "
            "to the captured function."
        ),
        # Audited line: the module-level torch_chunk_gated_delta_rule and
        # torch_recurrent_gated_delta_rule bindings are contract-equal across
        # v5.16.1..v5.19.0 (signature, parameter names/defaults, return
        # structure and decorators unchanged; 5.17 only rewrites the
        # reference internals with solve_triangular), and
        # Qwen3_5GatedDeltaNet calls them by module-global names in every
        # audited version, so the AttrPatch replacement stays visible; the
        # use_kernelized_func decorators (q35 since 5.16.1, q35m since 5.17)
        # only attach opt-in kernelize attributes and do not bypass the
        # default call path. torch_musa follows the shared TileLang
        # dispatcher line (megatron.ssm): the 2.13 stack passed the TileLang
        # JIT/dispatch hardware smoke. <5.20 and <2.14 are conservative
        # re-check bounds (no audited sources/tags beyond 5.19.0 / 2.13).
        version_gates=(
            "transformers >=5.16,<5.20",
            "torch_musa >=2.9.0,<2.14",
        ),
        upstream=(
            f"transformers/models/{model}/modeling_{model}.py:"
            "torch_chunk_gated_delta_rule and Qwen3_5GatedDeltaNet.forward, "
            "Transformers 5.16.1..5.19.0 (module-level binding contract "
            "unchanged; 5.17 rewrites the reference internals; q35m gains "
            "use_kernelized_func in 5.17)"
        ),
        remove_when=(
            "Remove when the Transformers Qwen3.5 path selects a validated "
            "MUSA GDN kernel itself; compare dense and packed forward/backward "
            "with this patch disabled."
        ),
    )
    for model in ("qwen3_5", "qwen3_5_moe")
)

PATCHES += (
    AttrPatch(
        id="transformers.qwen35.gdn-head8.torch-reference",
        target="transformers.integrations.hub_kernels:use_kernel_func_from_hub_with_fallback",
        replace=replace_small_head_reference,
        version_gates=(
            "transformers >=5.16.1,<5.17",
            "torch_musa >=2.9.0,<2.10.0",
            "triton_musa >=3.2,<3.3",
            "fla-core >=0.5,<0.6",
            "kernels >=0.16,<0.17",
        ),
        rationale="Eight-wide BF16 Qwen3.5 GDN backward aborts in the MUSA Triton compiler while lowering FLA chunk_o, preventing tiny dense/MoE training.",
        strategy="Before execution, select the captured HF Torch reference only for plain dense MUSA BF16 Q/K/V/beta with equal heads and width eight, FP32 decay/state and chunk_size=64. Keep the Hub module, explicit kernel ownership, signatures and original delegation for other calls. kernels is optional: without it the HF fallback decorator returns a plain function, wrapped the same way. No kernel retry, host tensor copy or precision-setting change.",
        upstream="Compared Qwen3.5 dense/MoE reference functions, callers and Hub decorator in local HF v5.15.1-v5.19.0. The 5.16.1 reference matches 5.16.0; 5.17 changes normalization/recurrence internals and is excluded. Kernels 0.16.2 creates a fresh Func class; without kernels, HF 5.16.1 use_kernel_forward_from_hub is an identity stub, so the decorator returns its plain wrapped fallback. Current FLA 0.5.2/Triton 3.2/MUSA 2.9.0.post1 head8 abort reproduced; later compiler stacks are unverified.",
        remove_when="Remove after native head8 FLA values, all input/state gradients, repeated calls and Qwen3.5 dense/MoE training pass without this binding on the audited stack.",
    ),
)
