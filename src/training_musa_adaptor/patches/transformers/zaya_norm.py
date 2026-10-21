"""Preserve Zaya L2 normalization and gradients on the audited MUSA 2.9 stack."""

from __future__ import annotations

import ast
import functools
import hashlib
import inspect
import textwrap
from types import FunctionType
from typing import Any

from ..._engine import AttrPatch, compat

_SOURCE_SHA = "53ad9363f016a0d4c4e2a27f437e54956f23bb98e3be3b186b019b70bb735a95"


def replace_norm(original: Any) -> Any:
    if (
        type(original) is not FunctionType
        or original.__closure__
        or getattr(original, "__module__", None)
        != "transformers.models.zaya.modeling_zaya"
        or getattr(original, "__qualname__", None) != "ZayaQKNorm.forward"
    ):
        return None
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    except (OSError, TypeError):
        return None
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return None
    definition = tree.body[0]
    if hashlib.sha256(ast.dump(definition).encode()).hexdigest() != _SOURCE_SHA:
        return None
    namespace: dict[str, Any] = {}
    exec(
        compile(tree, original.__code__.co_filename, "exec", dont_inherit=True),
        original.__globals__,
        namespace,
    )
    baseline = namespace[definition.name]
    if (
        original.__defaults__ != baseline.__defaults__
        or original.__kwdefaults__ != baseline.__kwdefaults__
        or any(
            getattr(original.__code__, name) != getattr(baseline.__code__, name)
            for name in ("co_code", "co_consts", "co_names", "co_varnames")
        )
    ):
        return None
    import torch

    if (
        not hasattr(torch, "musa")
        or torch.version.cuda is not None
        or getattr(torch.version, "hip", None) is not None
    ):
        return None
    if compat.find_spec_without_watchers("triton") is None:
        return None
    # The non-importing probe cannot discover children of an unloaded package.
    # Resolve its backend registry only at this post-gate factory boundary.
    from triton.backends import backends

    if "mtgpu" not in backends:
        return None
    if any(
        getattr(torch, name) is not getattr(torch._C._VariableFunctions, name)
        for name in ("_foreach_mul", "_foreach_div")
    ):
        return None
    from ...backends.zaya_norm import forward as normalize

    owner = original.__globals__.get("ZayaQKNorm")
    plain = (torch.Tensor, torch.nn.Parameter)
    supported = (torch.float32, torch.float16, torch.bfloat16)

    @functools.wraps(original)
    def forward(self, query_states, key_states):
        if (
            type(self) is not owner
            or any(
                type(t) not in plain
                or t.layout != torch.strided
                or t.is_nested
                or t.ndim != 4
                for t in (query_states, key_states)
            )
            or query_states.device.type != "musa"
            or key_states.device != query_states.device
            or query_states.dtype not in supported
            or key_states.dtype != query_states.dtype
            or type(self.temp) not in plain
            or self.temp.device != query_states.device
            or self.temp.dtype not in supported
            or self.temp.ndim != 1
            or self.temp.shape[0] != key_states.shape[-2]
            or type(self.head_dim_scale) not in (int, float)
            or any(
                t.numel() == 0
                or t.shape[-1] > 256
                or t.shape[0] * t.shape[1] * t.shape[2] >= 2**31
                for t in (query_states, key_states)
            )
        ):
            return original(self, query_states, key_states)
        return normalize(query_states, key_states, self.temp, self.head_dim_scale)

    return forward


PATCHES = (
    AttrPatch(
        id="transformers.zaya.qk-norm.precise-musa.torch29",
        target="transformers.models.zaya.modeling_zaya:ZayaQKNorm.forward",
        replace=replace_norm,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "torch >=2.9.0,<2.9.1",
            "torch_musa >=2.9.0,<2.9.1",
            "triton ==3.2.0",
        ),
        rationale="The original strided norm backward fails in muDNN; a layout-only repair still exceeds the independent reference for small-norm FP32 gradients.",
        strategy="For plain four-dimensional MUSA inputs, use device FP64 accumulation with original epsilon, scale, output dtype/layout and learned temperature. Fused eager first-order kernels avoid activation host copies; GPU differentiable rules retain higher derivatives, forward AD and vmap. Compiler tracing exposes an ATen expression validated under Inductor. Preserve original CPU, subclass, unsupported shape/provider and invalid-call behavior; never retry after execution failure.",
        upstream="ZayaQKNorm and its attention caller are unchanged in audited HF v5.15.1-v5.19.0. Native MUSA 08d66e7 BinarycommonDtype copies FP64 Tensor mul/div to CPU; device foreach routes and MTGPU Triton3.2 were probed separately. Runtime gates retain the old 2.7 variant and restrict this implementation to the current 2.9.0 stack.",
        remove_when="Remove when native MUSA norm forward/backward accepts CCA strides and passes zero/small-norm values, input/temperature gradients and functional-transform checks without this precision/layout repair; revalidate compile, graph replay and original training nodes.",
    ),
)
